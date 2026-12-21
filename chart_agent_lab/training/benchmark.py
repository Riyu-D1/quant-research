"""Step 3: honest sealed out-of-sample benchmark (final 15% window only).

    python -m chart_agent_lab.training.benchmark prompts            # CPU: causal observations at test decision bars
    python -m chart_agent_lab.training.benchmark generate --model base|ft   # GPU: greedy replies (no labels, no outcomes)
    python -m chart_agent_lab.training.benchmark score              # CPU: lab PaperBroker 1x + 2x costs -> BENCHMARK.md

The LLMs see the same observation format as training, built only from bars <= the decision bar plus a FROZEN
memory snapshot from Train/Val trades. Every subject is executed by ``chart_agent_lab.backend.engine.PaperBroker``
(next-bar-open fills, 10 bps/side fee + 5 bps/side slippage; stress run at 2x both).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chart_agent_lab.backend.engine import AuditLog, Candle, PaperBroker
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.swarm import SWARM_PRESETS
from chart_agent_lab.backend.tournament import _run_preset_slice

from .config import INTERVAL_MS, TRAINING_DIR, DistillConfig
from .data import read_csv
from .schema import parse_reply
from .splits import candles_sha256, compute_windows
from .trajectories import CausalMemory, build_context, chat_prompt

SUBJECTS = ("finetuned", "base", "swarm", "buy_hold")
LABELS = {
    "finetuned": "Qwen2.5-7B-Trading (SFT+DPO)",
    "base": "Qwen2.5-7B-Instruct (zero-shot)",
    "swarm": "Algorithmic Swarm",
    "buy_hold": "Buy-and-Hold",
}


def bench_dir(cfg: DistillConfig) -> Path:
    return cfg.artifacts / "bench"


def load_sealed(cfg: DistillConfig, symbol: str, interval: str) -> tuple[list[Candle], list[Candle]]:
    """Return (warm-up history, sealed test bars) and verify the test window integrity."""
    candles, _ = read_csv(cfg.artifacts / "sealed" / f"{symbol}_{interval}.csv")
    test_w = compute_windows(cfg)["test"]
    iv = INTERVAL_MS[interval]
    warm = [c for c in candles if c.open_time < test_w.start_ms]
    test = [c for c in candles if test_w.contains(c.open_time, iv)]
    manifest = json.loads((cfg.artifacts / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    want = next(
        s["sealed"]["sha256"]
        for s in manifest["series"]
        if s["symbol"] == symbol and s["interval"] == interval
    )
    if candles_sha256(test) != want:
        raise SystemExit(f"sealed test window for {symbol} {interval} changed (sha256 mismatch)")
    return warm, test


def build_prompts(cfg: DistillConfig) -> Path:
    rows = []
    for s in cfg.data.symbols:
        for iv in cfg.data.intervals:
            warm, test = load_sealed(cfg, s, iv)
            full = warm + test
            snap = json.loads((cfg.artifacts / "memory" / f"{s}_{iv}.json").read_text(encoding="utf-8"))
            memory, audit = CausalMemory.from_snapshot(snap), AuditLog(":memory:")
            stride, hist = cfg.bench.decision_stride[iv], cfg.traj.history_bars
            for j in range(0, len(test) - 1, stride):
                i = len(warm) + j
                ctx = build_context(full[i - hist + 1 : i + 1], s, iv, memory, audit)
                rows.append(
                    {
                        "id": f"{s}_{iv}_{j}",
                        "symbol": s,
                        "interval": iv,
                        "test_index": j,
                        "price": ctx.obs["price"],
                        "prompt": chat_prompt(ctx.obs),
                    }
                )
    out = bench_dir(cfg) / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} sealed-test decision prompts -> {out}")
    return out


def generate(cfg: DistillConfig, which: str, adapter: Path | None = None) -> Path:
    import torch

    from .train_common import generate_replies, gpu_report, load_4bit_base, load_tokenizer

    gpu = gpu_report()
    rows = [
        json.loads(x) for x in (bench_dir(cfg) / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tok = load_tokenizer(cfg)
    model = load_4bit_base(cfg, gpu)
    model.config.use_cache = True
    if which == "ft":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter or cfg.artifacts / "adapters" / "dpo"))
    order = sorted(range(len(rows)), key=lambda k: len(rows[k]["prompt"][1]["content"]))
    t0 = time.time()
    replies = generate_replies(
        model, tok, [rows[k]["prompt"] for k in order], cfg.bench.max_new_tokens, cfg.bench.batch_size
    )
    by_id = {rows[k]["id"]: r for k, r in zip(order, replies, strict=True)}
    out = bench_dir(cfg) / f"replies_{which}.jsonl"
    out.write_text(
        "".join(json.dumps({"id": r["id"], "reply": by_id[r["id"]]}) + "\n" for r in rows), encoding="utf-8"
    )
    info = {
        "model": which,
        "prompts": len(rows),
        "minutes": round((time.time() - t0) / 60, 2),
        "gpu": gpu,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    (bench_dir(cfg) / f"generate_{which}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))
    return out


def run_decisions(test: list[Candle], decisions: dict[int, dict[str, Any]], mult: float) -> PaperBroker:
    """Decision made at the close of test bar j is filled by the broker at the open of bar j+1."""
    b = PaperBroker(fee_bps=10.0 * mult, slippage_bps=5.0 * mult)
    for j, c in enumerate(test):
        b.process_bar(c, j)
        d = decisions.get(j)
        if d and d["action"] in ("long", "short") and b.position is None and b.pending is None:
            b.queue_trade(
                d["action"],
                d["size_pct"],
                d.get("stop_loss"),
                d.get("take_profit"),
                d.get("reason", ""),
                signal_index=j,
            )
    b.finalize(test[-1].close, len(test) - 1, test[-1].open_time)
    return b


def _daily(b: PaperBroker, test: list[Candle]) -> dict[str, float]:
    days: dict[str, float] = {}
    for k, eq in enumerate(b.equity):
        t = test[min(k, len(test) - 1)].open_time
        days[datetime.fromtimestamp(t / 1000, tz=UTC).date().isoformat()] = eq / b.initial_cash
    return days


def aggregate(runs: list[tuple[PaperBroker, list[Candle]]]) -> dict[str, Any]:
    """Equal-weight portfolio of the per-series sub-accounts (daily marks); trades pooled."""
    curves = [_daily(b, test) for b, test in runs]
    days = sorted(set().union(*curves))
    last = [1.0] * len(curves)
    port = []
    for d in days:
        for i, c in enumerate(curves):
            last[i] = c.get(d, last[i])
        port.append(sum(last) / len(last))
    port = [1.0, *port]
    rets = [b / a - 1 for a, b in itertools.pairwise(port)]
    mean = sum(rets) / len(rets)
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1))
    peak, mdd = port[0], 0.0
    for v in port:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    trades = [t for b, _ in runs for t in b.trades]
    cash = sum(b.initial_cash for b, _ in runs)
    wins = sum(t.pnl for t in trades if (t.pnl or 0) > 0)
    losses = -sum(t.pnl for t in trades if (t.pnl or 0) < 0)
    return {
        "net_return_pct": round((port[-1] - 1) * 100, 3),
        "sharpe": round(mean / sd * math.sqrt(365), 3) if sd > 1e-12 else 0.0,
        "max_drawdown_pct": round(mdd * 100, 3),
        "win_rate_pct": round(100 * sum(1 for t in trades if (t.pnl or 0) > 0) / len(trades), 2)
        if trades
        else None,
        "profit_factor": round(wins / losses, 3) if losses > 0 else None,
        "trade_count": len(trades),
        "fee_drag_pct": round(100 * sum(t.fee for t in trades) / cash, 3),
        "days": len(days),
    }


def _policy_decisions(
    cfg: DistillConfig, which: str
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, Any]] | None:
    path = bench_dir(cfg) / f"replies_{which}.jsonl"
    if not path.exists():
        return None
    prompts = {
        r["id"]: r
        for r in map(json.loads, (bench_dir(cfg) / "prompts.jsonl").read_text(encoding="utf-8").splitlines())
    }
    out: dict[str, dict[int, dict[str, Any]]] = {}
    valid = trades = 0
    errors: dict[str, int] = {}
    replies = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    for r in replies:
        p = prompts[r["id"]]
        action, errs = parse_reply(r["reply"], p["price"])
        if errs:
            errors[errs[0][:60]] = errors.get(errs[0][:60], 0) + 1
            continue  # invalid output => no order (treated as hold)
        valid += 1
        trades += action["action"] != "hold"
        out.setdefault(f"{p['symbol']}_{p['interval']}", {})[p["test_index"]] = action
    top_err = sorted(errors.items(), key=lambda kv: -kv[1])[:5]
    return out, {
        "replies": len(replies),
        "valid": valid,
        "validity_rate_pct": round(100 * valid / max(1, len(replies)), 2),
        "trade_signals": trades,
        "top_errors": top_err,
    }


def verdict(rows: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    ft, base = rows.get("finetuned"), rows.get("base")
    if ft is None or base is None:
        return "NOT RUN", ["fine-tuned and/or base model replies are missing (GPU stage not executed)"]
    why = []
    if ft["sharpe_2x"] <= 0:
        why.append(f"fails 2x-cost stress (2x Sharpe {ft['sharpe_2x']})")
    if ft["sharpe"] <= base["sharpe"]:
        why.append(f"does not beat base 7B on net Sharpe ({ft['sharpe']} vs {base['sharpe']})")
    if ft["validity_rate_pct"] < 90:
        why.append(f"JSON/tool-call validity only {ft['validity_rate_pct']}%")
    if why:
        return "KILL", why
    beats = [k for k in ("swarm", "buy_hold") if ft["sharpe"] > rows[k]["sharpe"]]
    if len(beats) == 2 and ft["net_return_pct"] > 0:
        return "PASS", [
            "beats base 7B, Algorithmic Swarm and Buy-and-Hold on net Sharpe and survives 2x costs"
        ]
    return "BORDERLINE", [
        f"beats base 7B and survives 2x costs but not {', '.join(LABELS[k] for k in ('swarm', 'buy_hold') if k not in beats) or 'positive net return'}"
    ]


def _fmt(v: Any, suffix: str = "") -> str:
    return "n/a" if v is None else f"{v}{suffix}"


def score(cfg: DistillConfig) -> dict[str, Any]:
    series = [(s, iv) for s in cfg.data.symbols for iv in cfg.data.intervals]
    sealed = {f"{s}_{iv}": load_sealed(cfg, s, iv)[1] for s, iv in series}
    preset = SWARM_PRESETS[cfg.bench.swarm_preset]
    runs: dict[str, dict[str, list[tuple[PaperBroker, list[Candle]]]]] = {
        k: {"1x": [], "2x": []} for k in SUBJECTS
    }
    per_series: dict[str, dict[str, Any]] = {}
    validity: dict[str, Any] = {}
    policies = {}
    for which, key in (("ft", "finetuned"), ("base", "base")):
        got = _policy_decisions(cfg, which)
        if got is not None:
            policies[key], validity[key] = got
    for sid, test in sealed.items():
        per_series[sid] = {}
        plans: dict[str, Any] = {k: policies[k].get(sid, {}) for k in policies}
        plans["buy_hold"] = {
            0: {
                "action": "long",
                "size_pct": 1.0,
                "stop_loss": None,
                "take_profit": None,
                "reason": "buy and hold",
            }
        }
        for k, dec in plans.items():
            for m, mult in (("1x", 1.0), ("2x", cfg.costs.stress_multiplier)):
                runs[k][m].append((run_decisions(test, dec, mult), test))
        sw = _run_preset_slice(
            test, preset["agents"], 10.0, 5.0, PatternRegimeLearner(), collect_events=False
        )
        runs["swarm"]["1x"].append((sw["committee_1x"], test))
        runs["swarm"]["2x"].append((sw["committee_2x"], test))
        for k in SUBJECTS:
            if runs[k]["1x"]:
                per_series[sid][k] = runs[k]["1x"][-1][0].metrics() | {
                    "sharpe_2x": runs[k]["2x"][-1][0].metrics()["net_sharpe"]
                }
    rows: dict[str, dict[str, Any]] = {}
    for k in SUBJECTS:
        if not runs[k]["1x"]:
            continue
        one, two = aggregate(runs[k]["1x"]), aggregate(runs[k]["2x"])
        rows[k] = one | {
            "sharpe_2x": two["sharpe"],
            "net_return_2x_pct": two["net_return_pct"],
            "validity_rate_pct": validity.get(k, {}).get("validity_rate_pct"),
        }
    v, why = verdict(rows)
    windows = compute_windows(cfg)
    result = {
        "verdict": v,
        "reasons": why,
        "aggregate": rows,
        "per_series": per_series,
        "validity": validity,
        "test_window": {
            "start": datetime.fromtimestamp(windows["test"].start_ms / 1000, tz=UTC).isoformat(),
            "end": datetime.fromtimestamp(windows["test"].end_ms / 1000, tz=UTC).isoformat(),
        },
        "test_bars": {sid: len(t) for sid, t in sealed.items()},
        "swarm_preset": cfg.bench.swarm_preset,
        "decision_stride": cfg.bench.decision_stride,
    }
    gen = {
        w: json.loads(p.read_text(encoding="utf-8"))
        for w in ("base", "ft")
        if (p := bench_dir(cfg) / f"generate_{w}.json").exists()
    }
    result["generation"] = gen
    reports = TRAINING_DIR / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "benchmark_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (TRAINING_DIR / "BENCHMARK.md").write_text(render(result), encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": v, "reasons": why, "aggregate": rows}, indent=2))
    return result


def render(r: dict[str, Any]) -> str:
    tw = r["test_window"]
    lines = [
        "# Sealed OOS benchmark — Qwen2.5-7B trading distillation",
        "",
        f"**Verdict: {r['verdict']}** — " + "; ".join(r["reasons"]),
        "",
        (
            f"Sealed test window: {tw['start']} → {tw['end']} (final 15% of the timeline, after a 50-bar purge; never used for "
            "training, labelling or hyper-parameter selection). BTCUSDT/ETHUSDT/SOLUSDT × 5m/15m, Binance public REST candles."
        ),
        (
            "Execution: `chart_agent_lab` PaperBroker, next-bar-open fills, 10 bps/side fee + 5 bps/side slippage; the 2x column "
            "re-runs every subject with 20 bps fee + 10 bps slippage per side. Portfolio = equal-weight six sub-accounts, daily "
            "marks, Sharpe annualised with √365. Invalid LLM output is counted as a hold (no order)."
        ),
        "",
        "| Subject | Net return % | Net Sharpe | 2x-cost Sharpe | Max DD % | Win rate % | Profit factor | Trades | Fee drag % | JSON/tool-call validity % |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in SUBJECTS:
        a = r["aggregate"].get(k)
        if a is None:
            lines.append(f"| {LABELS[k]} | not run | | | | | | | | |")
            continue
        validity = _fmt(a["validity_rate_pct"]) if k in ("finetuned", "base") else "n/a (deterministic)"
        lines.append(
            f"| {LABELS[k]} | {a['net_return_pct']} | {a['sharpe']} | {a['sharpe_2x']} | {a['max_drawdown_pct']} | "
            f"{_fmt(a['win_rate_pct'])} | {_fmt(a['profit_factor'])} | {a['trade_count']} | {a['fee_drag_pct']} | {validity} |"
        )
    lines += [
        "",
        "## Per series (lab `PaperBroker.metrics()`, Sharpe is the lab's per-bar ×√252 convention)",
        "",
        "| Series | Subject | Net return % | Sharpe | 2x Sharpe | Max DD % | Trades |",
        "|---|---|---|---|---|---|---|",
    ]
    for sid, subj in r["per_series"].items():
        for k, m in subj.items():
            lines.append(
                f"| {sid} | {LABELS[k]} | {round(m['net_return'] * 100, 3)} | {m['net_sharpe']} | {m['sharpe_2x']} | "
                f"{round(m['max_drawdown'] * 100, 3)} | {m['trade_count']} |"
            )
    if r["validity"]:
        lines += ["", "## LLM output validity", ""]
        for k, v in r["validity"].items():
            lines.append(
                f"- {LABELS[k]}: {v['valid']}/{v['replies']} valid ({v['validity_rate_pct']}%), {v['trade_signals']} trade signals; top errors: {v['top_errors']}"
            )
    lines += ["", "Raw numbers: `reports/benchmark_metrics.json`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["prompts", "generate", "score"])
    ap.add_argument("--model", choices=["base", "ft"], default="ft")
    ap.add_argument("--adapter")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = DistillConfig.load(args.config)
    if args.step == "prompts":
        build_prompts(cfg)
    elif args.step == "generate":
        generate(cfg, args.model, Path(args.adapter) if args.adapter else None)
    else:
        score(cfg)


if __name__ == "__main__":
    main()
