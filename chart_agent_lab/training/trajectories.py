"""Causal observations + offline expert-rule / hindsight-labelled trajectories (Train/Val only).

Observation at decision bar t is built ONLY from candles with open_time <= t (a trailing window handed to
chart_agent_lab's own extractors). Hindsight labels look at the next ``horizon`` bars of the SAME split, and
are used for selecting/pairing training examples only — never at inference.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from chart_agent_lab.backend.engine import AgentTools, AuditLog, Candle, PaperBroker, _decide_persona_bar
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.memory import Episode, TradeMemory, build_deterministic_lesson
from chart_agent_lab.backend.orderflow import ORDERFLOW_SOURCE_ESTIMATED, compute_orderflow_at
from chart_agent_lab.backend.patterns import analyze_bar, regime_bucket

from .config import INTERVAL_MS, CostConfig, DistillConfig
from .schema import SYSTEM_PROMPT
from .splits import Window

PERSONAS = ("structure_smc", "orderflow_momentum", "mean_reversion_vol")
_DRAW_ARGS = {
    "draw_level": ("price", "label"),
    "draw_zone": ("low", "high", "label"),
    "draw_trendline": ("t1", "p1", "t2", "p2", "label"),
    "draw_fib": ("t1", "p1", "t2", "p2", "label"),
    "draw_measure": ("t1", "p1", "t2", "p2", "label"),
    "draw_note": ("time", "price", "text"),
}


def rnd(x: float | None, price: float | None = None) -> float | None:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    if price is None:
        return round(float(x), 4)
    digits = max(0, 6 - math.floor(math.log10(max(abs(price), 1e-9))) - 1)
    return round(float(x), min(digits, 6))


def _pct(x: float | None, price: float) -> float | None:
    return None if x is None else round((float(x) / price - 1.0) * 100, 3)


class CausalMemory:
    """TradeMemory fed only with episodes whose trade closed before the current decision bar."""

    def __init__(self, cap: int = 400) -> None:
        self.cap = cap
        self.pending: list[tuple[int, Episode]] = []
        self.active: list[Episode] = []
        self.mem = TradeMemory(":memory:")
        self.learner = PatternRegimeLearner()

    def add_pending(self, available_ms: int, ep: Episode) -> None:
        self.pending.append((available_ms, ep))

    def advance(self, now_ms: int) -> None:
        ready = [p for p in self.pending if p[0] <= now_ms]
        if not ready:
            return
        self.pending = [p for p in self.pending if p[0] > now_ms]
        for _, ep in sorted(ready, key=lambda p: p[0]):
            self.mem.add(ep)
            self.active.append(ep)
            self.learner.record_closed_trade(
                agent=ep.agent,
                patterns=ep.patterns,
                regime=ep.regime_label,
                net_pnl_pct=ep.pnl_pct,
                r_multiple=ep.r_multiple,
                fee_drag=ep.fee_drag,
                bar_index=0,
            )
        if len(self.active) > self.cap:
            self.active = self.active[-self.cap // 2 :]
            self.mem = TradeMemory(":memory:")
            for ep in self.active:
                self.mem.add(ep)

    def snapshot(self) -> list[dict[str, Any]]:
        return [ep.__dict__ for ep in self.active[-200:]]

    @classmethod
    def from_snapshot(cls, episodes: list[dict[str, Any]]) -> CausalMemory:
        m = cls()
        for raw in episodes:
            ep = Episode(**raw)
            m.mem.add(ep)
            m.active.append(ep)
            m.learner.record_closed_trade(
                agent=ep.agent,
                patterns=ep.patterns,
                regime=ep.regime_label,
                net_pnl_pct=ep.pnl_pct,
                r_multiple=ep.r_multiple,
                fee_drag=ep.fee_drag,
                bar_index=0,
            )
        return m


@dataclass
class Context:
    window: list[Candle]
    price: float
    analysis: dict[str, Any]
    indicators: dict[str, Any]
    orderflow: dict[str, Any]
    recalled: list[dict[str, Any]]
    regime_label: str
    regime_vec: dict[str, float]
    obs: dict[str, Any] = field(default_factory=dict)


def build_context(
    window: list[Candle], symbol: str, interval: str, memory: CausalMemory, audit: AuditLog
) -> Context:
    """Run the lab's causal extractors on ``window`` (last element = the just-closed decision bar)."""
    idx = len(window) - 1
    c = window[idx]
    tools = AgentTools("observer", window, idx, PaperBroker(), [], audit, memory.mem)
    ind = tools.get_indicators()
    analysis = analyze_bar(window, idx)
    of = compute_orderflow_at(window, idx)
    s, htf = analysis["structure"], analysis["htf"]
    atr = float(ind.get("atr14") or c.close * 0.004)
    regime_vec = {
        "trend": 1.0 if htf.get("trend") == "up" else (-1.0 if htf.get("trend") == "down" else 0.0),
        "volatility": round(atr / max(c.close, 1e-9), 5),
        "rsi": round((ind.get("rsi14") or 50.0) / 100.0, 4),
    }
    recalled = memory.mem.retrieve(regime_vec, agent=None, top_k=3) if memory.active else []
    p = c.close
    fvg = (s.get("fair_value_gaps") or [None])[-1]
    ob = (s.get("order_blocks") or [None])[-1]
    sweep = (s.get("liquidity_sweeps") or [None])[-1]
    sq = s.get("volatility_squeeze") or {}
    recent = window[-6:]
    vol_mean = sum(x.volume for x in window[-30:]) / max(1, len(window[-30:]))
    obs = {
        "symbol": symbol,
        "interval": interval,
        "bar_open_time": c.open_time,
        "price": rnd(p, p),
        "recent_bars_ohlc_vol_ratio": [
            [
                rnd(x.open, p),
                rnd(x.high, p),
                rnd(x.low, p),
                rnd(x.close, p),
                round(x.volume / max(vol_mean, 1e-9), 2),
            ]
            for x in recent
        ],
        "indicators": {
            "ema20_dist_pct": _pct(ind.get("ema20"), p),
            "ema50_dist_pct": _pct(ind.get("ema50"), p),
            "ema200_dist_pct": _pct(ind.get("ema200"), p),
            "rsi14": rnd(ind.get("rsi14")) and round(float(ind["rsi14"]), 1),
            "atr14": rnd(atr, p),
            "atr14_pct": round(atr / p * 100, 3),
            "vwap30_dist_pct": _pct(ind.get("vwap"), p),
        },
        "patterns": analysis["pattern_tags"][:6],
        "structure": {
            "trend": s.get("trend"),
            "bos": s.get("bos"),
            "choch": s.get("choch"),
            "last_fvg": {"dir": fvg["direction"], "low": rnd(fvg["low"], p), "high": rnd(fvg["high"], p)}
            if fvg
            else None,
            "last_order_block": {"dir": ob["direction"], "low": rnd(ob["low"], p), "high": rnd(ob["high"], p)}
            if ob
            else None,
            "last_sweep": sweep["direction"] if sweep else None,
            "squeeze": bool(sq.get("in_squeeze")),
            "squeeze_breakout": sq.get("breakout"),
            "vwap_z": s.get("vwap_zscore"),
            "volume_ratio": s.get("volume_ratio"),
            "session_high": rnd(s.get("session_high"), p),
            "session_low": rnd(s.get("session_low"), p),
        },
        "htf": {
            "trend": htf.get("trend"),
            "support": rnd(htf.get("support"), p),
            "resistance": rnd(htf.get("resistance"), p),
        },
        "orderflow": {
            "source": of.get("source", ORDERFLOW_SOURCE_ESTIMATED),
            "is_real": bool(of.get("is_real", False)),
            "bar_delta": rnd(of.get("delta")),
            "cvd_divergence": of.get("cvd_divergence"),
            "stacked_buy_imbalances": of.get("stacked_buy_imbalances", 0),
            "stacked_sell_imbalances": of.get("stacked_sell_imbalances", 0),
            "session_poc": rnd(of.get("session_poc"), p),
            "session_vah": rnd(of.get("session_vah"), p),
            "session_val": rnd(of.get("session_val"), p),
        },
        "regime": regime_bucket(s, htf),
        "memory": [
            {
                "setup": r["setup"][:60],
                "pnl_pct": round(r["pnl_pct"] * 100, 3),
                "r": round(r["r_multiple"], 2),
                "regime": r["regime_label"],
            }
            for r in recalled
        ],
        "account": {"position": None, "costs_round_trip_bps": 30},
    }
    return Context(window, p, analysis, ind, of, recalled, regime_bucket(s, htf), regime_vec, obs)


def user_prompt(obs: dict[str, Any]) -> str:
    return json.dumps(obs, separators=(",", ":"), sort_keys=True)


def chat_prompt(obs: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(obs)}]


@dataclass
class Candidate:
    kind: str  # persona name | "scalp" | "hold"
    side: str  # long | short | hold
    size_pct: float = 0.0
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""
    patterns: list[str] = field(default_factory=list)
    drawings: list[dict[str, Any]] = field(default_factory=list)
    label: dict[str, Any] = field(default_factory=dict)


def persona_candidates(ctx: Context, memory: CausalMemory, audit: AuditLog) -> list[Candidate]:
    out: list[Candidate] = []
    idx = len(ctx.window) - 1
    c = ctx.window[idx]
    guard = {"paused": False, "size_multiplier": 1.0, "reason": None}
    for name in PERSONAS:
        drawings: list[Any] = []
        tools = AgentTools(name, ctx.window, idx, PaperBroker(), drawings, audit, memory.mem)
        prop, _, _ = _decide_persona_bar(
            name, c, idx, ctx.window, tools, ctx.indicators, ctx.analysis, memory.learner, guard, ctx.recalled
        )
        if prop is None:
            continue
        draws = []
        for call in tools.tool_calls:
            keys = _DRAW_ARGS.get(call["tool"])
            if keys and all(k in call["args"] for k in keys):
                draws.append({"name": call["tool"], "arguments": {k: call["args"][k] for k in keys}})
        out.append(
            Candidate(
                name,
                prop["side"],
                round(max(0.05, min(0.5, prop["size_pct"])), 3),
                rnd(prop["stop_loss"], ctx.price),
                rnd(prop["take_profit"], ctx.price),
                prop["reason"],
                list(prop.get("patterns", [])),
                draws[-3:],
            )
        )
    return out


def scalp_candidates(ctx: Context) -> list[Candidate]:
    """Tight-target scalps: the classic fee-bleeding overtrade used as DPO negatives."""
    p, atr = ctx.price, float(ctx.indicators.get("atr14") or ctx.price * 0.003)
    out = []
    for side, sgn in (("long", 1.0), ("short", -1.0)):
        sl, tp = rnd(p - sgn * 0.6 * atr, p), rnd(p + sgn * 0.6 * atr, p)
        out.append(
            Candidate(
                "scalp",
                side,
                0.5,
                sl,
                tp,
                f"quick {side} scalp on last-bar momentum",
                [],
                [{"name": "draw_level", "arguments": {"price": rnd(p, p), "label": "scalp entry"}}],
            )
        )
    return out


def simulate(future: list[Candle], cand: Candidate, costs: CostConfig, interval_ms: int) -> dict[str, Any]:
    """Offline hindsight label: run the candidate through the lab PaperBroker over ``future`` bars."""
    b = PaperBroker(fee_bps=costs.fee_bps, slippage_bps=costs.slippage_bps)
    b.queue_trade(cand.side, 1.0, cand.stop_loss, cand.take_profit, cand.reason, signal_index=0)
    closed = None
    for i, bar in enumerate(future):
        closed = b.process_bar(bar, i + 1)
        if closed is not None:
            break
    if closed is None:
        last = future[-1]
        closed = b.finalize(last.close, len(future), last.open_time)
    assert closed is not None and closed.exit is not None
    gross = (closed.exit / closed.entry - 1.0) * (1 if closed.side == "long" else -1)
    closed_time = int(closed.closed_time or future[-1].open_time)
    return {
        "net_ret": round(float(closed.pnl_pct or 0.0), 6),
        "gross_ret": round(gross, 6),
        "r": round(float(closed.r_multiple or 0.0), 3),
        "exit": closed.reason.split("close=")[-1],
        "closed_time": closed_time,
        "available_ms": closed_time + interval_ms,
    }


def _levels(ctx: Context) -> list[dict[str, Any]]:
    htf = ctx.obs["htf"]
    out = []
    if htf.get("support") is not None:
        out.append({"name": "draw_level", "arguments": {"price": htf["support"], "label": "HTF support"}})
    if htf.get("resistance") is not None:
        out.append(
            {"name": "draw_level", "arguments": {"price": htf["resistance"], "label": "HTF resistance"}}
        )
    return out


def _analysis_text(ctx: Context, cand: Candidate) -> str:
    """Rationale written ONLY from causal observation fields (never from the hindsight label)."""
    o = ctx.obs
    of = o["orderflow"]
    delta = "positive" if (of["bar_delta"] or 0) > 0 else "negative"
    tags = ", ".join(o["patterns"][:3]) or "no fresh pattern"
    base = f"HTF {o['htf']['trend']} ({o['regime']}); {tags}; RSI {o['indicators']['rsi14']}; estimated delta {delta}"
    base += f", {of['cvd_divergence']}." if of["cvd_divergence"] else "."
    if cand.side == "hold":
        return base + " Expected move does not clearly beat ~30 bps round-trip costs here, so stand aside."
    risk = abs(ctx.price - float(cand.stop_loss or ctx.price))
    reward = abs(float(cand.take_profit or ctx.price) - ctx.price)
    rr = reward / risk if risk > 0 else 0.0
    return (
        base + f" {cand.side.capitalize()} setup ({cand.kind.replace('_', ' ')}) targets {rr:.1f}R vs costs."
    )


def reply_json(ctx: Context, cand: Candidate) -> str:
    if cand.side == "hold":
        calls = _levels(ctx)[:2] + [{"name": "hold", "arguments": {"reason": cand.reason or HOLD_REASON}}]
    else:
        draws = (cand.drawings or [])[:1] + [
            {"name": "draw_level", "arguments": {"price": cand.stop_loss, "label": "SL"}},
            {"name": "draw_level", "arguments": {"price": cand.take_profit, "label": "TP"}},
        ]
        calls = draws[-3:] + [
            {
                "name": "open_paper_trade",
                "arguments": {
                    "side": cand.side,
                    "size_pct": cand.size_pct,
                    "stop_loss": cand.stop_loss,
                    "take_profit": cand.take_profit,
                    "reason": cand.reason[:120],
                },
            }
        ]
    return json.dumps({"analysis": _analysis_text(ctx, cand), "tool_calls": calls}, separators=(",", ":"))


HOLD_REASON = "no edge after ~30 bps round-trip costs in this regime"


def generate_series(
    candles: list[Candle],
    symbol: str,
    interval: str,
    windows: dict[str, Window],
    cfg: DistillConfig,
    splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, Any]:
    """Label every ``stride``-th bar of the requested splits; returns labelled decisions per split.

    ``candles`` must not contain sealed-test bars (checked). The decision bar's observation uses only the
    trailing ``history_bars`` window ending at that bar; its label uses the next ``horizon`` bars, which
    must all lie inside the same split window.
    """
    iv = INTERVAL_MS[interval]
    if any(c.open_time + iv > windows["test"].start_ms for c in candles):
        raise ValueError("sealed test bars passed to trajectory generation")
    stride, horizon, hist = cfg.traj.stride[interval], cfg.traj.horizon_bars[interval], cfg.traj.history_bars
    memory, audit = CausalMemory(), AuditLog(":memory:")
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}
    for split in splits:
        w = windows[split]
        idxs = [i for i, c in enumerate(candles) if w.contains(c.open_time, iv)]
        if not idxs:
            continue
        first, last = idxs[0], idxs[-1]
        for i in range(first, last + 1, stride):
            if i < hist or i + horizon > last:
                continue
            future = candles[i + 1 : i + 1 + horizon]
            label_end = future[-1].open_time + iv
            if label_end > w.end_ms:
                continue
            now = candles[i].open_time
            memory.advance(now + iv)  # only trades that closed by the close of bar i are recalled
            ctx = build_context(candles[i - hist + 1 : i + 1], symbol, interval, memory, audit)
            personas = persona_candidates(ctx, memory, audit)
            scalps = scalp_candidates(ctx)
            for cand in personas + scalps:
                cand.label = simulate(future, cand, cfg.costs, iv)
            if personas:
                taken = max(personas, key=lambda c: c.size_pct)
                lab = taken.label
                memory.add_pending(
                    lab["available_ms"],
                    Episode(
                        agent="teacher",
                        regime=ctx.regime_vec,
                        setup=taken.reason.split(";")[0],
                        lesson=build_deterministic_lesson(
                            taken.reason.split(";")[0],
                            taken.patterns,
                            lab["net_ret"],
                            lab["r"],
                            0.0,
                            lab["exit"],
                        ),
                        pnl_pct=lab["net_ret"] * taken.size_pct,
                        r_multiple=lab["r"],
                        fee_drag=0.0,
                        created_at=lab["closed_time"] / 1000.0,
                        patterns=taken.patterns,
                        regime_label=ctx.regime_label,
                    ),
                )
            out[split].append(
                {
                    "symbol": symbol,
                    "interval": interval,
                    "split": split,
                    "decision_time": now,
                    "label_end_time": label_end,
                    "ctx": ctx,
                    "personas": personas,
                    "scalps": scalps,
                }
            )
    return {"decisions": out, "memory": memory.snapshot()}


def _meta(d: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "symbol": d["symbol"],
        "interval": d["interval"],
        "split": d["split"],
        "decision_time": d["decision_time"],
        "label_end_time": d["label_end_time"],
        "regime": d["ctx"].regime_label,
        **extra,
    }


def _label(c: Candidate) -> str:
    if c.side == "hold":
        return "hold"
    return ("fee_bleed_" if c.kind == "scalp" else "") + f"{c.kind}_{c.side}"


def select_examples(
    decisions: list[dict[str, Any]], cfg: DistillConfig, split: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """SFT = top winners (>= min_win_r net of costs) + disciplined holds on negative-EV bars.

    DPO pairs are built on the SAME decision bar (identical regime): chosen winner vs a losing trade,
    or chosen hold vs the tempting persona trade / fee-bleeding scalp that lost after costs.
    """
    rng = random.Random(f"{cfg.traj.seed}:{split}")
    t = cfg.traj
    winners: list[tuple[float, dict[str, Any], Candidate]] = []
    holds: list[tuple[int, dict[str, Any], Candidate]] = []
    dpo_win: list[tuple[dict[str, Any], Candidate, Candidate]] = []
    dpo_hold: list[tuple[dict[str, Any], Candidate, Candidate]] = []
    for d in decisions:
        trades = d["personas"] + d["scalps"]
        wins = [c for c in trades if c.label["r"] >= t.min_win_r and c.label["net_ret"] > 0]
        losers = [c for c in trades if c.label["net_ret"] <= 0]
        if wins:
            best = max(wins, key=lambda c: c.label["r"])
            winners.append((best.label["r"], d, best))
            if losers:
                persona_losers = [c for c in losers if c.kind != "scalp"]
                dpo_win.append((d, best, min(persona_losers or losers, key=lambda c: c.label["net_ret"])))
        elif trades and not any(c.label["net_ret"] > 0 for c in trades):
            hold = Candidate("hold", "hold", reason=HOLD_REASON, label={"net_ret": 0.0, "r": 0.0})
            tempting = [c for c in d["personas"] if c.label["net_ret"] <= 0]
            holds.append((1 if tempting else 0, d, hold))
            dpo_hold.append(
                (d, hold, tempting[0] if tempting else min(d["scalps"], key=lambda c: c.label["net_ret"]))
            )
    winners.sort(key=lambda x: x[0], reverse=True)
    keep_w = winners[: int(len(winners) * t.top_win_frac)]
    rng.shuffle(holds)
    holds.sort(key=lambda x: x[0], reverse=True)  # restraint where a persona WANTED to trade comes first
    max_sft = t.max_sft_train if split == "train" else t.max_sft_val
    n_w = min(len(keep_w), max_sft // 2)
    n_h = min(len(holds), int(n_w * t.hold_per_win), max_sft - n_w)
    sft_src = [(d, c) for _, d, c in rng.sample(keep_w, n_w)] + [(d, c) for _, d, c in holds[:n_h]]
    sft = [
        {
            "messages": chat_prompt(d["ctx"].obs)
            + [{"role": "assistant", "content": reply_json(d["ctx"], c)}],
            "meta": _meta(d, label=_label(c), r=c.label.get("r"), net_ret=c.label.get("net_ret")),
        }
        for d, c in sft_src
    ]
    rng.shuffle(sft)
    max_dpo = t.max_dpo_train if split == "train" else t.max_dpo_val
    n_dw = min(len(dpo_win), max_dpo // 2)
    n_dh = min(len(dpo_hold), max_dpo - n_dw)
    pairs = rng.sample(dpo_win, n_dw) + rng.sample(dpo_hold, n_dh)
    dpo = [
        {
            "prompt": chat_prompt(d["ctx"].obs),
            "chosen": [{"role": "assistant", "content": reply_json(d["ctx"], ch)}],
            "rejected": [{"role": "assistant", "content": reply_json(d["ctx"], rj)}],
            "meta": _meta(
                d,
                chosen_label=_label(ch),
                rejected_label=_label(rj),
                chosen_net_ret=ch.label.get("net_ret"),
                rejected_net_ret=rj.label.get("net_ret"),
            ),
        }
        for d, ch, rj in pairs
    ]
    rng.shuffle(dpo)
    stats = {
        "decision_bars": len(decisions),
        "winner_bars": len(winners),
        "negative_ev_bars": len(holds),
        "sft_rows": len(sft),
        "sft_wins": n_w,
        "sft_holds": n_h,
        "dpo_rows": len(dpo),
        "dpo_win_pairs": n_dw,
        "dpo_hold_pairs": n_dh,
    }
    return sft, dpo, stats
