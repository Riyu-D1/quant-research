#!/usr/bin/env python3
"""Auto-loop research runner.

All strategy trials are preregistered in results/auto_loop/trials.csv before
any model fitting or backtest evaluation. Research data is hard-capped before
2026-06-01 by quant_research.holdout_guard.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import funding_carry as FC
from quant_research.auto_loop import AUTO_LOOP_BASE_TRIALS, TrialLedger
from quant_research.crypto_microstructure import download_perp_daily, merge_daily_funding
from quant_research.deflated import deflated_sharpe
from quant_research.fx_research import load_fx_data, run_fx_trial
from quant_research.microstrategy import MicroConfig, run_micro_factor_trial, run_microstructure_trial
from quant_research.multiasset_research import WIDE_ETF_UNIVERSE, load_etf_panel, run_etf_trend

LEDGER_PATH = REPO / "results" / "auto_loop" / "trials.csv"
ARTIFACT_DIR = REPO / "results" / "auto_loop"
CACHE_DIR = REPO / "data" / "cache"
DOC_PATH = REPO / "docs" / "AUTO_LOOP.md"
# Completed but not decision-eligible: AL0001 crashed in the reporting harness;
# AL0002 scored multi-asset Sharpe without subtracting the cash return. Both
# rows stay in the immutable ledger and in the true trial count.
NON_DECISION_TRIALS = {"AL0001", "AL0002"}
# The repaired phase-20 run is a killed fixed-spec experiment; its stress rows
# and flat hold-out rows count toward the total but are not alpha candidates.
PHASE20_TRIALS = {f"AL{n:04d}" for n in range(18, 26)}

BASE_FEATURES = (
    "ret_1", "ret_3", "ret_7", "ret_30", "vol_20", "taker_ratio", "taker_z30",
    "volume_z30", "count_z30", "adv_log",
)
FUNDING_FEATURES = ("funding_1", "funding_3", "funding_7")

PHASE20_VARIANTS = {
    "phase20_relaxed_entry_l7": {
        "hypothesis": "The hedged funding-carry structure trades often enough at the still cost-aware 2x one-way entry threshold to retain net edge with fixed seven-day funding ranking",
        "lookback": 7,
        "entry_cost_multiplier": 1.0,
    },
    "phase20_cross_sectional_l7": {
        "hypothesis": "Continuously holding the highest-ranked hedged funding-carry pairs captures a persistent cross-sectional funding spread after costs",
        "lookback": 7,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": False,
    },
    "phase20_cross_sectional_l14": {
        "hypothesis": "A fourteen-day funding ranking stabilizes continuous hedged funding-carry positions enough for the gross spread to survive costs",
        "lookback": 14,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": False,
    },
    "phase20_cross_sectional_l14_band2": {
        "hypothesis": "A 2% rebalance band cuts economically unnecessary daily hedge rebalancing enough for continuous fourteen-day funding carry to survive costs",
        "lookback": 14,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": False,
        "rebalance_band": 0.02,
    },
    "phase20_cross_sectional_l14_sticky": {
        "hypothesis": "Top-five entry with top-ten exit hysteresis cuts funding-carry membership churn enough for the gross hedged spread to survive costs",
        "lookback": 14,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": False,
        "positive_score_required": False,
        "exit_rank": 10,
    },
    "phase20_cross_sectional_l30_monthly": {
        "hypothesis": "Monthly rotation of thirty-day hedged funding-carry rankings cuts membership turnover enough for persistent post-2021 net carry",
        "lookback": 30,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": False,
        "positive_score_required": False,
        "rebalance_days": 30,
        "rebalance_band": 0.02,
    },
    "phase20_amortized_l30_monthly": {
        "hypothesis": "Amortizing round-trip cost over the monthly holding period selects economically positive funding-carry trades without continuous churn",
        "lookback": 30,
        "entry_cost_multiplier": 1.0,
        "absolute_threshold": True,
        "positive_score_required": False,
        "rebalance_days": 30,
        "rebalance_band": 0.02,
        "cost_amortization_days": 30,
    },
}

TRIAL_CONFIGS = {
    "micro_orderflow_lgbm_1d": MicroConfig(
        hypothesis="Crypto daily order-flow/microstructure features predict next-day cross-sectional returns with LightGBM",
        feature_set=BASE_FEATURES,
    ),
    "micro_orderflow_funding_lgbm_1d": MicroConfig(
        hypothesis="Adding settled funding history improves daily crypto microstructure cross-sectional predictions",
        feature_set=BASE_FEATURES + FUNDING_FEATURES,
    ),
    "micro_orderflow_lgbm_1d_q3": MicroConfig(
        hypothesis="A smaller top/bottom basket raises conviction but may concentrate the crypto microstructure edge",
        feature_set=BASE_FEATURES + FUNDING_FEATURES,
        top_bottom=3,
    ),
    "micro_orderflow_lgbm_7d_hold7": MicroConfig(
        hypothesis="A seven-day funding-aware crypto order-flow LightGBM label with weekly holding reduces turnover enough to leave net edge",
        feature_set=BASE_FEATURES,
        horizon_days=7,
        rebalance_days=7,
    ),
    "micro_orderflow_lgbm_1d_q3_hold7": MicroConfig(
        hypothesis="The stronger concentrated daily crypto order-flow signal persists enough over weekly holding to survive lower turnover costs",
        feature_set=BASE_FEATURES + FUNDING_FEATURES,
        horizon_days=1,
        rebalance_days=7,
        top_bottom=3,
    ),
    "micro_orderflow_funding_lgbm_7d_hold7": MicroConfig(
        hypothesis="Funding features improve a seven-day funding-aware crypto order-flow LightGBM label with weekly holding",
        feature_set=BASE_FEATURES + FUNDING_FEATURES,
        horizon_days=7,
        rebalance_days=7,
    ),
}

ETF_TRIALS = {
    "etf_trend_vote_voltarget": "Multi-asset vote trend with inverse-vol sizing and 10% vol target survives ETF trading costs",
    "etf_tsmom12_voltarget": "Multi-asset 12-month time-series momentum with inverse-vol sizing and 10% vol target survives ETF trading costs",
    "etf_trend_vote_wide": "A wider pre-2008-inception multi-asset ETF universe adds enough breadth for vote trend to survive costs",
}

MICRO_FACTOR_TRIALS = {
    "micro_taker_reversal": ("taker_z30", -1, "Crypto taker-flow extremes mean-revert cross-sectionally after liquidity and cost filters"),
    "micro_taker_momentum": ("taker_z30", 1, "Crypto taker-flow imbalance persists cross-sectionally after liquidity and cost filters"),
    "micro_ret7_reversal": ("ret_7", -1, "Crypto seven-day winners and losers mean-revert cross-sectionally after liquidity and cost filters"),
    "micro_ret30_momentum": ("ret_30", 1, "Crypto thirty-day momentum persists cross-sectionally after liquidity and cost filters"),
}

MICRO_HOLDING_TRIALS = {
    "micro_taker_momentum_7d": ("taker_z30", 1, {"rebalance_days": 7},
        "Weekly rebalancing lets positive gross crypto taker-flow momentum survive lower turnover costs"),
    "micro_ret30_momentum_7d": ("ret_30", 1, {"rebalance_days": 7},
        "Weekly rebalancing lets positive gross crypto thirty-day momentum survive lower turnover costs"),
    "micro_ret30_momentum_7d_q10": ("ret_30", 1, {"rebalance_days": 7, "top_bottom": 10},
        "A wider weekly crypto momentum basket reduces concentration and turnover while retaining gross momentum"),
    "micro_funding_carry_7d": ("funding_7", -1, {"rebalance_days": 7},
        "Shorting high-funding perps and long low-funding perps captures weekly cross-sectional funding carry after one-leg costs"),
}

FX_TRIALS = {
    "fx_carry": "Publication-lagged FX carry top-vs-bottom basket survives 3bps execution costs",
    "fx_carry3": "A broader three-versus-three publication-lagged FX carry basket diversifies crash risk enough to raise net Sharpe",
    "fx_carry_trend": "Publication-lagged FX carry filtered by six-month momentum survives 3bps execution costs",
    "fx_trend": "Six-month FX time-series momentum without carry survives 3bps execution costs",
}


def log(msg: str) -> None:
    print(f"[auto-loop {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    try:
        x = float(obj)
    except (TypeError, ValueError):
        return str(obj)
    return x if math.isfinite(x) else None


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False))


def load_spec() -> dict:
    return yaml.safe_load((REPO / "configs" / "experiments" / "phase20_funding_carry.yaml").read_text())


def universe_symbols(spec: dict) -> list[str]:
    path = CACHE_DIR / "micro_universe.json"
    if path.exists():
        return json.loads(path.read_text())
    scan = CACHE_DIR / "funding_scan" / "funding.parquet"
    if scan.exists():
        syms = sorted(pd.read_parquet(scan)["perp"].unique())
    else:
        syms = sorted(FC.discover_mappings(spec))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(syms))
    return syms


def load_funding_events() -> pd.DataFrame:
    scan = CACHE_DIR / "funding_scan" / "funding.parquet"
    if scan.exists():
        return pd.read_parquet(scan)
    raise FileNotFoundError("funding scan cache is not ready yet")


def load_micro_daily(spec: dict, start: str = "2020-01-01", end: str = "2026-05-31") -> pd.DataFrame:
    merged_path = CACHE_DIR / "micro_daily_merged.pkl"
    meta_path = CACHE_DIR / "micro_daily_merged.json"
    want = {"start": start, "end": end}
    if merged_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == want:
        return pd.read_pickle(merged_path)
    syms = universe_symbols(spec)
    log(f"downloading/loading daily perp klines for {len(syms)} symbols")
    daily = download_perp_daily(
        syms, start, end, CACHE_DIR / "micro_daily", workers=int(spec["data"]["workers"]),
        base_url=spec["data"]["base_url"], s3_url=spec["data"]["s3_url"],
        timeout=int(spec["data"]["request_timeout"]), retries=int(spec["data"]["retries"]),
    )
    funding = load_funding_events()
    merged = merge_daily_funding(daily, funding)
    merged.to_pickle(merged_path)
    meta_path.write_text(json.dumps(want))
    return merged


def run_etf_trial(name: str, hypothesis: str, ledger: TrialLedger) -> dict:
    data_start, data_end = "2008-01-01", "2026-05-31"
    tid = ledger.preregister(hypothesis, {
        "trial": name, "model": "fixed causal trend rule", "universe": "liquid broad ETFs",
        "cost_model": "7.5bps per side plus sell fee; stress 15bps",
    }, data_start, data_end)
    try:
        ret = load_etf_panel(data_start, data_end, CACHE_DIR / "etf_yahoo",
                             tickers=WIDE_ETF_UNIVERSE if name == "etf_trend_vote_wide" else None)
        result = run_etf_trend(ret, name)
        result["config"] = {"kind": name, "data_start": data_start, "data_end": data_end}
        artifact = ARTIFACT_DIR / f"{tid}_{name}.json"
        write_json(artifact, compact_result(result))
        result["base"]["daily"]["net"].to_frame("net").to_csv(ARTIFACT_DIR / f"{tid}_{name}_daily.csv")
        metrics = {k: result["base"][k] for k in (
            "net_sharpe", "gross_sharpe", "sharpe_ex_best_year", "mdd", "turnover_ann", "costs",
            "top_symbol_pnl_share", "n_days", "start", "end")}
        metrics["beta"] = result["base"]["beta_spy"]
        metrics.update({
            "passed": result["passed"], "kill_rules": result["kill_rules"],
            "stress_2x_net_sharpe": result["stress_2x"]["net_sharpe"],
            "artifact": str(artifact.relative_to(REPO)),
        })
        ledger.complete(tid, metrics)
        log(f"{name} complete: net Sharpe {metrics['net_sharpe']:.3f}, passed={result['passed']}")
        return result
    except Exception as e:
        ledger.fail(tid, e)
        raise


def run_fx_candidate(name: str, hypothesis: str, ledger: TrialLedger) -> dict:
    data_start, data_end = "2004-01-01", "2026-05-31"
    tid = ledger.preregister(hypothesis, {
        "trial": name, "model": "fixed causal FX carry/trend rule", "universe": "EUR JPY GBP AUD CAD CHF NZD vs USD",
        "rates": "OECD/FRED 3m interbank monthly, shifted two observations", "cost_model": "3bps per side; stress 6bps",
    }, data_start, data_end)
    try:
        data = load_fx_data(data_start, data_end, CACHE_DIR / "fx")
        result = run_fx_trial(data, name)
        result["config"] = {"kind": name, "data_start": data_start, "data_end": data_end}
        artifact = ARTIFACT_DIR / f"{tid}_{name}.json"
        write_json(artifact, compact_result(result))
        result["base"]["daily"]["net"].to_frame("net").to_csv(ARTIFACT_DIR / f"{tid}_{name}_daily.csv")
        metrics = {k: result["base"][k] for k in (
            "net_sharpe", "gross_sharpe", "sharpe_ex_best_year", "mdd", "turnover_ann", "costs",
            "top_symbol_pnl_share", "n_days", "start", "end")}
        metrics["beta"] = result["base"]["beta_spy"]
        metrics.update({"passed": result["passed"], "kill_rules": result["kill_rules"],
                        "stress_2x_net_sharpe": result["stress_2x"]["net_sharpe"],
                        "artifact": str(artifact.relative_to(REPO))})
        ledger.complete(tid, metrics)
        log(f"{name} complete: net Sharpe {metrics['net_sharpe']:.3f}, passed={result['passed']}")
        return result
    except Exception as e:
        ledger.fail(tid, e)
        raise


def run_micro_factor_candidate(name: str, spec_tuple: tuple, ledger: TrialLedger) -> dict:
    if len(spec_tuple) == 3:
        factor, direction, hypothesis = spec_tuple
        overrides = {}
    else:
        factor, direction, overrides, hypothesis = spec_tuple
    spec = load_spec()
    cfg = MicroConfig(hypothesis=hypothesis, feature_set=(factor,), **overrides)
    tid = ledger.preregister(hypothesis, {
        "trial": name, "model": "fixed causal cross-sectional factor", "factor": factor, "direction": direction,
        "top_bottom": cfg.top_bottom, "min_adv30_usd": cfg.min_adv30_usd,
        "cost_model": "perp 5bps taker + tiered slippage", "rebalance_days": cfg.rebalance_days,
    }, "2020-01-01", cfg.test_end)
    try:
        daily = load_micro_daily(spec, "2020-01-01", cfg.test_end)
        result = run_micro_factor_trial(daily, cfg, factor, direction)
        artifact = ARTIFACT_DIR / f"{tid}_{name}.json"
        write_json(artifact, compact_result(result))
        result["base"]["daily"]["net"].to_frame("net").to_csv(ARTIFACT_DIR / f"{tid}_{name}_daily.csv")
        metrics = {k: result["base"][k] for k in (
            "net_sharpe", "gross_sharpe", "sharpe_ex_best_year", "mdd", "turnover_ann", "costs",
            "beta_btc", "top_symbol_pnl_share", "n_days", "start", "end")}
        metrics["beta"] = metrics.pop("beta_btc")
        metrics.update({"passed": result["passed"], "kill_rules": result["kill_rules"],
                        "stress_2x_net_sharpe": result["stress_2x"]["net_sharpe"],
                        "artifact": str(artifact.relative_to(REPO))})
        ledger.complete(tid, metrics)
        log(f"{name} complete: net Sharpe {metrics['net_sharpe']:.3f}, passed={result['passed']}")
        return result
    except Exception as e:
        ledger.fail(tid, e)
        raise


def compact_result(result: dict) -> dict:
    out = {"passed": result["passed"], "kill_rules": result["kill_rules"], "config": result.get("config", {})}
    for key in ("base", "stress_2x"):
        r = result[key]
        out[key] = {k: v for k, v in r.items() if k not in {"daily", "contrib"}}
    return out


def sharpe_excluding_best_year_simple(r: pd.Series, periods: float = 365.0) -> float:
    best_year = r.groupby(r.index.year).sum().idxmax()
    x = r[r.index.year != best_year].dropna()
    sd = float(x.std())
    return float(x.mean() / sd * math.sqrt(periods)) if len(x) > 1 and sd > 0 else 0.0


def positive_symbol_share(contrib: pd.DataFrame) -> float:
    total = contrib.sum(axis=0)
    den = float(total.clip(lower=0.0).sum())
    return float(total.max() / den) if den > 0 and len(total) else 0.0


def run_phase20_variant(name: str, spec_override: dict, ledger: TrialLedger) -> dict:
    data_start, data_end = "2020-01-01", "2026-05-31"
    eval_start = "2021-01-01"
    tid = ledger.preregister(spec_override["hypothesis"], {
        "trial": name, "base_spec": "phase20_funding_carry.yaml", "lookback": spec_override["lookback"],
        "entry_cost_multiplier": spec_override["entry_cost_multiplier"],
        "absolute_threshold": spec_override.get("absolute_threshold", True),
        "rebalance_band": spec_override.get("rebalance_band", 0.0),
        "positive_score_required": spec_override.get("positive_score_required", True),
        "exit_rank": spec_override.get("exit_rank", 0),
        "rebalance_days": spec_override.get("rebalance_days", 1),
        "cost_amortization_days": spec_override.get("cost_amortization_days", 1),
        "cost_model": "unchanged perp 5bps/spot 10bps + tiered slippage",
    }, data_start, data_end)
    try:
        daily = pd.read_parquet(REPO / "data" / "phase20" / "daily.parquet")
        funding = pd.read_parquet(REPO / "data" / "phase20" / "funding.parquet")
        spec = copy.deepcopy(yaml.safe_load((REPO / "configs" / "experiments" / "phase20_funding_carry.yaml").read_text()))
        spec["strategy"]["entry_cost_multiplier"] = float(spec_override["entry_cost_multiplier"])
        spec["strategy"]["absolute_threshold"] = bool(spec_override.get("absolute_threshold", True))
        spec["strategy"]["rebalance_band"] = float(spec_override.get("rebalance_band", 0.0))
        spec["strategy"]["positive_score_required"] = bool(spec_override.get("positive_score_required", True))
        spec["strategy"]["exit_rank"] = int(spec_override.get("exit_rank", 0))
        spec["strategy"]["rebalance_days"] = int(spec_override.get("rebalance_days", 1))
        spec["strategy"]["cost_amortization_days"] = float(spec_override.get("cost_amortization_days", 1))
        panels = FC.build_panels(daily, funding, spec)
        L = int(spec_override["lookback"])
        targets = FC.carry_targets(panels, L, spec, multiplier=1.0)[0]
        ev = FC.evaluate_targets(panels, targets, spec, eval_start, data_end, multiplier=1.0)
        gross_frames = FC.pair_frames(panels, spec, multiplier=0.0)
        ev_gross = FC.evaluate_targets(panels, targets, spec, eval_start, data_end, multiplier=1.0, frames=gross_frames)
        stress_targets = FC.carry_targets(panels, L, spec, multiplier=2.0)[0]
        ev_stress = FC.evaluate_targets(panels, stress_targets, spec, eval_start, data_end, multiplier=2.0)
        benches = FC.benchmark_returns(panels)
        summ = FC.summarize(ev, eval_start, data_end, benches)
        r = ev["daily"].loc[eval_start:data_end].dropna()
        rg = ev_gross["daily"].loc[eval_start:data_end].dropna()
        rs = ev_stress["daily"].loc[eval_start:data_end].dropna()
        metrics = {
            "net_sharpe": float(summ["sharpe"]), "gross_sharpe": float(FC.sharpe365(rg)),
            "sharpe_ex_best_year": float(sharpe_excluding_best_year_simple(r)),
            "mdd": float(summ["mdd"]), "turnover_ann": float(summ["turnover_ann"]),
            "costs": float(summ["costs"]), "beta_btc": float(summ["beta_btc"]),
            "top_symbol_pnl_share": positive_symbol_share(ev["contrib"].loc[eval_start:data_end]),
            "n_days": int(summ["n_days"]), "start": summ["start"], "end": summ["end"],
            "time_in_market": float(summ["time_in_market"]), "funding": float(summ["funding"]),
            "stress_2x_net_sharpe": float(FC.sharpe365(rs)),
        }
        kill = []
        if metrics["net_sharpe"] < 0.7: kill.append("net Sharpe < 0.7 on walk-forward")
        if metrics["sharpe_ex_best_year"] < 0.5: kill.append("Sharpe < 0.5 excluding the single best year")
        if metrics["stress_2x_net_sharpe"] <= 0.0: kill.append("edge disappears at 2x costs")
        if abs(metrics["beta_btc"]) > 0.3: kill.append("|beta| > 0.3 to BTC")
        if metrics["top_symbol_pnl_share"] > 0.5: kill.append("more than 50% of P&L from one symbol")
        metrics["kill_rules"] = kill
        metrics["passed"] = not kill
        artifact = ARTIFACT_DIR / f"{tid}_{name}.json"
        write_json(artifact, metrics)
        r.to_frame("net").to_csv(ARTIFACT_DIR / f"{tid}_{name}_daily.csv")
        out_metrics = {k: metrics[k] for k in ("net_sharpe", "gross_sharpe", "mdd", "turnover_ann", "costs", "beta_btc", "top_symbol_pnl_share")}
        out_metrics.update({"passed": metrics["passed"], "kill_rules": kill, "artifact": str(artifact.relative_to(REPO))})
        ledger.complete(tid, out_metrics)
        log(f"{name} complete: net Sharpe {metrics['net_sharpe']:.3f}, passed={metrics['passed']}")
        return metrics
    except Exception as e:
        ledger.fail(tid, e)
        raise


def run_trial(name: str, cfg: MicroConfig, ledger: TrialLedger) -> dict:
    spec = load_spec()
    data_start, data_end = "2020-01-01", cfg.test_end
    tid = ledger.preregister(cfg.hypothesis, {
        "trial": name, "features": list(cfg.feature_set), "horizon_days": cfg.horizon_days,
        "top_bottom": cfg.top_bottom, "min_adv30_usd": cfg.min_adv30_usd,
        "train_min_adv30_usd": cfg.train_min_adv30_usd, "embargo_days": cfg.embargo_days,
        "model": "LightGBM", "cost_model": "perp 5bps taker + tiered slippage", "rebalance_days": cfg.rebalance_days,
    }, data_start, data_end)
    try:
        daily = load_micro_daily(spec, data_start, data_end)
        result = run_microstructure_trial(daily, cfg)
        artifact = ARTIFACT_DIR / f"{tid}_{name}.json"
        write_json(artifact, compact_result(result))
        daily_ret = result["base"]["daily"]["net"]
        daily_ret.to_frame("net").to_csv(ARTIFACT_DIR / f"{tid}_{name}_daily.csv")
        metrics = {k: result["base"][k] for k in (
            "net_sharpe", "gross_sharpe", "sharpe_ex_best_year", "mdd", "turnover_ann", "costs",
            "beta_btc", "top_symbol_pnl_share", "n_days", "start", "end")}
        metrics.update({
            "passed": result["passed"], "kill_rules": result["kill_rules"],
            "stress_2x_net_sharpe": result["stress_2x"]["net_sharpe"],
            "artifact": str(artifact.relative_to(REPO)),
        })
        ledger.complete(tid, metrics)
        log(f"{name} complete: net Sharpe {metrics['net_sharpe']:.3f}, passed={result['passed']}")
        return result
    except Exception as e:
        ledger.fail(tid, e)
        raise


def ledger_table_rows(ledger: TrialLedger) -> list[dict]:
    first, last = {}, {}
    for row in ledger.rows():
        tid = row.get("trial_id")
        if not tid:
            continue
        first.setdefault(tid, row)
        last[tid] = row
    rows = []
    for tid, endrow in last.items():
        startrow = first[tid]
        try:
            start_params = json.loads(startrow.get("params_json") or "{}")
        except json.JSONDecodeError:
            start_params = {}
        if endrow.get("event") != "result" or endrow.get("status") != "completed":
            status = endrow.get("status", "registered")
            rows.append({"tid": tid, "hypothesis": startrow.get("hypothesis", ""), "status": status,
                     "final_holdout": startrow.get("final_holdout") == "true",
                     "source_trial": start_params.get("source_trial", "")})
            continue
        try:
            details = json.loads(endrow.get("results_json") or "{}")
        except json.JSONDecodeError:
            details = {}
        rows.append({
            "tid": tid, "hypothesis": startrow.get("hypothesis", ""), "status": "completed",
            "sharpe": float(endrow.get("net_sharpe") or 0.0),
            "mdd": float(endrow.get("max_drawdown") or 0.0),
            "turnover": float(endrow.get("turnover") or 0.0),
            "beta": float(endrow.get("beta") or 0.0),
            "passed": details.get("passed"), "kill_rules": details.get("kill_rules", []),
            "stage": details.get("stage", ""), "cost_multiplier": details.get("cost_multiplier"),
            "artifact": details.get("artifact", ""),
            "final_holdout": startrow.get("final_holdout") == "true",
            "source_trial": start_params.get("source_trial", ""),
        })
    return rows


def best_dsr(ledger: TrialLedger, done: list[dict]) -> dict | None:
    if len(done) < 5:
        return None
    if not done:
        return None
    best = max(done, key=lambda r: r["sharpe"])
    files = sorted(ARTIFACT_DIR.glob(f"{best['tid']}_*_daily.csv"))
    if not files:
        return None
    ret = pd.read_csv(files[0], index_col=0, parse_dates=True)["net"]
    periods = 252.0 if ("etf_" in files[0].name or "fx_" in files[0].name) else 365.0
    if "etf_" in files[0].name:
        # ETF ledger Sharpes are cash-excess. Derive the same excess series
        # from the cached input panel; this is a transformation of the stored
        # result, not a rerun or a new trial.
        panel = load_etf_panel("2008-01-01", "2026-05-31", CACHE_DIR / "etf_yahoo")
        cash = panel["CASH"].reindex(ret.index).fillna(0.0)
        ret = ret - cash
    return deflated_sharpe(ret, ledger.total_trials(), [r["sharpe"] for r in done], periods_per_year=periods)


def update_doc(ledger: TrialLedger) -> None:
    rows = ledger_table_rows(ledger)
    done = [r for r in rows if r["status"] == "completed" and "sharpe" in r
            and r["tid"] not in NON_DECISION_TRIALS and not r.get("final_holdout")]
    done.sort(key=lambda r: r["sharpe"], reverse=True)
    candidate_done = [r for r in done if r["tid"] not in PHASE20_TRIALS]
    total = ledger.total_trials()
    dsr = best_dsr(ledger, candidate_done)
    lines = [
        "# Auto-loop research ledger",
        "",
        "Started: 2026-12-15, branch `research/auto-loop`.",
        "",
        "## Fixed rules",
        "",
        "- Final hold-out is sealed from **2026-06-01 inclusive** through the latest available data.",
        "- Research, training, walk-forward selection and feature exploration end no later than **2026-05-31**.",
        "- Only the final one-shot evaluation may read the sealed window, once per candidate, for at most three candidates.",
        "- Every backtest/configuration is appended to `results/auto_loop/trials.csv` before it runs; rows are never deleted.",
        f"- Inherited trial count before this loop: **1,915**. Current true total including this loop: **{total}**.",
        "- Kill rules: net Sharpe < 0.7; Sharpe < 0.5 excluding the best year; edge gone at 2x costs; |beta| > 0.3; or >50% of P&L from one symbol.",
        "- No paper trading, meta bot, live trading, real orders, paper orders, paid data, or workflow enablement.",
        "- GPU status: the T4 is attached but the NVIDIA driver is not installed; no GPU model has run because the user has not yet chosen session-only installation versus a blueprint update.",
        "",
        "## Leaderboard",
        "",
        "| rank | trial | idea | walk-forward net Sharpe | status | notes |",
        "|---:|---|---|---:|---|---|",
    ]
    if not done:
        lines.append("| — | — | — | — | — | no completed auto-loop trials yet |")
    for i, r in enumerate(done, 1):
        idea = (r["hypothesis"][:90] + "…") if len(r["hypothesis"]) > 90 else r["hypothesis"]
        if r["tid"] in PHASE20_TRIALS:
            status = "phase20 KILL"
            why = "frozen spec mostly flat; validation/holdout zero"
        elif r.get("passed") is False:
            status = "killed"
            why = "; ".join(r.get("kill_rules", [])[:2]) or "kill rule"
        elif r.get("passed") is True:
            status = "passed walk-forward kills"
            why = "candidate"
        else:
            status = "completed"
            why = "no pass flag"
        lines.append(f"| {i} | {r['tid']} | {idea} | {r['sharpe']:.3f} | {status} | {why}; mdd {r['mdd']:.1%}, beta {r['beta']:.2f} |")
    pending = [r for r in rows if r["status"] != "completed"]
    final_done = [r for r in rows if r["status"] == "completed" and r.get("final_holdout")]
    lines += ["", "## Plain-English running notes", ""]
    if final_done:
        lines.append("The sealed 2026-06-01+ hold-out was read once, only for final candidate evaluation. Results above the final verdict are causal research-window results, but candidates were adapted across counted iterations, so they are not pristine out-of-sample evidence.")
    else:
        lines.append("The sealed 2026-06-01+ hold-out has not been read. Results above are walk-forward research-window results only.")
    if dsr is not None:
        dsr_text = f"{dsr['DSR']:.3f}" if dsr["DSR"] >= 0.001 else f"{dsr['DSR']:.3e}"
        lines.append(
            "Best-candidate deflated Sharpe probability: "
            f"{dsr_text} (benchmark Sharpe {dsr['SR_star']:.3f}, true total trials {dsr['n_trials']}; "
            "trial-Sharpe dispersion uses this loop's completed candidates because inherited per-trial Sharpes are unavailable)."
        )
    if pending:
        lines.append(f"Preregistered trials that failed before evaluation: {', '.join(r['tid'] for r in pending)}.")
    lines.append("Phase-20 repaired verdict: KILL under the unchanged predeclared spec. The original all-flat bug is fixed (positions opened on six 2021 decision days), but the strict funding/cost entry threshold left 2022-2024 and the 2025+ validation window flat. See docs/PHASE20_FUNDING_CARRY.md.")
    lines.append("Non-decision trials: AL0001 failed in the reporting harness; AL0002 used raw rather than cash-excess multi-asset Sharpe and is superseded by AL0003.")
    if final_done:
        lines += [
            "", "## Final verdict", "",
            "**Verdict: no tested model is worth paper trading.** The only walk-forward survivor failed the sealed hold-out; the result is reported as-is and was not tuned or rerun.", "",
            "| candidate | walk-forward net Sharpe | hold-out net Sharpe | hold-out return | hold-out max drawdown | annualized turnover | hold-out costs | hold-out funding |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in final_done:
            fm = json.loads((REPO / row["artifact"]).read_text())
            source_id = row.get("source_trial") or row["tid"]
            source_row = next((x for x in done if x["tid"] == source_id), None)
            wf = source_row["sharpe"] if source_row else float("nan")
            lines.append(
                f"| {source_id} | {wf:.3f} | {fm['net_sharpe']:.3f} | {fm['total_return']:.2%} | "
                f"{fm['mdd']:.2%} | {fm['turnover_ann']:.2f} | {fm['costs']:.2%} | {fm['funding']:.2%} |"
            )
            holdout_note = (
                f"Hold-out window: {fm['start']} through {fm['end']} ({fm['n_days']} end-labelled days). "
                f"Gross Sharpe before trading costs was {fm['gross_sharpe']:.3f}, but net Sharpe was {fm['net_sharpe']:.3f}; "
                f"costs were {fm['costs']:.2%} of capital while funding collected was only {fm['funding']:.2%}. "
                f"BTC beta was {fm['beta_btc']:.4f}, time in market {fm['time_in_market']:.1%}, and top-symbol positive-P&L share {fm['top_symbol_pnl_share']:.1%}. "
                f"Holdout data download had {fm['download_error_symbols']} symbols with errors."
            )
            research_note = ""
            source_files = sorted(ARTIFACT_DIR.glob(f"{source_id}_*.json"))
            if source_files:
                sm = json.loads(source_files[0].read_text())
                research_note = (
                    f"Research-window companion metrics for {source_id}: max drawdown {sm['mdd']:.2%}, "
                    f"annualized turnover {sm['turnover_ann']:.2f}, costs {sm['costs']:.2%}, "
                    f"funding {sm['funding']:.2%}, 2x-cost net Sharpe {sm['stress_2x_net_sharpe']:.3f}, "
                    f"and ex-best-year net Sharpe {sm['sharpe_ex_best_year']:.3f}."
                )
            lines += [
                "",
                holdout_note,
                "",
                research_note,
                "",
                "The research-window pass was therefore not confirmed out of sample. Combined with the near-zero deflated Sharpe probability after the true trial count, the honest conclusion is that this loop did **not** find a genuinely good after-cost trading model. No paper-bot wiring or order path was created.",
                "",
            ]
    else:
        lines += ["", "## Final verdict", "", "Not reached. The sealed 2026-06-01+ hold-out has not been read.", ""]
    DOC_PATH.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run-trial", "run-next", "update-doc"])
    p.add_argument("--trial", choices=sorted([*TRIAL_CONFIGS, *ETF_TRIALS, *FX_TRIALS, *PHASE20_VARIANTS, *MICRO_FACTOR_TRIALS, *MICRO_HOLDING_TRIALS]))
    args = p.parse_args()
    ledger = TrialLedger(LEDGER_PATH, AUTO_LOOP_BASE_TRIALS)
    if args.command == "update-doc":
        update_doc(ledger)
        return
    if args.command == "run-trial":
        if not args.trial:
            sys.exit("--trial is required")
        if args.trial in TRIAL_CONFIGS:
            run_trial(args.trial, TRIAL_CONFIGS[args.trial], ledger)
        elif args.trial in ETF_TRIALS:
            run_etf_trial(args.trial, ETF_TRIALS[args.trial], ledger)
        elif args.trial in FX_TRIALS:
            run_fx_candidate(args.trial, FX_TRIALS[args.trial], ledger)
        elif args.trial in PHASE20_VARIANTS:
            run_phase20_variant(args.trial, PHASE20_VARIANTS[args.trial], ledger)
        else:
            run_micro_factor_candidate(args.trial, {**MICRO_FACTOR_TRIALS, **MICRO_HOLDING_TRIALS}[args.trial], ledger)
        update_doc(ledger)
        return
    existing = set()
    for r in ledger.rows():
        try:
            params = json.loads(r.get("params_json") or "{}")
            if params.get("trial"):
                existing.add(params["trial"])
        except json.JSONDecodeError:
            pass
    todo = [name for name in [*TRIAL_CONFIGS, *ETF_TRIALS, *FX_TRIALS, *PHASE20_VARIANTS, *MICRO_FACTOR_TRIALS, *MICRO_HOLDING_TRIALS] if name not in existing]
    if not todo:
        log("no predeclared untested microstructure trials remain")
        update_doc(ledger)
        return
    name = todo[0]
    log(f"running next predeclared trial {name}; remaining {todo}")
    if name in TRIAL_CONFIGS:
        run_trial(name, TRIAL_CONFIGS[name], ledger)
    elif name in ETF_TRIALS:
        run_etf_trial(name, ETF_TRIALS[name], ledger)
    elif name in FX_TRIALS:
        run_fx_candidate(name, FX_TRIALS[name], ledger)
    elif name in PHASE20_VARIANTS:
        run_phase20_variant(name, PHASE20_VARIANTS[name], ledger)
    else:
        run_micro_factor_candidate(name, {**MICRO_FACTOR_TRIALS, **MICRO_HOLDING_TRIALS}[name], ledger)
    update_doc(ledger)


if __name__ == "__main__":
    main()
