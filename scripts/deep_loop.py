#!/usr/bin/env python3
"""Deep-loop research runner.

Every scored configuration is preregistered in the append-only auto-loop ledger
before its first evaluation. Family-specific seals are enforced by the loaders
and by trial preregistration.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import oi_research as oi
from quant_research import onchain_research as oc
from quant_research.auto_loop import AUTO_LOOP_BASE_TRIALS, TrialLedger

LEDGER_PATH = REPO / "results" / "auto_loop" / "trials.csv"
OUT_DIR = REPO / "results" / "deep_loop"
CACHE_DIR = REPO / "data" / "cache" / "deep_loop"
FAMILY = "crypto_onchain_timing"


def log(msg: str) -> None:
    print(f"[deep-loop {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (np.integer, np.floating)):
        x = float(obj)
        return x if np.isfinite(x) else None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return str(obj)


def ledger() -> TrialLedger:
    return TrialLedger(LEDGER_PATH, prior_trials=AUTO_LOOP_BASE_TRIALS)


def run_onchain_mvrv(config_file: str = "deeploop_onchain_mvrv.yaml", label: str = "onchain_mvrv") -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / config_file).read_text())
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    eval_start, eval_end = cfg["evaluation"]["start"], cfg["evaluation"]["end"]
    hypothesis = cfg["hypothesis"]
    params = cfg
    led = ledger()
    tid = led.preregister(hypothesis, params, data_start, data_end, family=FAMILY)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        log("downloading pre-seal CoinMetrics MVRV")
        metrics = oc.fetch_coinmetrics_mvrv(list(cfg["data"]["assets"]), data_start, data_end,
                                            CACHE_DIR / "coinmetrics", family=FAMILY)
        log(f"metrics rows {len(metrics)}; downloading pre-seal Binance spot daily bars")
        prices = oc.load_spot_daily(list(cfg["data"]["symbols"]), data_start, data_end,
                                    CACHE_DIR / "binance_spot", family=FAMILY)
        log(f"price rows {len(prices)}; building causal targets")
        sig = cfg["signal"]
        frame = oc.build_mvrv_targets(
            prices, metrics, eval_start=eval_start, eval_end=eval_end,
            volatility_target=sig.get("volatility_target_annual"),
            volatility_lookback=int(sig.get("volatility_lookback_days", 60)),
        )
        rebal = cfg["evaluation"].get("rebalance_weekday")
        base = oc.evaluate_mvrv_targets(frame, cost_multiplier=1.0, rebalance_weekday=rebal)
        stress = oc.evaluate_mvrv_targets(frame, cost_multiplier=2.0, rebalance_weekday=rebal)
        kills = oc.mvrv_kill_result(base, stress)
        artifact = {
            "trial_id": tid,
            "hypothesis": hypothesis,
            "params": params,
            "base": oc.artifact_metrics(base),
            "stress_2x": oc.artifact_metrics(stress),
            "kill_reasons": kills,
            "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
            "data_rows": {"coinmetrics": len(metrics), "binance_spot": len(prices), "aligned": len(frame)},
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        base["daily"].to_csv(OUT_DIR / f"{tid}_{label}_daily.csv")
        oc.write_json(OUT_DIR / f"{tid}_{label}.json", jsonable(artifact))
        results = {
            "net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
            "max_drawdown": base["mdd"], "turnover": base["turnover_ann"],
            "costs": base["costs"], "beta": base["beta_btc"],
            "top_symbol_pnl_share": base["top_symbol_pnl_share"],
            "sharpe_ex_best_year": base["sharpe_ex_best_year"],
            "stress_net_sharpe": stress["net_sharpe"], "kill_reasons": kills,
            "verdict": artifact["verdict"], "artifact": str(OUT_DIR / f"{tid}_{label}.json"),
        }
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as e:
        led.fail(tid, e)
        log(f"{tid} failed: {e}")
        raise


def run_oi_quadrant() -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "deeploop_oi_quadrant.yaml").read_text())
    family = cfg["family"]
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    eval_start, eval_end = cfg["evaluation"]["start"], cfg["evaluation"]["end"]
    hypothesis = cfg["hypothesis"]
    led = ledger()
    tid = led.preregister(hypothesis, cfg, data_start, data_end, family=family)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        symbols = list(cfg["data"]["symbols"])
        log("downloading pre-seal 4h perp klines")
        prices = oi.download_perp_4h(symbols, data_start, data_end, CACHE_DIR / "oi_4h", family=family)
        log(f"price rows {len(prices)}; downloading pre-seal open-interest metrics (many small files)")
        metrics = oi.download_metrics(symbols, data_start, data_end, CACHE_DIR / "oi_metrics", family=family)
        log(f"metric rows {len(metrics)}; downloading funding")
        funding = oi.download_funding(symbols, data_start, data_end, CACHE_DIR / "oi_funding", family=family)
        log(f"funding rows {len(funding)}; building causal quadrant frame")
        frame = oi.build_quadrant_frame(
            prices, metrics, funding, eval_start=eval_start, eval_end=eval_end,
            min_adv20_usd=float(cfg["signal"]["min_adv20_4h_usd"]),
        )
        base = oi.evaluate_quadrant(frame, cost_multiplier=1.0)
        stress = oi.evaluate_quadrant(frame, cost_multiplier=2.0)
        kills = oi.kill_result(base, stress)
        artifact = {
            "trial_id": tid, "hypothesis": hypothesis, "params": cfg,
            "base": oi.artifact_metrics(base), "stress_2x": oi.artifact_metrics(stress),
            "kill_reasons": kills, "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
            "data_rows": {"prices": len(prices), "metrics": len(metrics), "funding": len(funding), "aligned": len(frame)},
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        base["daily"].to_csv(OUT_DIR / f"{tid}_oi_quadrant_daily.csv")
        oi.write_json(OUT_DIR / f"{tid}_oi_quadrant.json", jsonable(artifact))
        results = {
            "net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
            "max_drawdown": base["mdd"], "turnover": base["turnover_ann"],
            "costs": base["costs"], "beta": base["beta_btc"],
            "top_symbol_pnl_share": base["top_symbol_pnl_share"],
            "sharpe_ex_best_year": base["sharpe_ex_best_year"],
            "stress_net_sharpe": stress["net_sharpe"], "kill_reasons": kills,
            "verdict": artifact["verdict"], "artifact": str(OUT_DIR / f"{tid}_oi_quadrant.json"),
        }
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as e:
        led.fail(tid, e)
        log(f"{tid} failed: {e}")
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run-onchain-mvrv")
    sub.add_parser("run-onchain-mvrv-volscaled")
    sub.add_parser("run-oi-quadrant")
    args = ap.parse_args()
    if args.cmd == "run-onchain-mvrv":
        run_onchain_mvrv()
    elif args.cmd == "run-onchain-mvrv-volscaled":
        run_onchain_mvrv("deeploop_onchain_mvrv_volscaled.yaml", "onchain_mvrv_volscaled")
    elif args.cmd == "run-oi-quadrant":
        run_oi_quadrant()


if __name__ == "__main__":
    main()
