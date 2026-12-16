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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import crypto_microstructure as micro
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


def run_dvol() -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "deeploop_dvol_realized.yaml").read_text())
    family = cfg["family"]
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    led = ledger()
    tid = led.preregister(cfg["hypothesis"], cfg, data_start, data_end, family=family)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        symbols = list(cfg["data"]["symbols"])
        prices = micro.download_perp_daily(symbols, data_start, data_end, CACHE_DIR / "dvol_daily", workers=8,
                                           base_url="https://data.binance.vision",
                                           s3_url="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision")
        funding = oi.download_funding(symbols, data_start, data_end, CACHE_DIR / "dvol_funding", family=family)
        start_ms = int(pd.Timestamp(data_start, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(data_end, tz="UTC").timestamp() * 1000)
        response = requests.get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                                params={"currency": "BTC", "start_timestamp": start_ms,
                                        "end_timestamp": end_ms, "resolution": "1D"}, timeout=60)
        response.raise_for_status()
        raw = response.json()["result"]["data"]
        dvol = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close"])
        dvol["date"] = pd.to_datetime(dvol.pop("timestamp"), unit="ms", utc=True).dt.tz_localize(None)
        frame = oi.build_dvol_frame(prices, funding, dvol, eval_start=cfg["evaluation"]["start"],
                                    eval_end=cfg["evaluation"]["end"],
                                    realized_lookback_days=int(cfg["evaluation"]["realized_lookback_days"]),
                                    entry_spread_vol_points=float(cfg["evaluation"]["entry_spread_vol_points"]),
                                    exit_spread_vol_points=float(cfg["evaluation"]["exit_spread_vol_points"]))
        base = oi.evaluate_reversal(frame, cost_multiplier=1.0)
        stress = oi.evaluate_reversal(frame, cost_multiplier=2.0)
        kills = oi.kill_result(base, stress)
        artifact = {"trial_id": tid, "hypothesis": cfg["hypothesis"], "params": cfg,
                    "base": oi.artifact_metrics(base), "stress_2x": oi.artifact_metrics(stress),
                    "kill_reasons": kills, "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
                    "data_rows": {"prices": len(prices), "funding": len(funding), "dvol": len(dvol), "aligned": len(frame)}}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        oi.write_json(OUT_DIR / f"{tid}_dvol_realized.json", jsonable(artifact))
        results = {"net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
                   "max_drawdown": base["mdd"], "turnover": base["turnover_ann"], "costs": base["costs"],
                   "beta": base["beta_btc"], "top_symbol_pnl_share": base["top_symbol_pnl_share"],
                   "sharpe_ex_best_year": base["sharpe_ex_best_year"], "stress_net_sharpe": stress["net_sharpe"],
                   "kill_reasons": kills, "verdict": artifact["verdict"],
                   "artifact": str(OUT_DIR / f"{tid}_dvol_realized.json")}
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as exc:
        led.fail(tid, exc)
        log(f"{tid} failed: {exc}")
        raise


def run_crypto_pairs() -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "deeploop_crypto_pairs.yaml").read_text())
    family = cfg["family"]
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    led = ledger()
    tid = led.preregister(cfg["hypothesis"], cfg, data_start, data_end, family=family)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        symbols = list(cfg["data"]["symbols"])
        prices = micro.download_perp_daily(
            symbols, data_start, data_end, CACHE_DIR / "reversal_daily", workers=8,
            base_url="https://data.binance.vision",
            s3_url="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
        )
        funding = oi.download_funding(symbols, data_start, data_end,
                                       CACHE_DIR / "reversal_funding", family=family)
        frame = oi.build_pair_frame(
            prices, funding, eval_start=cfg["evaluation"]["start"], eval_end=cfg["evaluation"]["end"],
            lookback_days=int(cfg["evaluation"]["lookback_days"]),
            entry_z=float(cfg["evaluation"]["entry_z"]), exit_z=float(cfg["evaluation"]["exit_z"]),
        )
        base = oi.evaluate_reversal(frame, cost_multiplier=1.0)
        stress = oi.evaluate_reversal(frame, cost_multiplier=2.0)
        kills = oi.kill_result(base, stress)
        artifact = {"trial_id": tid, "hypothesis": cfg["hypothesis"], "params": cfg,
                    "base": oi.artifact_metrics(base), "stress_2x": oi.artifact_metrics(stress),
                    "kill_reasons": kills, "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
                    "data_rows": {"prices": len(prices), "funding": len(funding), "aligned": len(frame)}}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        oi.write_json(OUT_DIR / f"{tid}_crypto_pairs.json", jsonable(artifact))
        results = {"net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
                   "max_drawdown": base["mdd"], "turnover": base["turnover_ann"], "costs": base["costs"],
                   "beta": base["beta_btc"], "top_symbol_pnl_share": base["top_symbol_pnl_share"],
                   "sharpe_ex_best_year": base["sharpe_ex_best_year"], "stress_net_sharpe": stress["net_sharpe"],
                   "kill_reasons": kills, "verdict": artifact["verdict"],
                   "artifact": str(OUT_DIR / f"{tid}_crypto_pairs.json")}
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as exc:
        led.fail(tid, exc)
        log(f"{tid} failed: {exc}")
        raise


def run_crypto_reversal() -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "deeploop_crypto_reversal.yaml").read_text())
    family = cfg["family"]
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    led = ledger()
    tid = led.preregister(cfg["hypothesis"], cfg, data_start, data_end, family=family)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        symbols = list(cfg["data"]["symbols"])
        prices = micro.download_perp_daily(
            symbols, data_start, data_end, CACHE_DIR / "reversal_daily", workers=8,
            base_url="https://data.binance.vision",
            s3_url="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
        )
        funding = oi.download_funding(symbols, data_start, data_end,
                                       CACHE_DIR / "reversal_funding", family=family)
        frame = oi.build_reversal_frame(
            prices, funding, eval_start=cfg["evaluation"]["start"], eval_end=cfg["evaluation"]["end"],
            lookback_days=int(cfg["evaluation"]["lookback_days"]),
            losers=int(cfg["evaluation"]["losers"]), winners=int(cfg["evaluation"]["winners"]),
            min_adv20_usd=float(cfg["evaluation"]["min_adv20_usd"]),
            rebalance_weekday=int(cfg["evaluation"]["rebalance_weekday"]),
        )
        base = oi.evaluate_reversal(frame, cost_multiplier=1.0)
        stress = oi.evaluate_reversal(frame, cost_multiplier=2.0)
        kills = oi.kill_result(base, stress)
        artifact = {
            "trial_id": tid, "hypothesis": cfg["hypothesis"], "params": cfg,
            "base": oi.artifact_metrics(base), "stress_2x": oi.artifact_metrics(stress),
            "kill_reasons": kills, "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
            "data_rows": {"prices": len(prices), "funding": len(funding), "aligned": len(frame)},
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        oi.write_json(OUT_DIR / f"{tid}_crypto_reversal.json", jsonable(artifact))
        results = {
            "net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
            "max_drawdown": base["mdd"], "turnover": base["turnover_ann"],
            "costs": base["costs"], "beta": base["beta_btc"],
            "top_symbol_pnl_share": base["top_symbol_pnl_share"],
            "sharpe_ex_best_year": base["sharpe_ex_best_year"],
            "stress_net_sharpe": stress["net_sharpe"], "kill_reasons": kills,
            "verdict": artifact["verdict"], "artifact": str(OUT_DIR / f"{tid}_crypto_reversal.json"),
        }
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as exc:
        led.fail(tid, exc)
        log(f"{tid} failed: {exc}")
        raise


def run_onchain_mvrv_pit() -> str:
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "deeploop_onchain_mvrv_pit.yaml").read_text())
    family = cfg["family"]
    data_start, data_end = cfg["data"]["start"], cfg["data"]["end"]
    eval_start, eval_end = cfg["evaluation"]["start"], cfg["evaluation"]["end"]
    led = ledger()
    tid = led.preregister(cfg["hypothesis"], cfg, data_start, data_end, family=family)
    log(f"{tid} preregistered; true trial count after registration {led.total_trials()}")
    try:
        catalog = requests.get(
            "https://community-api.coinmetrics.io/v4/catalog/asset-metrics",
            params={"metrics": "CapMVRVCur,CapMrktCurUSD"}, timeout=60,
        )
        catalog.raise_for_status()
        frequencies = catalog.json()["data"]
        available = set()
        for metric in frequencies:
            if metric.get("metric") == "CapMVRVCur":
                available.update(metric["frequencies"][0]["assets"])
        assets = sorted(a for a in available if a.isascii() and a.isalnum())
        log(f"loading PIT market-cap/MVRV data for {len(assets)} plain-ticker assets")
        pit_metrics = oc.fetch_coinmetrics_pit_universe(
            assets, data_start, data_end, CACHE_DIR / "coinmetrics_pit", family=family,
        )
        pit = oc.pit_top_assets(pit_metrics, top_n=20)
        pit["date"] = pd.to_datetime(pit["date"]) + pd.Timedelta(days=1)
        candidate_assets = sorted(set(pit["asset"]))
        symbols = [f"{asset.upper()}USDT" for asset in candidate_assets]
        log(f"PIT top-20 union has {len(symbols)} candidate Binance symbols")
        def load_one(symbol: str):
            try:
                return symbol, oc.load_spot_daily([symbol], data_start, data_end,
                                                  CACHE_DIR / "binance_spot_pit", family=family), None
            except (OSError, RuntimeError, requests.RequestException) as exc:
                return symbol, None, str(exc)

        price_frames = []
        unavailable = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for symbol, frame_part, error in pool.map(load_one, symbols):
                if frame_part is not None:
                    price_frames.append(frame_part)
                else:
                    unavailable.append({"symbol": symbol, "error": error})
        if not price_frames:
            raise RuntimeError("no executable historical Binance symbols in PIT universe")
        prices = pd.concat(price_frames, ignore_index=True)
        log(f"loaded {len(price_frames)} executable symbols; {len(unavailable)} unavailable")
        sig = cfg["signal"]
        frame = oc.build_mvrv_targets(
            prices, pit_metrics.rename(columns={"market_cap_usd": "market_cap_usd"}),
            eval_start=eval_start, eval_end=eval_end,
            min_adv30_usd=float(sig["min_adv30_usd"]),
            volatility_target=float(sig["volatility_target_annual"]),
            volatility_lookback=int(sig["volatility_lookback_days"]),
            pit_assets=pit,
        )
        base = oc.evaluate_mvrv_targets(frame, cost_multiplier=1.0,
                                        rebalance_weekday=int(cfg["evaluation"]["rebalance_weekday"]))
        stress = oc.evaluate_mvrv_targets(frame, cost_multiplier=2.0,
                                          rebalance_weekday=int(cfg["evaluation"]["rebalance_weekday"]))
        kills = oc.mvrv_kill_result(base, stress)
        artifact = {
            "trial_id": tid, "hypothesis": cfg["hypothesis"], "params": cfg,
            "base": oc.artifact_metrics(base), "stress_2x": oc.artifact_metrics(stress),
            "kill_reasons": kills, "verdict": "KILL" if kills else "SURVIVES_WALK_FORWARD",
            "data_rows": {"pit_metrics": len(pit_metrics), "pit_selected_rows": len(pit),
                          "prices": len(prices), "aligned": len(frame)},
            "unavailable_symbols": unavailable,
            "executable_symbols": sorted(prices["symbol"].unique().tolist()),
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        oc.write_json(OUT_DIR / f"{tid}_onchain_mvrv_pit.json", jsonable(artifact))
        results = {
            "net_sharpe": base["net_sharpe"], "gross_sharpe": base["gross_sharpe"],
            "max_drawdown": base["mdd"], "turnover": base["turnover_ann"],
            "costs": base["costs"], "beta": base["beta_btc"],
            "top_symbol_pnl_share": base["top_symbol_pnl_share"],
            "sharpe_ex_best_year": base["sharpe_ex_best_year"],
            "stress_net_sharpe": stress["net_sharpe"], "kill_reasons": kills,
            "verdict": artifact["verdict"],
            "artifact": str(OUT_DIR / f"{tid}_onchain_mvrv_pit.json"),
        }
        led.complete(tid, results)
        log(f"{tid} {artifact['verdict']} net Sharpe {base['net_sharpe']:.3f}; kills={len(kills)}")
        return tid
    except Exception as exc:
        led.fail(tid, exc)
        log(f"{tid} failed: {exc}")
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
    sub.add_parser("run-onchain-mvrv-pit")
    sub.add_parser("run-crypto-reversal")
    sub.add_parser("run-crypto-pairs")
    sub.add_parser("run-dvol")
    args = ap.parse_args()
    if args.cmd == "run-onchain-mvrv":
        run_onchain_mvrv()
    elif args.cmd == "run-onchain-mvrv-volscaled":
        run_onchain_mvrv("deeploop_onchain_mvrv_volscaled.yaml", "onchain_mvrv_volscaled")
    elif args.cmd == "run-oi-quadrant":
        run_oi_quadrant()
    elif args.cmd == "run-onchain-mvrv-pit":
        run_onchain_mvrv_pit()
    elif args.cmd == "run-crypto-reversal":
        run_crypto_reversal()
    elif args.cmd == "run-crypto-pairs":
        run_crypto_pairs()
    elif args.cmd == "run-dvol":
        run_dvol()


if __name__ == "__main__":
    main()
