#!/usr/bin/env python3
"""One-shot sealed-holdout evaluation for the selected auto-loop survivor."""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import funding_carry as FC
from quant_research.auto_loop import AUTO_LOOP_BASE_TRIALS, TrialLedger
from quant_research.holdout_guard import FINAL_HOLDOUT_START

DATA_DIR = REPO / "data" / "phase20"
HO_CACHE = REPO / "data" / "phase20_final_pairs"
OUT_DIR = REPO / "results" / "auto_loop"
LEDGER_PATH = OUT_DIR / "trials.csv"
FINAL_END = pd.Timestamp("2026-11-30")  # latest complete funding month observed in the research manifest
CANDIDATE = {
    "source_trial": "AL0039",
    "trial": "final_holdout_phase20_amortized_l30_monthly",
    "lookback": 30,
    "entry_cost_multiplier": 1.0,
    "absolute_threshold": True,
    "positive_score_required": False,
    "rebalance_days": 30,
    "rebalance_band": 0.02,
    "cost_amortization_days": 30,
}


def log(msg: str) -> None:
    print(f"[final-holdout {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    path.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False))


def download_holdout_pair(meta: dict, months: list[str], spec: dict) -> dict:
    d = spec["data"]
    perp, spot = meta["perp"], meta["spot"]
    daily_parts, funding_parts, errors = [], [], []
    for month in months:
        try:
            rows = {}
            for market, sym, key in (("futures/um", perp, "perp"), ("spot", spot, "spot")):
                content = FC.fetch_bytes(FC.kline_url(market, sym, month, d["base_url"], "1d"),
                                         d["request_timeout"], d["retries"])
                if content is None:
                    raise RuntimeError(f"missing {market} daily klines {sym} {month}")
                rows[key] = FC.parse_daily_kline_zip(content)
            both = rows["perp"].join(rows["spot"], how="outer", lsuffix="_perp", rsuffix="_spot")
            rename = {}
            for c in both.columns:
                if c.endswith("_perp"):
                    rename[c] = "perp_" + c[:-5]
                elif c.endswith("_spot"):
                    rename[c] = "spot_" + c[:-5]
            both = both.rename(columns=rename)
            need = {"perp_open", "perp_quote_volume", "spot_open", "spot_quote_volume"}
            if not need.issubset(both.columns):
                raise RuntimeError(f"bad joined daily kline columns {sorted(both.columns)}")
            daily_parts.append(both.reset_index(names="date"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"klines {month}: {type(e).__name__}: {e}"[:240])
        if month in meta["funding_months"]:
            try:
                content = FC.fetch_bytes(FC.funding_url(perp, month, d["base_url"]),
                                         d["request_timeout"], d["retries"])
                if content is None:
                    raise RuntimeError(f"missing funding {perp} {month}")
                funding_parts.append(FC.parse_funding_zip(content, perp))
            except Exception as e:  # noqa: BLE001
                errors.append(f"funding {month}: {type(e).__name__}: {e}"[:240])
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    funding = pd.concat(funding_parts, ignore_index=True) if funding_parts else pd.DataFrame()
    if len(daily):
        daily["perp"] = perp
        daily["spot_symbol"] = spot
    if len(funding):
        funding["perp"] = perp
    return {"perp": perp, "daily": daily, "funding": funding, "errors": errors}


def cache_paths(perp: str) -> tuple[Path, Path, Path]:
    return (HO_CACHE / f"{perp}-daily.pkl", HO_CACHE / f"{perp}-funding.pkl", HO_CACHE / f"{perp}-meta.json")


def download_holdout_data(spec: dict, months: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    mappings = FC.discover_mappings(spec)
    with ThreadPoolExecutor(max_workers=int(spec["data"]["workers"])) as ex:
        metas = list(ex.map(lambda kv: metadata_with_symbol(kv[0], kv[1], spec), mappings.items()))
    plans = []
    for m in metas:
        use = sorted(m["perp_months"] & m["spot_months"] & set(months))
        if use or (m["funding_months"] & set(months)):
            plans.append((m, use))
    log(f"holdout download plans: {len(plans)} symbols x months {months[0]}..{months[-1]}")
    HO_CACHE.mkdir(parents=True, exist_ok=True)
    parts, errors = [], {}
    def one(item):
        m, kline_months = item
        dp, fp, mp = cache_paths(m["perp"])
        if dp.exists() and fp.exists() and mp.exists():
            meta = json.loads(mp.read_text())
            if meta.get("months") == months:
                return {"perp": m["perp"], "daily": pd.read_pickle(dp), "funding": pd.read_pickle(fp),
                        "errors": meta.get("errors", [])}
        # Funding is needed even in a month where one price leg is absent; use
        # all requested months for funding and the intersection for prices.
        mm = dict(m)
        mm["perp_months"] = set(kline_months)
        mm["spot_months"] = set(kline_months)
        part = download_holdout_pair(mm, kline_months, spec)
        part["daily"].to_pickle(dp)
        part["funding"].to_pickle(fp)
        mp.write_text(json.dumps({"months": months, "errors": part["errors"]}, default=str))
        return part
    with ThreadPoolExecutor(max_workers=int(spec["data"]["workers"])) as ex:
        futs = {ex.submit(one, item): item[0]["perp"] for item in plans}
        for n, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            try:
                part = fut.result()
            except Exception as e:  # noqa: BLE001
                errors[sym] = [f"pair failed: {type(e).__name__}: {e}"[:240]]
                continue
            parts.append(part)
            if part["errors"]:
                errors[sym] = part["errors"]
            if n % 25 == 0:
                log(f"pairs {n}/{len(plans)}")
    daily_parts = [p["daily"] for p in parts if len(p["daily"])]
    funding_parts = [p["funding"] for p in parts if len(p["funding"])]
    if not daily_parts or not funding_parts:
        raise RuntimeError("holdout download produced no aligned data")
    return pd.concat(daily_parts, ignore_index=True), pd.concat(funding_parts, ignore_index=True), errors


def metadata_with_symbol(perp: str, spot: str, spec: dict) -> dict:
    m = FC.metadata_for_pair(perp, spot, spec["data"]["s3_url"], spec["data"]["request_timeout"])
    m["perp"], m["spot"] = perp, spot
    return m


def main() -> None:
    ledger = TrialLedger(LEDGER_PATH, AUTO_LOOP_BASE_TRIALS)
    data_start, data_end = str(FINAL_HOLDOUT_START.date()), str(FINAL_END.date())
    tid = ledger.preregister(
        "Final one-shot sealed-holdout evaluation of the single walk-forward survivor",
        CANDIDATE, data_start, data_end, final_holdout=True)
    try:
        spec = yaml.safe_load((REPO / "configs" / "experiments" / "phase20_funding_carry.yaml").read_text())
        spec = copy.deepcopy(spec)
        for k in ("entry_cost_multiplier", "absolute_threshold", "positive_score_required",
                  "rebalance_days", "rebalance_band", "cost_amortization_days"):
            spec["strategy"][k] = CANDIDATE[k]
        months = [str(x) for x in pd.period_range("2026-06", "2026-11", freq="M")]
        ho_daily, ho_funding, errors = download_holdout_data(spec, months)
        daily = pd.concat([pd.read_parquet(DATA_DIR / "daily.parquet"), ho_daily], ignore_index=True)
        funding = pd.concat([pd.read_parquet(DATA_DIR / "funding.parquet"), ho_funding], ignore_index=True)
        daily = daily.drop_duplicates(["perp", "date"], keep="last")
        funding = funding.drop_duplicates(["perp", "time"], keep="last")
        panels = FC.build_panels(daily, funding, spec, final_holdout=True)
        targets = FC.carry_targets(panels, int(CANDIDATE["lookback"]), spec, multiplier=1.0)[0]
        ev = FC.evaluate_targets(panels, targets, spec, "2021-01-01", data_end, multiplier=1.0)
        gross_frames = FC.pair_frames(panels, spec, multiplier=0.0)
        ev_gross = FC.evaluate_targets(panels, targets, spec, "2021-01-01", data_end,
                                       multiplier=1.0, frames=gross_frames)
        benches = FC.benchmark_returns(panels)
        summ = FC.summarize(ev, data_start, data_end, benches)
        r = ev["daily"].loc[data_start:data_end].dropna()
        rg = ev_gross["daily"].loc[data_start:data_end].dropna()
        contrib = ev["contrib"].loc[data_start:data_end]
        positive = contrib.sum().clip(lower=0.0)
        possum = float(positive.sum())
        metrics = {
            "net_sharpe": float(summ["sharpe"]), "gross_sharpe": float(FC.sharpe365(rg)),
            "mdd": float(summ["mdd"]), "turnover_ann": float(summ["turnover_ann"]),
            "costs": float(summ["costs"]), "funding": float(summ["funding"]),
            "beta_btc": float(summ["beta_btc"]),
            "top_symbol_pnl_share": float(positive.max() / possum) if possum > 0 else float("nan"),
            "n_days": int(summ["n_days"]), "start": summ["start"], "end": summ["end"],
            "time_in_market": float(summ["time_in_market"]),
            "total_return": float(summ["total"]), "annualized_return": float(summ["ar"]),
            "download_error_symbols": len(errors),
        }
        artifact = OUT_DIR / f"{tid}_final_holdout.json"
        write_json(artifact, metrics)
        r.to_frame("net").to_csv(OUT_DIR / f"{tid}_final_holdout_daily.csv")
        ledger.complete(tid, {
            "net_sharpe": metrics["net_sharpe"], "gross_sharpe": metrics["gross_sharpe"],
            "mdd": metrics["mdd"], "turnover": metrics["turnover_ann"], "costs": metrics["costs"],
            "beta": metrics["beta_btc"], "top_symbol_pnl_share": metrics["top_symbol_pnl_share"],
            "artifact": str(artifact.relative_to(REPO)), "final_holdout": True,
        })
        log(f"complete: net Sharpe {metrics['net_sharpe']:.3f}, return {metrics['total_return']:.3%}")
    except Exception as e:
        ledger.fail(tid, e)
        raise


if __name__ == "__main__":
    main()
