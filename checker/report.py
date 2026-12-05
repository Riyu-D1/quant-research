from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from checker import benchmark as bm
from checker import checks as CK
from checker.costs import apply_costs
from checker.ingest import InputData
from quant_research import leaderboard as LB

DISCLAIMER = (
    "This report is software-generated analysis of uploaded numbers. It is not investment advice, "
    "not a recommendation, and not a prediction that any strategy will make or lose money. "
    "It cannot prove that a backtest is real. Use it only as one evidence check."
)


def _finite(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    return _finite(obj)


def public_metrics(m: dict | None) -> dict | None:
    if m is None:
        return None
    return {
        "cagr": float(m.get("ar", 0.0)),
        "sharpe": float(m.get("sharpe", 0.0)),
        "volatility": float(m.get("vol", 0.0)),
        "max_drawdown": float(m.get("mdd", 0.0)),
        "total_return": float(m.get("total", 0.0)),
        "days": int(m.get("n_days", 0)),
        "start": m.get("start"),
        "end": m.get("end"),
    }


def _scores(checks: list[dict], cfg: dict) -> dict:
    weights = {c["id"]: float(c["weight"]) for c in checks}
    credit_rule = cfg["credit"]
    credits = {c["id"]: round(float(c["weight"]) * float(credit_rule[c["status"]]), 2) for c in checks}
    value = sum(credits.values())
    capped_by = []
    for c in checks:
        if c["status"] == "fail" and c["id"] in cfg["verdict"]["fail_caps"]:
            cap = float(cfg["verdict"]["fail_caps"][c["id"]])
            if value > cap:
                value = cap
                capped_by.append(c["id"])
    value = round(max(0.0, min(100.0, value)))
    if value >= int(cfg["verdict"]["no_red_flags_min"]):
        verdict = "No red flags found"
    elif value >= int(cfg["verdict"]["suspicious_min"]):
        verdict = "Suspicious"
    else:
        verdict = "Serious red flags"
    return {"value": value, "verdict": verdict, "scale": "0-100", "weights": weights,
            "credits": credits, "capped_by": capped_by,
            "explanation": "Each check contributes its full weight when it passes, half when it warns or cannot be verified, and nothing when it fails; some critical failures cap the total."}


def realistic_return_range(after: dict, benchmark_metrics: dict | None, returns: pd.Series,
                           variants_tried: int | None, cfg: dict, *, reliable: bool = True) -> dict:
    if not reliable:
        return {
            "low": None, "high": None, "reliable": False,
            "message": "Not enough reliable data to estimate a realistic annual return range.",
            "method": "not estimated because the data-hygiene check failed",
            "note": "Repair the data first. This is not a forecast and not a promise.",
        }
    variants = max(1, int(variants_tried or cfg["thresholds"]["luck"]["unknown_variants"]))
    haircut = min(0.85, 0.15 + 0.20 * math.log10(variants))
    cagr = float(after["ar"])
    vol = float(after.get("vol", 0.0) or 0.0)
    years = max(len(returns) / 252.0, 0.25)
    if benchmark_metrics is not None:
        bench = float(benchmark_metrics["ar"])
        active = cagr - bench
        centre = bench + (active * (1.0 - haircut) if active > 0 else active)
    else:
        centre = cagr * (1.0 - haircut) if cagr > 0 else cagr
    uncertainty = max(0.03, vol / math.sqrt(years))
    low = max(-0.99, centre - uncertainty)
    high = min(cagr, centre + 0.5 * uncertainty)
    high = max(high, low)
    return {
        "low": float(low), "high": float(high), "reliable": True,
        "message": "A rough range around the after-cost annual return, shrunk when many variants were tried.",
        "method": "after-cost CAGR, with positive market-beating performance shrunk for the number of variants tried, plus or minus one rough year-count uncertainty band; the lower end is floored at -99% because this upload format represents an account that cannot compound below zero",
        "note": "This is a plausibility range, not a forecast and not a promise.",
    }


def _curve(reported: pd.Series, net: pd.Series, benchmark: pd.Series | None, cfg: dict) -> dict:
    series = {"reported": (1.0 + reported).cumprod(), "after_costs": (1.0 + net).cumprod()}
    if benchmark is not None and len(benchmark):
        series["benchmark"] = (1.0 + benchmark).cumprod()
    idx = series["reported"].index.union(series["after_costs"].index)
    if "benchmark" in series:
        idx = idx.union(series["benchmark"].index)
    idx = pd.DatetimeIndex(idx).sort_values()
    max_points = int(cfg["limits"]["curve_points"])
    keep = np.arange(len(idx))
    downsampled = len(idx) > max_points
    if downsampled:
        keep = np.unique(np.linspace(0, len(idx) - 1, max_points).round().astype(int))
    aligned_series = {
        key: eq.reindex(eq.index.union(idx)).sort_index().ffill().reindex(idx)
        for key, eq in series.items()
    }
    points = []
    for pos in keep:
        day = idx[pos]
        row = {"date": day.strftime("%Y-%m-%d"), "reported": None, "after_costs": None, "benchmark": None}
        for key, aligned in aligned_series.items():
            value = aligned.iloc[pos]
            row[key] = float(value) if pd.notna(value) else None
        points.append(row)
    return {"downsampled": bool(downsampled), "points": points}


def analyze(data: InputData, facts: dict, cfg: dict, *, variants_tried: int | None = None,
            costs_included: bool | None = None,
            benchmark_fetcher: Callable[[], pd.Series] | None = None) -> dict:
    warnings = list(data.assumptions)
    benchmark = data.benchmark_returns
    benchmark_source = data.benchmark_source
    if benchmark is None:
        try:
            fetched = benchmark_fetcher() if benchmark_fetcher is not None else bm.fetch_market_returns(cfg)
            benchmark = fetched
            benchmark_source = "ken-french-us-market"
            warnings.append(
                "The default benchmark is the broad US market total return, not the SPY fund itself, because no free keyless long-term SPY source is allowed by the sites checked."
            )
        except bm.BenchmarkUnavailable as exc:
            warnings.append(f"The market benchmark could not be fetched: {exc}")
    overlap = {"overlap_days": 0, "coverage": 0.0}
    if benchmark is not None:
        benchmark, overlap = bm.align_benchmark(data.returns, benchmark, int(cfg["benchmark"]["min_overlap"]))
        if benchmark is None:
            warnings.append("The benchmark did not overlap the upload for enough days, so the market comparison was not scored.")
    net_returns, cost_drag, cost_details = apply_costs(data, cfg, costs_included)
    warnings.extend(cost_details["assumptions"])
    cash = pd.Series(0.0, index=data.returns.index)
    before = LB.score(data.returns, cash, benchmark)
    cash_net = pd.Series(0.0, index=net_returns.index)
    after = LB.score(net_returns, cash_net, benchmark, cost=cost_drag, turnover=data.turnover)
    benchmark_metrics = LB.score(benchmark, pd.Series(0.0, index=benchmark.index)) if benchmark is not None else None

    variants_assumed = variants_tried is None or int(variants_tried) < 1
    market_check = CK.check_market(after, benchmark_metrics, cfg)
    if benchmark_source == "uploaded":
        market_check["details"]["benchmark_name"] = "uploaded benchmark"
    report_checks = [
        market_check,
        CK.check_luck(net_returns, after, variants_tried, variants_assumed, cfg),
        CK.check_costs(before, after, cost_details, cfg),
        CK.check_sample_size(data.returns, data.n_trades, benchmark_metrics, cfg),
        CK.check_too_good(data.returns, before, cfg),
        CK.check_data_hygiene(data.returns, facts, data.rows, cfg, data.asset_type),
        CK.check_lookahead(data.trades, cfg),
    ]
    score = _scores(report_checks, cfg)
    data_hygiene_failed = next(c for c in report_checks if c["id"] == "data_hygiene")["status"] == "fail"
    realistic = realistic_return_range(after, benchmark_metrics, net_returns, variants_tried, cfg, reliable=not data_hygiene_failed)
    curve = _curve(data.returns, net_returns, benchmark, cfg)
    report = {
        "schema_version": cfg["schema_version"],
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": DISCLAIMER,
        "input_summary": {
            "kind": data.kind,
            "rows": int(data.rows),
            "return_days": len(data.returns),
            "start": data.returns.index.min().strftime("%Y-%m-%d") if len(data.returns) else None,
            "end": data.returns.index.max().strftime("%Y-%m-%d") if len(data.returns) else None,
            "asset_type": data.asset_type,
            "starting_capital": data.starting_capital,
            "variants_tried": None if variants_assumed else int(variants_tried),
            "variants_assumed": bool(variants_assumed),
            "costs_included": costs_included,
            "benchmark_source": benchmark_source,
            "benchmark_label": ("your uploaded benchmark" if benchmark_source == "uploaded" else cfg["benchmark"]["name"] if benchmark_source else "no usable benchmark"),
            "benchmark_overlap_days": int(overlap["overlap_days"]),
        },
        "score": score,
        "metrics": {
            "as_reported": public_metrics(before),
            "after_costs": public_metrics(after),
            "benchmark": public_metrics(benchmark_metrics),
            "information_ratio": float(after.get("ir", 0.0)) if benchmark_metrics is not None else None,
            "tracking_error": float(after.get("te", 0.0)) if benchmark_metrics is not None else None,
            "turnover_annual": cost_details.get("turnover_annual"),
        },
        "costs": {k: v for k, v in cost_details.items() if k != "assumptions"},
        "realistic_return_estimate": realistic,
        "checks": report_checks,
        "equity_curve": curve,
        "warnings": list(dict.fromkeys(warnings)),
    }
    return clean_json(report)
