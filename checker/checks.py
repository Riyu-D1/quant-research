from __future__ import annotations

import math

import numpy as np
import pandas as pd

from checker.guidance import guidance_for
from quant_research.deflated import deflated_sharpe


def result(check_id: str, title: str, status: str, number: float | None, unit: str,
           weight: float, reason: str, details: dict | None = None) -> dict:
    guidance = guidance_for(check_id, status)
    return {"id": check_id, "title": title, "status": status, "number": number, "unit": unit,
            "weight": float(weight), "reason": reason, "meaning": guidance["meaning"],
            "fix": guidance["fix"], "details": details or {}}


def distribution_stats(returns: pd.Series) -> dict:
    r = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < 3:
        return {"autocorr_lag1": None, "skew": None, "excess_kurtosis": None,
                "tail_ratio": None, "hit_rate": None}
    positive = r[r > 0]
    negative = r[r < 0].sort_values()
    tail = None
    if len(positive) and len(negative):
        k = max(1, math.ceil(0.05 * len(r)))
        typical_win = float(positive.median())
        loss_tail = float(-negative.iloc[:k].mean())
        tail = loss_tail / typical_win if typical_win > 0 else None
    return {
        "autocorr_lag1": float(r.autocorr(1)) if len(r) > 3 and r.std() > 0 else None,
        "skew": float(r.skew()),
        "excess_kurtosis": float(r.kurt()),
        "tail_ratio": float(tail) if tail is not None and math.isfinite(tail) else None,
        "hit_rate": float((r > 0).mean()),
    }


def check_market(metrics: dict, benchmark_metrics: dict | None, cfg: dict) -> dict:
    w = cfg["weights"]["market"]
    if benchmark_metrics is None:
        return result("market", "Compared with just holding the market", "not_verified", None, "information ratio", w,
                      "No usable market benchmark was available, so this important comparison could not be made.")
    t = cfg["thresholds"]["market"]
    ir = float(metrics.get("ir", 0.0) or 0.0)
    cagr = float(metrics["ar"])
    excess = cagr - float(benchmark_metrics["ar"])
    details = {"information_ratio": ir, "tracking_error": metrics.get("te"),
               "strategy_cagr": cagr, "benchmark_cagr": float(benchmark_metrics["ar"]),
               "excess_cagr": excess, "benchmark_name": cfg["benchmark"]["name"]}
    if ir >= t["ir_fail"] or cagr >= t["cagr_fail"]:
        status = "fail"
        reason = "The market-beating performance is in rare-or-made-up territory."
    elif ir >= t["ir_warn"] or cagr >= t["cagr_warn"]:
        status = "warn"
        reason = "It beats the market by so much that very strong proof is needed."
    else:
        status = "pass"
        reason = "The performance is not implausibly far ahead of simply holding the market."
    return result("market", "Compared with just holding the market", status, ir, "information ratio", w, reason, details)


def minimum_track_days(sharpe: float) -> int | None:
    if sharpe <= 0:
        return None
    return math.ceil((1.645 * math.sqrt(252) / sharpe) ** 2)


def check_luck(returns: pd.Series, metrics: dict, variants_tried: int | None,
               variants_assumed: bool, cfg: dict) -> dict:
    w = cfg["weights"]["luck"]
    t = cfg["thresholds"]["luck"]
    variants = int(variants_tried) if variants_tried else int(t["unknown_variants"])
    variants = max(1, variants)
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    spread = float(t["trial_sharpe_spread"])
    dsr = None
    if len(returns.dropna()) >= 3 and float(returns.std()) > 0:
        dsr = deflated_sharpe(returns, variants, [-spread, spread])
    details = {
        "variants_counted": variants,
        "variants_were_assumed": bool(variants_assumed),
        "deflated_sharpe": None if dsr is None else float(dsr["DSR"]),
        "luck_sharpe_estimate": None if dsr is None else float(dsr["SR_star"]),
        "minimum_track_days": minimum_track_days(sharpe),
        "track_days": len(returns),
    }
    if sharpe <= 0:
        return result("luck", "Could luck explain it?", "pass", None if dsr is None else float(dsr["DSR"]),
                      "deflated Sharpe", w,
                      "The result does not look like a winning outlier because it is not unusually strong.",
                      details)
    if dsr is None:
        return result("luck", "Could luck explain it?", "not_verified", None, "deflated Sharpe", w,
                      "There is not enough variation in the returns to run the luck correction.", details)
    value = float(dsr["DSR"])
    if value >= t["dsr_pass"]:
        status = "pass"
    elif value >= t["dsr_warn"]:
        status = "warn"
    else:
        status = "fail"
    if len(returns) < int(t["min_days_floor"]) and status == "pass":
        status = "warn"
    if variants_assumed:
        reason = (f"The number of variants was not given, so {variants} were assumed; after that allowance, "
                  "the result still looks " + ("unlikely to be just the lucky best one." if status == "pass" else
                                               "like it could be the lucky best one."))
    else:
        reason = (f"After allowing for {variants} tried variant(s), the result looks " +
                  ("unlikely to be just the lucky best one." if status == "pass" else
                   "like it could be the lucky best one."))
    return result("luck", "Could luck explain it?", status, value, "deflated Sharpe", w, reason, details)


def check_costs(before: dict, after: dict, cost_details: dict, cfg: dict) -> dict:
    w = cfg["weights"]["costs"]
    t = cfg["thresholds"]["costs"]
    gross, net = float(before["ar"]), float(after["ar"])
    drag = float(cost_details.get("cost_drag_annual", 0.0) or 0.0)
    turnover = cost_details.get("turnover_annual")
    frac = max(0.0, gross - net) / max(abs(gross), 0.01) if gross > 0 else 0.0
    details = {"cagr_before_costs": gross, "cagr_after_costs": net, "annual_cost_drag": drag,
               "annual_turnover": turnover, "roundtrip_cost_bps": cost_details.get("roundtrip_bps"),
               "cost_fraction_of_positive_return": frac,
               "independent_check": bool(cost_details.get("cost_independent_check"))}
    independent = bool(cost_details.get("cost_independent_check"))
    if not independent:
        status = "not_verified"
    else:
        status = "pass"
        if turnover is not None and float(turnover) >= float(t["turnover_fail"]):
            status = "fail"
        elif turnover is not None and float(turnover) >= float(t["turnover_warn"]):
            status = "warn"
        if gross > 0 and net <= 0 or frac >= float(t["drag_fail_frac"]):
            status = "fail"
        elif frac >= float(t["drag_warn_frac"]) and status != "fail":
            status = "warn"
    if status == "fail":
        reason = "Realistic trading costs remove most of the return, or the turnover is extremely high."
    elif status == "warn":
        reason = "Costs or turnover are high enough that the shown return may not survive real trading."
    elif independent:
        reason = "The result still holds up after the fixed cost model is applied."
    else:
        reason = "The uploader says costs are included, but the checker cannot independently prove what was included."
    return result("costs", "Trading costs and turnover", status, drag, "annual cost drag", w, reason, details)


def _covers_stress_window(index: pd.DatetimeIndex, windows: list) -> bool:
    if len(index) == 0:
        return False
    start, end = index.min(), index.max()
    return any(start <= pd.Timestamp(a) and end >= pd.Timestamp(b) for a, b in windows)


def check_sample_size(returns: pd.Series, n_trades: int, benchmark_metrics: dict | None,
                      cfg: dict) -> dict:
    w = cfg["weights"]["sample_size"]
    t = cfg["thresholds"]["sample_size"]
    days = len(returns)
    years = days / 252.0
    problems, cautions = [], []
    status = "pass"
    if days < int(t["days_fail"]):
        problems.append(f"only {days} return days")
    elif days < int(t["days_warn"]):
        cautions.append(f"only {days} return days")
    if years < float(t["years_warn"]):
        cautions.append(f"only about {years:.1f} year(s)")
    if n_trades:
        if n_trades < int(t["trades_fail"]):
            problems.append(f"only {n_trades} trades")
        elif n_trades < int(t["trades_warn"]):
            cautions.append(f"only {n_trades} trades")
    stress_cover = _covers_stress_window(returns.index, t["stress_windows"])
    stress_seen = bool(benchmark_metrics is not None and float(benchmark_metrics["mdd"]) <= float(t["stress_mdd"]))
    one_regime = not (stress_cover or stress_seen)
    if one_regime:
        cautions.append("the period does not include a clear market stress such as 2020 or 2022")
    if problems:
        status = "fail"
    elif cautions:
        status = "warn"
    details = {"return_days": days, "years": years, "trades": n_trades,
               "stress_period_covered": bool(stress_cover or stress_seen),
               "problems": problems, "cautions": cautions}
    if status == "pass":
        reason = "The record is long enough to give the basic statistics some meaning."
    elif status == "warn":
        reason = "The record is short or covers too little market weather, so it is easy to read too much into it."
    else:
        reason = "The record is far too small to support the result."
    return result("sample_size", "Enough history and trades", status, days, "return days", w, reason, details)


def check_too_good(returns: pd.Series, metrics: dict, cfg: dict) -> dict:
    w = cfg["weights"]["too_good"]
    t = cfg["thresholds"]["too_good"]
    stats = distribution_stats(returns)
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    mdd = float(metrics.get("mdd", 0.0) or 0.0)
    warn_flags, fail_flags = [], []
    if sharpe >= float(t["sharpe_fail"]):
        fail_flags.append("an extremely high Sharpe ratio")
    elif sharpe >= float(t["sharpe_warn"]):
        warn_flags.append("a very high Sharpe ratio")
    if len(returns) >= 252:
        if mdd > float(t["mdd_fail"]):
            fail_flags.append("almost no drawdown over a year or more")
        elif mdd > float(t["mdd_warn"]):
            warn_flags.append("a suspiciously small drawdown")
    ac = stats["autocorr_lag1"]
    if ac is not None:
        if ac >= float(t["autocorr_fail"]):
            fail_flags.append("returns that copy the previous day too closely")
        elif ac >= float(t["autocorr_warn"]):
            warn_flags.append("a very smooth return stream")
    hit = stats["hit_rate"] or 0.0
    skew = stats["skew"] or 0.0
    kurt = stats["excess_kurtosis"] or 0.0
    tail = stats["tail_ratio"] or 1.0
    tail_shape = hit >= float(t["hit_rate_warn"]) and tail >= float(t["tail_ratio_warn"])
    if tail_shape and (skew <= float(t["skew_fail"]) or kurt >= float(t["kurtosis_fail"]) or tail >= float(t["tail_ratio_fail"])):
        fail_flags.append("many small wins with rare very large losses")
    elif tail_shape and (skew <= float(t["skew_warn"]) or kurt >= float(t["kurtosis_warn"])):
        warn_flags.append("a many-small-wins, rare-big-loss shape")
    if hit >= 0.999 and len(returns) >= 60:
        fail_flags.append("a run of positive days with no normal losses")
    status = "fail" if fail_flags else ("warn" if warn_flags else "pass")
    flags = fail_flags + warn_flags
    reason = ("The shape of the returns has no strong too-good-to-be-true sign." if not flags else
              "The return shape shows " + "; ".join(flags[:2]) + ".")
    details = {**stats, "sharpe": sharpe, "max_drawdown": mdd, "red_flags": flags}
    return result("too_good", "Too good to be true?", status, sharpe, "Sharpe ratio", w, reason, details)


def check_data_hygiene(returns: pd.Series, facts: dict, rows: int, cfg: dict, asset_type: str) -> dict:
    w = cfg["weights"]["data_hygiene"]
    t = cfg["thresholds"]["data_hygiene"]
    asset = cfg["costs"]["asset_types"][asset_type]
    max_jump = float(asset["max_daily_jump"])
    absr = returns.abs().replace([np.inf], np.nan).dropna()
    extreme = absr[absr > max_jump]
    huge_up = returns > float(t["split_jump"])
    reversal = pd.Series(False, index=returns.index)
    for shift in (1, 2):
        nxt = returns.shift(-shift)
        reversal |= nxt < -0.8 * returns / (1.0 + returns.clip(lower=-0.99))
    split_like = int((huge_up & reversal).sum())
    duplicate_frac = float(facts["duplicate_rows"]) / max(rows, 1)
    weekend_frac = float(facts["weekend_rows"]) / max(rows, 1)
    stale_frac = float(facts["stale_rows"]) / max(rows, 1)
    warns, fails = [], []
    if facts["future_rows"]:
        fails.append("dates in the future")
    if facts["duplicate_rows"]:
        (fails if duplicate_frac > float(t["duplicate_fail_frac"]) else warns).append("duplicate dates")
    if facts["longest_gap_bdays"] >= int(t["gap_fail_bdays"]):
        fails.append("a very long missing stretch")
    elif facts["longest_gap_bdays"] >= int(t["gap_warn_bdays"]):
        warns.append("long gaps in the calendar")
    if facts["weekend_rows"]:
        (fails if weekend_frac > float(t["weekend_fail_frac"]) else warns).append("weekend dates for a weekday market")
    if facts["stale_longest_run"] >= int(t["stale_fail_run"]) or stale_frac >= float(t["stale_warn_frac"]):
        fails.append("long runs of repeated values")
    elif facts["stale_longest_run"] >= int(t["stale_warn_run"]):
        warns.append("repeated stale values")
    if split_like or float(absr.max() or 0.0) > 2.0 * max_jump:
        fails.append("impossible one-day jumps that resemble broken split adjustments")
    elif len(extreme):
        warns.append("implausibly large one-day jumps")
    status = "fail" if fails else ("warn" if warns else "pass")
    flags = fails + warns
    issue_count = int(facts["duplicate_rows"] + facts["weekend_rows"] + facts["future_rows"] +
                      len(extreme) + split_like + facts["stale_rows"])
    reason = ("The dates and values pass the basic cleanliness checks." if not flags else
              "The data contain " + "; ".join(flags[:3]) + ".")
    details = {**facts, "extreme_jump_rows": len(extreme), "split_like_jump_rows": split_like,
               "largest_abs_daily_return": float(absr.max()) if len(absr) else 0.0,
               "max_allowed_daily_jump": max_jump, "flags": flags}
    return result("data_hygiene", "Clean dates and values", status, float(issue_count), "flagged rows", w, reason, details)


def check_lookahead(trades: pd.DataFrame | None, cfg: dict) -> dict:
    w = cfg["weights"]["lookahead"]
    t = cfg["thresholds"]["lookahead"]
    if trades is None or trades.empty:
        return result("lookahead", "Look-ahead hints in fills", "not_verified", 0.0, "hint rows", w,
                      "No trade list was uploaded, so there were no fills to inspect; this is not proof either way.",
                      {"hint_only": True, "rows_checked": 0})
    n = len(trades)
    tol = float(t["price_tolerance"])
    outside = pd.Series(False, index=trades.index)
    close_exact = pd.Series(False, index=trades.index)
    before_start = pd.Series(False, index=trades.index)
    if {"high", "low"} <= set(trades.columns):
        high = pd.to_numeric(trades["high"], errors="coerce")
        low = pd.to_numeric(trades["low"], errors="coerce")
        ok = high.notna() & low.notna() & (high >= low)
        outside |= ok & ((trades["price"] > high * (1 + tol)) | (trades["price"] < low * (1 - tol)))
    if "close" in trades.columns:
        close = pd.to_numeric(trades["close"], errors="coerce")
        close_exact = close.notna() & ((trades["price"] - close).abs() <= close.abs() * tol)
    if "data_start" in trades.columns:
        ds = pd.to_datetime(trades["data_start"], errors="coerce", utc=True, format="mixed").dt.tz_convert(None).dt.normalize()
        before_start = ds.notna() & (trades["_parsed_date"] < ds)
    same_day_close = pd.Series(False, index=trades.index)
    if "signal_date" in trades.columns:
        sd = pd.to_datetime(trades["signal_date"], errors="coerce", utc=True, format="mixed").dt.tz_convert(None).dt.normalize()
        same_day_close = close_exact & sd.notna() & (sd == trades["_parsed_date"])
    impossible = outside | before_start
    bad_frac = float(impossible.mean())
    close_frac = float(close_exact.mean())
    same_frac = float(same_day_close.mean())
    hints = int((outside | before_start | same_day_close).sum())
    details = {"hint_only": True, "rows_checked": int(n), "outside_day_range_rows": int(outside.sum()),
               "before_data_start_rows": int(before_start.sum()), "exact_close_fill_fraction": close_frac,
               "same_day_signal_close_rows": int(same_day_close.sum()),
               "note": "These are hints, not proof: some honest backtests deliberately use close-to-close rules."}
    if bad_frac > float(t["bad_row_fail_frac"]) or same_frac > float(t["same_day_close_fail_frac"]):
        status = "fail"
        reason = "Many fills look impossible or appear to use information from the same close that generated them."
    elif hints or close_frac >= float(t["close_fill_warn_frac"]):
        status = "warn"
        reason = "Some fill patterns deserve a manual look because they can be a sign of look-ahead."
    else:
        status = "pass"
        reason = "No clear impossible fill or same-close look-ahead hint was found in the trade list."
    return result("lookahead", "Look-ahead hints in fills", status, float(hints), "hint rows", w, reason, details)
