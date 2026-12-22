"""Volatility-Targeted Fractional Kelly Position Sizing for Chart Agent Lab v9.

Strictly causal: computes position size from current equity, ATR stop distance,
trailing realized volatility vs target volatility, and conservative fractional
Kelly (0.25x-0.50x) estimated from each skill pack's Bayesian posterior win rate
and payoff ratio — strictly bounded by `GlobalRiskGuard` caps.
"""
from __future__ import annotations

import math
from typing import Any

from .engine import Candle


def realized_bar_vol_pct(candles: list[Candle], index: int, lookback: int = 20) -> float:
    """Compute strictly causal trailing realized volatility (%) up to `candles[index]`."""
    if not candles or index < 2:
        return 1.0
    idx = max(1, min(index, len(candles) - 1))
    start = max(1, idx - lookback + 1)
    rets: list[float] = []
    for i in range(start, idx + 1):
        prev = candles[i - 1].close
        cur = candles[i].close
        if prev > 0 and cur > 0:
            rets.append(math.log(cur / prev))
    if len(rets) < 2:
        return 1.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(len(rets) - 1, 1)
    return max(math.sqrt(var) * 100.0, 0.05)


def compute_position_size(
    *,
    equity: float,
    entry_price: float,
    stop_price: float,
    realized_vol_pct: float = 1.0,
    target_vol_pct: float = 1.0,
    base_risk_pct: float = 1.0,
    posterior_win_rate: float = 0.52,
    payoff_ratio: float = 1.8,
    kelly_fraction: float = 0.35,
    max_trade_risk_pct: float = 2.0,
    max_notional_fraction: float = 0.95,
    learner_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Compute volatility-targeted fractional Kelly position size bounded by GlobalRiskGuard.

    Returns a breakdown dict with `qty`, `notional`, `effective_risk_pct`,
    `vol_scale`, `kelly_risk_pct`, and `capped_by_risk_guard`.
    """
    eq = max(float(equity), 0.0)
    entry = float(entry_price)
    stop_dist = abs(entry - float(stop_price))
    if eq <= 0 or entry <= 0 or stop_dist <= 0:
        return {
            "qty": 0.0,
            "notional": 0.0,
            "effective_risk_pct": 0.0,
            "vol_scale": 1.0,
            "kelly_risk_pct": 0.0,
            "capped_by_risk_guard": False,
        }

    # 1. Volatility targeting scale (target_vol / realized_vol), bounded [0.35, 1.50]
    rv = max(float(realized_vol_pct), 0.05)
    tv = max(float(target_vol_pct), 0.05)
    vol_scale = max(0.35, min(1.50, tv / rv))

    # 2. Conservative Fractional Kelly (0.25x - 0.50x) from Bayesian posterior
    p = max(0.05, min(0.95, float(posterior_win_rate)))
    b = max(0.25, float(payoff_ratio))
    kf = max(0.25, min(0.50, float(kelly_fraction)))
    full_kelly = max(0.0, p - (1.0 - p) / b)
    # Fractional Kelly risk budget in % of equity (floor at 0.25% if positive edge, 0.15% cold-start)
    if full_kelly <= 0:
        kelly_risk_pct = min(base_risk_pct * 0.35, 0.35)
    else:
        kelly_risk_pct = max(0.25, min(max_trade_risk_pct, kf * full_kelly * 100.0))

    # 3. Combine base risk * vol scale * learner multiplier, capped by fractional Kelly and GlobalRiskGuard
    raw_risk_pct = float(base_risk_pct) * vol_scale * max(0.15, min(1.5, float(learner_multiplier)))
    kelly_capped_pct = min(raw_risk_pct, kelly_risk_pct)
    guard_cap = max(0.1, float(max_trade_risk_pct))
    capped_by_guard = kelly_capped_pct > guard_cap
    effective_risk_pct = min(kelly_capped_pct, guard_cap)

    risk_dollars = eq * (effective_risk_pct / 100.0)
    raw_qty = risk_dollars / stop_dist

    # 4. Paper cash / notional ceiling (never exceed max_notional_fraction * equity)
    max_notional = eq * max(0.05, min(1.0, float(max_notional_fraction)))
    if raw_qty * entry > max_notional:
        raw_qty = max_notional / entry
        effective_risk_pct = ((raw_qty * stop_dist) / eq) * 100.0

    qty = round(max(0.0, raw_qty), 6)
    notional = round(qty * entry, 2)
    return {
        "qty": qty,
        "notional": notional,
        "effective_risk_pct": round(effective_risk_pct, 3),
        "vol_scale": round(vol_scale, 3),
        "kelly_risk_pct": round(kelly_risk_pct, 3),
        "full_kelly_pct": round(full_kelly * 100.0, 2),
        "capped_by_risk_guard": capped_by_guard,
    }
