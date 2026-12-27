"""Regime-aware rule strategies for slower Chart Agent Lab timeframes.

These candidates are deterministic and causal. They abstain in chop / high-cost
regimes and are scored by the same purged walk-forward, 2x-cost, DSR, and
PASS/BORDERLINE/KILL gates as swarm presets.
"""
from __future__ import annotations

from typing import Any

from .engine import Candle
from .regime_context import compute_regime_features, no_trade_gate

RULE_STRATEGIES: dict[str, dict[str, Any]] = {
    "htf_trend_funding": {
        "id": "htf_trend_funding",
        "name": "HTF Trend + Funding/OI Crowding",
        "kind": "rule_strategy",
        "horizon": "1h/4h",
        "description": "Trade with closed higher-timeframe trend unless funding/OI crowding is extreme against the setup.",
    },
    "vol_targeted_breakout": {
        "id": "vol_targeted_breakout",
        "name": "Vol-Targeted Donchian Breakout",
        "kind": "rule_strategy",
        "horizon": "15m/1h",
        "description": "Break the prior 20-bar range only in a trending, non-chop regime; size by realized-vol target.",
    },
    "slow_pullback_trend": {
        "id": "slow_pullback_trend",
        "name": "Slow EMA Pullback Trend",
        "kind": "rule_strategy",
        "horizon": "1h/4h",
        "description": "Buy/sell pullbacks to the 21-EMA only when higher-timeframe trend is aligned.",
    },
}


def _ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    k = 2.0 / (period + 1.0)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = v * k + ema * (1.0 - k)
    return ema


def _atr(candles: list[Candle], index: int, period: int = 14) -> float:
    if index < 1:
        return max(candles[index].high - candles[index].low, 1e-9) if candles else 1e-9
    start = max(1, index - period + 1)
    trs: list[float] = []
    for i in range(start, index + 1):
        prev = candles[i - 1].close
        cur = candles[i]
        trs.append(max(cur.high - cur.low, abs(cur.high - prev), abs(cur.low - prev)))
    return max(sum(trs) / len(trs), 1e-9)


def _size_from_vol(features: dict[str, Any], target: float = 0.012) -> float:
    realized = max(float(features.get("realized_vol") or 0.0), 1e-6)
    return round(max(0.08, min(0.35, 0.22 * (target / realized))), 4)


def evaluate_rule_strategy(
    strategy_id: str,
    candles: list[Candle],
    index: int,
    *,
    interval: str = "1h",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    derivatives: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a causal long/short/abstain decision for one closed bar."""
    spec = RULE_STRATEGIES.get(strategy_id)
    if spec is None:
        return {"action": "abstain", "reason": f"Unknown rule strategy {strategy_id}", "side": ""}
    if not candles or index < 30:
        return {"action": "abstain", "reason": "Warmup: need 30 closed bars.", "side": ""}

    features = compute_regime_features(candles, index, interval=interval, derivatives=derivatives)
    gate = no_trade_gate(features, fee_bps=fee_bps, slippage_bps=slippage_bps)
    if gate["blocked"]:
        return {"action": "abstain", "reason": gate["reason"], "side": "", "features": features}

    close = candles[index].close
    atr = _atr(candles, index)
    size = _size_from_vol(features)
    alignment = float(features.get("htf_alignment") or 0.0)
    funding = features.get("funding_rate")
    oi_chg = features.get("oi_change_pct")

    if strategy_id == "htf_trend_funding":
        if abs(alignment) < 0.35:
            return {"action": "abstain", "reason": "HTF trend is not aligned.", "side": "", "features": features}
        crowded_long = isinstance(funding, (int, float)) and float(funding) >= 0.0005
        crowded_short = isinstance(funding, (int, float)) and float(funding) <= -0.0005
        oi_rising = isinstance(oi_chg, (int, float)) and float(oi_chg) >= 4.0
        if alignment > 0:
            if crowded_long and oi_rising:
                return {
                    "action": "abstain",
                    "reason": f"NO TRADE: long crowding (funding {float(funding):.5f}, OI {float(oi_chg):+.2f}%).",
                    "side": "",
                    "features": features,
                }
            side = "long"
        else:
            if crowded_short and oi_rising:
                return {
                    "action": "abstain",
                    "reason": f"NO TRADE: short crowding (funding {float(funding):.5f}, OI {float(oi_chg):+.2f}%).",
                    "side": "",
                    "features": features,
                }
            side = "short"
        reason = f"HTF {features.get('htf_label')} alignment {alignment:+.2f}"
        if isinstance(funding, (int, float)):
            reason += f", funding {float(funding):.5f}"
    elif strategy_id == "vol_targeted_breakout":
        lookback = candles[index - 20 : index]
        hh = max(c.high for c in lookback)
        ll = min(c.low for c in lookback)
        if close > hh and alignment >= 0.15 and float(features.get("adx") or 0.0) >= 20.0:
            side = "long"
            reason = f"Donchian breakout above {hh:.4f} with ADX {float(features['adx']):.1f}"
        elif close < ll and alignment <= -0.15 and float(features.get("adx") or 0.0) >= 20.0:
            side = "short"
            reason = f"Donchian breakdown below {ll:.4f} with ADX {float(features['adx']):.1f}"
        else:
            return {"action": "abstain", "reason": "No confirmed range breakout.", "side": "", "features": features}
    else:
        closes = [c.close for c in candles[: index + 1]]
        ema = _ema(closes, 21)
        if ema is None:
            return {"action": "abstain", "reason": "EMA warmup incomplete.", "side": "", "features": features}
        pulled_long = alignment >= 0.35 and candles[index].low <= ema <= close
        pulled_short = alignment <= -0.35 and candles[index].high >= ema >= close
        if pulled_long:
            side = "long"
            reason = f"Pullback to EMA21 in HTF uptrend ({alignment:+.2f})"
        elif pulled_short:
            side = "short"
            reason = f"Pullback to EMA21 in HTF downtrend ({alignment:+.2f})"
        else:
            return {"action": "abstain", "reason": "No HTF-aligned EMA pullback.", "side": "", "features": features}

    sl = close - 1.8 * atr if side == "long" else close + 1.8 * atr
    tp = close + 2.8 * atr if side == "long" else close - 2.8 * atr
    return {
        "action": side,
        "side": side,
        "size_pct": size,
        "stop_loss": round(sl, 6),
        "take_profit": round(tp, 6),
        "reason": reason,
        "features": features,
        "conviction_pct": 72.0,
    }


def rule_signal_to_consensus(signal: dict[str, Any]) -> dict[str, Any]:
    side = str(signal.get("side") or "")
    if side == "long":
        direction = "bullish"
    elif side == "short":
        direction = "bearish"
    else:
        direction = "neutral"
    conviction = float(signal.get("conviction_pct") or (72.0 if side else 0.0))
    return {
        "direction": direction,
        "conviction_pct": conviction,
        "participating": 1 if side else 0,
        "total_active": 1,
        "long_votes": 1 if side == "long" else 0,
        "short_votes": 1 if side == "short" else 0,
        "hold_votes": 0 if side else 1,
        "rule_reason": signal.get("reason") or "",
        "rule_action": signal.get("action") or "abstain",
    }
