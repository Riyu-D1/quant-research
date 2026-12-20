"""Strictly causal algorithmic candlestick, market-structure, and HTF pattern engine."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol


class CandleLike(Protocol):
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def _atr(window: Sequence[CandleLike], period: int = 14) -> float:
    if not window:
        return 0.0
    trs: list[float] = []
    for i, c in enumerate(window):
        if i == 0:
            trs.append(max(0.0, c.high - c.low))
        else:
            prev_close = window[i - 1].close
            trs.append(max(c.high - c.low, abs(c.high - prev_close), abs(c.low - prev_close)))
    recent = trs[-period:]
    return sum(recent) / len(recent) if recent else 0.0


def _ema(values: Sequence[float], period: int) -> float | None:
    if not values:
        return None
    alpha = 2.0 / (period + 1)
    val = values[0]
    for x in values[1:]:
        val = alpha * x + (1.0 - alpha) * val
    return val


def detect_candlestick_patterns(candles: Sequence[CandleLike], index: int) -> list[dict[str, Any]]:
    """Detect deterministic candlestick patterns using only bars <= index."""
    if index < 0 or index >= len(candles):
        return []
    c = candles[index]
    rng = c.high - c.low
    if rng <= 1e-12:
        return []
    body = abs(c.close - c.open)
    upper_wick = c.high - max(c.open, c.close)
    lower_wick = min(c.open, c.close) - c.low
    bullish = c.close > c.open
    bearish = c.close < c.open
    found: list[dict[str, Any]] = []

    if body / rng <= 0.12:
        found.append({
            "name": "doji",
            "direction": "neutral",
            "strength": round(1.0 - (body / rng) / 0.12, 3),
            "index": index,
            "time": c.open_time,
            "price": c.close,
        })

    if lower_wick >= max(body * 2.0, rng * 0.55) and upper_wick <= rng * 0.25:
        found.append({
            "name": "hammer_pin_bar",
            "direction": "bullish",
            "strength": round(min(1.0, lower_wick / rng), 3),
            "index": index,
            "time": c.open_time,
            "price": c.low,
        })

    if upper_wick >= max(body * 2.0, rng * 0.55) and lower_wick <= rng * 0.25:
        found.append({
            "name": "shooting_star_pin_bar",
            "direction": "bearish",
            "strength": round(min(1.0, upper_wick / rng), 3),
            "index": index,
            "time": c.open_time,
            "price": c.high,
        })

    if index >= 1:
        p = candles[index - 1]
        p_body = abs(p.close - p.open)
        if p.close < p.open and bullish and c.open <= p.close and c.close >= p.open and body > p_body:
            found.append({
                "name": "bullish_engulfing",
                "direction": "bullish",
                "strength": round(min(1.0, body / max(p_body, 1e-9) / 2.0), 3),
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })
        elif p.close > p.open and bearish and c.open >= p.close and c.close <= p.open and body > p_body:
            found.append({
                "name": "bearish_engulfing",
                "direction": "bearish",
                "strength": round(min(1.0, body / max(p_body, 1e-9) / 2.0), 3),
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })

    if index >= 2:
        c2 = candles[index - 2]
        c1 = candles[index - 1]
        r2 = max(c2.high - c2.low, 1e-12)
        r1 = max(c1.high - c1.low, 1e-12)
        b2 = abs(c2.close - c2.open)
        b1 = abs(c1.close - c1.open)
        mid2 = (c2.open + c2.close) / 2.0
        if c2.close < c2.open and b2 / r2 >= 0.45 and b1 / r1 <= 0.35 and bullish and c.close >= mid2:
            found.append({
                "name": "morning_star",
                "direction": "bullish",
                "strength": 0.85,
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })
        elif c2.close > c2.open and b2 / r2 >= 0.45 and b1 / r1 <= 0.35 and bearish and c.close <= mid2:
            found.append({
                "name": "evening_star",
                "direction": "bearish",
                "strength": 0.85,
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })

        is_inside = c1.high <= c2.high and c1.low >= c2.low
        if is_inside and c.close > c2.high:
            found.append({
                "name": "inside_bar_breakout_bull",
                "direction": "bullish",
                "strength": 0.8,
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })
        elif is_inside and c.close < c2.low:
            found.append({
                "name": "inside_bar_breakout_bear",
                "direction": "bearish",
                "strength": 0.8,
                "index": index,
                "time": c.open_time,
                "price": c.close,
            })

    return found


def detect_market_structure(candles: Sequence[CandleLike], index: int, lookback: int = 80) -> dict[str, Any]:
    """Detect causal market structure, zones, squeeze, VWAP deviation, and volume delta spikes."""
    if index < 0 or index >= len(candles):
        return {}
    start = max(0, index - lookback + 1)
    window = candles[start : index + 1]
    n = len(window)
    current = window[-1]
    atr14 = _atr(window, 14)

    swing_highs: list[dict[str, Any]] = []
    swing_lows: list[dict[str, Any]] = []
    for i in range(2, n - 2):
        h = window[i].high
        lo = window[i].low
        if h > window[i - 2].high and h > window[i - 1].high and h >= window[i + 1].high and h >= window[i + 2].high:
            swing_highs.append({"index": start + i, "time": window[i].open_time, "price": h})
        if lo < window[i - 2].low and lo < window[i - 1].low and lo <= window[i + 1].low and lo <= window[i + 2].low:
            swing_lows.append({"index": start + i, "time": window[i].open_time, "price": lo})

    # Determine causal structural trend from last two confirmed swings
    trend = "neutral"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1]["price"] > swing_highs[-2]["price"]
        hl = swing_lows[-1]["price"] > swing_lows[-2]["price"]
        lh = swing_highs[-1]["price"] < swing_highs[-2]["price"]
        ll = swing_lows[-1]["price"] < swing_lows[-2]["price"]
        if hh and hl:
            trend = "bullish"
        elif lh and ll:
            trend = "bearish"

    bos: str | None = None
    choch: str | None = None
    if swing_highs and current.close > swing_highs[-1]["price"]:
        if trend == "bearish":
            choch = "bullish_choch"
        else:
            bos = "bullish_bos"
    elif swing_lows and current.close < swing_lows[-1]["price"]:
        if trend == "bullish":
            choch = "bearish_choch"
        else:
            bos = "bearish_bos"

    # Fair value gaps (3-bar imbalances) in recent window
    fvgs: list[dict[str, Any]] = []
    for i in range(max(2, n - 30), n):
        c0, c2 = window[i - 2], window[i]
        if c0.high < c2.low:
            gap_low, gap_high = c0.high, c2.low
            mitigated = any(w.low <= gap_high for w in window[i + 1 :])
            fvgs.append({
                "direction": "bullish",
                "low": gap_low,
                "high": gap_high,
                "index": start + i,
                "time": c2.open_time,
                "mitigated": mitigated,
            })
        elif c0.low > c2.high:
            gap_low, gap_high = c2.high, c0.low
            mitigated = any(w.high >= gap_low for w in window[i + 1 :])
            fvgs.append({
                "direction": "bearish",
                "low": gap_low,
                "high": gap_high,
                "index": start + i,
                "time": c2.open_time,
                "mitigated": mitigated,
            })
    active_fvgs = [f for f in fvgs if not f["mitigated"]][-4:]

    # Order blocks: last opposite candle before a displacement bar (>= 1.25 * ATR body)
    order_blocks: list[dict[str, Any]] = []
    if atr14 > 0:
        for i in range(max(1, n - 35), n):
            imp = window[i]
            prev = window[i - 1]
            imp_body = abs(imp.close - imp.open)
            if imp_body >= 1.25 * atr14:
                if imp.close > imp.open and prev.close <= prev.open:
                    order_blocks.append({
                        "direction": "bullish",
                        "low": prev.low,
                        "high": prev.high,
                        "index": start + i - 1,
                        "time": prev.open_time,
                    })
                elif imp.close < imp.open and prev.close >= prev.open:
                    order_blocks.append({
                        "direction": "bearish",
                        "low": prev.low,
                        "high": prev.high,
                        "index": start + i - 1,
                        "time": prev.open_time,
                    })
    order_blocks = order_blocks[-4:]

    # Liquidity sweeps on current bar against recent confirmed swings
    sweeps: list[dict[str, Any]] = []
    if swing_highs:
        ref_h = swing_highs[-1]
        if current.high > ref_h["price"] and current.close < ref_h["price"]:
            sweeps.append({
                "direction": "bearish",
                "level": ref_h["price"],
                "index": index,
                "time": current.open_time,
            })
    if swing_lows:
        ref_l = swing_lows[-1]
        if current.low < ref_l["price"] and current.close > ref_l["price"]:
            sweeps.append({
                "direction": "bullish",
                "level": ref_l["price"],
                "index": index,
                "time": current.open_time,
            })

    # Support / resistance clusters from confirmed swing pivots
    tolerance = max(current.close * 0.004, atr14 * 0.6)
    clusters: list[dict[str, Any]] = []
    for level in [*(s["price"] for s in swing_highs), *(s["price"] for s in swing_lows)]:
        matched = False
        for cl in clusters:
            if abs(cl["price"] - level) <= tolerance:
                count = cl["touches"] + 1
                cl["price"] = (cl["price"] * cl["touches"] + level) / count
                cl["touches"] = count
                matched = True
                break
        if not matched:
            clusters.append({"price": level, "touches": 1})
    for cl in clusters:
        cl["kind"] = "resistance" if cl["price"] >= current.close else "support"
        cl["price"] = round(cl["price"], 4)
    clusters.sort(key=lambda x: (-x["touches"], abs(x["price"] - current.close)))
    sr_clusters = clusters[:6]

    # Volatility squeeze: 20-bar Bollinger inside 20-bar Keltner
    closes_20 = [c.close for c in window[-20:]]
    mean_20 = sum(closes_20) / len(closes_20)
    var_20 = sum((x - mean_20) ** 2 for x in closes_20) / max(1, len(closes_20))
    std_20 = math.sqrt(var_20)
    bb_upper = mean_20 + 2.0 * std_20
    bb_lower = mean_20 - 2.0 * std_20
    ema_20 = _ema([c.close for c in window], 20) or mean_20
    atr_20 = _atr(window, 20)
    kc_upper = ema_20 + 1.5 * atr_20
    kc_lower = ema_20 - 1.5 * atr_20
    bb_width = bb_upper - bb_lower
    kc_width = max(kc_upper - kc_lower, 1e-12)
    squeeze = len(closes_20) >= 15 and bb_upper < kc_upper and bb_lower > kc_lower
    squeeze_breakout: str | None = None
    if not squeeze and len(closes_20) >= 15:
        if current.close > bb_upper:
            squeeze_breakout = "bullish"
        elif current.close < bb_lower:
            squeeze_breakout = "bearish"

    # VWAP deviation over recent session window (up to 48 bars)
    vwap_win = window[-48:]
    vol_sum = sum(c.volume for c in vwap_win)
    vwap = sum(((c.high + c.low + c.close) / 3.0) * c.volume for c in vwap_win) / vol_sum if vol_sum > 0 else current.close
    vwap_diffs = [c.close - vwap for c in vwap_win]
    vwap_std = math.sqrt(sum(d * d for d in vwap_diffs) / max(1, len(vwap_diffs)))
    vwap_zscore = (current.close - vwap) / vwap_std if vwap_std > 1e-12 else 0.0
    vwap_dev_pct = (current.close / vwap - 1.0) if vwap > 0 else 0.0

    # Volume delta spike
    vol_win = [c.volume for c in window[-20:]]
    avg_vol = sum(vol_win[:-1]) / max(1, len(vol_win) - 1) if len(vol_win) > 1 else current.volume
    vol_ratio = current.volume / avg_vol if avg_vol > 1e-12 else 1.0
    bar_range = max(current.high - current.low, 1e-12)
    delta_ratio = ((current.close - current.low) - (current.high - current.close)) / bar_range
    volume_delta = delta_ratio * current.volume
    volume_spike: str | None = None
    if vol_ratio >= 1.6 and delta_ratio >= 0.35:
        volume_spike = "bullish_volume_spike"
    elif vol_ratio >= 1.6 and delta_ratio <= -0.35:
        volume_spike = "bearish_volume_spike"

    return {
        "trend": trend,
        "swing_highs": swing_highs[-5:],
        "swing_lows": swing_lows[-5:],
        "bos": bos,
        "choch": choch,
        "fair_value_gaps": active_fvgs,
        "order_blocks": order_blocks,
        "liquidity_sweeps": sweeps,
        "sr_clusters": sr_clusters,
        "volatility_squeeze": {
            "in_squeeze": squeeze,
            "bb_width": round(bb_width, 4),
            "kc_width": round(kc_width, 4),
            "ratio": round(bb_width / kc_width, 4),
            "breakout": squeeze_breakout,
        },
        "vwap": round(vwap, 4),
        "vwap_zscore": round(vwap_zscore, 4),
        "vwap_dev_pct": round(vwap_dev_pct, 5),
        "volume_ratio": round(vol_ratio, 3),
        "volume_delta": round(volume_delta, 3),
        "volume_spike": volume_spike,
        "session_high": max(c.high for c in window[-30:]),
        "session_low": min(c.low for c in window[-30:]),
        "atr14": round(atr14, 4),
    }


def detect_htf_context(candles: Sequence[CandleLike], index: int, factor: int = 12) -> dict[str, Any]:
    """Build strictly aligned completed higher-timeframe bars from candles[:index + 1]."""
    if index < 0 or index >= len(candles) or factor <= 0:
        return {"bars": 0, "trend": "unknown", "high": None, "low": None, "ema_fast": None, "ema_slow": None}
    history = candles[: index + 1]
    completed_len = len(history) - (len(history) % factor)
    if completed_len <= 0:
        return {"bars": 0, "trend": "unknown", "high": None, "low": None, "ema_fast": None, "ema_slow": None}
    completed = history[:completed_len]
    htf_bars = []
    for i in range(0, completed_len, factor):
        chunk = completed[i : i + factor]
        htf_bars.append({
            "open_time": chunk[0].open_time,
            "open": chunk[0].open,
            "high": max(c.high for c in chunk),
            "low": min(c.low for c in chunk),
            "close": chunk[-1].close,
            "volume": sum(c.volume for c in chunk),
        })
    closes = [b["close"] for b in htf_bars]
    ema_fast = _ema(closes, 5)
    ema_slow = _ema(closes, 12)
    last = htf_bars[-1]
    if ema_fast is not None and ema_slow is not None and len(htf_bars) >= 3:
        trend = "up" if ema_fast >= ema_slow else "down"
    else:
        trend = "up" if last["close"] >= last["open"] else "down"
    recent_htf = htf_bars[-6:]
    return {
        "bars": len(htf_bars),
        "trend": trend,
        "open": last["open"],
        "high": last["high"],
        "low": last["low"],
        "close": last["close"],
        "resistance": max(b["high"] for b in recent_htf),
        "support": min(b["low"] for b in recent_htf),
        "ema_fast": round(ema_fast, 4) if ema_fast is not None else None,
        "ema_slow": round(ema_slow, 4) if ema_slow is not None else None,
    }


def analyze_bar(candles: Sequence[CandleLike], index: int, htf_factor: int = 12) -> dict[str, Any]:
    """Combined strictly causal pattern, structure, and HTF snapshot for bar `index`."""
    candlesticks = detect_candlestick_patterns(candles, index)
    structure = detect_market_structure(candles, index)
    htf = detect_htf_context(candles, index, factor=htf_factor)
    tags: list[str] = [p["name"] for p in candlesticks]
    if structure.get("bos"):
        tags.append(str(structure["bos"]))
    if structure.get("choch"):
        tags.append(str(structure["choch"]))
    for sw in structure.get("liquidity_sweeps", []):
        tags.append(f"{sw['direction']}_liquidity_sweep")
    if structure.get("volatility_squeeze", {}).get("in_squeeze"):
        tags.append("volatility_squeeze")
    elif structure.get("volatility_squeeze", {}).get("breakout"):
        tags.append(f"squeeze_breakout_{structure['volatility_squeeze']['breakout']}")
    if structure.get("volume_spike"):
        tags.append(str(structure["volume_spike"]))
    vwap_z = float(structure.get("vwap_zscore", 0.0))
    if vwap_z <= -1.6:
        tags.append("vwap_oversold")
    elif vwap_z >= 1.6:
        tags.append("vwap_overbought")
    if structure.get("fair_value_gaps"):
        last_fvg = structure["fair_value_gaps"][-1]
        tags.append(f"{last_fvg['direction']}_fvg")
    if structure.get("order_blocks"):
        last_ob = structure["order_blocks"][-1]
        tags.append(f"{last_ob['direction']}_order_block")
    return {
        "index": index,
        "candlesticks": candlesticks,
        "structure": structure,
        "htf": htf,
        "pattern_tags": list(dict.fromkeys(tags)),
    }


def regime_bucket(structure: dict[str, Any], htf: dict[str, Any]) -> str:
    """Compact deterministic regime label for online expectancy tracking."""
    htf_trend = htf.get("trend", "unknown")
    squeeze = structure.get("volatility_squeeze", {}).get("in_squeeze", False)
    vol_state = "squeeze" if squeeze else "normal"
    return f"htf_{htf_trend}:{vol_state}"
