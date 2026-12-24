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


def _ts_to_seconds(ts: int) -> int:
    """Normalize ms or sec epoch timestamps to seconds."""
    return int(ts // 1000) if ts > 10_000_000_000 else int(ts)


def _compute_pac_extras(
    window: Sequence[CandleLike],
    start: int,
    index: int,
    atr14: float,
    swing_highs: list[dict[str, Any]],
    swing_lows: list[dict[str, Any]],
    trend: str,
    raw_fvgs: list[dict[str, Any]],
    raw_obs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute strictly causal LuxAlgo-grade PAC primitives from `window`."""
    from datetime import UTC, datetime

    n = len(window)
    if n == 0:
        return {
            "swing_labels": [],
            "internal_structure": [],
            "structure_events": [],
            "choch_plus": None,
            "breaker_blocks": [],
            "inverse_fvgs": [],
            "equal_highs": [],
            "equal_lows": [],
            "buyside_liquidity": [],
            "sellside_liquidity": [],
            "key_levels": {"pdh": None, "pdl": None, "midnight_open": None, "session_open": None},
            "premium_discount": {"high": None, "low": None, "equilibrium": None, "position_pct": 50.0, "zone": "equilibrium"},
            "ote_fib": {"direction": "bullish", "anchor_high": None, "anchor_low": None, "fib_62": None, "fib_705": None, "fib_79": None},
            "trendlines": [],
            "classical_patterns": [],
        }
    current = window[-1]
    tol = max(current.close * 0.0025, atr14 * 0.35)

    # 1. HH / HL / LH / LL labels on swing pivots
    swing_labels: list[dict[str, Any]] = []
    for idx_h, sh in enumerate(swing_highs):
        label = "HH" if (idx_h > 0 and sh["price"] > swing_highs[idx_h - 1]["price"]) else ("LH" if idx_h > 0 else "H")
        sh["label"] = label
        swing_labels.append({**sh, "kind": "high", "label": label})
    for idx_l, sl in enumerate(swing_lows):
        label = "HL" if (idx_l > 0 and sl["price"] > swing_lows[idx_l - 1]["price"]) else ("LL" if idx_l > 0 else "L")
        sl["label"] = label
        swing_labels.append({**sl, "kind": "low", "label": label})
    swing_labels.sort(key=lambda x: x["index"])

    # 2. Internal swings (1-bar pivot) & structure events (BOS / CHoCH / CHoCH+ / MSS)
    int_highs: list[dict[str, Any]] = []
    int_lows: list[dict[str, Any]] = []
    for i in range(1, n - 1):
        h = window[i].high
        lo = window[i].low
        if h > window[i - 1].high and h >= window[i + 1].high:
            int_highs.append({"index": start + i, "time": window[i].open_time, "price": h})
        if lo < window[i - 1].low and lo <= window[i + 1].low:
            int_lows.append({"index": start + i, "time": window[i].open_time, "price": lo})

    structure_events: list[dict[str, Any]] = []
    cur_body = abs(current.close - current.open)
    is_displacement = atr14 > 0 and cur_body >= 1.1 * atr14
    choch_plus: str | None = None

    if swing_highs and current.close > swing_highs[-1]["price"]:
        ref = swing_highs[-1]
        if trend == "bearish":
            kind = "CHoCH+" if is_displacement else "CHoCH"
            if is_displacement:
                choch_plus = "bullish_choch_plus"
        else:
            kind = "BOS"
        structure_events.append({
            "kind": kind,
            "scope": "swing",
            "direction": "bullish",
            "price": round(ref["price"], 6),
            "t1": ref["time"],
            "t2": current.open_time,
            "index": index,
        })
    elif swing_lows and current.close < swing_lows[-1]["price"]:
        ref = swing_lows[-1]
        if trend == "bullish":
            kind = "CHoCH+" if is_displacement else "CHoCH"
            if is_displacement:
                choch_plus = "bearish_choch_plus"
        else:
            kind = "BOS"
        structure_events.append({
            "kind": kind,
            "scope": "swing",
            "direction": "bearish",
            "price": round(ref["price"], 6),
            "t1": ref["time"],
            "t2": current.open_time,
            "index": index,
        })

    # Recent historical swing breaks for clean visual structure overlays (last 40 bars)
    for k in range(max(4, n - 40), n - 1):
        bar = window[k]
        bar_t = bar.open_time
        prior_hs = [s for s in swing_highs if s["index"] < start + k - 1]
        prior_ls = [s for s in swing_lows if s["index"] < start + k - 1]
        if prior_hs and window[k - 1].close <= prior_hs[-1]["price"] < bar.close:
            ref = prior_hs[-1]
            disp = atr14 > 0 and abs(bar.close - bar.open) >= 1.1 * atr14
            structure_events.append({
                "kind": "CHoCH+" if (disp and trend == "bearish") else ("BOS" if trend != "bearish" else "CHoCH"),
                "scope": "swing",
                "direction": "bullish",
                "price": round(ref["price"], 6),
                "t1": ref["time"],
                "t2": bar_t,
                "index": start + k,
            })
        elif prior_ls and window[k - 1].close >= prior_ls[-1]["price"] > bar.close:
            ref = prior_ls[-1]
            disp = atr14 > 0 and abs(bar.close - bar.open) >= 1.1 * atr14
            structure_events.append({
                "kind": "CHoCH+" if (disp and trend == "bullish") else ("BOS" if trend != "bullish" else "CHoCH"),
                "scope": "swing",
                "direction": "bearish",
                "price": round(ref["price"], 6),
                "t1": ref["time"],
                "t2": bar_t,
                "index": start + k,
            })

    internal_structure: list[dict[str, Any]] = []
    if len(int_highs) >= 2 and current.close > int_highs[-1]["price"]:
        internal_structure.append({
            "kind": "iBOS" if int_highs[-1]["price"] >= int_highs[-2]["price"] else "iCHoCH",
            "scope": "internal",
            "direction": "bullish",
            "price": round(int_highs[-1]["price"], 6),
            "t1": int_highs[-1]["time"],
            "t2": current.open_time,
        })
    elif len(int_lows) >= 2 and current.close < int_lows[-1]["price"]:
        internal_structure.append({
            "kind": "iBOS" if int_lows[-1]["price"] <= int_lows[-2]["price"] else "iCHoCH",
            "scope": "internal",
            "direction": "bearish",
            "price": round(int_lows[-1]["price"], 6),
            "t1": int_lows[-1]["time"],
            "t2": current.open_time,
        })

    # Deduplicate structure events by (kind, direction, price rounded)
    seen_ev: set[tuple[str, str, float]] = set()
    dedup_events: list[dict[str, Any]] = []
    for ev in reversed(structure_events):
        key = (ev["kind"], ev["direction"], round(ev["price"], 4))
        if key in seen_ev:
            continue
        seen_ev.add(key)
        dedup_events.append(ev)
    dedup_events.reverse()
    structure_events = dedup_events[-6:]

    # 3. Breaker blocks (mitigated OBs whose level was broken by a close)
    breaker_blocks: list[dict[str, Any]] = []
    for ob in raw_obs:
        if ob.get("is_breaker"):
            breaker_blocks.append({
                "direction": "bearish" if ob["direction"] == "bullish" else "bullish",
                "original_direction": ob["direction"],
                "low": ob["low"],
                "high": ob["high"],
                "index": ob["index"],
                "time": ob["time"],
                "mitigated": False,
                "volume_bias": ob.get("volume_bias", "balanced"),
            })
    breaker_blocks = breaker_blocks[-4:]

    # 4. Inverse FVGs (mitigated FVGs inverted by a clean close through opposite edge)
    inverse_fvgs: list[dict[str, Any]] = []
    for f in raw_fvgs:
        if f.get("inverted"):
            inverse_fvgs.append({
                "direction": "bearish" if f["direction"] == "bullish" else "bullish",
                "original_direction": f["direction"],
                "low": f["low"],
                "high": f["high"],
                "index": f["index"],
                "time": f["time"],
            })
    inverse_fvgs = inverse_fvgs[-3:]

    # 5. Liquidity Pools: EQH / EQL, BSL / SSL
    equal_highs: list[dict[str, Any]] = []
    for i in range(len(swing_highs) - 1):
        a, b = swing_highs[i], swing_highs[i + 1]
        if abs(a["price"] - b["price"]) <= tol:
            equal_highs.append({
                "label": "EQH",
                "price": round((a["price"] + b["price"]) / 2.0, 6),
                "t1": a["time"],
                "t2": b["time"],
            })
    equal_lows: list[dict[str, Any]] = []
    for i in range(len(swing_lows) - 1):
        a, b = swing_lows[i], swing_lows[i + 1]
        if abs(a["price"] - b["price"]) <= tol:
            equal_lows.append({
                "label": "EQL",
                "price": round((a["price"] + b["price"]) / 2.0, 6),
                "t1": a["time"],
                "t2": b["time"],
            })

    buyside_liquidity = [
        {"label": "BSL", "price": round(s["price"], 6), "time": s["time"]}
        for s in sorted([x for x in swing_highs if x["price"] > current.close], key=lambda x: x["price"])[:3]
    ]
    sellside_liquidity = [
        {"label": "SSL", "price": round(s["price"], 6), "time": s["time"]}
        for s in sorted([x for x in swing_lows if x["price"] < current.close], key=lambda x: -x["price"])[:3]
    ]

    # 6. Key Levels: PDH / PDL & Midnight Open (UTC)
    day_buckets: dict[str, list[CandleLike]] = {}
    for c in window:
        dt = datetime.fromtimestamp(_ts_to_seconds(c.open_time), tz=UTC)
        key = dt.strftime("%Y-%m-%d")
        day_buckets.setdefault(key, []).append(c)
    sorted_days = sorted(day_buckets.keys())
    if len(sorted_days) >= 2:
        prev_day = day_buckets[sorted_days[-2]]
        cur_day = day_buckets[sorted_days[-1]]
        pdh = max(c.high for c in prev_day)
        pdl = min(c.low for c in prev_day)
        midnight_open = cur_day[0].open
    elif n >= 2:
        split = max(1, min(n - 1, n // 2))
        prev_slice = window[:split]
        pdh = max(c.high for c in prev_slice)
        pdl = min(c.low for c in prev_slice)
        midnight_open = window[split].open
    else:
        # Single-candle window: fall back to the bar's own range safely.
        pdh = current.high
        pdl = current.low
        midnight_open = current.open

    key_levels = {
        "pdh": round(pdh, 6),
        "pdl": round(pdl, 6),
        "midnight_open": round(midnight_open, 6),
        "session_open": round(window[0].open, 6),
    }

    # 7. Premium / Equilibrium / Discount & OTE Fibonacci (0.62 / 0.705 / 0.79)
    dr_high = max(c.high for c in window[-min(n, 50):])
    dr_low = min(c.low for c in window[-min(n, 50):])
    dr_span = max(dr_high - dr_low, 1e-12)
    eq = (dr_high + dr_low) / 2.0
    pos_pct = (current.close - dr_low) / dr_span
    if pos_pct >= 0.55:
        pd_zone = "premium"
    elif pos_pct <= 0.45:
        pd_zone = "discount"
    else:
        pd_zone = "equilibrium"

    premium_discount = {
        "high": round(dr_high, 6),
        "low": round(dr_low, 6),
        "equilibrium": round(eq, 6),
        "position_pct": round(pos_pct * 100.0, 2),
        "zone": pd_zone,
    }

    if trend == "bearish":
        # Bearish retracement measured from high down to low, OTE upward
        ote_fib = {
            "direction": "bearish",
            "anchor_high": round(dr_high, 6),
            "anchor_low": round(dr_low, 6),
            "fib_62": round(dr_low + 0.62 * dr_span, 6),
            "fib_705": round(dr_low + 0.705 * dr_span, 6),
            "fib_79": round(dr_low + 0.79 * dr_span, 6),
        }
    else:
        # Bullish retracement measured from low up to high, OTE downward
        ote_fib = {
            "direction": "bullish",
            "anchor_high": round(dr_high, 6),
            "anchor_low": round(dr_low, 6),
            "fib_62": round(dr_high - 0.62 * dr_span, 6),
            "fib_705": round(dr_high - 0.705 * dr_span, 6),
            "fib_79": round(dr_high - 0.79 * dr_span, 6),
        }

    # 8. Auto Trendlines & Classical Patterns (triangles, wedges, double tops/bottoms)
    trendlines: list[dict[str, Any]] = []
    upper_slope: float | None = None
    lower_slope: float | None = None
    if len(swing_highs) >= 2:
        h1, h2 = swing_highs[-2], swing_highs[-1]
        dx = max(1, h2["index"] - h1["index"])
        upper_slope = (h2["price"] - h1["price"]) / dx
        trendlines.append({
            "kind": "resistance",
            "t1": h1["time"],
            "p1": round(h1["price"], 6),
            "t2": h2["time"],
            "p2": round(h2["price"], 6),
            "slope": round(upper_slope, 6),
            "label": "Upper TL",
        })
    if len(swing_lows) >= 2:
        l1, l2 = swing_lows[-2], swing_lows[-1]
        dx = max(1, l2["index"] - l1["index"])
        lower_slope = (l2["price"] - l1["price"]) / dx
        trendlines.append({
            "kind": "support",
            "t1": l1["time"],
            "p1": round(l1["price"], 6),
            "t2": l2["time"],
            "p2": round(l2["price"], 6),
            "slope": round(lower_slope, 6),
            "label": "Lower TL",
        })

    classical_patterns: list[dict[str, Any]] = []
    slope_flat = max(atr14 * 0.03, current.close * 0.0001)
    if upper_slope is not None and lower_slope is not None:
        if upper_slope < -slope_flat and lower_slope > slope_flat:
            classical_patterns.append({"name": "symmetrical_triangle", "direction": "neutral", "confidence": 0.72})
        elif abs(upper_slope) <= slope_flat and lower_slope > slope_flat:
            classical_patterns.append({"name": "ascending_triangle", "direction": "bullish", "confidence": 0.78})
        elif upper_slope < -slope_flat and abs(lower_slope) <= slope_flat:
            classical_patterns.append({"name": "descending_triangle", "direction": "bearish", "confidence": 0.78})
        elif upper_slope > slope_flat and lower_slope > upper_slope:
            classical_patterns.append({"name": "rising_wedge", "direction": "bearish", "confidence": 0.74})
        elif lower_slope < -slope_flat and upper_slope < lower_slope:
            classical_patterns.append({"name": "falling_wedge", "direction": "bullish", "confidence": 0.74})

    if equal_highs:
        last_eqh = equal_highs[-1]
        if current.close < last_eqh["price"] - 0.3 * atr14:
            classical_patterns.append({
                "name": "double_top",
                "direction": "bearish",
                "level": last_eqh["price"],
                "confidence": 0.76,
            })
    if equal_lows:
        last_eql = equal_lows[-1]
        if current.close > last_eql["price"] + 0.3 * atr14:
            classical_patterns.append({
                "name": "double_bottom",
                "direction": "bullish",
                "level": last_eql["price"],
                "confidence": 0.76,
            })

    return {
        "swing_labels": swing_labels[-10:],
        "internal_structure": internal_structure[-4:],
        "structure_events": structure_events,
        "choch_plus": choch_plus,
        "breaker_blocks": breaker_blocks,
        "inverse_fvgs": inverse_fvgs,
        "equal_highs": equal_highs[-3:],
        "equal_lows": equal_lows[-3:],
        "buyside_liquidity": buyside_liquidity,
        "sellside_liquidity": sellside_liquidity,
        "key_levels": key_levels,
        "premium_discount": premium_discount,
        "ote_fib": ote_fib,
        "trendlines": trendlines,
        "classical_patterns": classical_patterns,
    }


def build_pac_drawings(structure: dict[str, Any], last_time: int, atr: float = 0.0) -> list[dict[str, Any]]:
    """Build deterministic, animated chart-markup primitives from PAC structure output."""
    drawings: list[dict[str, Any]] = []
    if not structure:
        return drawings

    # Structure events (BOS / CHoCH / CHoCH+)
    for ev in structure.get("structure_events", [])[-4:]:
        drawings.append({
            "layer": "structure",
            "type": "structure_break",
            "label": ev["kind"],
            "direction": ev["direction"],
            "t1": ev["t1"],
            "t2": ev["t2"],
            "price": ev["price"],
        })

    # Swing HH / HL / LH / LL labels
    for sl in structure.get("swing_labels", [])[-6:]:
        drawings.append({
            "layer": "structure",
            "type": "swing_label",
            "label": sl["label"],
            "kind": sl["kind"],
            "time": sl["time"],
            "price": sl["price"],
        })

    # Order blocks & breakers
    for ob in structure.get("order_blocks", [])[-3:]:
        drawings.append({
            "layer": "order_blocks",
            "type": "zone",
            "label": f"{'Bull' if ob['direction'] == 'bullish' else 'Bear'} OB",
            "direction": ob["direction"],
            "t1": ob["time"],
            "t2": last_time,
            "low": ob["low"],
            "high": ob["high"],
            "volume_bias": ob.get("volume_bias", "balanced"),
            "mitigated": bool(ob.get("mitigated", False)),
            "is_breaker": False,
        })
    for br in structure.get("breaker_blocks", [])[-2:]:
        drawings.append({
            "layer": "order_blocks",
            "type": "zone",
            "label": f"{'Bull' if br['direction'] == 'bullish' else 'Bear'} Breaker",
            "direction": br["direction"],
            "t1": br["time"],
            "t2": last_time,
            "low": br["low"],
            "high": br["high"],
            "mitigated": False,
            "is_breaker": True,
        })

    # FVGs & Inverse FVGs
    for fvg in structure.get("fair_value_gaps", [])[-3:]:
        drawings.append({
            "layer": "fvgs",
            "type": "zone",
            "label": f"{'Bull' if fvg['direction'] == 'bullish' else 'Bear'} FVG",
            "direction": fvg["direction"],
            "t1": fvg["time"],
            "t2": last_time,
            "low": fvg.get("current_low", fvg["low"]),
            "high": fvg.get("current_high", fvg["high"]),
            "fill_pct": fvg.get("fill_pct", 0.0),
            "is_inverse": False,
        })
    for ifvg in structure.get("inverse_fvgs", [])[-2:]:
        drawings.append({
            "layer": "fvgs",
            "type": "zone",
            "label": f"{'Bull' if ifvg['direction'] == 'bullish' else 'Bear'} iFVG",
            "direction": ifvg["direction"],
            "t1": ifvg["time"],
            "t2": last_time,
            "low": ifvg["low"],
            "high": ifvg["high"],
            "is_inverse": True,
        })

    # Liquidity (BSL / SSL / EQH / EQL / Sweeps)
    for bsl in structure.get("buyside_liquidity", [])[:2]:
        drawings.append({
            "layer": "liquidity",
            "type": "level",
            "label": "BSL",
            "direction": "bearish",
            "price": bsl["price"],
            "dashed": True,
        })
    for ssl in structure.get("sellside_liquidity", [])[:2]:
        drawings.append({
            "layer": "liquidity",
            "type": "level",
            "label": "SSL",
            "direction": "bullish",
            "price": ssl["price"],
            "dashed": True,
        })
    for eqh in structure.get("equal_highs", [])[-2:]:
        drawings.append({
            "layer": "liquidity",
            "type": "structure_break",
            "label": "EQH",
            "direction": "bearish",
            "t1": eqh["t1"],
            "t2": eqh["t2"],
            "price": eqh["price"],
        })
    for eql in structure.get("equal_lows", [])[-2:]:
        drawings.append({
            "layer": "liquidity",
            "type": "structure_break",
            "label": "EQL",
            "direction": "bullish",
            "t1": eql["t1"],
            "t2": eql["t2"],
            "price": eql["price"],
        })
    for sw in structure.get("liquidity_sweeps", [])[-2:]:
        drawings.append({
            "layer": "liquidity",
            "type": "note",
            "label": f"{'Bull' if sw['direction'] == 'bullish' else 'Bear'} Sweep",
            "direction": sw["direction"],
            "time": sw["time"],
            "price": sw["level"],
        })

    # Key Levels (PDH / PDL / Midnight Open / Equilibrium / OTE)
    kl = structure.get("key_levels") or {}
    if kl.get("pdh") is not None:
        drawings.append({"layer": "key_levels", "type": "level", "label": "PDH", "price": kl["pdh"], "color": "#f59e0b"})
    if kl.get("pdl") is not None:
        drawings.append({"layer": "key_levels", "type": "level", "label": "PDL", "price": kl["pdl"], "color": "#38bdf8"})
    if kl.get("midnight_open") is not None:
        drawings.append({"layer": "key_levels", "type": "level", "label": "00:00 Open", "price": kl["midnight_open"], "color": "#a78bfa", "dashed": True})

    pd_info = structure.get("premium_discount") or {}
    if pd_info.get("equilibrium") is not None:
        drawings.append({"layer": "key_levels", "type": "level", "label": "EQ 50%", "price": pd_info["equilibrium"], "color": "#94a3b8", "dashed": True})

    ote = structure.get("ote_fib") or {}
    if ote.get("fib_62") is not None and ote.get("fib_79") is not None:
        drawings.append({
            "layer": "key_levels",
            "type": "zone",
            "label": "OTE 0.62–0.79",
            "direction": ote.get("direction", "bullish"),
            "t1": last_time,
            "t2": last_time,
            "low": min(ote["fib_62"], ote["fib_79"]),
            "high": max(ote["fib_62"], ote["fib_79"]),
            "is_ote": True,
        })

    # Auto Trendlines
    for tl in structure.get("trendlines", [])[:2]:
        drawings.append({
            "layer": "structure",
            "type": "trendline",
            "label": tl["label"],
            "kind": tl["kind"],
            "t1": tl["t1"],
            "p1": tl["p1"],
            "t2": tl["t2"],
            "p2": tl["p2"],
        })

    return drawings


def detect_market_structure(candles: Sequence[CandleLike], index: int, lookback: int = 80) -> dict[str, Any]:
    """Detect causal market structure, zones, squeeze, VWAP deviation, and volume delta spikes."""
    if index < 0 or index >= len(candles):
        return {}
    start = max(0, index - lookback + 1)
    window = candles[start : index + 1]
    if not window:
        return {}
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

    # Fair value gaps (3-bar imbalances) with auto-trim & inversion tracking
    fvgs: list[dict[str, Any]] = []
    for i in range(max(2, n - 40), n):
        c0, c2 = window[i - 2], window[i]
        later = window[i + 1 :]
        if c0.high < c2.low:
            gap_low, gap_high = c0.high, c2.low
            span = max(gap_high - gap_low, 1e-12)
            cur_high = gap_high
            for w in later:
                if w.low < cur_high:
                    cur_high = max(gap_low, w.low)
            filled_pct = max(0.0, min(100.0, ((gap_high - cur_high) / span) * 100.0))
            mitigated = cur_high <= gap_low + 1e-9 or any(w.low <= gap_low for w in later)
            inverted = any(w.close < gap_low for w in later)
            fvgs.append({
                "direction": "bullish",
                "low": round(gap_low, 6),
                "high": round(gap_high, 6),
                "current_low": round(gap_low, 6),
                "current_high": round(cur_high, 6),
                "fill_pct": round(filled_pct, 1),
                "index": start + i,
                "time": c2.open_time,
                "mitigated": mitigated,
                "inverted": inverted,
            })
        elif c0.low > c2.high:
            gap_low, gap_high = c2.high, c0.low
            span = max(gap_high - gap_low, 1e-12)
            cur_low = gap_low
            for w in later:
                if w.high > cur_low:
                    cur_low = min(gap_high, w.high)
            filled_pct = max(0.0, min(100.0, ((cur_low - gap_low) / span) * 100.0))
            mitigated = cur_low >= gap_high - 1e-9 or any(w.high >= gap_high for w in later)
            inverted = any(w.close > gap_high for w in later)
            fvgs.append({
                "direction": "bearish",
                "low": round(gap_low, 6),
                "high": round(gap_high, 6),
                "current_low": round(cur_low, 6),
                "current_high": round(gap_high, 6),
                "fill_pct": round(filled_pct, 1),
                "index": start + i,
                "time": c2.open_time,
                "mitigated": mitigated,
                "inverted": inverted,
            })
    active_fvgs = [f for f in fvgs if not f["mitigated"]][-4:]

    # Volumetric Order Blocks & Breakers: last opposite candle before displacement (>= 1.25 * ATR body)
    all_order_blocks: list[dict[str, Any]] = []
    if atr14 > 0:
        for i in range(max(1, n - 45), n):
            imp = window[i]
            prev = window[i - 1]
            imp_body = abs(imp.close - imp.open)
            if imp_body >= 1.25 * atr14 and (
                (imp.close > imp.open and prev.close <= prev.open)
                or (imp.close < imp.open and prev.close >= prev.open)
            ):
                direction = "bullish" if imp.close > imp.open else "bearish"
                later = window[i + 1 :]
                # Estimate buy/sell volume split from candle close location in range
                rng = max(prev.high - prev.low, 1e-12)
                buy_share = max(0.1, min(0.9, (prev.close - prev.low) / rng))
                buy_vol = prev.volume * buy_share
                sell_vol = prev.volume * (1.0 - buy_share)
                delta_pct = ((buy_vol - sell_vol) / max(prev.volume, 1e-12)) * 100.0
                if delta_pct >= 15.0:
                    vol_bias = "bullish"
                elif delta_pct <= -15.0:
                    vol_bias = "bearish"
                else:
                    vol_bias = "balanced"

                mitigation_type = "none"
                is_breaker = False
                if direction == "bullish":
                    if any(w.close < prev.low for w in later):
                        mitigation_type = "close"
                        is_breaker = True
                    elif any(w.low <= prev.high for w in later):
                        mitigation_type = "wick"
                else:
                    if any(w.close > prev.high for w in later):
                        mitigation_type = "close"
                        is_breaker = True
                    elif any(w.high >= prev.low for w in later):
                        mitigation_type = "wick"

                all_order_blocks.append({
                    "direction": direction,
                    "low": round(prev.low, 6),
                    "high": round(prev.high, 6),
                    "index": start + i - 1,
                    "time": prev.open_time,
                    "buy_volume": round(buy_vol, 2),
                    "sell_volume": round(sell_vol, 2),
                    "delta_pct": round(delta_pct, 1),
                    "volume_bias": vol_bias,
                    "mitigated": mitigation_type != "none",
                    "mitigation_type": mitigation_type,
                    "is_breaker": is_breaker,
                })
    order_blocks = [ob for ob in all_order_blocks if not ob["is_breaker"]][-4:]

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

    pac_extras = _compute_pac_extras(
        window=window,
        start=start,
        index=index,
        atr14=atr14,
        swing_highs=swing_highs,
        swing_lows=swing_lows,
        trend=trend,
        raw_fvgs=fvgs,
        raw_obs=all_order_blocks,
    )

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
        **pac_extras,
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
    if structure.get("choch_plus"):
        tags.append(str(structure["choch_plus"]))
    if structure.get("breaker_blocks"):
        tags.append(f"{structure['breaker_blocks'][-1]['direction']}_breaker")
    if structure.get("inverse_fvgs"):
        tags.append(f"{structure['inverse_fvgs'][-1]['direction']}_ifvg")
    if structure.get("equal_highs"):
        tags.append("eqh")
    if structure.get("equal_lows"):
        tags.append("eql")
    pd_zone = (structure.get("premium_discount") or {}).get("zone")
    if pd_zone in ("premium", "discount"):
        tags.append(f"in_{pd_zone}")
    for cp in structure.get("classical_patterns", [])[:2]:
        tags.append(str(cp["name"]))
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
