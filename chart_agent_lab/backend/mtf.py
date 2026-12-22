"""Causal Multi-Timeframe (MTF) Confluence Engine for Chart Agent Lab v7.

Strictly causal: higher-timeframe (HTF) bars are aggregated or filtered using ONLY
bars whose HTF period has fully closed at or before the current execution bar's
close timestamp. Future bars (index > current) and incomplete HTF bars are never
read or leaked.
"""
from __future__ import annotations

import math
from typing import Any

from .engine import Candle

_INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}


def interval_to_ms(interval: str) -> int:
    """Convert an interval string (e.g. '5m', '1h', '4h', '1d') to milliseconds."""
    key = (interval or "5m").strip().lower()
    if key in _INTERVAL_MS:
        return _INTERVAL_MS[key]
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    if len(key) >= 2 and key[-1] in units and key[:-1].isdigit():
        val = int(key[:-1])
        if val > 0:
            return val * units[key[-1]]
    return 300_000


def default_htf_intervals(exec_interval: str) -> list[str]:
    """Return sensible higher timeframes strictly greater than `exec_interval`."""
    exec_ms = interval_to_ms(exec_interval)
    if exec_ms <= 60_000:
        return ["15m", "1h"]
    if exec_ms <= 300_000:
        return ["1h", "4h"]
    if exec_ms <= 900_000:
        return ["1h", "4h", "1d"]
    if exec_ms <= 3_600_000:
        return ["4h", "1d"]
    if exec_ms < 86_400_000:
        return ["1d"]
    return ["1w"]


def aggregate_closed_htf_candles(
    candles: list[Candle],
    exec_interval: str,
    htf_interval: str,
    *,
    up_to_index: int | None = None,
) -> list[Candle]:
    """Causally aggregate lower-timeframe candles into CLOSED higher-timeframe candles.

    Only candles at indices `0 .. up_to_index` are inspected, and an aggregated HTF
    bucket is emitted ONLY if its bucket close (`bucket_start + htf_ms`) is <= the
    current execution bar's close (`candles[idx].open_time + exec_ms`). Incomplete
    in-progress HTF buckets are excluded so future HTF high/low/close can never leak.
    """
    if not candles:
        return []
    idx = len(candles) - 1 if up_to_index is None else max(0, min(up_to_index, len(candles) - 1))
    exec_ms = interval_to_ms(exec_interval)
    htf_ms = interval_to_ms(htf_interval)
    if htf_ms <= exec_ms:
        return list(candles[: idx + 1])

    current_close_ts = int(candles[idx].open_time) + exec_ms
    buckets: dict[int, list[Candle]] = {}
    for c in candles[: idx + 1]:
        b_start = (int(c.open_time) // htf_ms) * htf_ms
        # Strictly exclude any bucket whose close extends beyond current_close_ts
        if b_start + htf_ms > current_close_ts:
            continue
        buckets.setdefault(b_start, []).append(c)

    out: list[Candle] = []
    for b_start in sorted(buckets.keys()):
        group = buckets[b_start]
        out.append(
            Candle(
                open_time=b_start,
                open=group[0].open,
                high=max(g.high for g in group),
                low=min(g.low for g in group),
                close=group[-1].close,
                volume=round(sum(g.volume for g in group), 6),
            )
        )
    return out


def filter_closed_htf_candles(
    htf_candles: list[Candle],
    htf_interval: str,
    current_close_ts: int,
) -> list[Candle]:
    """Filter externally provided HTF candles strictly to bars closed at or before `current_close_ts`."""
    htf_ms = interval_to_ms(htf_interval)
    return [c for c in htf_candles if int(c.open_time) + htf_ms <= current_close_ts]


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (max(1, period) + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def _atr_latest(bars: list[Candle], period: int = 14) -> float:
    if not bars:
        return 0.0
    trs: list[float] = []
    for i, c in enumerate(bars):
        if i == 0:
            trs.append(max(0.0, c.high - c.low))
        else:
            prev_c = bars[i - 1].close
            trs.append(max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c)))
    window = trs[-max(1, period) :]
    return sum(window) / len(window)


def _analyze_single_htf(
    closed_bars: list[Candle],
    tf: str,
    exec_price: float,
) -> dict[str, Any]:
    """Compute causal trend, swing S/R, FVGs, and order blocks on closed HTF bars."""
    n = len(closed_bars)
    if n < 3:
        return {
            "timeframe": tf,
            "closed_bars": n,
            "trend": "neutral",
            "trend_score": 0.0,
            "last_close": closed_bars[-1].close if closed_bars else None,
            "swing_highs": [],
            "swing_lows": [],
            "fvgs": [],
            "order_blocks": [],
            "zones": [],
        }

    closes = [c.close for c in closed_bars]
    fast_p = min(8, max(3, n // 3))
    slow_p = min(21, max(fast_p + 2, n // 2))
    ema_fast = _ema_series(closes, fast_p)
    ema_slow = _ema_series(closes, slow_p)
    atr_v = max(_atr_latest(closed_bars, 14), exec_price * 0.001, 1e-9)

    # Trend score from EMA spread + slope + price vs slow EMA
    spread = (ema_fast[-1] - ema_slow[-1]) / atr_v
    slope = (ema_fast[-1] - ema_fast[max(0, n - 4)]) / atr_v
    price_pos = (exec_price - ema_slow[-1]) / (2.0 * atr_v)
    raw_score = 0.45 * math.tanh(spread) + 0.30 * math.tanh(slope) + 0.25 * math.tanh(price_pos)
    trend_score = round(max(-1.0, min(1.0, raw_score)), 4)
    if trend_score >= 0.18:
        trend = "bullish"
    elif trend_score <= -0.18:
        trend = "bearish"
    else:
        trend = "neutral"

    # Confirmed causal 2-bar pivots (pivot at i requires bars i-2..i+2 all closed)
    swing_highs: list[dict[str, Any]] = []
    swing_lows: list[dict[str, Any]] = []
    look = 2 if n >= 5 else 1
    for i in range(look, n - look):
        hi = closed_bars[i].high
        lo = closed_bars[i].low
        if all(hi >= closed_bars[j].high for j in range(i - look, i + look + 1) if j != i):
            swing_highs.append({"time": closed_bars[i].open_time, "price": round(hi, 6)})
        if all(lo <= closed_bars[j].low for j in range(i - look, i + look + 1) if j != i):
            swing_lows.append({"time": closed_bars[i].open_time, "price": round(lo, 6)})
    swing_highs = swing_highs[-3:]
    swing_lows = swing_lows[-3:]

    # HTF Fair Value Gaps (strictly on closed 3-bar sequences)
    fvgs: list[dict[str, Any]] = []
    for i in range(2, n):
        c0, c2 = closed_bars[i - 2], closed_bars[i]
        if c2.low > c0.high and (c2.low - c0.high) >= 0.15 * atr_v:
            mitigated = any(b.low <= c0.high for b in closed_bars[i + 1 :])
            fvgs.append({
                "kind": "bullish_fvg",
                "time": c2.open_time,
                "low": round(c0.high, 6),
                "high": round(c2.low, 6),
                "mitigated": mitigated,
            })
        elif c2.high < c0.low and (c0.low - c2.high) >= 0.15 * atr_v:
            mitigated = any(b.high >= c0.low for b in closed_bars[i + 1 :])
            fvgs.append({
                "kind": "bearish_fvg",
                "time": c2.open_time,
                "low": round(c2.high, 6),
                "high": round(c0.low, 6),
                "mitigated": mitigated,
            })
    active_fvgs = [g for g in fvgs if not g["mitigated"]][-2:] or fvgs[-2:]

    # HTF Order Blocks (last opposite candle preceding a >1.1*ATR displacement bar)
    order_blocks: list[dict[str, Any]] = []
    for i in range(1, n):
        prev, cur = closed_bars[i - 1], closed_bars[i]
        body = abs(cur.close - cur.open)
        if body < 1.1 * atr_v:
            continue
        if cur.close > cur.open and prev.close < prev.open:
            order_blocks.append({
                "kind": "bullish_ob",
                "time": prev.open_time,
                "low": round(prev.low, 6),
                "high": round(prev.open, 6),
            })
        elif cur.close < cur.open and prev.close > prev.open:
            order_blocks.append({
                "kind": "bearish_ob",
                "time": prev.open_time,
                "low": round(prev.open, 6),
                "high": round(prev.high, 6),
            })
    order_blocks = order_blocks[-2:]

    # Build unified chart-renderable HTF zones
    zones: list[dict[str, Any]] = []
    for sh in swing_highs[-2:]:
        zones.append({
            "kind": "htf_resistance",
            "tf": tf,
            "label": f"{tf.upper()} Swing High",
            "price": sh["price"],
            "low": sh["price"],
            "high": sh["price"],
            "bias": "bearish",
            "color": "#f87171",
            "time": sh["time"],
        })
    for sl in swing_lows[-2:]:
        zones.append({
            "kind": "htf_support",
            "tf": tf,
            "label": f"{tf.upper()} Swing Low",
            "price": sl["price"],
            "low": sl["price"],
            "high": sl["price"],
            "bias": "bullish",
            "color": "#34d399",
            "time": sl["time"],
        })
    for g in active_fvgs:
        is_bull = g["kind"] == "bullish_fvg"
        zones.append({
            "kind": g["kind"],
            "tf": tf,
            "label": f"{tf.upper()} {'Bull' if is_bull else 'Bear'} FVG",
            "price": round((g["low"] + g["high"]) / 2.0, 6),
            "low": g["low"],
            "high": g["high"],
            "bias": "bullish" if is_bull else "bearish",
            "color": "#38bdf8" if is_bull else "#fb923c",
            "time": g["time"],
        })
    for ob in order_blocks:
        is_bull = ob["kind"] == "bullish_ob"
        zones.append({
            "kind": ob["kind"],
            "tf": tf,
            "label": f"{tf.upper()} {'Bull' if is_bull else 'Bear'} OB",
            "price": round((ob["low"] + ob["high"]) / 2.0, 6),
            "low": ob["low"],
            "high": ob["high"],
            "bias": "bullish" if is_bull else "bearish",
            "color": "#22c55e" if is_bull else "#ef4444",
            "time": ob["time"],
        })

    return {
        "timeframe": tf,
        "closed_bars": n,
        "trend": trend,
        "trend_score": trend_score,
        "last_close": round(closed_bars[-1].close, 6),
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "fvgs": active_fvgs,
        "order_blocks": order_blocks,
        "zones": zones,
    }


def get_higher_timeframe_context(
    candles: list[Candle],
    index: int,
    exec_interval: str = "5m",
    htf_intervals: list[str] | None = None,
    htf_candles_by_tf: dict[str, list[Candle]] | None = None,
) -> dict[str, Any]:
    """Compute strictly causal multi-timeframe confluence context at `candles[index]`.

    Returns per-HTF trend, swing S/R, FVGs, order blocks, unified chart zones,
    and an overall `alignment_score` in [-1.0, +1.0].
    """
    if not candles:
        return {
            "exec_interval": exec_interval,
            "bar_index": 0,
            "bar_time": 0,
            "alignment_score": 0.0,
            "confluence_label": "Neutral",
            "timeframes": {},
            "zones": [],
        }

    idx = max(0, min(index, len(candles) - 1))
    exec_ms = interval_to_ms(exec_interval)
    current_bar = candles[idx]
    current_close_ts = int(current_bar.open_time) + exec_ms
    tfs = htf_intervals or default_htf_intervals(exec_interval)

    tf_results: dict[str, dict[str, Any]] = {}
    all_zones: list[dict[str, Any]] = []
    weighted_sum = 0.0
    weight_total = 0.0

    for rank, tf in enumerate(tfs):
        if htf_candles_by_tf and tf in htf_candles_by_tf:
            closed_htf = filter_closed_htf_candles(htf_candles_by_tf[tf], tf, current_close_ts)
        else:
            closed_htf = aggregate_closed_htf_candles(candles, exec_interval, tf, up_to_index=idx)

        info = _analyze_single_htf(closed_htf, tf, current_bar.close)
        tf_results[tf] = info
        all_zones.extend(info["zones"])
        if info["closed_bars"] >= 3:
            # Higher timeframes get slightly more weight in confluence alignment
            w = 1.0 + 0.25 * rank
            weighted_sum += w * info["trend_score"]
            weight_total += w

    alignment_score = round(max(-1.0, min(1.0, weighted_sum / weight_total)), 4) if weight_total > 0 else 0.0
    if alignment_score >= 0.45:
        label = "Strong Bullish"
    elif alignment_score >= 0.15:
        label = "Bullish"
    elif alignment_score <= -0.45:
        label = "Strong Bearish"
    elif alignment_score <= -0.15:
        label = "Bearish"
    else:
        label = "Neutral"

    return {
        "exec_interval": exec_interval,
        "bar_index": idx,
        "bar_time": int(current_bar.open_time),
        "current_close_ts": current_close_ts,
        "alignment_score": alignment_score,
        "confluence_label": label,
        "timeframes": tf_results,
        "zones": all_zones,
    }
