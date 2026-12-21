"""Real & estimated causal orderflow engine for Chart Agent Lab v4.

Computes strictly causal (bars <= t) orderflow metrics:
- Bar Delta & Cumulative Volume Delta (CVD) + causal price/CVD divergence
- Candle Footprint price-bucket clusters, stacked imbalances, and candle POC
- Session Volume Profile (POC, VAH, VAL, HVN, LVN)
- Orderbook top-20 liquidity imbalance & large resting bid/ask wall detector

Always labels data explicitly as ``Real Trade Orderflow`` (from live Binance
``@aggTrade`` and ``@depth20@100ms`` streams) or ``Estimated OHLCV Delta``
(when running in Replay or offline/Synthetic Demo mode).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from .engine import Candle

ORDERFLOW_SOURCE_REAL = "Real Trade Orderflow"
ORDERFLOW_SOURCE_ESTIMATED = "Estimated OHLCV Delta"


@dataclass
class AggTrade:
    price: float
    qty: float
    is_buyer_maker: bool  # True => aggressive sell; False => aggressive buy
    trade_time_ms: int


@dataclass
class OrderbookSnapshot:
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]
    ts_ms: int
    source: str = ORDERFLOW_SOURCE_REAL


def _safe_float(v: float, default: float = 0.0) -> float:
    return float(v) if math.isfinite(v) else default


def compute_candle_footprint(
    candle: Candle,
    trades: list[AggTrade] | None = None,
    num_buckets: int = 8,
    imbalance_ratio: float = 3.0,
) -> dict[str, Any]:
    """Compute price-bucket footprint, imbalances, delta, and candle POC for one bar."""
    n = max(4, min(16, int(num_buckets)))
    low = float(candle.low)
    high = float(candle.high)
    span = high - low
    if span <= 1e-12:
        span = max(abs(candle.close) * 1e-4, 1e-6)
        low = candle.close - span * 0.5
        high = candle.close + span * 0.5
    step = span / n

    bid_vols = [0.0] * n  # aggressive sell volume (hitting bids)
    ask_vols = [0.0] * n  # aggressive buy volume (lifting asks)

    if trades:
        source = ORDERFLOW_SOURCE_REAL
        for tr in trades:
            idx = int((tr.price - low) / step)
            idx = max(0, min(n - 1, idx))
            if tr.is_buyer_maker:
                bid_vols[idx] += max(0.0, tr.qty)
            else:
                ask_vols[idx] += max(0.0, tr.qty)
    else:
        source = ORDERFLOW_SOURCE_ESTIMATED
        total_vol = max(0.0, float(candle.volume))
        # Causal OHLCV buy/sell split based on close position inside [low, high]
        close_pos = max(0.05, min(0.95, (candle.close - low) / max(high - low, 1e-12)))
        est_buy = total_vol * close_pos
        est_sell = total_vol - est_buy
        anchor = 0.5 * (candle.open + candle.close)
        weights = []
        for i in range(n):
            center = low + (i + 0.5) * step
            dist = abs(center - anchor) / max(span, 1e-12)
            weights.append(max(0.15, 1.15 - dist))
        w_sum = sum(weights) or 1.0
        for i, w in enumerate(weights):
            frac = w / w_sum
            # Upper buckets lean slightly more ask (buy), lower buckets more bid (sell)
            tilt = 0.35 + 0.30 * (i / max(n - 1, 1))
            ask_vols[i] = est_buy * frac * (0.7 + tilt)
            bid_vols[i] = est_sell * frac * (1.3 - tilt)
        # Re-normalize so sum(ask) == est_buy and sum(bid) == est_sell exactly
        a_sum = sum(ask_vols)
        b_sum = sum(bid_vols)
        if a_sum > 0:
            ask_vols = [v * (est_buy / a_sum) for v in ask_vols]
        if b_sum > 0:
            bid_vols = [v * (est_sell / b_sum) for v in bid_vols]

    buckets: list[dict[str, Any]] = []
    poc_idx = 0
    poc_vol = -1.0
    for i in range(n):
        price = round(low + (i + 0.5) * step, 6)
        bv = round(bid_vols[i], 6)
        av = round(ask_vols[i], 6)
        tot = bv + av
        if tot > poc_vol:
            poc_vol = tot
            poc_idx = i
        imb: str | None = None
        if av > 0 and av >= imbalance_ratio * max(bv, 1e-9):
            imb = "buy_imbalance"
        elif bv > 0 and bv >= imbalance_ratio * max(av, 1e-9):
            imb = "sell_imbalance"
        buckets.append({
            "price": price,
            "bid_vol": bv,
            "ask_vol": av,
            "delta": round(av - bv, 6),
            "imbalance": imb,
        })

    # Count stacked imbalances (2+ adjacent buckets with the same imbalance side)
    stacked_buy = 0
    stacked_sell = 0
    run_buy = 0
    run_sell = 0
    for b in buckets:
        if b["imbalance"] == "buy_imbalance":
            run_buy += 1
            run_sell = 0
            if run_buy >= 2:
                stacked_buy += 1
        elif b["imbalance"] == "sell_imbalance":
            run_sell += 1
            run_buy = 0
            if run_sell >= 2:
                stacked_sell += 1
        else:
            run_buy = 0
            run_sell = 0

    buy_vol = sum(ask_vols)
    sell_vol = sum(bid_vols)
    return {
        "open_time": candle.open_time,
        "buy_vol": round(buy_vol, 6),
        "sell_vol": round(sell_vol, 6),
        "delta": round(buy_vol - sell_vol, 6),
        "poc_price": buckets[poc_idx]["price"],
        "stacked_buy_imbalances": stacked_buy,
        "stacked_sell_imbalances": stacked_sell,
        "buckets": buckets,
        "source": source,
    }


def compute_volume_profile(
    candles: list[Candle],
    bars_of: list[dict[str, Any]] | None = None,
    num_bins: int = 24,
) -> dict[str, Any]:
    """Compute causal Session Volume Profile (POC, VAH, VAL, HVN, LVN) over ``candles``."""
    if not candles:
        return {
            "poc": 0.0,
            "vah": 0.0,
            "val": 0.0,
            "hvn": [],
            "lvn": [],
            "bins": [],
            "total_volume": 0.0,
        }
    n = max(8, min(48, int(num_bins)))
    lo = min(c.low for c in candles)
    hi = max(c.high for c in candles)
    span = hi - lo
    if span <= 1e-12:
        span = max(abs(candles[-1].close) * 1e-3, 1e-6)
        lo = candles[-1].close - span * 0.5
        hi = candles[-1].close + span * 0.5
    step = span / n

    vols = [0.0] * n
    buy_vols = [0.0] * n
    sell_vols = [0.0] * n

    for idx, c in enumerate(candles):
        bar_buy = bars_of[idx]["buy_vol"] if bars_of and idx < len(bars_of) else c.volume * 0.5
        bar_sell = bars_of[idx]["sell_vol"] if bars_of and idx < len(bars_of) else c.volume * 0.5
        b_lo = max(0, min(n - 1, int((c.low - lo) / step)))
        b_hi = max(0, min(n - 1, int((c.high - lo) / step)))
        count = max(1, b_hi - b_lo + 1)
        per_buy = bar_buy / count
        per_sell = bar_sell / count
        for b in range(b_lo, b_hi + 1):
            buy_vols[b] += per_buy
            sell_vols[b] += per_sell
            vols[b] += per_buy + per_sell

    total_vol = sum(vols)
    poc_idx = max(range(n), key=lambda i: vols[i])
    poc_price = round(lo + (poc_idx + 0.5) * step, 6)

    # Expand Value Area around POC until >= 70% of session volume is covered
    target = total_vol * 0.70
    covered = vols[poc_idx]
    va_lo = poc_idx
    va_hi = poc_idx
    while covered < target and (va_lo > 0 or va_hi < n - 1):
        left_v = vols[va_lo - 1] if va_lo > 0 else -1.0
        right_v = vols[va_hi + 1] if va_hi < n - 1 else -1.0
        if right_v >= left_v and va_hi < n - 1:
            va_hi += 1
            covered += vols[va_hi]
        elif va_lo > 0:
            va_lo -= 1
            covered += vols[va_lo]
        else:
            break

    vah = round(lo + (va_hi + 1.0) * step, 6)
    val = round(lo + va_lo * step, 6)

    avg_vol = (total_vol / n) if n else 0.0
    hvn = [round(lo + (i + 0.5) * step, 6) for i in range(n) if avg_vol > 0 and vols[i] >= 1.45 * avg_vol]
    lvn = [round(lo + (i + 0.5) * step, 6) for i in range(n) if avg_vol > 0 and 0 < vols[i] <= 0.45 * avg_vol]

    bins = [
        {
            "price": round(lo + (i + 0.5) * step, 6),
            "volume": round(vols[i], 6),
            "buy_vol": round(buy_vols[i], 6),
            "sell_vol": round(sell_vols[i], 6),
        }
        for i in range(n)
    ]
    return {
        "poc": poc_price,
        "vah": vah,
        "val": val,
        "hvn": hvn[:6],
        "lvn": lvn[:6],
        "bins": bins,
        "total_volume": round(total_vol, 6),
    }


def compute_orderflow_series(
    candles: list[Candle],
    real_trades_by_bar: dict[int, list[AggTrade]] | None = None,
    lookback_div: int = 10,
    num_buckets: int = 8,
) -> dict[str, Any]:
    """Compute full strictly causal orderflow series for ``candles``."""
    bars: list[dict[str, Any]] = []
    cvd = 0.0
    real_bars = 0
    for idx, c in enumerate(candles):
        trades = real_trades_by_bar.get(c.open_time) if real_trades_by_bar else None
        fp = compute_candle_footprint(c, trades=trades, num_buckets=num_buckets)
        if fp["source"] == ORDERFLOW_SOURCE_REAL:
            real_bars += 1
        cvd += fp["delta"]

        # Strictly causal CVD divergence against prior lookback window [start, idx-1]
        div: str | None = None
        if idx >= lookback_div:
            win_candles = candles[idx - lookback_div : idx]
            win_cvds = [bars[k]["cvd"] for k in range(idx - lookback_div, idx)]
            prev_min_low = min(x.low for x in win_candles)
            prev_max_high = max(x.high for x in win_candles)
            prev_min_cvd = min(win_cvds)
            prev_max_cvd = max(win_cvds)
            if c.low < prev_min_low and cvd > prev_min_cvd:
                div = "bullish_divergence"
            elif c.high > prev_max_high and cvd < prev_max_cvd:
                div = "bearish_divergence"

        bars.append({
            "index": idx,
            "open_time": c.open_time,
            "buy_vol": fp["buy_vol"],
            "sell_vol": fp["sell_vol"],
            "delta": fp["delta"],
            "cvd": round(cvd, 6),
            "poc_price": fp["poc_price"],
            "stacked_buy_imbalances": fp["stacked_buy_imbalances"],
            "stacked_sell_imbalances": fp["stacked_sell_imbalances"],
            "cvd_divergence": div,
            "buckets": fp["buckets"],
            "source": fp["source"],
        })

    is_real = real_bars > 0
    overall_source = ORDERFLOW_SOURCE_REAL if is_real else ORDERFLOW_SOURCE_ESTIMATED
    vp = compute_volume_profile(candles, bars_of=bars)

    latest_bar = bars[-1] if bars else None
    latest = {
        "source": overall_source,
        "is_real": is_real,
        "real_bar_count": real_bars,
        "total_bars": len(bars),
        "delta": latest_bar["delta"] if latest_bar else 0.0,
        "cvd": latest_bar["cvd"] if latest_bar else 0.0,
        "cvd_divergence": latest_bar["cvd_divergence"] if latest_bar else None,
        "candle_poc": latest_bar["poc_price"] if latest_bar else 0.0,
        "stacked_buy_imbalances": latest_bar["stacked_buy_imbalances"] if latest_bar else 0,
        "stacked_sell_imbalances": latest_bar["stacked_sell_imbalances"] if latest_bar else 0,
        "session_poc": vp["poc"],
        "session_vah": vp["vah"],
        "session_val": vp["val"],
        "hvn": vp["hvn"],
        "lvn": vp["lvn"],
    }
    return {
        "source": overall_source,
        "is_real": is_real,
        "bars": bars,
        "volume_profile": vp,
        "latest": latest,
    }


def compute_orderflow_at(
    candles: list[Candle],
    index: int,
    real_trades_by_bar: dict[int, list[AggTrade]] | None = None,
    num_buckets: int = 8,
) -> dict[str, Any]:
    """Strictly causal orderflow state at bar ``index`` (uses only ``candles[:index+1]``)."""
    if not candles:
        return compute_orderflow_series([], real_trades_by_bar=None, num_buckets=num_buckets)["latest"]
    clamped = max(0, min(index, len(candles) - 1))
    sliced = candles[: clamped + 1]
    allowed_times = {c.open_time for c in sliced}
    filtered_trades = (
        {t: trs for t, trs in real_trades_by_bar.items() if t in allowed_times}
        if real_trades_by_bar
        else None
    )
    series = compute_orderflow_series(sliced, real_trades_by_bar=filtered_trades, num_buckets=num_buckets)
    return series["latest"]


def detect_orderbook_walls(
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    wall_multiplier: float = 2.5,
    source: str = ORDERFLOW_SOURCE_REAL,
) -> dict[str, Any]:
    """Detect top-20 bid/ask liquidity imbalance and large resting walls."""
    clean_bids = [(float(p), max(0.0, float(q))) for p, q in bids[:20] if float(q) > 0]
    clean_asks = [(float(p), max(0.0, float(q))) for p, q in asks[:20] if float(q) > 0]
    clean_bids.sort(key=lambda x: x[0], reverse=True)
    clean_asks.sort(key=lambda x: x[0])

    bid_liq = sum(q for _, q in clean_bids)
    ask_liq = sum(q for _, q in clean_asks)
    tot = bid_liq + ask_liq
    imbalance = ((bid_liq - ask_liq) / tot) if tot > 0 else 0.0
    ratio = (bid_liq / ask_liq) if ask_liq > 0 else (10.0 if bid_liq > 0 else 1.0)

    best_bid = clean_bids[0][0] if clean_bids else 0.0
    best_ask = clean_asks[0][0] if clean_asks else 0.0
    mid = 0.5 * (best_bid + best_ask) if (best_bid > 0 and best_ask > 0) else (best_bid or best_ask)
    spread_bps = ((best_ask - best_bid) / mid * 10_000.0) if (mid > 0 and best_bid > 0 and best_ask > 0) else 0.0

    avg_bid = (bid_liq / len(clean_bids)) if clean_bids else 0.0
    avg_ask = (ask_liq / len(clean_asks)) if clean_asks else 0.0

    bid_walls = [
        {
            "side": "bid",
            "price": round(p, 6),
            "qty": round(q, 6),
            "strength": round(q / max(avg_bid, 1e-9), 2),
            "distance_bps": round(((mid - p) / mid * 10_000.0), 2) if mid > 0 else 0.0,
        }
        for p, q in clean_bids
        if avg_bid > 0 and q >= wall_multiplier * avg_bid
    ]
    ask_walls = [
        {
            "side": "ask",
            "price": round(p, 6),
            "qty": round(q, 6),
            "strength": round(q / max(avg_ask, 1e-9), 2),
            "distance_bps": round(((p - mid) / mid * 10_000.0), 2) if mid > 0 else 0.0,
        }
        for p, q in clean_asks
        if avg_ask > 0 and q >= wall_multiplier * avg_ask
    ]

    return {
        "source": source,
        "is_real": source == ORDERFLOW_SOURCE_REAL,
        "mid_price": round(mid, 6),
        "spread_bps": round(_safe_float(spread_bps), 2),
        "bid_liquidity": round(bid_liq, 6),
        "ask_liquidity": round(ask_liq, 6),
        "imbalance_ratio": round(_safe_float(imbalance), 4),
        "bid_ask_ratio": round(min(10.0, _safe_float(ratio, 1.0)), 4),
        "bid_walls": bid_walls[:5],
        "ask_walls": ask_walls[:5],
        "nearest_bid_wall": bid_walls[0] if bid_walls else None,
        "nearest_ask_wall": ask_walls[0] if ask_walls else None,
    }


def estimate_orderbook_walls_from_candles(candles: list[Candle], index: int) -> dict[str, Any]:
    """Causal estimated liquidity levels when live depth20 stream is unavailable."""
    if not candles:
        return detect_orderbook_walls([], [], source=ORDERFLOW_SOURCE_ESTIMATED)
    clamped = max(0, min(index, len(candles) - 1))
    window = candles[max(0, clamped - 39) : clamped + 1]
    last = window[-1]
    mid = last.close
    # Build synthetic bid/ask book from recent high-volume candle lows (support) and highs (resistance)
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for c in window:
        if c.low <= mid:
            bids.append((c.low, max(1e-6, c.volume * (1.4 if c.close >= c.open else 0.6))))
        if c.high >= mid:
            asks.append((c.high, max(1e-6, c.volume * (1.4 if c.close < c.open else 0.6))))
    return detect_orderbook_walls(bids, asks, wall_multiplier=2.0, source=ORDERFLOW_SOURCE_ESTIMATED)


class LiveOrderflowCollector:
    """In-memory live Binance aggTrade + depth20@100ms collector for one symbol/interval."""

    def __init__(self, symbol: str, interval_ms: int, max_bars: int = 240) -> None:
        self.symbol = symbol.upper()
        self.interval_ms = max(1000, int(interval_ms))
        self.max_bars = max_bars
        self.trades_by_bar: dict[int, list[AggTrade]] = {}
        self.latest_book: OrderbookSnapshot | None = None
        self.last_event_ms: int = 0
        self.last_latency_ms: float = 0.0
        self.trade_count: int = 0
        self.depth_updates: int = 0

    def ingest_agg_trade(self, msg: dict[str, Any]) -> None:
        price = float(msg.get("p", 0.0))
        qty = float(msg.get("q", 0.0))
        if price <= 0 or qty <= 0:
            return
        t_ms = int(msg.get("T") or msg.get("E") or int(time.time() * 1000))
        bar_open = (t_ms // self.interval_ms) * self.interval_ms
        tr = AggTrade(
            price=price,
            qty=qty,
            is_buyer_maker=bool(msg.get("m", False)),
            trade_time_ms=t_ms,
        )
        bucket = self.trades_by_bar.setdefault(bar_open, [])
        bucket.append(tr)
        # Bound per-bar trade list without discarding executed volume: compact the oldest
        # slice by (rounded price, side) so delta, CVD, and price buckets stay exact.
        if len(bucket) > 5000:
            head = bucket[:1000]
            agg: dict[tuple[float, bool], list[float]] = {}
            for old_tr in head:
                key = (round(old_tr.price, 2), old_tr.is_buyer_maker)
                entry = agg.get(key)
                if entry is None:
                    agg[key] = [old_tr.price * old_tr.qty, old_tr.qty, float(old_tr.trade_time_ms)]
                else:
                    entry[0] += old_tr.price * old_tr.qty
                    entry[1] += old_tr.qty
            compacted = [
                AggTrade(
                    price=vals[0] / vals[1],
                    qty=vals[1],
                    is_buyer_maker=is_bm,
                    trade_time_ms=int(vals[2]),
                )
                for (_, is_bm), vals in agg.items()
                if vals[1] > 0
            ]
            bucket[:1000] = compacted
        if len(self.trades_by_bar) > self.max_bars:
            oldest = sorted(self.trades_by_bar.keys())[: len(self.trades_by_bar) - self.max_bars]
            for k in oldest:
                self.trades_by_bar.pop(k, None)
        self.trade_count += 1
        now_ms = int(time.time() * 1000)
        self.last_event_ms = now_ms
        ev_ms = int(msg.get("E") or t_ms)
        self.last_latency_ms = max(0.0, float(now_ms - ev_ms))

    def ingest_depth20(self, msg: dict[str, Any]) -> None:
        raw_bids = msg.get("bids") or msg.get("b") or []
        raw_asks = msg.get("asks") or msg.get("a") or []
        bids = [(float(p), float(q)) for p, q in raw_bids[:20]]
        asks = [(float(p), float(q)) for p, q in raw_asks[:20]]
        now_ms = int(time.time() * 1000)
        self.latest_book = OrderbookSnapshot(bids=bids, asks=asks, ts_ms=now_ms, source=ORDERFLOW_SOURCE_REAL)
        self.depth_updates += 1
        self.last_event_ms = now_ms

    def orderbook_walls(self, candles: list[Candle]) -> dict[str, Any]:
        if self.latest_book and (self.latest_book.bids or self.latest_book.asks):
            return detect_orderbook_walls(
                self.latest_book.bids,
                self.latest_book.asks,
                source=ORDERFLOW_SOURCE_REAL,
            )
        return estimate_orderbook_walls_from_candles(candles, len(candles) - 1)

    def orderflow_snapshot(self, candles: list[Candle]) -> dict[str, Any]:
        series = compute_orderflow_series(candles, real_trades_by_bar=self.trades_by_bar or None)
        series["orderbook"] = self.orderbook_walls(candles)
        series["telemetry"] = {
            "trade_count": self.trade_count,
            "depth_updates": self.depth_updates,
            "latency_ms": round(self.last_latency_ms, 1),
            "last_event_ms": self.last_event_ms,
        }
        return series
