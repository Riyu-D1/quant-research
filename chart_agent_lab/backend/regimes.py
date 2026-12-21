"""Causal Session & Volatility/Trend Regime Tagger for Chart Agent Lab v7.

Strictly causal: every bar at index `i` is tagged using ONLY `candles[: i + 1]`
(trailing ATR, trailing ADX, trailing returns, and the bar's own UTC timestamp).
Future bars `candles[i + 1 :]` are never read.
"""
from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from .engine import Candle

SESSIONS = ("Asia", "London", "New York", "Off-hours")
REGIMES = ("Low-Vol Range", "High-Vol Range", "Trending Up", "Trending Down")


def utc_market_session(timestamp_ms: float | None) -> str:
    """Map a UTC millisecond/second timestamp to Asia / London / New York / Off-hours."""
    if timestamp_ms is None:
        return "Off-hours"
    ts = float(timestamp_ms)
    if ts > 1e11:
        ts /= 1000.0
    hour = datetime.fromtimestamp(ts, tz=UTC).hour
    if 0 <= hour < 8:
        return "Asia"
    if 8 <= hour < 13:
        return "London"
    if 13 <= hour < 21:
        return "New York"
    return "Off-hours"


def compute_trailing_adx(
    candles: list[Candle],
    index: int,
    period: int = 14,
) -> tuple[float, float, float]:
    """Compute strictly causal trailing (ADX, +DI, -DI) at `candles[index]`."""
    if not candles or index < 2:
        return 0.0, 0.0, 0.0
    idx = max(0, min(index, len(candles) - 1))
    start = max(1, idx - period * 3)
    trs: list[float] = []
    plus_dms: list[float] = []
    minus_dms: list[float] = []
    for i in range(start, idx + 1):
        cur = candles[i]
        prev = candles[i - 1]
        up_move = cur.high - prev.high
        down_move = prev.low - cur.low
        plus_dm = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0) else 0.0
        tr = max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close))
        trs.append(max(tr, 1e-12))
        plus_dms.append(plus_dm)
        minus_dms.append(minus_dm)

    if len(trs) < 2:
        return 0.0, 0.0, 0.0

    # Wilder-style causal smoothing over trailing window
    p = max(2, min(period, len(trs)))
    sm_tr = sum(trs[:p])
    sm_pdm = sum(plus_dms[:p])
    sm_mdm = sum(minus_dms[:p])
    dxs: list[float] = []

    def _di_dx(s_tr: float, s_p: float, s_m: float) -> tuple[float, float, float]:
        pdi = 100.0 * s_p / s_tr if s_tr > 0 else 0.0
        mdi = 100.0 * s_m / s_tr if s_tr > 0 else 0.0
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
        return pdi, mdi, dx

    pdi, mdi, dx = _di_dx(sm_tr, sm_pdm, sm_mdm)
    dxs.append(dx)
    for j in range(p, len(trs)):
        sm_tr = sm_tr - (sm_tr / p) + trs[j]
        sm_pdm = sm_pdm - (sm_pdm / p) + plus_dms[j]
        sm_mdm = sm_mdm - (sm_mdm / p) + minus_dms[j]
        pdi, mdi, dx = _di_dx(sm_tr, sm_pdm, sm_mdm)
        dxs.append(dx)

    adx = sum(dxs[-p:]) / len(dxs[-p:])
    return round(adx, 3), round(pdi, 3), round(mdi, 3)


def _trailing_atr_pct(candles: list[Candle], index: int, period: int = 14) -> tuple[float, float]:
    """Return (current trailing ATR%, trailing median ATR% over lookback) strictly causally."""
    idx = max(0, min(index, len(candles) - 1))
    lookback = max(1, idx - 60)
    atr_pcts: list[float] = []
    trs: list[float] = []
    for i in range(lookback, idx + 1):
        c = candles[i]
        if i == 0:
            tr = max(0.0, c.high - c.low)
        else:
            prev_c = candles[i - 1].close
            tr = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
        trs.append(tr)
        win = trs[-period:]
        atr_v = sum(win) / len(win)
        atr_pcts.append(atr_v / max(abs(c.close), 1e-9))

    cur_atr_pct = atr_pcts[-1] if atr_pcts else 0.0
    sorted_vals = sorted(atr_pcts)
    med = sorted_vals[len(sorted_vals) // 2] if sorted_vals else cur_atr_pct
    return cur_atr_pct, med


def tag_bar_regime(candles: list[Candle], index: int) -> dict[str, Any]:
    """Causally tag `candles[index]` with UTC Market Session and Volatility/Trend Regime."""
    if not candles:
        return {
            "session": "Off-hours",
            "regime": "Low-Vol Range",
            "bucket_key": "Off-hours|Low-Vol Range",
            "adx": 0.0,
            "plus_di": 0.0,
            "minus_di": 0.0,
            "atr_pct": 0.0,
            "trailing_return_pct": 0.0,
        }

    idx = max(0, min(index, len(candles) - 1))
    bar = candles[idx]
    session = utc_market_session(bar.open_time)

    adx, plus_di, minus_di = compute_trailing_adx(candles, idx, period=14)
    atr_pct, med_atr_pct = _trailing_atr_pct(candles, idx, period=14)
    ret_lb = max(0, idx - 20)
    base_close = max(abs(candles[ret_lb].close), 1e-9)
    trailing_ret = (bar.close - candles[ret_lb].close) / base_close

    # Classify strictly causally from trailing ADX, trailing return, and trailing ATR%
    is_trending = (adx >= 22.0 and abs(trailing_ret) >= 0.002) or abs(trailing_ret) >= max(0.012, 3.0 * atr_pct)
    if is_trending:
        if trailing_ret > 0 and (plus_di >= minus_di or trailing_ret > 0.006):
            regime = "Trending Up"
        elif trailing_ret < 0 and (minus_di >= plus_di or trailing_ret < -0.006):
            regime = "Trending Down"
        else:
            regime = "High-Vol Range" if atr_pct >= max(med_atr_pct * 1.15, 0.004) else "Low-Vol Range"
    else:
        if atr_pct >= max(med_atr_pct * 1.15, 0.005):
            regime = "High-Vol Range"
        else:
            regime = "Low-Vol Range"

    return {
        "session": session,
        "regime": regime,
        "bucket_key": f"{session}|{regime}",
        "adx": round(adx, 2),
        "plus_di": round(plus_di, 2),
        "minus_di": round(minus_di, 2),
        "atr_pct": round(atr_pct * 100.0, 4),
        "trailing_return_pct": round(trailing_ret * 100.0, 4),
    }


def tag_candles_regimes(candles: list[Candle]) -> list[dict[str, Any]]:
    """Causally tag every bar in `candles`."""
    return [tag_bar_regime(candles, i) for i in range(len(candles))]


def compute_session_regime_breakdown(
    trades: list[dict[str, Any]],
    candles: list[Candle] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate trade PnL, win rate, expectancy, and profit factor by (session, regime)."""
    candle_by_time: dict[int, int] = {}
    if candles:
        for i, c in enumerate(candles):
            candle_by_time[int(c.open_time)] = i

    buckets: dict[tuple[str, str], list[float]] = {}
    for t in trades:
        pnl = float(t.get("pnl") if t.get("pnl") is not None else t.get("net_pnl", 0.0))
        if not math.isfinite(pnl):
            continue
        sess = t.get("session")
        reg = t.get("vol_regime") or t.get("regime")
        if (not sess or not reg or reg not in REGIMES) and candles:
            open_idx = t.get("opened_index")
            ts = t.get("open_time") or t.get("opened_at") or t.get("time")
            idx = int(open_idx) if isinstance(open_idx, int) and 0 <= open_idx < len(candles) else candle_by_time.get(int(ts or 0))
            if idx is not None:
                tag = tag_bar_regime(candles, idx)
                sess = sess or tag["session"]
                reg = reg if reg in REGIMES else tag["regime"]
        if not sess:
            ts = t.get("open_time") or t.get("opened_at") or t.get("time")
            sess = utc_market_session(ts)
        if not reg or reg not in REGIMES:
            reg = "Low-Vol Range"
        buckets.setdefault((str(sess), str(reg)), []).append(pnl)

    rows: list[dict[str, Any]] = []
    for (sess, reg), pnls in sorted(buckets.items()):
        n = len(pnls)
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        pf = round(gross_win / gross_loss, 3) if gross_loss > 0 else (round(gross_win, 3) if gross_win > 0 else 0.0)
        rows.append({
            "session": sess,
            "regime": reg,
            "bucket_key": f"{sess}|{reg}",
            "trades": n,
            "wins": len(wins),
            "win_rate": round(len(wins) / n, 4) if n else 0.0,
            "total_pnl": round(sum(pnls), 2),
            "expectancy": round(sum(pnls) / n, 2) if n else 0.0,
            "profit_factor": pf,
        })
    return rows
