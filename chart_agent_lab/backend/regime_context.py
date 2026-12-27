"""Free public regime and crypto-derivatives context for Chart Agent Lab.

All candle features are strictly causal: bar `i` uses only `candles[: i + 1]`.
Funding and open interest come from Binance USD-M public REST endpoints and
fall back cleanly for spot-only or non-crypto symbols. Historical series are
aligned so a bar never sees a print timestamped after that bar's close.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import requests

from .engine import Candle
from .markets import classify_symbol
from .mtf import get_higher_timeframe_context, interval_to_ms
from .regimes import compute_trailing_adx, tag_bar_regime

_FAPI_HOSTS = ("https://fapi.binance.com", "https://www.binance.com")
_LIVE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_LIVE_TTL_SEC = 45.0


def _safe_get(url: str, params: dict[str, Any] | None = None, timeout: float = 6.0) -> Any | None:
    try:
        resp = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "ChartAgentLab/10"})
        resp.raise_for_status()
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def _safe_get_fapi(path: str, params: dict[str, Any] | None = None) -> Any | None:
    """Try Binance USD-M public hosts; fapi can 451 from restricted regions."""
    for host in _FAPI_HOSTS:
        data = _safe_get(f"{host}{path}", params)
        if data is not None:
            return data
    return None


def empty_derivatives(symbol: str, reason: str) -> dict[str, Any]:
    return {
        "symbol": symbol.upper(),
        "available": False,
        "source": "unavailable",
        "reason": reason,
        "funding_rate": None,
        "mark_price": None,
        "open_interest": None,
        "oi_change_pct": None,
        "funding_history": [],
        "oi_history": [],
    }


def fetch_live_derivatives(symbol: str) -> dict[str, Any]:
    """Fetch current public funding rate and open interest, with a short cache."""
    sym = symbol.strip().upper()
    profile = classify_symbol(sym)
    if profile.asset_class != "crypto":
        return empty_derivatives(sym, "Derivatives context is crypto-only; using candle regime.")
    if os.getenv("CHART_LAB_OFFLINE_REGIME", "").strip().lower() in {"1", "true", "yes"}:
        return empty_derivatives(sym, "Offline regime mode: candle features only.")
    now = time.time()
    cached = _LIVE_CACHE.get(sym)
    if cached and now - cached[0] < _LIVE_TTL_SEC:
        return dict(cached[1])

    premium = _safe_get_fapi("/fapi/v1/premiumIndex", {"symbol": sym})
    oi = _safe_get_fapi("/fapi/v1/openInterest", {"symbol": sym})
    oi_hist = _safe_get_fapi(
        "/futures/data/openInterestHist",
        {"symbol": sym, "period": "1h", "limit": 8},
    )
    if not isinstance(premium, dict) or premium.get("lastFundingRate") is None:
        out = empty_derivatives(sym, "Binance Futures public funding endpoint unavailable.")
        _LIVE_CACHE[sym] = (now, out)
        return dict(out)

    funding = float(premium.get("lastFundingRate") or 0.0)
    mark = float(premium.get("markPrice") or 0.0) or None
    open_interest = None
    if isinstance(oi, dict) and oi.get("openInterest") is not None:
        open_interest = float(oi["openInterest"])
    oi_change = None
    if isinstance(oi_hist, list) and len(oi_hist) >= 2:
        try:
            first = float(oi_hist[0].get("sumOpenInterest") or 0.0)
            last = float(oi_hist[-1].get("sumOpenInterest") or 0.0)
            if first > 0:
                oi_change = (last / first) - 1.0
        except (TypeError, ValueError, AttributeError):
            oi_change = None
    out = {
        "symbol": sym,
        "available": True,
        "source": "binance_futures_public",
        "reason": "",
        "funding_rate": funding,
        "mark_price": mark,
        "open_interest": open_interest,
        "oi_change_pct": None if oi_change is None else round(oi_change * 100.0, 4),
        "funding_history": [],
        "oi_history": [],
    }
    _LIVE_CACHE[sym] = (now, out)
    return dict(out)


def fetch_derivatives_history(symbol: str, start_ms: int, end_ms: int) -> dict[str, Any]:
    """Fetch historical funding and OI for causal tournament alignment."""
    live = fetch_live_derivatives(symbol)
    if not live.get("available"):
        return live
    sym = symbol.strip().upper()
    funding_rows = _safe_get_fapi(
        "/fapi/v1/fundingRate",
        {"symbol": sym, "startTime": int(start_ms), "endTime": int(end_ms), "limit": 1000},
    )
    oi_rows = _safe_get_fapi(
        "/futures/data/openInterestHist",
        {"symbol": sym, "period": "1h", "limit": 500},
    )
    funding_hist: list[dict[str, Any]] = []
    if isinstance(funding_rows, list):
        for row in funding_rows:
            try:
                funding_hist.append({
                    "ts": int(row.get("fundingTime") or 0),
                    "funding_rate": float(row.get("fundingRate") or 0.0),
                })
            except (TypeError, ValueError, AttributeError):
                continue
    oi_hist: list[dict[str, Any]] = []
    if isinstance(oi_rows, list):
        for row in oi_rows:
            try:
                oi_hist.append({
                    "ts": int(row.get("timestamp") or 0),
                    "open_interest": float(row.get("sumOpenInterest") or 0.0),
                })
            except (TypeError, ValueError, AttributeError):
                continue
    live["funding_history"] = sorted(funding_hist, key=lambda r: r["ts"])
    live["oi_history"] = sorted(oi_hist, key=lambda r: r["ts"])
    return live


def derivatives_asof(history: dict[str, Any] | None, bar_close_ms: int) -> dict[str, Any]:
    """Return the latest funding/OI print at or before `bar_close_ms`.

    Live snapshot fields are never copied forward: a historical bar only sees
    prints timestamped at or before that bar's close.
    """
    src = dict(history or empty_derivatives("", "no derivatives history"))
    out = empty_derivatives(str(src.get("symbol") or ""), str(src.get("reason") or "no print at or before bar close"))
    out["source"] = src.get("source") or "unavailable"
    funding_hist = list(src.get("funding_history") or [])
    oi_hist = list(src.get("oi_history") or [])
    chosen_f = None
    for row in funding_hist:
        if int(row.get("ts") or 0) <= bar_close_ms:
            chosen_f = row
        else:
            break
    chosen_oi = None
    prev_oi = None
    for row in oi_hist:
        ts = int(row.get("ts") or 0)
        if ts <= bar_close_ms:
            prev_oi = chosen_oi
            chosen_oi = row
        else:
            break
    if chosen_f is not None:
        out["funding_rate"] = float(chosen_f["funding_rate"])
        out["available"] = True
        out["reason"] = ""
        out["source"] = src.get("source") or "binance_futures_public"
    if chosen_oi is not None:
        out["open_interest"] = float(chosen_oi["open_interest"])
        out["available"] = True
        out["reason"] = ""
        out["source"] = src.get("source") or "binance_futures_public"
        if prev_oi and float(prev_oi.get("open_interest") or 0.0) > 0:
            out["oi_change_pct"] = round(
                (float(chosen_oi["open_interest"]) / float(prev_oi["open_interest"]) - 1.0) * 100.0,
                4,
            )
    return out


def _returns(candles: list[Candle], index: int, lookback: int) -> list[float]:
    start = max(1, index - lookback + 1)
    out: list[float] = []
    for i in range(start, index + 1):
        prev = candles[i - 1].close
        if prev > 0:
            out.append(candles[i].close / prev - 1.0)
    return out


def _efficiency_ratio(candles: list[Candle], index: int, lookback: int = 20) -> float:
    if index < 2:
        return 0.0
    start = max(0, index - lookback)
    net = abs(candles[index].close - candles[start].close)
    path = 0.0
    for i in range(start + 1, index + 1):
        path += abs(candles[i].close - candles[i - 1].close)
    return net / path if path > 1e-12 else 0.0


def compute_regime_features(
    candles: list[Candle],
    index: int,
    interval: str = "5m",
    derivatives: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal trend, volatility, chop, and optional funding/OI features at `index`."""
    if not candles:
        return {
            "regime": "Low-Vol Range",
            "session": "Off-hours",
            "adx": 0.0,
            "atr_pct": 0.0,
            "realized_vol": 0.0,
            "vol_regime": "unknown",
            "efficiency_ratio": 0.0,
            "chop": True,
            "htf_alignment": 0.0,
            "htf_label": "Neutral",
            "trend_aligned": False,
            "funding_rate": None,
            "open_interest": None,
            "oi_change_pct": None,
            "derivatives_available": False,
        }
    idx = max(0, min(index, len(candles) - 1))
    tagged = tag_bar_regime(candles, idx)
    adx, _, _ = compute_trailing_adx(candles, idx, period=14)
    rets = _returns(candles, idx, 20)
    realized = math.sqrt(sum(r * r for r in rets) / len(rets)) if rets else 0.0
    trail = _returns(candles, idx, 60)
    trail_vol = math.sqrt(sum(r * r for r in trail) / len(trail)) if trail else realized
    if trail_vol <= 1e-12:
        vol_regime = "unknown"
    elif realized < trail_vol * 0.75:
        vol_regime = "low"
    elif realized > trail_vol * 1.35:
        vol_regime = "high"
    else:
        vol_regime = "normal"
    er = _efficiency_ratio(candles, idx, 20)
    chop = bool(adx < 18.0 and er < 0.22)
    htf = get_higher_timeframe_context(candles, idx, exec_interval=interval)
    alignment = float(htf.get("alignment_score") or 0.0)
    deriv = derivatives or {}
    return {
        "regime": tagged.get("regime"),
        "session": tagged.get("session"),
        "adx": round(float(adx), 3),
        "atr_pct": round(float(tagged.get("atr_pct") or 0.0), 6),
        "realized_vol": round(realized, 6),
        "vol_regime": vol_regime,
        "efficiency_ratio": round(er, 4),
        "chop": chop,
        "htf_alignment": round(alignment, 4),
        "htf_label": str(htf.get("confluence_label") or "Neutral"),
        "trend_aligned": abs(alignment) >= 0.35,
        "funding_rate": deriv.get("funding_rate"),
        "open_interest": deriv.get("open_interest"),
        "oi_change_pct": deriv.get("oi_change_pct"),
        "derivatives_available": bool(deriv.get("available")),
        "derivatives_source": deriv.get("source") or "unavailable",
        "bar_close_ms": int(candles[idx].open_time) + interval_to_ms(interval),
    }


def no_trade_gate(
    features: dict[str, Any],
    *,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Abstain in chop, high-cost, or chaotic high-vol regimes. Reasons are explicit."""
    atr_pct = float(features.get("atr_pct") or 0.0)
    round_trip = 2.0 * (max(0.0, fee_bps) + max(0.0, slippage_bps)) / 10_000.0
    adx = float(features.get("adx") or 0.0)
    if features.get("chop"):
        return {
            "blocked": True,
            "reason": (
                f"NO TRADE: chop/range regime (ADX {adx:.1f}, efficiency "
                f"{float(features.get('efficiency_ratio') or 0.0):.2f})."
            ),
        }
    if atr_pct > 0 and atr_pct < round_trip * 1.5:
        return {
            "blocked": True,
            "reason": (
                f"NO TRADE: high-cost regime (ATR {atr_pct * 100:.3f}% < "
                f"{round_trip * 1.5 * 100:.3f}% cost hurdle)."
            ),
        }
    if str(features.get("vol_regime")) == "high" and adx < 20.0:
        return {
            "blocked": True,
            "reason": f"NO TRADE: high-vol chop (vol regime high, ADX {adx:.1f}).",
        }
    return {"blocked": False, "reason": ""}


def build_live_regime_snapshot(
    candles: list[Candle],
    *,
    symbol: str,
    interval: str,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    derivatives: dict[str, Any] | None = None,
) -> dict[str, Any]:
    deriv = derivatives if derivatives is not None else fetch_live_derivatives(symbol)
    features = compute_regime_features(
        candles,
        len(candles) - 1 if candles else 0,
        interval=interval,
        derivatives=deriv,
    )
    gate = no_trade_gate(features, fee_bps=fee_bps, slippage_bps=slippage_bps)
    return {
        "paper_only": True,
        "symbol": symbol.upper(),
        "interval": interval,
        "features": features,
        "gate": gate,
        "derivatives": {
            "available": bool(deriv.get("available")),
            "source": deriv.get("source"),
            "reason": deriv.get("reason") or "",
            "funding_rate": deriv.get("funding_rate"),
            "open_interest": deriv.get("open_interest"),
            "oi_change_pct": deriv.get("oi_change_pct"),
        },
    }
