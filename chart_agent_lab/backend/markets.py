"""Multi-market free data engine for Chart Agent Lab v6.

Supports three asset classes with realistic per-asset cost models and session awareness:
- Crypto (24/7): Binance Vision public REST (fallback Coinbase Exchange), 10 bps fee + 5 bps slippage
- US Equities & ETFs (market hours): Yahoo Finance public chart API, 2 bps fee + 3 bps spread/slippage
- FX & Metals (24/5): Yahoo Finance public chart API, 1.5 bps/side spread/slippage

Never silently disguises synthetic fallback candles as real market data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import requests

from .engine import Candle, synthetic_candles

_YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ChartAgentLab/6.0",
    "Accept": "application/json",
}

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "1d": 86_400_000,
}

_YAHOO_INTERVAL_MAP: dict[str, tuple[str, str]] = {
    "1m": ("1m", "5d"),
    "5m": ("5m", "1mo"),
    "15m": ("15m", "1mo"),
    "1h": ("60m", "3mo"),
    "1d": ("1d", "2y"),
}


@dataclass(frozen=True)
class MarketProfile:
    symbol: str
    name: str
    asset_class: str  # "crypto" | "equity" | "fx_metals"
    group_label: str
    feed_provider: str
    fee_bps: float
    slippage_bps: float
    session_schedule: str
    supports_live_ws: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MARKET_CATALOG: list[MarketProfile] = [
    # Crypto (24/7)
    MarketProfile("BTCUSDT", "Bitcoin / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    MarketProfile("ETHUSDT", "Ethereum / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    MarketProfile("SOLUSDT", "Solana / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    MarketProfile("BNBUSDT", "BNB / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    MarketProfile("XRPUSDT", "XRP / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    MarketProfile("AVAXUSDT", "Avalanche / USDT", "crypto", "Crypto", "binance", 10.0, 5.0, "24/7", True),
    # US Equities & ETFs (market hours)
    MarketProfile("SPY", "SPDR S&P 500 ETF", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("QQQ", "Invesco QQQ Trust", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("NVDA", "NVIDIA Corp.", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("AAPL", "Apple Inc.", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("TSLA", "Tesla Inc.", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("MSFT", "Microsoft Corp.", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("AMZN", "Amazon.com Inc.", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    MarketProfile("IWM", "iShares Russell 2000 ETF", "equity", "US Stocks & ETFs", "yahoo_finance", 2.0, 3.0, "US 09:30-16:00 ET", False),
    # FX & Metals (24/5)
    MarketProfile("EURUSD=X", "EUR / USD Spot FX", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "FX 24/5 (Sun 22:00-Fri 22:00 UTC)", False),
    MarketProfile("GBPUSD=X", "GBP / USD Spot FX", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "FX 24/5 (Sun 22:00-Fri 22:00 UTC)", False),
    MarketProfile("USDJPY=X", "USD / JPY Spot FX", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "FX 24/5 (Sun 22:00-Fri 22:00 UTC)", False),
    MarketProfile("GC=F", "Gold Futures (COMEX)", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "Futures 23/5", False),
    MarketProfile("SI=F", "Silver Futures (COMEX)", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "Futures 23/5", False),
    MarketProfile("CL=F", "WTI Crude Oil Futures", "fx_metals", "FX & Metals", "yahoo_finance", 0.0, 1.5, "Futures 23/5", False),
]

_CATALOG_BY_SYMBOL: dict[str, MarketProfile] = {m.symbol.upper(): m for m in MARKET_CATALOG}


def normalize_symbol(raw: str) -> str:
    return (raw or "BTCUSDT").strip().upper()


def classify_symbol(raw_symbol: str) -> MarketProfile:
    sym = normalize_symbol(raw_symbol)
    if sym in _CATALOG_BY_SYMBOL:
        return _CATALOG_BY_SYMBOL[sym]
    if sym.endswith(("=X", "=F")):
        return MarketProfile(
            symbol=sym,
            name=f"{sym} (FX / Futures)",
            asset_class="fx_metals",
            group_label="FX & Metals",
            feed_provider="yahoo_finance",
            fee_bps=0.0,
            slippage_bps=1.5,
            session_schedule="FX/Futures 24/5",
            supports_live_ws=False,
        )
    if sym.endswith(("USDT", "USDC", "BUSD")) or "-USD" in sym:
        return MarketProfile(
            symbol=sym,
            name=f"{sym} (Crypto)",
            asset_class="crypto",
            group_label="Crypto",
            feed_provider="binance",
            fee_bps=10.0,
            slippage_bps=5.0,
            session_schedule="24/7",
            supports_live_ws=True,
        )
    return MarketProfile(
        symbol=sym,
        name=f"{sym} (US Equity / ETF)",
        asset_class="equity",
        group_label="US Stocks & ETFs",
        feed_provider="yahoo_finance",
        fee_bps=2.0,
        slippage_bps=3.0,
        session_schedule="US 09:30-16:00 ET",
        supports_live_ws=False,
    )


def market_session_status(asset_class: str, now_utc: datetime | None = None) -> dict[str, Any]:
    now = now_utc or datetime.now(UTC)
    weekday = now.weekday()  # 0=Mon .. 6=Sun
    hour_utc = now.hour + now.minute / 60.0

    if asset_class == "crypto":
        return {"is_open": True, "label": "24/7 Open", "session": "Crypto 24/7"}

    if asset_class == "fx_metals":
        # FX closed Friday 22:00 UTC -> Sunday 22:00 UTC
        closed = (weekday == 5) or (weekday == 4 and hour_utc >= 22.0) or (weekday == 6 and hour_utc < 22.0)
        if closed:
            return {"is_open": False, "label": "Weekend Closed", "session": "FX Closed"}
        if 0.0 <= hour_utc < 8.0:
            sess = "Asia Session"
        elif 8.0 <= hour_utc < 13.0:
            sess = "London Session"
        elif 13.0 <= hour_utc < 21.0:
            sess = "New York Session"
        else:
            sess = "Sydney / Rollover"
        return {"is_open": True, "label": f"Open ({sess})", "session": sess}

    # US Equities approximate regular hours in UTC (13:30-20:00 EDT / 14:30-21:00 EST)
    if weekday >= 5:
        return {"is_open": False, "label": "Weekend Closed", "session": "US Market Closed"}
    if 13.5 <= hour_utc < 21.0:
        return {"is_open": True, "label": "US Regular Session", "session": "New York"}
    if 9.0 <= hour_utc < 13.5:
        return {"is_open": False, "label": "US Pre-Market", "session": "Pre-Market"}
    return {"is_open": False, "label": "US After-Hours", "session": "After-Hours"}


def search_symbols(query: str = "") -> dict[str, Any]:
    q = (query or "").strip().upper()
    items = [
        m.to_dict()
        for m in MARKET_CATALOG
        if not q or q in m.symbol.upper() or q in m.name.upper() or q in m.group_label.upper()
    ]
    exact_match = any(m["symbol"].upper() == q for m in items)
    if q and not exact_match and 1 <= len(q) <= 16 and all(c.isalnum() or c in "=-.^" for c in q):
        custom = classify_symbol(q).to_dict()
        custom["custom"] = True
        items.insert(0, custom)

    grouped: dict[str, list[dict[str, Any]]] = {
        "Crypto": [],
        "US Stocks & ETFs": [],
        "FX & Metals": [],
    }
    for it in items:
        grouped.setdefault(it["group_label"], []).append(it)
    return {
        "query": q,
        "results": items,
        "groups": grouped,
    }


def _closed_candles(candles: list[Candle], interval: str) -> list[Candle]:
    iv_ms = INTERVAL_MS.get(interval, 300_000)
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    return [c for c in candles if c.open_time + iv_ms <= now_ms]


def fetch_binance_candles(symbol: str, interval: str, limit: int) -> list[Candle]:
    sym = normalize_symbol(symbol)
    if sym.endswith("-USD"):
        sym = sym.replace("-USD", "USDT")
    resp = requests.get(
        "https://data-api.binance.vision/api/v3/klines",
        params={"symbol": sym, "interval": interval, "limit": max(1, min(limit, 1000))},
        timeout=10,
    )
    resp.raise_for_status()
    return [
        Candle(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        for r in resp.json()
    ]


def fetch_coinbase_candles(symbol: str, interval: str, limit: int) -> list[Candle]:
    granularity = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "1d": 86400}.get(interval, 300)
    product = normalize_symbol(symbol).replace("USDT", "-USD").replace("USDC", "-USD")
    resp = requests.get(
        f"https://api.exchange.coinbase.com/products/{quote(product)}/candles",
        params={"granularity": granularity},
        timeout=10,
    )
    resp.raise_for_status()
    rows = sorted(resp.json(), key=lambda row: row[0])[-limit:]
    return [
        Candle(int(row[0]) * 1000, float(row[3]), float(row[2]), float(row[1]), float(row[4]), float(row[5]))
        for row in rows
    ]


def fetch_yahoo_candles(symbol: str, interval: str, limit: int) -> list[Candle]:
    sym = normalize_symbol(symbol)
    yf_interval, yf_range = _YAHOO_INTERVAL_MAP.get(interval, ("5m", "1mo"))
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(sym)}"
    resp = requests.get(
        url,
        params={"interval": yf_interval, "range": yf_range, "includePrePost": "false"},
        headers=_YAHOO_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        raise requests.RequestException(f"Yahoo Finance returned no chart data for {sym}")
    entry = results[0]
    timestamps = entry.get("timestamp") or []
    quote_list = (entry.get("indicators") or {}).get("quote") or []
    if not timestamps or not quote_list:
        raise requests.RequestException(f"Yahoo Finance returned empty OHLCV for {sym}")
    q = quote_list[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    volumes = q.get("volume") or []

    candles: list[Candle] = []
    for i, ts in enumerate(timestamps):
        if i >= len(opens) or i >= len(highs) or i >= len(lows) or i >= len(closes):
            continue
        o, h, lo, c = opens[i], highs[i], lows[i], closes[i]
        v = volumes[i] if i < len(volumes) and volumes[i] is not None else 0.0
        if o is None or h is None or lo is None or c is None:
            continue
        if float(c) <= 0 or float(h) < float(lo):
            continue
        candles.append(Candle(int(ts) * 1000, float(o), float(h), float(lo), float(c), max(0.0, float(v))))
    if not candles:
        raise requests.RequestException(f"No valid bars parsed for {sym}")
    return candles[-max(1, min(limit, 2000)):]


def load_market_candles(
    symbol: str,
    interval: str = "5m",
    limit: int = 240,
    source_pref: str = "auto",
) -> tuple[list[Candle], str, dict[str, Any]]:
    """Load closed candles for any crypto, equity, ETF, FX, or metals symbol.

    Returns (candles, resolved_source, market_meta). Never disguises synthetic data as live.
    """
    profile = classify_symbol(symbol)
    requested_limit = max(1, min(limit, 1000))
    fetch_limit = min(requested_limit + 2, 1000)
    session_info = market_session_status(profile.asset_class)

    def _meta(source: str, *, is_synthetic: bool, warning: str = "") -> dict[str, Any]:
        return {
            **profile.to_dict(),
            "source": source,
            "is_synthetic": is_synthetic,
            "warning": warning,
            "session_status": session_info,
        }

    if source_pref == "synthetic":
        return (
            synthetic_candles(requested_limit),
            "synthetic_demo",
            _meta("synthetic_demo", is_synthetic=True, warning="Synthetic demo candles explicitly requested."),
        )

    if profile.asset_class == "crypto":
        try:
            raw = fetch_binance_candles(profile.symbol, interval, fetch_limit)
            closed = _closed_candles(raw, interval)[-requested_limit:]
            if closed:
                return closed, "binance", _meta("binance", is_synthetic=False)
        except requests.RequestException:
            pass
        try:
            raw = fetch_coinbase_candles(profile.symbol, interval, fetch_limit)
            closed = _closed_candles(raw, interval)[-requested_limit:]
            if closed:
                return closed, "coinbase_fallback", _meta("coinbase_fallback", is_synthetic=False)
        except requests.RequestException:
            pass
        return (
            synthetic_candles(requested_limit),
            "synthetic_demo",
            _meta(
                "synthetic_demo",
                is_synthetic=True,
                warning=f"Live crypto feed unavailable for {profile.symbol}; showing synthetic demo candles.",
            ),
        )

    # Equities, ETFs, FX, and Metals via free Yahoo Finance public chart API
    try:
        raw = fetch_yahoo_candles(profile.symbol, interval, fetch_limit)
        closed = _closed_candles(raw, interval)[-requested_limit:]
        if closed:
            return closed, "yahoo_finance", _meta("yahoo_finance", is_synthetic=False)
        if raw:
            # Outside regular market hours Yahoo's latest bar is already closed; keep it honestly
            return raw[-requested_limit:], "yahoo_finance", _meta("yahoo_finance", is_synthetic=False)
    except requests.RequestException as exc:
        err_msg = str(exc)
    else:
        err_msg = "empty response"

    return (
        synthetic_candles(requested_limit),
        "synthetic_demo",
        _meta(
            "synthetic_demo",
            is_synthetic=True,
            warning=f"Yahoo Finance feed unavailable for {profile.symbol} ({err_msg}); showing synthetic demo candles.",
        ),
    )
