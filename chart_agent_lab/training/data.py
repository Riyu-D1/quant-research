"""Historical candle download: Binance public REST (data-api.binance.vision), Coinbase public fallback.

Raw candles are cached as CSV under the gitignored ``artifacts/data/`` directory.
"""

from __future__ import annotations

import csv
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from chart_agent_lab.backend.engine import Candle

from .config import INTERVAL_MS, DistillConfig

BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"
COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
UA = {"User-Agent": "chart-agent-lab-research/1.0"}


def _ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)


def fetch_binance(
    symbol: str, interval: str, start_ms: int, end_ms: int, session: requests.Session | None = None
) -> list[Candle]:
    s = session or requests.Session()
    iv = INTERVAL_MS[interval]
    out: dict[int, Candle] = {}
    cursor = start_ms
    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms - 1,
            "limit": 1000,
        }
        for attempt in range(5):
            try:
                resp = s.get(BINANCE_URL, params=params, timeout=20, headers=UA)
                resp.raise_for_status()
                rows = resp.json()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not rows:
            break
        for r in rows:
            ot = int(r[0])
            if start_ms <= ot and ot + iv <= end_ms:
                out[ot] = Candle(ot, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        nxt = int(rows[-1][0]) + iv
        if nxt <= cursor:
            break
        cursor = nxt
    return [out[k] for k in sorted(out)]


def fetch_coinbase(
    symbol: str, interval: str, start_ms: int, end_ms: int, session: requests.Session | None = None
) -> list[Candle]:
    s = session or requests.Session()
    product = symbol.replace("USDT", "-USD")
    iv = INTERVAL_MS[interval]
    gran = iv // 1000
    out: dict[int, Candle] = {}
    cursor = start_ms
    while cursor < end_ms:
        chunk_end = min(end_ms, cursor + 300 * iv)
        params = {
            "granularity": gran,
            "start": datetime.fromtimestamp(cursor / 1000, tz=UTC).isoformat(),
            "end": datetime.fromtimestamp((chunk_end - 1) / 1000, tz=UTC).isoformat(),
        }
        for attempt in range(5):
            try:
                resp = s.get(COINBASE_URL.format(product=product), params=params, timeout=20, headers=UA)
                resp.raise_for_status()
                rows = resp.json()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        for t, low, high, op, cl, vol in rows:
            ot = int(t) * 1000
            if start_ms <= ot and ot + iv <= end_ms:
                out[ot] = Candle(ot, float(op), float(high), float(low), float(cl), float(vol))
        cursor = chunk_end
        time.sleep(0.12)
    return [out[k] for k in sorted(out)]


def cache_path(cfg: DistillConfig, symbol: str, interval: str) -> Path:
    return cfg.artifacts / "data" / f"{symbol}_{interval}_{cfg.data.start}_{cfg.data.end}.csv"


def write_csv(path: Path, candles: list[Candle], source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["open_time", "open", "high", "low", "close", "volume", "source"])
        for c in candles:
            w.writerow([c.open_time, c.open, c.high, c.low, c.close, c.volume, source])


def read_csv(path: Path) -> tuple[list[Candle], str]:
    candles: list[Candle] = []
    source = "unknown"
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            candles.append(
                Candle(
                    int(row["open_time"]),
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    float(row["volume"]),
                )
            )
            source = row["source"]
    return candles, source


def load_candles(
    cfg: DistillConfig, symbol: str, interval: str, refresh: bool = False
) -> tuple[list[Candle], str]:
    path = cache_path(cfg, symbol, interval)
    if path.exists() and not refresh:
        return read_csv(path)
    start, end = _ms(cfg.data.start), _ms(cfg.data.end)
    expected = (end - start) // INTERVAL_MS[interval]
    candles: list[Candle] = []
    source = ""
    if cfg.data.source in {"auto", "binance"}:
        try:
            candles, source = fetch_binance(symbol, interval, start, end), "binance_rest"
        except requests.RequestException:
            candles = []
    if len(candles) < 0.95 * expected and cfg.data.source in {"auto", "coinbase"}:
        candles, source = fetch_coinbase(symbol, interval, start, end), "coinbase_rest"
    if len(candles) < 0.95 * expected:
        raise RuntimeError(
            f"{symbol} {interval}: got {len(candles)} of {expected} bars from {source or 'no source'}"
        )
    write_csv(path, candles, source)
    return candles, source
