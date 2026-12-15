"""Point-in-time Binance USD-M perp microstructure research dataset.

Uses only public data.binance.vision monthly ZIPs. Research downloads are
hard-capped before the sealed final hold-out.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from quant_research import funding_carry as FC
from quant_research.holdout_guard import assert_frame_before_holdout, clamp_research_end

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
NUMERIC_COLS = ["open", "high", "low", "close", "volume", "quote_volume", "count",
                "taker_buy_volume", "taker_buy_quote_volume"]


def parse_daily_kline_zip(content: bytes, symbol: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one csv in zip, got {names}")
        raw = z.read(names[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLS, dtype=str)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "quote_volume"])
    if df.empty:
        return pd.DataFrame(columns=["date", "perp", *NUMERIC_COLS])
    df["date"] = FC.epoch_to_utc_naive(df["open_time"]).dt.floor("D")
    df["perp"] = symbol
    return df[["date", "perp", *NUMERIC_COLS]]


def kline_daily_url(symbol: str, month: str, base: str) -> str:
    return f"{base}/data/futures/um/monthly/klines/{symbol}/1d/{symbol}-1d-{month}.zip"


def perp_kline_months(symbol: str, s3_url: str, timeout: int) -> set[str]:
    keys, _ = FC.s3_listing(f"data/futures/um/monthly/klines/{symbol}/1d/", s3_url, timeout)
    rx = re.compile(re.escape(symbol) + r"-1d-(\d{4}-\d{2})\.zip$")
    return {m.group(1) for k in keys if (m := rx.search(k))}


def download_perp_daily(symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                        cache_dir: Path, *, workers: int = 8, base_url: str,
                        s3_url: str, timeout: int = 60, retries: int = 3) -> pd.DataFrame:
    """Download/cached daily USD-M perp klines, never beyond the research boundary."""
    data_end = clamp_research_end(end)
    data_start = pd.Timestamp(start)
    months = FC.month_range(data_start, data_end)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(symbol: str) -> pd.DataFrame:
        fp = cache_dir / f"{symbol}.pkl"
        meta_p = cache_dir / f"{symbol}.json"
        want = {"start": str(data_start.date()), "end": str(data_end.date())}
        if fp.exists() and meta_p.exists() and json.loads(meta_p.read_text()) == want:
            return pd.read_pickle(fp)
        have = perp_kline_months(symbol, s3_url, timeout)
        parts = []
        for month in sorted(set(months) & have):
            url = kline_daily_url(symbol, month, base_url)
            content = FC.fetch_bytes(url, timeout, retries)
            if content is not None:
                parts.append(parse_daily_kline_zip(content, symbol))
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(out):
            out = out.drop_duplicates(["perp", "date"], keep="last").sort_values(["perp", "date"])
        out.to_pickle(fp)
        meta_p.write_text(json.dumps(want))
        return out

    frames = []
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        futs = {ex.submit(one, s): s for s in symbols}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                x = fut.result()
                if len(x):
                    frames.append(x)
            except Exception as e:  # noqa: BLE001
                print(f"[micro] {futs[fut]} failed: {type(e).__name__}: {e}", flush=True)
            if i % 50 == 0:
                print(f"[micro] symbols {i}/{len(symbols)}", flush=True)
    if not frames:
        raise RuntimeError("no daily perp klines downloaded")
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["date"] >= data_start) & (out["date"] <= data_end)].copy()
    assert_frame_before_holdout(out, "microstructure daily klines", date_col="date")
    return out.reset_index(drop=True)


def wide_fields(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fields = {}
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "count",
              "taker_buy_volume", "taker_buy_quote_volume"]:
        fields[c] = daily.pivot(index="date", columns="perp", values=c).sort_index()
    return fields


def merge_daily_funding(daily: pd.DataFrame, funding_events: pd.DataFrame) -> pd.DataFrame:
    funding = FC.funding_by_day(funding_events).stack().rename("funding").reset_index()
    funding = funding.rename(columns={"end_day": "date", "perp": "perp"})
    out = daily.merge(funding, on=["date", "perp"], how="left")
    assert_frame_before_holdout(out, "microstructure merged daily", date_col="date")
    return out
