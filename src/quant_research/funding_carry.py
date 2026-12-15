"""Phase-20 Binance USDT-perpetual funding-carry experiment.

The module is deliberately self-contained apart from the use of
leaderboard.simulate for the portfolio accounting. Raw public ZIPs become
end-aligned daily panels; signals, costs, walk-forward validation, stress
checks, trial logging and report tables are all computed here.
"""
from __future__ import annotations

import io
import json
import math
import re
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_research import leaderboard as LB
from quant_research.holdout_guard import FINAL_HOLDOUT_START, assert_frame_before_holdout, clamp_research_end

CASH = "CASH"
PERIODS_PER_YEAR = 365.0
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]


@dataclass
class Panels:
    funding: pd.DataFrame
    spot_ret: pd.DataFrame
    perp_ret: pd.DataFrame
    perp_adv: pd.DataFrame
    spot_adv: pd.DataFrame
    eligible: pd.DataFrame
    last_valid: pd.Series


@dataclass
class PairFrames:
    net_ret: pd.DataFrame
    funding_component: pd.DataFrame
    internal_cost: pd.DataFrame
    side_cost: pd.DataFrame


# ---------------------------------------------------------------------------
# Binance Vision archive discovery and parsing


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _tag_texts(root: ET.Element, name: str) -> list[str]:
    return [str(x.text) for x in root.iter() if _local(x.tag) == name]


def s3_listing(prefix: str, s3_url: str, timeout: int = 60) -> tuple[list[str], list[str]]:
    keys, prefixes, token = [], [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = None
        for attempt in range(3):
            try:
                r = requests.get(s3_url, params=params, timeout=timeout)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5 * (attempt + 1))
        if r is None or r.status_code != 200:
            raise RuntimeError(f"S3 listing failed for {prefix}")
        root = ET.fromstring(r.content)
        for child in root:
            if _local(child.tag) == "Contents":
                keys += [str(x.text) for x in child if _local(x.tag) == "Key"]
            elif _local(child.tag) == "CommonPrefixes":
                prefixes += [str(x.text) for x in child if _local(x.tag) == "Prefix"]
        truncated = (_tag_texts(root, "IsTruncated") or ["false"])[0].lower() == "true"
        if not truncated:
            break
        nxt = _tag_texts(root, "NextContinuationToken")
        if not nxt:
            break
        token = nxt[0]
    return keys, prefixes


def archive_symbols(prefix: str, s3_url: str, timeout: int = 60) -> list[str]:
    _, prefixes = s3_listing(prefix, s3_url, timeout)
    return sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes)


def valid_perp_symbol(symbol: str, quote: str = "USDT") -> bool:
    return (symbol.endswith(quote) and len(symbol) > len(quote)
            and symbol.upper() == symbol and "_" not in symbol)


def map_spot_symbol(perp: str, spot_symbols: set[str], prefixes: list[str] | tuple[str, ...]) -> str | None:
    if perp in spot_symbols:
        return perp
    for p in sorted(prefixes, key=len, reverse=True):
        if perp.startswith(p) and perp[len(p):] in spot_symbols:
            return perp[len(p):]
    return None


def discover_mappings(spec: dict) -> dict[str, str]:
    d, u = spec["data"], spec["universe"]
    perp_symbols = archive_symbols("data/futures/um/monthly/fundingRate/", d["s3_url"], d["request_timeout"])
    spot_symbols = set(archive_symbols("data/spot/monthly/klines/", d["s3_url"], d["request_timeout"]))
    out = {}
    for s in perp_symbols:
        if not valid_perp_symbol(s, u["quote"]):
            continue
        spot = map_spot_symbol(s, spot_symbols, u["multiplier_prefixes"])
        if spot:
            out[s] = spot
    return out


def archive_months(prefix: str, symbol: str, funding: bool, s3_url: str, timeout: int) -> set[str]:
    keys, _ = s3_listing(prefix, s3_url, timeout)
    kind = "fundingRate" if funding else "1h"
    pat = re.escape(symbol) + rf"-{kind}-(\d{{4}}-\d{{2}})\.zip$"
    rx = re.compile(pat)
    return {m.group(1) for k in keys if (m := rx.search(k))}


def metadata_for_pair(perp: str, spot: str, s3_url: str, timeout: int) -> dict:
    fp = f"data/futures/um/monthly/fundingRate/{perp}/"
    pp = f"data/futures/um/monthly/klines/{perp}/1h/"
    sp = f"data/spot/monthly/klines/{spot}/1h/"
    return {
        "perp": perp,
        "spot": spot,
        "funding_months": archive_months(fp, perp, True, s3_url, timeout),
        "perp_months": archive_months(pp, perp, False, s3_url, timeout),
        "spot_months": archive_months(sp, spot, False, s3_url, timeout),
    }


def month_range(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    return [str(x) for x in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")]


def month_end(month: str) -> pd.Timestamp:
    return pd.Period(month, freq="M").end_time.normalize()


def epoch_to_utc_naive(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    med = float(x.dropna().median()) if x.notna().any() else 0.0
    unit = "ns" if med > 1e17 else "us" if med > 1e14 else "ms"
    return pd.to_datetime(x, unit=unit, utc=True).dt.tz_localize(None)


def zip_csv_bytes(content: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one csv in zip, got {names}")
        return z.read(names[0])


def parse_kline_zip(content: bytes) -> pd.DataFrame:
    raw = zip_csv_bytes(content)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLUMNS, dtype=str)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "quote_volume"])
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "quote_volume", "bars"])
    df["dt"] = epoch_to_utc_naive(df["open_time"])
    df["day"] = df["dt"].dt.floor("D")
    g = df.groupby("day", sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "quote_volume": g["quote_volume"].sum(),
        "bars": g["open"].size(),
        "first_t": g["dt"].min(),
        "last_t": g["dt"].max(),
    })
    complete = ((out["bars"] == 24)
                & (out["first_t"] == out.index)
                & (out["last_t"] == out.index + pd.Timedelta(hours=23)))
    return out.loc[complete, ["open", "high", "low", "close", "volume", "quote_volume", "bars"]]


def parse_daily_kline_zip(content: bytes) -> pd.DataFrame:
    """Parse a monthly 1d kline archive into the same columns as the 1h parser."""
    raw = zip_csv_bytes(content)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLUMNS, dtype=str)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "quote_volume"])
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "quote_volume", "bars"])
    df["day"] = epoch_to_utc_naive(df["open_time"])
    df = df[df["day"] == df["day"].dt.floor("D")]
    out = df.set_index("day")[["open", "high", "low", "close", "volume", "quote_volume"]].sort_index()
    out = out.groupby(level=0).first()
    out["bars"] = 1
    return out


def _header_indices(first: list[str], ncols: int) -> tuple[int, int, int | None]:
    norm = [str(x).strip().lower().replace("_", "") for x in first]
    def find(candidates: list[str], default: int | None) -> int | None:
        for c in candidates:
            if c in norm:
                return norm.index(c)
        return default
    calc = find(["calctime", "fundingtime"], 0)
    rate = find(["lastfundingrate", "fundingrate"], ncols - 1)
    interval = find(["fundingintervalhours"], None)
    return int(calc), int(rate), interval


def canonical_settlement_times(times: pd.Series, interval_hours: pd.Series,
                               tolerance_seconds: float = 2.0) -> pd.Series:
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    ns = t.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ih = pd.to_numeric(interval_hours, errors="coerce").fillna(8.0).replace(0.0, 8.0).to_numpy()
    step = (ih * 3600 * 1e9).astype(np.int64)
    nearest = ((ns + step // 2) // step) * step
    snap = np.abs(nearest - ns) <= int(tolerance_seconds * 1e9)
    return pd.Series(pd.to_datetime(np.where(snap, nearest, ns)), index=times.index)


def parse_funding_zip(content: bytes, symbol: str | None = None) -> pd.DataFrame:
    raw = zip_csv_bytes(content)
    df = pd.read_csv(io.BytesIO(raw), header=None, dtype=str)
    if df.empty:
        return pd.DataFrame(columns=["time", "rate", "interval_hours", "perp"])
    first = [str(x) for x in df.iloc[0].tolist()]
    has_header = any(re.search(r"[A-Za-z]", x) for x in first)
    if has_header:
        calc_i, rate_i, int_i = _header_indices(first, len(df.columns))
        df = df.iloc[1:].copy()
    else:
        calc_i, rate_i, int_i = 0, len(df.columns) - 1, 1 if len(df.columns) > 2 else None
    out = pd.DataFrame({
        "time": epoch_to_utc_naive(df.iloc[:, calc_i]),
        "rate": pd.to_numeric(df.iloc[:, rate_i], errors="coerce"),
        "interval_hours": pd.to_numeric(df.iloc[:, int_i], errors="coerce") if int_i is not None else np.nan,
    }).dropna(subset=["time", "rate"])
    out["time"] = canonical_settlement_times(out["time"], out["interval_hours"]).to_numpy()
    out["perp"] = symbol
    return out[["time", "rate", "interval_hours", "perp"]].reset_index(drop=True)


def fetch_bytes(url: str, timeout: int, retries: int) -> bytes | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} tries: {url}")


def kline_url(market: str, symbol: str, month: str, base: str, interval: str = "1h") -> str:
    return f"{base}/data/{market}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"


def funding_url(symbol: str, month: str, base: str) -> str:
    return f"{base}/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"


def download_pair(meta: dict, months: list[str], spec: dict) -> dict:
    d = spec["data"]
    perp, spot = meta["perp"], meta["spot"]
    daily_parts, funding_parts, errors = [], [], []
    for month in months:
        try:
            rows = {}
            for market, sym, key in (("futures/um", perp, "perp"), ("spot", spot, "spot")):
                content = fetch_bytes(kline_url(market, sym, month, d["base_url"]), d["request_timeout"], d["retries"])
                if content is None:
                    raise RuntimeError(f"missing {market} klines {sym} {month}")
                rows[key] = parse_kline_zip(content)
            both = rows["perp"].join(rows["spot"], how="outer", lsuffix="_perp", rsuffix="_spot")
            both.columns = [re.sub(r"^(.*)_perp$", r"perp_\1", c) if c.endswith("_perp")
                            else re.sub(r"^(.*)_spot$", r"spot_\1", c) if c.endswith("_spot") else c
                            for c in both.columns]
            daily_parts.append(both.reset_index(names="date"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"klines {month}: {type(e).__name__}: {e}"[:240])
        if month in meta["funding_months"]:
            try:
                content = fetch_bytes(funding_url(perp, month, d["base_url"]), d["request_timeout"], d["retries"])
                if content is None:
                    raise RuntimeError(f"missing funding {perp} {month}")
                funding_parts.append(parse_funding_zip(content, perp))
            except Exception as e:  # noqa: BLE001
                errors.append(f"funding {month}: {type(e).__name__}: {e}"[:240])
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    funding = pd.concat(funding_parts, ignore_index=True) if funding_parts else pd.DataFrame()
    if len(daily):
        daily["perp"] = perp
        daily["spot_symbol"] = spot
    if len(funding):
        funding["perp"] = perp
    return {"perp": perp, "spot": spot, "daily": daily, "funding": funding, "errors": errors}


def download_dataset(spec: dict, data_dir: Path, start: str | None = None, end: str | None = None) -> dict:
    d = spec["data"]
    mappings = discover_mappings(spec)
    with ThreadPoolExecutor(max_workers=int(d["workers"])) as ex:
        metas = list(ex.map(lambda kv: metadata_for_pair(kv[0], kv[1], d["s3_url"], d["request_timeout"]),
                            mappings.items()))
    latest_funding = max((max(m["funding_months"]) for m in metas if m["funding_months"]), default=None)
    if latest_funding is None:
        raise RuntimeError("no funding archives found")
    requested_end = pd.Timestamp(end) if end else month_end(latest_funding)
    data_end = min(requested_end, month_end(latest_funding))
    data_end = clamp_research_end(data_end)
    data_start = pd.Timestamp(start or d["start"])
    if data_end < data_start:
        raise RuntimeError(f"empty download range {data_start.date()}..{data_end.date()}")
    all_months = set(month_range(data_start, data_end))
    plans = []
    for m in metas:
        months = sorted((m["perp_months"] & m["spot_months"]) & all_months)
        if months:
            plans.append((m, months))
    daily_parts, funding_parts, errors = [], [], {}
    pair_cache = data_dir / "pairs"
    pair_cache.mkdir(parents=True, exist_ok=True)

    def cache_paths(perp: str) -> tuple[Path, Path, Path]:
        return (pair_cache / f"{perp}-daily.pkl", pair_cache / f"{perp}-funding.pkl",
                pair_cache / f"{perp}-meta.json")

    def read_cache(perp: str, months: list[str]) -> dict | None:
        dp, fp, mp = cache_paths(perp)
        if not (dp.exists() and fp.exists() and mp.exists()):
            return None
        try:
            meta = json.loads(mp.read_text())
            if meta.get("months") != months:
                return None
            return {"perp": perp, "daily": pd.read_pickle(dp), "funding": pd.read_pickle(fp),
                    "errors": meta.get("errors", [])}
        except (OSError, ValueError, KeyError, json.JSONDecodeError, EOFError):
            return None

    def write_cache(part: dict, months: list[str]) -> None:
        perp = part["perp"]
        dp, fp, mp = cache_paths(perp)
        if len(part["daily"]):
            part["daily"].to_pickle(dp)
        else:
            pd.DataFrame().to_pickle(dp)
        if len(part["funding"]):
            part["funding"].to_pickle(fp)
        else:
            pd.DataFrame().to_pickle(fp)
        mp.write_text(json.dumps({"months": months, "errors": part["errors"]}, default=str))

    def one_plan(item: tuple[dict, list[str]]) -> dict:
        m, months = item
        cached = read_cache(m["perp"], months)
        if cached is not None:
            return cached
        part = download_pair(m, months, spec)
        write_cache(part, months)
        return part

    with ThreadPoolExecutor(max_workers=int(d["workers"])) as ex:
        futs = {ex.submit(one_plan, item): item[0]["perp"] for item in plans}
        for n, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            try:
                part = fut.result()
            except Exception as e:  # noqa: BLE001
                errors[sym] = [f"pair failed: {type(e).__name__}: {e}"[:240]]
                continue
            if len(part["daily"]):
                daily_parts.append(part["daily"])
            if len(part["funding"]):
                funding_parts.append(part["funding"])
            if part["errors"]:
                errors[sym] = part["errors"]
            if n % 25 == 0:
                print(f"[phase20] pairs {n}/{len(plans)}", flush=True)
    if not daily_parts or not funding_parts:
        raise RuntimeError("download produced no aligned pair data")
    daily = pd.concat(daily_parts, ignore_index=True).drop_duplicates(["perp", "date"], keep="last")
    funding = pd.concat(funding_parts, ignore_index=True).drop_duplicates(["perp", "time"], keep="last")
    daily = daily[pd.to_datetime(daily["date"]) <= data_end].copy()
    funding_cutoff = min(data_end + pd.Timedelta(days=1), FINAL_HOLDOUT_START)
    funding = funding[pd.to_datetime(funding["time"]) < funding_cutoff].copy()
    data_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(data_dir / "daily.parquet", index=False)
    funding.to_parquet(data_dir / "funding.parquet", index=False)
    stats = {
        "start": str(data_start.date()), "end": str(data_end.date()),
        "latest_funding_month": latest_funding, "symbols_mapped": len(mappings),
        "symbols_downloaded": len(plans), "daily_rows": len(daily),
        "funding_rows": len(funding), "pairs_with_errors": len(errors),
        "errors": errors,
        "spots": {m["perp"]: m["spot"] for m, _ in plans},
    }
    (data_dir / "manifest.json").write_text(json.dumps(stats, indent=1, default=str))
    return stats


# ---------------------------------------------------------------------------
# end-aligned panels


def funding_by_day(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    e = events.copy()
    e["end_day"] = pd.to_datetime(e["time"]).dt.ceil("D")
    return e.pivot_table(index="end_day", columns="perp", values="rate", aggfunc="sum").sort_index()


def _wide(daily: pd.DataFrame, field: str) -> pd.DataFrame:
    return daily.pivot(index="date", columns="perp", values=field).sort_index()


def contiguous_calendar(frames: list[pd.DataFrame]) -> pd.DatetimeIndex:
    lo = min(f.index.min() for f in frames if len(f.index))
    hi = max(f.index.max() for f in frames if len(f.index))
    return pd.date_range(lo, hi, freq="D")


def build_panels(daily: pd.DataFrame, funding_events: pd.DataFrame, spec: dict,
                 *, final_holdout: bool = False) -> Panels:
    u = spec["universe"]
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    assert_frame_before_holdout(daily, "phase20 daily panels", date_col="date",
                                final_holdout=final_holdout)
    assert_frame_before_holdout(funding_events, "phase20 funding events", date_col="time",
                                final_holdout=final_holdout)
    frames = {f: _wide(daily, f) for f in ("perp_open", "spot_open", "perp_quote_volume", "spot_quote_volume")}
    days = contiguous_calendar(list(frames.values()))
    frames = {k: v.reindex(days) for k, v in frames.items()}
    spot_ret = frames["spot_open"] / frames["spot_open"].shift(1) - 1.0
    perp_ret = frames["perp_open"] / frames["perp_open"].shift(1) - 1.0
    # Missing post-launch archive days are zero-volume days for the trailing
    # calendar-day liquidity mean. Days before a pair's first archive bar stay
    # missing, so a new listing still needs a 30-observation trading history.
    def zero_fill_after_start(x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for c in out.columns:
            valid = out[c].notna()
            if valid.any():
                first = valid.idxmax()
                out.loc[first:, c] = out.loc[first:, c].fillna(0.0)
        return out

    perp_vol_end = zero_fill_after_start(frames["perp_quote_volume"]).shift(1)
    spot_vol_end = zero_fill_after_start(frames["spot_quote_volume"]).shift(1)
    n = int(u["adv_days"])
    perp_adv = perp_vol_end.rolling(n, min_periods=n).mean()
    spot_adv = spot_vol_end.rolling(n, min_periods=n).mean()
    funding = funding_by_day(funding_events).reindex(days)
    cols = frames["perp_open"].columns
    funding = funding.reindex(columns=cols)
    eligible = ((perp_adv >= float(u["min_adv30_usd"]))
                & funding.notna() & spot_ret.notna() & perp_ret.notna())
    basic = funding.notna() & spot_ret.notna() & perp_ret.notna()
    last = {}
    for c in cols:
        idx = basic.index[basic[c].fillna(False)]
        last[c] = idx.max() if len(idx) else pd.NaT
    return Panels(funding, spot_ret, perp_ret, perp_adv, spot_adv, eligible,
                  pd.Series(last))


# ---------------------------------------------------------------------------
# signal, costs and portfolio evaluation


def slip_bps_frame(adv: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    arr = np.select(
        [adv.to_numpy() >= float(cfg["top_adv_usd"]), adv.to_numpy() >= float(cfg["mid_adv_usd"])],
        [float(cfg["top_bps"]), float(cfg["mid_bps"])], default=float(cfg["low_bps"]))
    return pd.DataFrame(arr, index=adv.index, columns=adv.columns)


def combined_costs(panels: Panels, spec: dict, multiplier: float = 1.0) -> pd.DataFrame:
    c = spec["costs"]
    ps = slip_bps_frame(panels.perp_adv, c["slippage"])
    ss = slip_bps_frame(panels.spot_adv, c["slippage"])
    return ((float(c["perp_taker_bps"]) + ps + float(c["spot_taker_bps"]) + ss) / 1e4) * float(multiplier)


def pair_frames(panels: Panels, spec: dict, multiplier: float = 1.0) -> PairFrames:
    lev = float(spec["strategy"]["leverage"])
    scale = lev / (lev + 1.0)
    combined = combined_costs(panels, spec, multiplier)
    funding_component = panels.funding * scale
    market_component = (panels.spot_ret - panels.perp_ret) * scale
    internal = scale * (panels.spot_ret - panels.perp_ret).abs() * combined / 2.0
    net = market_component + funding_component - internal
    side = combined * scale
    return PairFrames(net, funding_component, internal, side)


def trailing_mean_funding(funding: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return funding.rolling(int(lookback), min_periods=int(lookback)).mean()


def carry_targets(panels: Panels, lookback: int, spec: dict, multiplier: float = 1.0) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    k = int(spec["strategy"]["k"])
    mean = trailing_mean_funding(panels.funding, lookback)
    combined = combined_costs(panels, spec, multiplier)
    amortize = float(spec["strategy"].get("cost_amortization_days", 1.0))
    threshold = 2.0 * float(spec["strategy"]["entry_cost_multiplier"]) * combined / amortize
    base = (panels.eligible.reindex_like(mean).fillna(False).to_numpy(bool)
            & mean.notna().to_numpy() & combined.notna().to_numpy())
    base_df = pd.DataFrame(base, index=mean.index, columns=mean.columns)
    median = mean.where(base_df).median(axis=1)
    score = mean.sub(median, axis=0)
    allowed = base.copy()
    if bool(spec["strategy"].get("positive_score_required", True)):
        allowed &= score.to_numpy() > 0.0
    if bool(spec["strategy"].get("absolute_threshold", True)):
        allowed &= mean.to_numpy() > threshold.to_numpy()
    days64 = mean.index.to_numpy(dtype="datetime64[ns]")
    last = pd.to_datetime(panels.last_valid.reindex(mean.columns), errors="coerce")
    lv = last.to_numpy(dtype="datetime64[ns]")
    has_last = ~np.isnat(lv)
    forced = np.zeros_like(allowed, dtype=bool)
    forced[:, has_last] = days64[:, None] >= lv[has_last][None, :]
    arr = score.to_numpy(dtype=float).copy()
    arr[~allowed | forced] = np.nan
    targets = {}
    cols = mean.columns.to_numpy()
    exit_rank = int(spec["strategy"].get("exit_rank", 0))
    rebalance_days = int(spec["strategy"].get("rebalance_days", 1))
    held: set[int] = set()
    for i, day in enumerate(mean.index):
        finite = np.flatnonzero(np.isfinite(arr[i]))
        if len(finite):
            order = finite[np.argsort(-arr[i, finite], kind="mergesort")]
            ranks = {int(j): n + 1 for n, j in enumerate(order)}
            if rebalance_days > 1:
                # Membership changes only on scheduled rebalance days. A pair
                # that ceases to be valid is still removed immediately.
                valid = {int(j) for j in finite}
                held &= valid
                if i % rebalance_days == 0:
                    held = {int(j) for j in order[:k]}
                chosen = sorted(held, key=lambda j: ranks.get(j, len(order) + 1))
            elif exit_rank > k and held:
                held = {j for j in held if ranks.get(j, exit_rank + 1) <= exit_rank}
                for j in order:
                    if len(held) >= k:
                        break
                    held.add(int(j))
                chosen = sorted(held, key=lambda j: ranks.get(j, exit_rank + 1))[:k]
            else:
                chosen = [int(j) for j in order[:k]]
                held = set(chosen)
            targets[day] = {str(cols[j]): 1.0 / k for j in chosen}
        else:
            held = set()
            targets[day] = {}
    return targets, mean, score


def evaluate_targets(panels: Panels, targets: dict, spec: dict, start: str | pd.Timestamp,
                     end: str | pd.Timestamp, multiplier: float = 1.0,
                     frames: PairFrames | None = None) -> dict:
    if frames is None:
        frames = pair_frames(panels, spec, multiplier)
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    days = panels.funding.index[(panels.funding.index >= a) & (panels.funding.index <= b)]
    cols = list(panels.funding.columns)
    R = frames.net_ret.reindex(index=days, columns=cols).copy()
    R[CASH] = float(spec["strategy"].get("cash_return", 0.0)) / PERIODS_PER_YEAR
    SC = frames.side_cost.reindex(index=days, columns=cols).copy()
    SC[CASH] = 0.0
    er = np.zeros(len(cols) + 1)
    tg = {d: targets.get(d, {}) for d in days}
    sim = LB.simulate(R, tg, SC, er, 0.0, band=float(spec["strategy"]["rebalance_band"]),
                      lag=0, cash=CASH, on_missing="cash")
    W = sim["weights"]
    held = W.shift(1).fillna(0.0).reindex(columns=cols).fillna(0.0)
    fc = frames.funding_component.reindex(index=days, columns=cols).fillna(0.0)
    ic = frames.internal_cost.reindex(index=days, columns=cols).fillna(0.0)
    net = frames.net_ret.reindex(index=days, columns=cols).fillna(0.0)
    funding_series = (held * fc).sum(axis=1)
    internal_series = (held * ic).sum(axis=1)
    contrib = held * net
    return {
        "daily": sim["daily"], "external_cost": sim["cost"], "internal_cost": internal_series,
        "total_cost": sim["cost"] + internal_series, "funding": funding_series,
        "turnover": sim["turnover"], "weights": W, "contrib": contrib,
        "pair_frames": frames,
    }


# ---------------------------------------------------------------------------
# metrics, validation and verdict


def sharpe365(r: pd.Series) -> float:
    r = r.dropna()
    sd = float(r.std())
    return float(r.mean() / sd * math.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 and sd > 0 else 0.0


def beta(r: pd.Series, b: pd.Series) -> float:
    d = pd.concat([r.rename("r"), b.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v > 0 else float("nan")


def worst_month(r: pd.Series) -> dict:
    if r.empty:
        return {"month": None, "return": float("nan")}
    m = (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0
    p = m.idxmin()
    return {"month": str(p), "return": float(m.loc[p])}


def concentration(contrib: pd.DataFrame) -> dict:
    total = contrib.sum().abs().sort_values(ascending=False)
    den = float(total.sum())
    return {
        "top1_abs_pl_share": float(total.head(1).sum() / den) if den > 0 else float("nan"),
        "top3_abs_pl_share": float(total.head(3).sum() / den) if den > 0 else float("nan"),
        "top5_abs_pl_share": float(total.head(5).sum() / den) if den > 0 else float("nan"),
        "top_pairs": {s: float(v) for s, v in total.head(5).items()},
    }


def benchmark_returns(panels: Panels) -> dict[str, pd.Series]:
    idx = panels.funding.index
    btc = panels.spot_ret["BTCUSDT"] if "BTCUSDT" in panels.spot_ret.columns else pd.Series(np.nan, index=idx)
    cols = [c for c in panels.spot_ret.columns if c != "BTCUSDT"]
    masked = panels.spot_ret[cols].where(panels.eligible[cols].fillna(False)) if cols else pd.DataFrame(index=idx)
    count = masked.notna().sum(axis=1) if cols else pd.Series(0, index=idx)
    alt = masked.mean(axis=1).where(count >= 5) if cols else pd.Series(np.nan, index=idx)
    return {"BTC": btc.reindex(idx), "ALT": alt.reindex(idx)}


def summarize(eval_result: dict, start: str | pd.Timestamp, end: str | pd.Timestamp,
              benches: dict[str, pd.Series]) -> dict:
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    r = eval_result["daily"].loc[a:b].dropna()
    if r.empty:
        return {"n_days": 0, "sharpe": 0.0, "ar": 0.0, "mdd": 0.0, "funding": 0.0, "costs": 0.0,
                "funding_to_costs": float("nan"), "beta_btc": float("nan"), "beta_alt": float("nan")}
    eq = (1.0 + r).cumprod()
    funding = float(eval_result["funding"].loc[a:b].sum())
    costs = float(eval_result["total_cost"].loc[a:b].sum())
    cont = eval_result["contrib"].loc[a:b]
    out = {
        "n_days": len(r),
        "start": str(r.index[0].date()), "end": str(r.index[-1].date()),
        "ar": float(eq.iloc[-1] ** (PERIODS_PER_YEAR / len(r)) - 1.0),
        "total": float(eq.iloc[-1] - 1.0),
        "sharpe": sharpe365(r),
        "mdd": float((eq / eq.cummax() - 1.0).min()),
        "funding": funding,
        "costs": costs,
        "funding_to_costs": funding / costs if costs > 0 else float("nan"),
        "beta_btc": beta(r, benches["BTC"]),
        "beta_alt": beta(r, benches["ALT"]),
        "worst_month": worst_month(r),
        "turnover_ann": float(eval_result["turnover"].loc[a:b].mean() * PERIODS_PER_YEAR),
        "time_in_market": float((eval_result["weights"].loc[a:b].drop(columns=[CASH], errors="ignore").sum(axis=1) > 0).mean()),
        **concentration(cont),
    }
    return out


def choose_lookback(results: dict[int, dict], spec: dict) -> int:
    default = int(spec["strategy"]["selection"]["default_lookback"])
    valid = {l: r for l, r in results.items() if r.get("n_days", 0) > 0}
    if not valid:
        return default
    def key(item: tuple[int, dict]) -> tuple[float, float, float]:
        l, r = item
        return (-float(r.get("sharpe", 0.0)), float(r.get("turnover_ann", 0.0)), -float(l))
    return min(valid.items(), key=key)[0]


def year_window(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")


def run_validation(panels: Panels, spec: dict, multiplier: float = 1.0) -> dict:
    years = [int(y) for y in spec["windows"]["dev_years"]]
    lookbacks = [int(x) for x in spec["strategy"]["lookbacks"]]
    benches = benchmark_returns(panels)
    target_cache, eval_cache = {}, {}
    frames = pair_frames(panels, spec, multiplier)
    for L in lookbacks:
        target_cache[L] = carry_targets(panels, L, spec, multiplier)[0]
    def eval_L(L: int, a: pd.Timestamp, b: pd.Timestamp) -> dict:
        key = (L, str(a.date()), str(b.date()))
        if key not in eval_cache:
            eval_cache[key] = evaluate_targets(panels, target_cache[L], spec, a, b, multiplier, frames)
        return eval_cache[key]
    choices = {years[0]: int(spec["strategy"]["selection"]["default_lookback"])}
    calibration = {}
    for y in years[1:]:
        a, _ = year_window(years[0])
        _, b = year_window(y - 1)
        res = {L: summarize(eval_L(L, a, b), a, b, benches) for L in lookbacks}
        calibration[str(y)] = res
        choices[y] = choose_lookback(res, spec)
    mixed_targets = {}
    for y in years:
        a, b = year_window(y)
        ty = target_cache[choices[y]]
        mixed_targets.update({d: v for d, v in ty.items() if a <= d <= b})
    dev_start, dev_end = year_window(years[0])[0], year_window(years[-1])[1]
    dev_eval = evaluate_targets(panels, mixed_targets, spec, dev_start, dev_end, multiplier, frames)
    dev_years = {}
    for y in years:
        a, b = year_window(y)
        dev_years[str(y)] = summarize(dev_eval, a, b, benches)
    dev_all = summarize(dev_eval, dev_start, dev_end, benches)
    ex_start = year_window(years[1])[0] if len(years) > 1 else dev_start
    dev_ex_first = summarize(dev_eval, ex_start, dev_end, benches)
    full_dev_res = {L: summarize(eval_L(L, dev_start, dev_end), dev_start, dev_end, benches) for L in lookbacks}
    holdout_L = choose_lookback(full_dev_res, spec)
    holdout_start = pd.Timestamp(spec["windows"]["holdout_start"])
    data_end = panels.funding.index.max()
    holdout_eval = evaluate_targets(panels, target_cache[holdout_L], spec, holdout_start, data_end,
                                    multiplier, frames)
    holdout = summarize(holdout_eval, holdout_start, data_end, benches)
    return {
        "cost_multiplier": multiplier, "choices": choices, "holdout_lookback": holdout_L,
        "calibration": calibration, "full_dev_candidates": full_dev_res,
        "dev_eval": dev_eval, "dev_years": dev_years, "dev": dev_all, "dev_ex_first_year": dev_ex_first,
        "holdout_eval": holdout_eval, "holdout": holdout, "benchmarks": benches,
        "targets": dict(target_cache), "mixed_targets": mixed_targets,
        "data_start": str(dev_start.date()), "data_end": str(data_end.date()),
    }


def concat_eval_series(parts: list[dict], field: str) -> pd.Series:
    s = pd.concat([p[field] for p in parts]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def concat_eval_contrib(parts: list[dict]) -> pd.DataFrame:
    x = pd.concat([p["contrib"] for p in parts]).sort_index()
    return x[~x.index.duplicated(keep="last")]


def combined_summary(dev_eval: dict, holdout_eval: dict, benches: dict[str, pd.Series]) -> dict:
    ev = {
        "daily": concat_eval_series([dev_eval, holdout_eval], "daily"),
        "funding": concat_eval_series([dev_eval, holdout_eval], "funding"),
        "total_cost": concat_eval_series([dev_eval, holdout_eval], "total_cost"),
        "turnover": concat_eval_series([dev_eval, holdout_eval], "turnover"),
        "weights": pd.concat([dev_eval["weights"], holdout_eval["weights"]]).sort_index(),
        "contrib": concat_eval_contrib([dev_eval, holdout_eval]),
    }
    ev["weights"] = ev["weights"][~ev["weights"].index.duplicated(keep="last")]
    idx = ev["daily"].index
    return summarize(ev, idx.min(), idx.max(), benches) if len(idx) else {}


def judge(result_base: dict, result_2x: dict, spec: dict) -> dict:
    k = spec["kill"]
    kills = []
    neg = sum(1 for x in result_base["dev_years"].values() if x.get("sharpe", 0.0) < 0.0)
    if result_base["dev"].get("sharpe", 0.0) < float(k["dev_sharpe"]):
        kills.append("dev walk-forward net Sharpe < 0.5")
    if neg > int(k["max_negative_dev_years"]):
        kills.append("net Sharpe negative in at least 2 of 4 dev years")
    if result_base["dev_ex_first_year"].get("sharpe", 0.0) < float(k["dev_sharpe"]):
        kills.append("dev net Sharpe excluding 2021 < 0.5")
    cb = combined_summary(result_base["dev_eval"], result_base["holdout_eval"], result_base["benchmarks"])
    c2 = combined_summary(result_2x["dev_eval"], result_2x["holdout_eval"], result_2x["benchmarks"])
    for label, comb in (("base", cb), ("2x", c2)):
        ratio = comb.get("funding_to_costs", float("nan"))
        if not np.isfinite(ratio) or ratio < float(k["funding_to_costs"]):
            kills.append(f"funding captured < 1.5x costs paid at {label} costs")
    for name, val in (("BTC", cb.get("beta_btc", float("nan"))), ("alt", cb.get("beta_alt", float("nan")))):
        if not np.isfinite(val):
            kills.append(f"beta unavailable against {name}")
        elif abs(val) > float(k["beta_cap"]):
            kills.append(f"|beta| > 0.2 against {name}")
    hs = float(result_base["holdout"].get("sharpe", 0.0))
    if hs <= float(k["holdout_sharpe"]):
        kills.append("hold-out net Sharpe <= 0")
    weak = hs > float(k["holdout_sharpe"]) and hs < float(k["holdout_flag_sharpe"])
    return {"verdict": "KILL" if kills else "PASS", "rules": kills,
            "holdout_weak_flag": bool(weak), "combined_base": cb, "combined_2x": c2}


# ---------------------------------------------------------------------------
# stress, trial accounting and reports


def stress_intraday(eval_result: dict, spec: dict, multiplier: float = 1.0) -> dict:
    W = eval_result["weights"].drop(columns=[CASH], errors="ignore")
    gross = W.sum(axis=1)
    nonzero = W[gross > 0]
    if nonzero.empty:
        return {"status": "no_position", "liquidated": False}
    day = nonzero.index[-1]
    sym = str(nonzero.iloc[-1].idxmax())
    w = float(nonzero.iloc[-1].max())
    lev = float(spec["strategy"]["leverage"])
    x = float(spec["stress"]["move"])
    mmr = float(spec["stress"]["maintenance_margin_rate"])
    liq_move = (1.0 / lev - mmr) / (1.0 + mmr)
    liquidated = bool(x >= liq_move)
    notional_frac = w * lev / (lev + 1.0)
    margin_frac = w / (lev + 1.0)
    frames = eval_result["pair_frames"]
    side = float(frames.side_cost.loc[day, sym]) if sym in frames.side_cost.columns and day in frames.side_cost.index else 0.0
    friction = w * side
    margin_at_risk = margin_frac if liquidated else 0.0
    operational_loss = margin_at_risk + friction
    return {
        "status": "ok", "day": str(day.date()), "symbol": sym, "weight": w,
        "move": x, "leverage": lev, "maintenance_margin_rate": mmr,
        "estimated_liquidation_move": float(liq_move), "liquidated": liquidated,
        "notional_frac_book": notional_frac, "isolated_margin_frac_book": margin_frac,
        "isolated_margin_at_risk_frac_book": margin_at_risk,
        "short_leg_loss_before_hedge_frac_book": notional_frac * x,
        "spot_leg_gain_before_friction_frac_book": notional_frac * x,
        "same_price_directional_pnl_frac_book": 0.0,
        "estimated_close_friction_frac_book": friction,
        "operational_loss_frac_book": operational_loss,
        "cost_multiplier": multiplier,
    }


def git_sha(repo: Path) -> str:
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                       check=False)
    return p.stdout.strip() if p.returncode == 0 else ""


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for ln in path.read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                rows.append({"_raw": ln})
    return rows


def write_trial_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def trial_rows(spec: dict, stage: str, candidates: dict[str, dict], repo: Path,
               fresh_window: bool = False) -> list[dict]:
    ts = pd.Timestamp.now().isoformat()
    return [{
        "ts": ts, "market": "crypto", "git_sha": git_sha(repo), "spec": spec["spec_tag"],
        "stage": stage, "candidate": f"phase20:{name}", "re_viewed_holdout": False,
        "fresh_window": fresh_window, "ar": m.get("ar"), "sharpe": m.get("sharpe"),
        "mdd": m.get("mdd"), "n_days": m.get("n_days"), "n_trials": None,
    } for name, m in candidates.items()]


def append_scored_trials(path: Path, spec: dict, stage: str, candidates: dict[str, dict],
                         repo: Path, fresh_window: bool = False) -> int:
    prior_logged = max([int(r.get("n_trials") or 0) for r in read_jsonl(path)] or [0])
    prior = max(int(spec.get("prior_trials", 0)), prior_logged)
    n = prior + len(candidates)
    rows = trial_rows(spec, stage, candidates, repo, fresh_window)
    for r in rows:
        r["n_trials"] = n
    write_trial_rows(path, rows)
    return n


def pct(x: float) -> str:
    return "NA" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def num(x: float) -> str:
    return "NA" if x is None or not np.isfinite(x) else f"{x:.2f}"


def window_table(rows: dict[str, dict]) -> str:
    cols = ["window", "net Sharpe", "funding captured", "costs paid", "funding/costs", "beta BTC", "beta alt",
            "worst month", "turnover/yr", "top1", "top3", "top5", "time in market"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, m in rows.items():
        wm = m.get("worst_month", {})
        lines.append("| " + " | ".join([
            str(name), num(m.get("sharpe", 0.0)), pct(m.get("funding", float("nan"))),
            pct(m.get("costs", float("nan"))), num(m.get("funding_to_costs", float("nan"))),
            num(m.get("beta_btc", float("nan"))), num(m.get("beta_alt", float("nan"))),
            f"{wm.get('month')} ({pct(wm.get('return', float('nan')))})",
            pct(m.get("turnover_ann", float("nan"))), pct(m.get("top1_abs_pl_share", float("nan"))),
            pct(m.get("top3_abs_pl_share", float("nan"))), pct(m.get("top5_abs_pl_share", float("nan"))),
            pct(m.get("time_in_market", float("nan"))),
        ]) + " |")
    return "\n".join(lines)


def stress_lines(stress: dict) -> list[str]:
    if stress.get("status") != "ok":
        return ["No non-flat holdout position was available for the intraday stress."]
    return [
        (f"Latest largest held pair: `{stress['symbol']}` on {stress['day']} "
         f"({pct(stress.get('weight', 0.0))} of book capital)."),
        (f"Estimated 3x isolated liquidation move: {pct(stress.get('estimated_liquidation_move', float('nan')))}; "
         f"the +50% move is {'liquidating' if stress.get('liquidated') else 'not liquidating'} "
         "under the fixed maintenance-margin approximation."),
        (f"Isolated margin at risk: {pct(stress.get('isolated_margin_at_risk_frac_book', 0.0))} of book; "
         f"forced-close friction: {pct(stress.get('estimated_close_friction_frac_book', 0.0))}; "
         f"operational-loss total: {pct(stress.get('operational_loss_frac_book', 0.0))}."),
        (f"The unhedged short-leg loss before the spot offset would be "
         f"{pct(stress.get('short_leg_loss_before_hedge_frac_book', 0.0))}; the simultaneous same-size "
         f"spot move offsets it before friction, so same-price directional P&L is "
         f"{pct(stress.get('same_price_directional_pnl_frac_book', 0.0))}."),
    ]


def render_report(output: dict) -> str:
    base, stress2 = output["base"], output["stress_2x"]
    verdict = output["verdict"]
    rows = {**{f"dev {y}": m for y, m in base["dev_years"].items()}, "holdout": base["holdout"]}
    stress = output["stress_intraday"]
    lines = [
        "## Results",
        "",
        f"Data end: **{output['data_end']}**. Coverage: "
        + json.dumps(output.get("data_coverage", {}), default=str)
        + ". Base-cost dev lookbacks by year: "
        + ", ".join(f"{y}=L{L}" for y, L in base["choices"].items())
        + f"; holdout L={base['holdout_lookback']}.",
        "",
        "### Main table",
        "",
        window_table(rows),
        "",
        ("Combined dev+holdout diagnostics used by the kill rules: "
         f"base funding/costs {num(verdict.get('combined_base', {}).get('funding_to_costs', float('nan')))}, "
         f"2x funding/costs {num(verdict.get('combined_2x', {}).get('funding_to_costs', float('nan')))}, "
         f"beta BTC {num(verdict.get('combined_base', {}).get('beta_btc', float('nan')))}, "
         f"beta alt {num(verdict.get('combined_base', {}).get('beta_alt', float('nan')))}."),
        "",
        "### Cost stress (2x costs)",
        "",
        window_table({**{f"dev {y}": m for y, m in stress2["dev_years"].items()}, "holdout": stress2["holdout"]}),
        "",
        "### +50% intraday stress",
        "",
        *stress_lines(stress),
        "",
        "### Verdict",
        "",
        f"**{verdict['verdict']}**" + (": " + "; ".join(verdict["rules"]) if verdict["rules"] else "."),
        "",
    ]
    if verdict.get("holdout_weak_flag"):
        lines += ["Flag: hold-out net Sharpe is positive but below 0.3.", ""]
    return "\n".join(lines)


def write_report(output: dict, doc_path: Path, report_path: Path) -> None:
    text = render_report(output)
    old = doc_path.read_text() if doc_path.exists() else ""
    marker = "## Results"
    head = old.split(marker)[0] if marker in old else old.rstrip() + "\n\n"
    doc_path.write_text(head + text)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)


def serialise_run(run: dict) -> dict:
    skip = {"dev_eval", "holdout_eval", "benchmarks", "targets", "mixed_targets"}
    return {k: v for k, v in run.items() if k not in skip}
