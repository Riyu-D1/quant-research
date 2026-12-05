from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from quant_research import attribution as AT
from quant_research import webdata


class BenchmarkUnavailable(RuntimeError):
    pass


def ken_french_market(content: bytes) -> pd.Series:
    """Ken French daily US market total return (Mkt-RF + RF)."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
        text = zf.read(zf.namelist()[0]).decode("latin-1")
        df = AT.parse_french_csv(text)
        out = (df["Mkt-RF"] + df["RF"]).dropna()
    except (KeyError, ValueError, zipfile.BadZipFile, IndexError) as exc:
        raise BenchmarkUnavailable("The market benchmark file could not be read.") from exc
    out.name = "benchmark"
    return out.sort_index()


def fetch_market_returns(cfg: dict, cache_dir: Path | None = None,
                         offline: dict | None = None) -> pd.Series:
    """Fetch the free benchmark with robots.txt checks and an on-disk cache.

    `offline` is a test fixture mapping URLs to response bodies; when it is
    supplied no network call is made.
    """
    b = cfg["benchmark"]
    cache = cache_dir
    if cache is None and offline is None:
        cache = Path.home() / ".cache" / "quant-research-checker"
    fetcher = webdata.Fetcher(
        {"user_agent": b["user_agent"], "min_interval_s": {"default": float(b["min_interval_s"])},
         "cache_ttl_min": float(b["cache_ttl_hours"]) * 60.0},
        cache_dir=cache, offline=offline,
    )
    try:
        response = fetcher.get(b["url"], ttl_s=float(b["cache_ttl_hours"]) * 3600.0)
    except (webdata.Blocked, requests.HTTPError, requests.RequestException) as exc:
        raise BenchmarkUnavailable(str(exc)) from exc
    return ken_french_market(response.content)


def align_benchmark(returns: pd.Series, benchmark: pd.Series, min_overlap: int) -> tuple[pd.Series | None, dict]:
    both = pd.concat([returns.rename("strategy"), benchmark.rename("benchmark")], axis=1, join="inner").dropna()
    info = {"overlap_days": len(both), "coverage": float(len(both) / max(len(returns), 1))}
    if len(both) < min_overlap:
        return None, info
    return both["benchmark"].sort_index(), info
