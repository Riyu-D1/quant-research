"""Phase-14 cross-sectional feature builders (days x symbols panels).

Every panel is causal: row t uses closes/opens/volumes up to and
including day t (the decision close); the simulator fills at the next
open. Prices are the dump's dividend- and split-adjusted bars, which is
fine for returns. Market cap is the one exception: it must use the raw
close and split-consistent share counts (`pit_price`, `pit_cap`), never
the adjusted close (phase 13: adjusted closes divide past prices by later
splits, which makes future splitters look small and cheap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research import fundamentals as F

ET = "America/New_York"


# ---------------------------------------------------------------------------
# price / volume


def ret(close: pd.DataFrame, n: int, skip: int = 0) -> pd.DataFrame:
    """Return from close t-n to close t-skip."""
    return close.shift(skip) / close.shift(n) - 1.0


def vol(close: pd.DataFrame, win: int) -> pd.DataFrame:
    return close.pct_change(fill_method=None).rolling(win, min_periods=int(win * 0.8)).std()


def beta(close: pd.DataFrame, mkt: pd.Series, win: int) -> pd.DataFrame:
    r = close.pct_change(fill_method=None)
    m = mkt.reindex(close.index).pct_change(fill_method=None)
    mp = int(win * 0.8)
    cov = r.mul(m, axis=0).rolling(win, min_periods=mp).mean() \
        - r.rolling(win, min_periods=mp).mean().mul(m.rolling(win, min_periods=mp).mean(), axis=0)
    return cov.div(m.rolling(win, min_periods=mp).var(ddof=0), axis=0)


def max_ret(close: pd.DataFrame, win: int = 21, k: int = 5) -> pd.DataFrame:
    """Mean of the k largest daily returns over the last `win` days
    (Bali, Cakici & Whitelaw 2011)."""
    r = close.pct_change(fill_method=None)
    out = np.full(r.shape, np.nan)
    a = r.values
    for t in range(win, len(r)):
        w = a[t - win + 1:t + 1]
        ok = np.isfinite(w).sum(axis=0) >= int(win * 0.8)
        top = -np.sort(-np.nan_to_num(w, nan=-np.inf), axis=0)[:k]
        out[t] = np.where(ok, top.mean(axis=0), np.nan)
    return pd.DataFrame(out, index=r.index, columns=r.columns)


def hi52(close: pd.DataFrame, win: int = 252) -> pd.DataFrame:
    """Close / highest close of the last `win` days (George & Hwang 2004)."""
    return close / close.rolling(win, min_periods=int(win * 0.8)).max()


def overnight(open_: pd.DataFrame, close: pd.DataFrame, win: int) -> pd.DataFrame:
    """Sum of log(open_t / close_t-1) over the last `win` days."""
    x = np.log(open_ / close.shift(1))
    return x.rolling(win, min_periods=int(win * 0.8)).sum()


def intraday(open_: pd.DataFrame, close: pd.DataFrame, win: int) -> pd.DataFrame:
    """Sum of log(close_t / open_t) over the last `win` days."""
    x = np.log(close / open_)
    return x.rolling(win, min_periods=int(win * 0.8)).sum()


def dvol_shock(close: pd.DataFrame, volume: pd.DataFrame, short: int = 5,
               long: int = 63) -> pd.DataFrame:
    """log(mean dollar volume, last `short` days / last `long` days)
    (Gervais, Kaniel & Mingelgrin 2001)."""
    dv = (close * volume).where(volume > 0)
    return np.log(dv.rolling(short, min_periods=short).mean()
                  / dv.rolling(long, min_periods=int(long * 0.8)).mean())


def group_demean(x: pd.DataFrame, group_of: dict[str, str]) -> pd.DataFrame:
    """x minus the same-day median of its group (sector); names without a
    group keep NaN."""
    g = pd.Series({c: group_of.get(c) for c in x.columns})
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for _, cols in g.dropna().groupby(g.dropna()):
        sub = x[list(cols.index)]
        out[list(cols.index)] = sub.sub(sub.median(axis=1), axis=0)
    return out


# ---------------------------------------------------------------------------
# point-in-time market cap


def pit_price(adj_close: pd.Series, factor: pd.Series, **split_kw) -> tuple[np.ndarray, np.ndarray]:
    """(raw close x K, K): the split-consistent price and the cumulative
    split index K read from the dump's factor (adjusted / raw close).
    K at day t uses factor values up to t only (F.split_index)."""
    f = factor.ffill().bfill()
    K = F.split_index(f.values, **split_kw)
    return adj_close.values / f.fillna(1.0).values * K, K


def pit_cap(adj_close: pd.Series, factor: pd.Series, shares: pd.DataFrame | None,
            days: pd.DatetimeIndex, **split_kw) -> np.ndarray:
    """Market cap on each day = shares visible (filed < d) in first-day
    units x raw close x K(d). Only splits between the share count's
    period end and d enter, so this is point in time; the adjusted close
    is never multiplied by a share count."""
    price, K = pit_price(adj_close, factor, **split_kw)
    sh = F.split_adjust_shares(shares, days, K)
    return F.shares_visible(sh, days) * price


# ---------------------------------------------------------------------------
# earnings announcement return (EAR) from 8-K Item 2.02 acceptance times


def announcement_day(accepted_utc: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """Trading day on which an 8-K's news first reaches the market:
    accepted before 16:00 ET on a trading day -> that day; at or after
    16:00 ET, or on a non-trading day -> the next trading day."""
    t = pd.to_datetime(accepted_utc, utc=True).dt.tz_convert(ET)
    day = t.dt.tz_localize(None).dt.normalize()
    after = (t.dt.hour >= 16).values
    c = cal.values.astype("datetime64[D]")
    d = day.values.astype("datetime64[D]")
    pos = np.searchsorted(c, d, side="left")
    same = (pos < len(c)) & (c[np.clip(pos, 0, len(c) - 1)] == d)
    pos = np.where(same & after, pos + 1, pos)
    out = pd.Series(pd.NaT, index=accepted_utc.index, dtype="datetime64[ns]")
    ok = pos < len(c)
    out[ok] = cal[pos[ok]]
    return out


def ear_panel(events: dict[str, pd.DatetimeIndex], close: pd.DataFrame,
              mkt: pd.Series, max_age: int) -> pd.DataFrame:
    """EAR = stock return minus market return from close(day0-1) to
    close(day0+1) (Brandt et al. 2008). It is known at the close of
    day0+1 and is carried for `max_age` trading days after that; a newer
    announcement replaces it."""
    days = close.index
    m = mkt.reindex(days).values
    out = pd.DataFrame(np.nan, index=days, columns=close.columns)
    for s, d0s in events.items():
        if s not in close.columns:
            continue
        c = close[s].values
        col = out.columns.get_loc(s)
        for i in sorted(set(days.get_indexer(pd.DatetimeIndex(d0s)))):
            if i < 1 or i + 1 >= len(days):
                continue
            e = c[i + 1] / c[i - 1] - m[i + 1] / m[i - 1]
            if np.isfinite(e):
                out.iloc[i + 1:i + 2 + max_age, col] = e
    return out
