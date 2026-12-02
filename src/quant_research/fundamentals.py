"""Phase-4 value/quality factors from SEC XBRL companyfacts (free, no key).

Same endpoint already used for shares-outstanding in Phase 3
(data.sec.gov/api/xbrl/companyfacts/CIK{n}.json); this pulls a tiny tag set
and keeps every fact's `filed` date so the features are point-in-time —
a value at day D is the latest fact whose `filed` is strictly before D.

Factors (per symbol, per day):
    vq_bm   book equity / market cap          (value: B/M)
    vq_ep   net income TTM / market cap       (value: E/P)
    vq_roe  net income TTM / book equity      (quality: ROE)

market cap = latest-filed shares outstanding (Phase-3 shares_out table)
            x close. Quarterly tags are selected by period length (~90d);
TTM = sum of the last 4 quarterly facts visible at D.

Versioning is point-in-time per period end: at day D each period end
contributes its latest `filed` < D version. (Earlier code deduped on the
whole frame first, so a post-D amendment both overwrote the visible
value AND made the period invisible until the amendment's filed date —
the phase-8 truncation audit caught it: 7,361 versioned cells.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# first tag found wins (XBRL tag names drifted across taxonomies)
BOOK_TAGS = ["StockholdersEquity",
             "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
             "CommonStockholdersEquity"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss"]
REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues", "SalesRevenueNet"]
MAX_QUARTER_DAYS = 130          # ~90d periods; tolerates 53-week years
VQ_GROUPS = (("book", BOOK_TAGS), ("ni", NI_TAGS), ("rev", REV_TAGS))
# phase 11 value/quality tilt (EBIT/TEV, gross profitability, ROA)
QV_GROUPS = (("ebit", ["OperatingIncomeLoss"]),
             ("assets", ["Assets"]),
             ("cash", ["CashAndCashEquivalentsAtCarryingValue",
                       "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]),
             ("debt", ["LongTermDebt", "LongTermDebtNoncurrent"]),
             ("gp", ["GrossProfit"]),
             ("cogs", ["CostOfRevenue", "CostOfGoodsAndServicesSold"]))


def parse_companyfacts(payload: dict, groups=VQ_GROUPS) -> pd.DataFrame:
    """companyfacts JSON -> tidy rows (tag, end, start, filed, val, fp, form).

    Only us-gaap facts for the declared tag set, USD/share units only."""
    gaap = payload.get("facts", {}).get("us-gaap", {})
    rows = []
    for group, tags in groups:
        for tag in tags:
            fact = gaap.get(tag)
            if not fact:
                continue
            for unit, vals in fact.get("units", {}).items():
                for v in vals:
                    rows.append({"group": group, "tag": tag, "unit": unit,
                                 "start": v.get("start"), "end": v.get("end"),
                                 "filed": v.get("filed"), "fy": v.get("fy"),
                                 "fp": v.get("fp"), "form": v.get("form"),
                                 "val": v.get("val")})
            break          # first available tag in the preference list
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna(subset=["end", "filed", "val"])


def _latest_point(facts: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """Latest `val` visible at day D (point facts: book equity).

    PIT per period end: each `end` contributes its latest `filed` < D
    version; the score sees the most recent end with a visible version."""
    d64 = days.values.astype("datetime64[D]")
    out = np.full(len(days), np.nan)
    for _end, g in facts.sort_values(["end", "filed"]).groupby("end"):
        filed = g["filed"].values.astype("datetime64[D]")
        vals = g["val"].values.astype(float)
        pos = np.searchsorted(filed, d64, side="left") - 1   # filed < D
        v = np.where(pos >= 0,
                     vals[np.clip(pos, 0, len(vals) - 1)], np.nan)
        out = np.where(pos >= 0, v, out)      # ascending end: later wins
    return out


def _quarter_matrix(facts: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray | None:
    """day x quarter-end matrix of the quarterly (period <= MAX_QUARTER_DAYS)
    facts visible at day D, ends ascending; each end holds its latest
    `filed` < D version (PIT per end). None when there are no such facts."""
    if facts.empty:
        return None
    f = facts.copy()
    span = (f["end"] - f["start"]).dt.days
    f = f[span <= MAX_QUARTER_DAYS].sort_values(["end", "filed"])
    if f.empty:
        return None
    d64 = days.values.astype("datetime64[D]")
    cols = []
    for _end, g in f.groupby("end"):          # ascending end order
        filed = g["filed"].values.astype("datetime64[D]")
        vals = g["val"].values.astype(float)
        pos = np.searchsorted(filed, d64, side="left") - 1
        cols.append(np.where(pos >= 0,
                             vals[np.clip(pos, 0, len(vals) - 1)], np.nan))
    return np.array(cols).T


def _ttm(facts: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """Trailing-twelve-month sum of quarterly facts visible at day D.

    Quarterly = period length <= MAX_QUARTER_DAYS. Each period end
    contributes its latest `filed` < D version (PIT per end); the TTM is
    the sum of the 4 most recent ends with a visible version."""
    M = _quarter_matrix(facts, days)
    out = np.full(len(days), np.nan)
    if M is None:
        return out
    for i in range(len(days)):
        v = M[i][np.isfinite(M[i])]
        if len(v) >= 4:
            out[i] = v[-4:].sum()
        elif len(v) >= 2:
            # partial window: scale only when at least 2 quarters known
            out[i] = v.sum() * 4.0 / len(v)
    return out


def vq_mcap(shares: pd.DataFrame | None, close: np.ndarray,
            days: pd.DatetimeIndex) -> np.ndarray:
    """Latest-filed (filed < D) shares outstanding x close."""
    if shares is None or shares.empty:
        return np.full(len(days), np.nan)
    sh = shares.dropna(subset=["filed", "shares"]).sort_values("filed")
    filed = sh["filed"].values.astype("datetime64[D]")
    vals = sh["shares"].values.astype(float)
    d64 = days.values.astype("datetime64[D]")
    pos = np.searchsorted(filed, d64, side="left") - 1      # filed < D
    so = np.where(pos >= 0, vals[np.clip(pos, 0, len(vals) - 1)], np.nan)
    return pd.Series(so).ffill().values * close


def vq_features(facts: pd.DataFrame, shares: pd.DataFrame | None,
                close: np.ndarray, days: pd.DatetimeIndex) -> dict:
    """One symbol -> {vq_bm, vq_ep, vq_roe} arrays on `days`.

    facts: parse_companyfacts output. shares: (filed, shares) rows (Phase-3
    shares_out schema). close: adjusted close aligned to `days`."""
    out = {c: np.full(len(days), np.nan) for c in ("vq_bm", "vq_ep", "vq_roe")}
    if facts.empty:
        return out
    book = _latest_point(facts[facts["group"] == "book"], days)
    ni = _ttm(facts[facts["group"] == "ni"], days)
    mcap = vq_mcap(shares, close, days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vq_bm"] = book / mcap
        out["vq_ep"] = ni / mcap
        out["vq_roe"] = ni / np.where(np.abs(book) > 0, book, np.nan)
    return out


def shares_visible(shares: pd.DataFrame | None,
                    days: pd.DatetimeIndex) -> np.ndarray:
    """Latest-filed shares outstanding visible at each day (filed < D)."""
    if shares is None or shares.empty:
        return np.full(len(days), np.nan)
    sh = shares.dropna(subset=["filed", "shares"]).sort_values("filed")
    filed = sh["filed"].values.astype("datetime64[D]")
    vals = sh["shares"].values.astype(float)
    d64 = days.values.astype("datetime64[D]")
    pos = np.searchsorted(filed, d64, side="left") - 1      # filed < D
    return pd.Series(np.where(pos >= 0,
                              vals[np.clip(pos, 0, len(vals) - 1)],
                              np.nan)).ffill().values


def qv_inputs(facts: pd.DataFrame, shares: pd.DataFrame | None,
              days: pd.DatetimeIndex) -> dict:
    """Point-in-time inputs behind the phase-11 QV ratios.

    The daily paper book stores these slowly-moving filing inputs in its
    snapshot and combines them with the signal day's close, so EBIT/TEV
    uses a current market cap rather than a price frozen at snapshot build
    time. Same visibility rule as qv_features: facts filed strictly
    before D only."""
    nan = np.full(len(days), np.nan)
    out = {k: nan.copy() for k in
           ("ebit", "assets", "cash", "debt", "gp", "ni", "shares")}
    if facts.empty:
        return out
    g = {k: facts[facts["group"] == k] for k in
         ("ebit", "assets", "cash", "debt", "gp", "cogs", "rev", "ni")}
    gp = _ttm(g["gp"], days)
    gp = np.where(np.isfinite(gp), gp,
                  _ttm(g["rev"], days) - _ttm(g["cogs"], days))
    out.update({
        "ebit": _ttm(g["ebit"], days),
        "assets": _latest_point(g["assets"], days),
        "cash": _latest_point(g["cash"], days),
        "debt": _latest_point(g["debt"], days),
        "gp": gp,
        "ni": _ttm(g["ni"], days),
        "shares": shares_visible(shares, days)})
    return out


def qv_features(facts: pd.DataFrame, shares: pd.DataFrame | None,
                close: np.ndarray, days: pd.DatetimeIndex) -> dict:
    """One symbol -> {ebit_tev, gpa, roa} arrays on `days` (phase-11 tilt).

    ebit_tev  operating income TTM / (market cap + long-term debt - cash);
              NaN unless TEV > 0                    (Gray & Carlisle value)
    gpa       gross profit TTM / total assets        (Novy-Marx 2013); gross
              profit = GrossProfit, else revenue - cost of revenue
    roa       net income TTM / total assets
    Same PIT rule as vq_features: only facts filed strictly before D."""
    nan = np.full(len(days), np.nan)
    out = {"ebit_tev": nan.copy(), "gpa": nan.copy(), "roa": nan.copy()}
    inp = qv_inputs(facts, shares, days)
    assets = np.where(inp["assets"] > 0, inp["assets"], np.nan)
    mcap = inp["shares"] * close
    tev = mcap + np.nan_to_num(inp["debt"]) - np.nan_to_num(inp["cash"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ebit_tev"] = inp["ebit"] / np.where(tev > 0, tev, np.nan)
        out["gpa"] = inp["gp"] / assets
        out["roa"] = inp["ni"] / assets
    return out


def net_issuance(shares: pd.DataFrame, lag: int = 252,
                 band: tuple[float, float] = (0.75, 4 / 3)) -> pd.DataFrame:
    """log(shares_t / shares_{t-lag}) on a days x symbols panel of visible
    (filed < D) shares outstanding — Pontiff & Woodgate (2008) net share
    issuance; buybacks are negative. dei share counts are not split-
    adjusted, so a ratio outside `band` (a 3:2 or larger split, a reverse
    split, or a share-count error) is set to NaN rather than read as
    issuance."""
    ratio = shares / shares.shift(lag)
    return np.log(ratio.where((ratio >= band[0]) & (ratio <= band[1])))


# ---------------------------------------------------------------------------
# phase 13: point-in-time market cap + extra quality legs


def split_index(factor: np.ndarray, jump: float = 1.25, max_den: int = 4,
                tol: float = 0.01) -> np.ndarray:
    """Cumulative split index K (1 on the first day, x k on a k-for-1
    split) from a qlib factor series (adjusted / raw close).

    The dump's factor is scaled by every later split and dividend, so a
    split shows up as a day-on-day factor ratio r = k. Dividends move it
    by a fraction of a percent. A day counts as a split when r > jump or
    r < 1/jump and r (or 1/r for a reverse split) is within `tol` of a
    ratio p/q with q <= max_den; other large jumps (spin-offs, bad prints)
    are ignored. K at day t uses factor values up to t only."""
    f = pd.Series(np.asarray(factor, dtype=float)).ffill().bfill().values
    if not np.isfinite(f).any():
        return np.ones(len(f))
    r = np.r_[1.0, f[1:] / f[:-1]]
    mult = np.ones(len(f))
    for i in np.flatnonzero((r > jump) | (r < 1 / jump)):
        x = r[i] if r[i] > 1 else 1 / r[i]
        if any(abs(x * q - round(x * q)) <= tol * x * q for q in range(1, max_den + 1)):
            mult[i] = r[i]
    return np.cumprod(mult)


def split_adjust_shares(shares: pd.DataFrame | None, days: pd.DatetimeIndex,
                        K: np.ndarray) -> pd.DataFrame | None:
    """Share counts in first-day share units: shares / K(end), K read at
    the last day <= the count's period end (K = 1 before the first day).
    Times raw_close x K(d) this gives the market cap at d using only the
    splits in (end, d] — point in time."""
    if shares is None or shares.empty:
        return shares
    end = pd.to_datetime(shares["end"]).values.astype("datetime64[D]")
    pos = np.searchsorted(days.values.astype("datetime64[D]"), end, side="right") - 1
    return shares.assign(shares=shares["shares"].values / K[np.clip(pos, 0, None)])


def merge_tags(facts: pd.DataFrame, order: dict[str, list[str]]) -> pd.DataFrame:
    """Keep, per (group, start, end) period, only the rows of the
    highest-priority tag in `order[group]` — several tags merged per period
    instead of parse_companyfacts' first-tag-a-filer-ever-used rule."""
    if facts.empty:
        return facts
    prio = {(g, t): i for g, tags in order.items() for i, t in enumerate(tags)}
    f = facts.assign(_p=[prio.get((g, t), len(prio)) for g, t in zip(facts["group"], facts["tag"])])
    best = f.groupby(["group", "start", "end"], dropna=False)["_p"].transform("min")
    return f[f["_p"] == best].drop(columns="_p").reset_index(drop=True)


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    return np.r_[np.full(min(lag, len(x)), np.nan), x[:-lag]] if lag else x


def quality_legs(facts: pd.DataFrame, shares: pd.DataFrame | None,
                 days: pd.DatetimeIndex, lag: int = 252, fscore_min: int = 6,
                 quarters: int = 12, min_quarters: int = 8) -> dict:
    """One symbol -> phase-13 quality legs on `days` (filed < D only).

    fscore     Piotroski (2000): share of the 9 signals that hold, NaN
               unless >= fscore_min are computable — ROA>0, CFO>0, dROA>0,
               CFO>NI, d(debt/assets)<0, d(current ratio)>0, shares not
               up, d(gross margin)>0, d(asset turnover)>0
    accruals   (NI - CFO) / assets on the latest fiscal year (Sloan 1996)
    ni_vol     std of the last `quarters` quarterly NI (>= min_quarters)
               / assets
    gm_trend   gross margin TTM minus its value `lag` days earlier
    issuance   log(shares / shares `lag` days earlier), NaN outside
               [0.75, 4/3] (net_issuance's guard)
    Flows are TTM of 3-month facts; CFO and the accrual test use the
    latest fiscal-year (350-380 day) facts because 10-Q cash flows are
    year-to-date. `shares` must be split-adjusted (split_adjust_shares)."""
    nan = np.full(len(days), np.nan)
    out = {k: nan.copy() for k in ("fscore", "accruals", "ni_vol", "gm_trend", "issuance")}
    if facts.empty:
        return out

    def g(k):
        return facts[facts["group"] == k]

    def annual(k):
        x = g(k)
        span = (x["end"] - x["start"]).dt.days
        return _latest_point(x[(span >= 350) & (span <= 380)], days)

    assets = _latest_point(g("assets"), days)
    assets = np.where(assets > 0, assets, np.nan)
    ni, rev = _ttm(g("ni"), days), _ttm(g("rev"), days)
    gp = _ttm(g("gp"), days)
    gp = np.where(np.isfinite(gp), gp, rev - _ttm(g("cogs"), days))
    cl = _latest_point(g("cl"), days)
    ni_fy, cfo_fy = annual("ni"), annual("cfo")
    with np.errstate(divide="ignore", invalid="ignore"):
        roa = ni / assets
        gm = gp / np.where(rev > 0, rev, np.nan)
        ato = rev / assets
        lev = _latest_point(g("debt"), days) / assets
        cr = _latest_point(g("ca"), days) / np.where(cl > 0, cl, np.nan)
        sh = shares_visible(shares, days)
        out["issuance"] = net_issuance(pd.Series(sh), lag).values
        out["accruals"] = (ni_fy - cfo_fy) / assets
        out["gm_trend"] = gm - _lagged(gm, lag)
        M = _quarter_matrix(g("ni"), days)
        if M is not None:
            for i in range(len(days)):
                v = M[i][np.isfinite(M[i])][-quarters:]
                if len(v) >= min_quarters:
                    out["ni_vol"][i] = v.std(ddof=1) / assets[i]
    d = {k: x - _lagged(x, lag) for k, x in (("roa", roa), ("lev", lev), ("cr", cr),
                                              ("gm", gm), ("ato", ato))}
    tests = [(roa, roa > 0), (cfo_fy, cfo_fy > 0), (d["roa"], d["roa"] > 0),
             (cfo_fy - ni_fy, cfo_fy > ni_fy), (d["lev"], d["lev"] < 0),
             (d["cr"], d["cr"] > 0), (out["issuance"], out["issuance"] <= 0),
             (d["gm"], d["gm"] > 0), (d["ato"], d["ato"] > 0)]
    ok = np.array([np.isfinite(x) for x, _ in tests])
    hit = np.array([np.isfinite(x) & t for x, t in tests])
    n = ok.sum(axis=0)
    out["fscore"] = np.where(n >= fscore_min, hit.sum(axis=0) / np.maximum(n, 1), np.nan)
    return out
