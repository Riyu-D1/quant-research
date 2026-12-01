"""Phase-12 performance attribution and risk metrics (pure, unit-tested).

Factor regressions on the Ken French daily factors, drawdown episodes,
Sortino/Calmar, rebalance schedules, book returns from target weights and
a sector Brinson decomposition against a cap-weighted benchmark. Every
function reads only the arrays it is given; nothing here touches data
files or the network.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from quant_research import multiasset as MA


# ---------------------------------------------------------------------------
# Fama-French factors


def parse_french_csv(text: str) -> pd.DataFrame:
    """Ken French data-library CSV -> the first block of YYYYMMDD rows as
    decimal returns (the files quote percent), columns named from the
    header line just above the first data row. Free-text header, footer
    and any later (annual) block are ignored."""
    lines = text.splitlines()
    rows, cols = [], None
    for i, ln in enumerate(lines):
        parts = [p.strip() for p in ln.split(",")]
        if re.fullmatch(r"\d{8}", parts[0]):
            if cols is None:
                cols = [p.strip() for p in lines[i - 1].split(",")][1:]
            rows.append(parts)
        elif rows:
            break
    idx = pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    return pd.DataFrame([r[1:len(cols) + 1] for r in rows], index=idx,
                        columns=cols).astype(float) / 100.0


def ols_nw(y: pd.Series, X: pd.DataFrame, lags: int) -> dict:
    """OLS of y on [1, X] over their common non-missing dates, with
    Newey-West (Bartlett kernel) standard errors."""
    d = pd.concat([y.rename("_y"), X], axis=1, join="inner").dropna()
    Y = d["_y"].values
    Z = np.column_stack([np.ones(len(d)), d[list(X.columns)].values])
    b = np.linalg.lstsq(Z, Y, rcond=None)[0]
    e = Y - Z @ b
    u = Z * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        g = u[lag:].T @ u[:-lag]
        S += (1 - lag / (lags + 1)) * (g + g.T)
    zzi = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(zzi @ S @ zzi))
    names = ["alpha"] + list(X.columns)
    return {"coef": dict(zip(names, b)), "t": dict(zip(names, b / se)),
            "r2": float(1 - e.var() / Y.var()), "n": int(len(d)),
            "resid": pd.Series(e, index=d.index)}


def factor_attribution(y: pd.Series, F: pd.DataFrame, lags: int) -> dict:
    """Annualised split of y's mean into alpha + sum_k beta_k * mean(f_k)
    (an exact OLS identity on the regression sample), plus the residual
    (idiosyncratic) volatility and its information ratio."""
    fit = ols_nw(y, F, lags)
    idx = fit["resid"].index
    a = fit["coef"]["alpha"] * 252
    rv = float(fit["resid"].std(ddof=0) * math.sqrt(252))
    return {"mean_ann": float(y.loc[idx].mean() * 252), "alpha_ann": float(a),
            "t_alpha": float(fit["t"]["alpha"]),
            "beta": {k: float(fit["coef"][k]) for k in F.columns},
            "t": {k: float(fit["t"][k]) for k in F.columns},
            "contrib_ann": {k: float(fit["coef"][k] * F.loc[idx, k].mean() * 252)
                            for k in F.columns},
            "r2": fit["r2"], "resid_vol_ann": rv,
            "resid_ir": a / rv if rv > 0 else 0.0, "n": fit["n"],
            "start": str(idx[0].date()), "end": str(idx[-1].date())}


# ---------------------------------------------------------------------------
# risk metrics


def risk_metrics(r: pd.Series, rf: pd.Series, bench: pd.Series | None = None) -> dict:
    """MA.perf plus Sortino (excess of rf over downside deviation), Calmar
    (CAGR / |MDD|) and, given a benchmark, excess AR, tracking error and IR."""
    r = r.dropna()
    m = MA.perf(r, rf)
    x = r - rf.reindex(r.index).fillna(0.0)
    dd = math.sqrt(float((np.minimum(x, 0.0) ** 2).mean()) * 252)
    m["sortino"] = float(x.mean() * 252 / dd) if dd > 0 else 0.0
    m["calmar"] = m["ar"] / abs(m["mdd"]) if m["mdd"] < 0 else 0.0
    if bench is not None:
        a = (r - bench.reindex(r.index)).dropna()
        te = float(a.std() * math.sqrt(252))
        m.update({"xs_ar": float(a.mean() * 252), "te": te,
                  "ir": float(a.mean() * 252 / te) if te > 0 else 0.0})
    return m


def drawdown_episodes(r: pd.Series, k: int) -> list[dict]:
    """The k deepest peak-to-trough drawdowns of a daily return series.
    peak = the last close at the running high before the fall, trough =
    the low before the high is regained, recovery = the first close back
    at or above the peak (None if never). Episodes never overlap."""
    eq = (1 + r.fillna(0.0)).cumprod()
    dd = (eq / eq.cummax() - 1).values
    days, eps, start = r.index, [], None
    for t in range(len(dd)):
        if dd[t] < 0 and start is None:
            start = max(t - 1, 0)
        if start is not None and (dd[t] == 0 or t == len(dd) - 1):
            end = t if dd[t] == 0 else t + 1
            tr = start + int(np.argmin(dd[start:end]))
            eps.append({"peak": days[start], "trough": days[tr],
                        "recovery": days[t] if dd[t] == 0 else None,
                        "depth": float(dd[tr]), "days_down": int(tr - start),
                        "days_to_recover": int(t - tr) if dd[t] == 0 else None})
            start = None
    return sorted(eps, key=lambda e: e["depth"])[:k]


def window_return(r: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> float:
    """Compounded return over (a, b] — from close a to close b."""
    w = r[(r.index > a) & (r.index <= b)].dropna()
    return float((1 + w).prod() - 1) if len(w) else float("nan")


# ---------------------------------------------------------------------------
# schedules and books


def refresh_mask(days: pd.DatetimeIndex, weekly: int | None = None,
                 monthly: int | None = None) -> pd.Series:
    """True on the days a pick list is recomputed.
    weekly=k  : the first trading day of each ISO week whose weekday >= k
                (0 = Monday; a holiday on day k moves it to the next day).
    monthly=k : the (k+1)-th trading day of each calendar month."""
    out = np.zeros(len(days), dtype=bool)
    if weekly is not None:
        last = None
        for i, d in enumerate(days):
            wk = d.isocalendar()[:2]
            if wk != last and d.weekday() >= weekly:
                out[i], last = True, wk
    else:
        ym = days.year * 100 + days.month
        pos = pd.Series(1, index=days).groupby(ym).cumcount().values
        out = pos == monthly
    return pd.Series(out, index=days)


def weights_frame(targets: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    """{day: {sym: weight}} -> days x symbols, 0 where not held."""
    W = pd.DataFrame.from_dict({d: targets.get(d, {}) for d in days}, orient="index")
    W.index = pd.DatetimeIndex(W.index)
    return W.reindex(days).fillna(0.0)


def book_returns(W: pd.DataFrame, close: pd.DataFrame) -> pd.Series:
    """Cost-free close-to-close return of the book whose day-t row is the
    target decided at close t: r_t = sum_s W[t-1, s] * ret[t, s] (a name
    without a return that day contributes 0)."""
    R = close.reindex(index=W.index, columns=W.columns).pct_change(fill_method=None)
    return (W.shift(1) * R).fillna(0.0).sum(axis=1).iloc[1:]


def name_contrib(W: pd.DataFrame, close: pd.DataFrame, a: pd.Timestamp,
                 b: pd.Timestamp) -> pd.Series:
    """Per-name sum of W[t-1] * ret[t] over (a, b] (gross P&L share)."""
    R = close.reindex(index=W.index, columns=W.columns).pct_change(fill_method=None)
    c = (W.shift(1) * R).fillna(0.0)
    return c[(c.index > a) & (c.index <= b)].sum()


def sector_brinson(w: pd.DataFrame, rets: pd.DataFrame, bench: pd.DataFrame,
                   sectors: pd.Series) -> dict:
    """Daily Brinson split of a sleeve vs a benchmark book, annualised.

    w, bench: days x symbols weights decided at close t (bench rows sum to
    1, sleeve rows to the sleeve's equity fraction W); rets: days x symbols
    returns. Day t+1 uses the day-t weights. Per sector s:
      alloc_s = (w_s - W * b_s) * rb_s        rb_s = bench-weighted sector return
      sel_s   = sum_{i in s} w_i r_i - w_s * rb_s
    so  sum(alloc) + sum(sel) = sleeve return - W * bench return (exact).
    Also the mean active sector weight (w_s / W - b_s)."""
    cols = w.columns.union(bench.columns)
    sec = sectors.reindex(cols).fillna("Unknown")
    w = w.reindex(columns=cols).fillna(0.0)
    b = bench.reindex(index=w.index, columns=cols).fillna(0.0)
    R = rets.reindex(index=w.index, columns=cols).fillna(0.0)
    w1, b1 = w.shift(1).iloc[1:], b.shift(1).iloc[1:]
    R1 = R.iloc[1:]
    grp = lambda df: df.T.groupby(sec).sum().T  # noqa: E731
    ws, bs = grp(w1), grp(b1)
    rb = (grp(b1 * R1) / bs.where(bs > 0)).fillna(0.0)
    W = ws.sum(axis=1)
    alloc = (ws - bs.mul(W, axis=0)) * rb
    sel = grp(w1 * R1) - ws * rb
    act = (ws.div(W.where(W > 0), axis=0) - bs).mean()
    return {"alloc_ann": (alloc.mean() * 252).to_dict(),
            "sel_ann": (sel.mean() * 252).to_dict(),
            "alloc_total": float(alloc.sum(axis=1).mean() * 252),
            "sel_total": float(sel.sum(axis=1).mean() * 252),
            "active_weight": act.to_dict()}
