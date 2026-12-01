"""Phase-14 ML ranking: predict the next-h-day cross-sectional return rank
from point-in-time feature ranks, in a purged, embargoed walk-forward.

Arrays are (days, symbols[, features]). Feature panels are member ranks
in [0, 1] known at the day's close. The label at day s is the member rank
of the return from the open of s+1 to the open of s+1+h (the simulator's
next-open fills), so it is fully known only on day s+1+h.

Purging (López de Prado 2018, ch. 7): a model fitted on decision day p
uses only sample days s with s + 1 + h + embargo <= p, so no training
label overlaps p or the days it is used for. Each model is used from its
fit day until the next fit day; before `min_dates` usable sample days
exist the score is the supplied fallback (the linear rank-average).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

Fit = Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]


def member_rank(panel: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional pct rank among the day's members only."""
    return panel.reindex_like(member).where(member).rank(axis=1, pct=True)


def signed_mean_rank(panels: dict[str, pd.DataFrame], signs: dict[str, int],
                     member: pd.DataFrame) -> pd.DataFrame:
    """Linear baseline: NaN-skipping mean of member ranks of the signed
    features (sign 0 = not used), re-ranked among members."""
    rk = [member_rank(panels[k] * s, member) for k, s in signs.items() if s]
    cnt = sum(r.notna().astype(float) for r in rk)
    avg = sum(r.fillna(0.0) for r in rk) / cnt.where(cnt > 0)
    return member_rank(avg, member)


def fwd_open_label(open_: pd.DataFrame, member: pd.DataFrame, h: int) -> pd.DataFrame:
    """Member rank of open(s+1+h) / open(s+1) - 1 — FUTURE data, for
    training rows only (purged by the caller)."""
    return member_rank(open_.shift(-(h + 1)) / open_.shift(-1) - 1.0, member)


def month_starts(days: pd.DatetimeIndex) -> np.ndarray:
    ym = days.year * 12 + days.month
    return np.flatnonzero(np.r_[True, ym[1:] != ym[:-1]])


def year_starts(days: pd.DatetimeIndex) -> np.ndarray:
    y = days.year
    return np.flatnonzero(np.r_[True, y[1:] != y[:-1]])


def usable_samples(sample_pos: np.ndarray, p: int, h: int, embargo: int) -> np.ndarray:
    """Sample days whose label is realised (plus embargo) by day p."""
    return sample_pos[sample_pos + 1 + h + embargo <= p]


def walk_forward(X: np.ndarray, M: np.ndarray, Y: np.ndarray, fit_pos: np.ndarray,
                 sample_pos: np.ndarray, h: int, embargo: int, fit: Fit,
                 min_dates: int, fallback: np.ndarray, start: int = 0) -> np.ndarray:
    """(days, symbols) OOS scores. X: (T, N, K) feature ranks, M: (T, N)
    members, Y: (T, N) label ranks. A model fitted on fit day p scores
    member cells of days [p, next fit day)."""
    T = X.shape[0]
    out = np.full(M.shape, np.nan)
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    fits = [p for p in fit_pos if p >= start] or [start]
    if fits[0] > start:
        fits = [start] + fits
    for j, p in enumerate(fits):
        q = fits[j + 1] if j + 1 < len(fits) else T
        use = usable_samples(sample_pos, p, h, embargo)
        if len(use) < min_dates:
            out[p:q] = fallback[p:q]
            continue
        for s in use:
            if s not in cache:
                ok = M[s] & np.isfinite(Y[s])
                cache[s] = (X[s][ok], Y[s][ok] - 0.5)
        Xs = np.concatenate([cache[s][0] for s in use])
        ys = np.concatenate([cache[s][1] for s in use])
        pred = fit(Xs, ys)
        rows = [(t, np.flatnonzero(M[t])) for t in range(p, q)]
        flat = np.concatenate([X[t][c] for t, c in rows]) if rows else np.empty((0, X.shape[2]))
        if len(flat):
            yhat = pred(flat)
            i = 0
            for t, c in rows:
                out[t, c] = yhat[i:i + len(c)]
                i += len(c)
    return out


def gbm(params: dict, rounds: int) -> Fit:
    import lightgbm as lgb

    def fit(X, y):
        b = lgb.train({**params, "verbose": -1}, lgb.Dataset(X, y), num_boost_round=rounds)
        return b.predict
    return fit


def mlp(hidden: list[int], alpha: float, max_iter: int, seed: int) -> Fit:
    from sklearn.neural_network import MLPRegressor

    def fit(X, y):
        m = MLPRegressor(hidden_layer_sizes=tuple(hidden), alpha=alpha, max_iter=max_iter,
                         early_stopping=True, random_state=seed)
        m.fit(np.nan_to_num(X, nan=0.5), y)
        return lambda Z: m.predict(np.nan_to_num(Z, nan=0.5))
    return fit


def rank_ic(S: np.ndarray, Y: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Per-day Spearman correlation of scores and label ranks among members."""
    out = np.full(len(S), np.nan)
    for t in range(len(S)):
        ok = M[t] & np.isfinite(S[t]) & np.isfinite(Y[t])
        if ok.sum() >= 20:
            a = pd.Series(S[t][ok]).rank().values
            out[t] = np.corrcoef(a, Y[t][ok])[0, 1]
    return out


def top_n_paper(S: np.ndarray, R1: np.ndarray, M: np.ndarray, n: int) -> np.ndarray:
    """Equal-weight top-n by score at t, return close t -> close t+1
    (R1[t] = next-day return), one value per day t (realised on t+1)."""
    out = np.full(len(S), np.nan)
    for t in range(len(S) - 1):
        ok = M[t] & np.isfinite(S[t]) & np.isfinite(R1[t])
        if ok.sum() >= n:
            c = np.flatnonzero(ok)
            out[t] = R1[t][c[np.argsort(-S[t][c])[:n]]].mean()
    return out


def drift_fallback(S: np.ndarray, S_alt: np.ndarray, Y: np.ndarray, R1: np.ndarray,
                   M: np.ndarray, fit_pos: np.ndarray, h: int, win: int,
                   ic_floor: float, rel_floor: float, n: int) -> np.ndarray:
    """Bool per day: True = fall back to the alternative ranking for the
    month. Decided on each fit day p from realised data only:
      * mean daily rank IC of S over the last `win` days whose labels are
        realised by p (s + 1 + h <= p) is <= ic_floor, or
      * the summed daily return of S's equal-weight top-n paper book minus
        the alternative's, over the last `win` realised days, < rel_floor."""
    ic = rank_ic(S, Y, M)
    rel = top_n_paper(S, R1, M, n) - top_n_paper(S_alt, R1, M, n)
    out = np.zeros(len(S), dtype=bool)
    fits = list(fit_pos) + [len(S)]
    for p, q in zip(fits[:-1], fits[1:]):
        a = max(0, p - win)
        i = ic[a:max(a, p - h)]
        r = rel[a:p]
        i, r = i[np.isfinite(i)], r[np.isfinite(r)]
        if len(i) >= win // 2 and len(r) >= win // 2:
            out[p:q] = (i.mean() <= ic_floor) or (r.sum() < rel_floor)
    return out
