"""Phase-18 weight rules: rebuilt rivals, the multi-asset trend core with
cash, volatility-managed equity and the walk-forward pick
(configs/experiments/phase18_us.yaml `rules`). Long only, unlevered.

Every rule reads daily total returns R (days x assets, NaN before an asset
exists, column CASH = T-bills) and returns {decision day: {asset: weight}}
using rows <= the decision day only; leaderboard.simulate trades it one
session later. Monthly rules decide at the last close of each month.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

CASH = "CASH"


def levels(R: pd.DataFrame) -> pd.DataFrame:
    """Total-return index per column, NaN before its first return."""
    first = R.notna().cumsum() > 0
    return (1 + R.fillna(0.0)).cumprod().where(first)


def month_ends(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(days, index=days)
    return pd.DatetimeIndex(s.groupby([days.year, days.month]).max().values)


def resolve(univ: dict, x):
    """Universe names ('eq', 'five', ...) -> asset names."""
    if isinstance(x, str) and x in univ:
        return univ[x]
    if isinstance(x, list):
        return [a for v in x for a in ([univ[v]] if isinstance(univ.get(v), str) else [v])]
    return x


class Panel:
    def __init__(self, R: pd.DataFrame):
        self.R, self.P = R, levels(R)
        self.days = R.index
        self.me = month_ends(R.index)
        self.pos = {d: i for i, d in enumerate(R.index)}
        self.Pv, self.Rv = self.P.to_numpy(float), R.to_numpy(float)
        self.col = {c: j for j, c in enumerate(R.columns)}
        self.me_pos = np.array([self.pos[d] for d in self.me])

    def px(self, a: str, i: int) -> float:
        return self.Pv[i, self.col[a]]

    def ret(self, a: str, i: int, n: int, skip: int = 0) -> float:
        if i - n < 0:
            return np.nan
        return self.px(a, i - skip) / self.px(a, i - n) - 1.0

    def beats_cash(self, a: str, i: int, n: int, skip: int = 0) -> bool | None:
        ra, rc = self.ret(a, i, n, skip), self.ret(CASH, i, n, skip)
        if not np.isfinite(ra) or not np.isfinite(rc):
            return None
        return bool(ra > rc)

    def sma_months(self, a: str, i: int, L: int) -> float:
        """Mean of the last L month-end closes up to and including row i."""
        idx = self.me_pos[self.me_pos <= i][-L:]
        v = self.Pv[idx, self.col[a]]
        return float(v.mean()) if len(v) == L and np.isfinite(v).all() else np.nan

    def vol(self, a: str, i: int, n: int) -> float:
        x = self.Rv[max(0, i - n + 1):i + 1, self.col[a]]
        return float(np.std(x, ddof=1) * math.sqrt(252)) if len(x) == n and np.isfinite(x).all() else np.nan

    def cov(self, cols: list[str], i: int, n: int) -> np.ndarray | None:
        x = self.Rv[max(0, i - n + 1):i + 1, [self.col[c] for c in cols]]
        return np.cov(x, rowvar=False) * 252 if len(x) == n and np.isfinite(x).all() else None

    def above_sma(self, a: str, i: int, L: int) -> bool | None:
        s, p = self.sma_months(a, i, L), self.px(a, i)
        return None if not (np.isfinite(s) and np.isfinite(p)) else bool(p > s)


def _monthly(pn: Panel, fn) -> dict:
    return {pn.days[i]: fn(i) for i in pn.me_pos}


def rule_targets(rule: dict, pn: Panel, univ: dict) -> dict:
    """{decision day: weights} for one rule (all kinds except `wf`)."""
    k = rule["kind"]
    if k == "hold":
        w = rule["w"]
        if w == "equal_all":
            assets = univ["all"]
            return _monthly(pn, lambda i: {a: 1 / len(assets) for a in assets if np.isfinite(pn.Rv[i, pn.col[a]])})
        w = {resolve(univ, a): x for a, x in w.items()}
        return _monthly(pn, lambda i: {a: x for a, x in w.items() if np.isfinite(pn.Rv[i, pn.col[a]])})
    if k == "sma_daily":
        a, n = resolve(univ, rule["asset"]), int(rule["days"])
        P = pn.P[a]
        on = (P > P.rolling(n, min_periods=n).mean()) & P.notna()
        return {d: ({a: 1.0} if bool(on.loc[d]) else {}) for d in pn.days}
    if k == "faber":
        assets, L = resolve(univ, rule["assets"]), int(rule["months"])
        return _monthly(pn, lambda i: {a: 1 / len(assets) for a in assets if pn.above_sma(a, i, L)})
    if k == "tsmom":
        assets, n, sk = resolve(univ, rule["assets"]), int(rule["days"]), int(rule["skip"])
        return _monthly(pn, lambda i: {a: 1 / len(assets) for a in assets if pn.beats_cash(a, i, n, sk)})
    if k == "vote":
        assets, H = resolve(univ, rule["assets"]), rule["horizons"]

        def f(i):
            out = {}
            for a in assets:
                v = [pn.beats_cash(a, i, h) for h in H]
                if None not in v and sum(v):
                    out[a] = sum(v) / len(H) / len(assets)
            return out
        return _monthly(pn, f)
    if k == "vote_vt":
        assets, H = resolve(univ, rule["assets"]), rule["horizons"]

        def f(i):
            ok = [a for a in assets if np.isfinite(pn.vol(a, i, rule["vol_days"]))
                  and None not in [pn.beats_cash(a, i, h) for h in H]]
            if not ok:
                return {}
            iv = np.array([1 / pn.vol(a, i, rule["vol_days"]) for a in ok])
            sig = np.array([np.mean([pn.beats_cash(a, i, h) for h in H]) for a in ok])
            w = sig * iv / iv.sum()
            c = pn.cov(ok, i, rule["cov_days"])
            if c is None or w.sum() == 0:
                return {}
            v = math.sqrt(max(float(w @ c @ w), 0.0))
            w = w * min(1.0, rule["target"] / v) if v > 0 else w
            return {a: float(x) for a, x in zip(ok, w) if x > 0}
        return _monthly(pn, f)
    if k == "ro_div":
        eq, dfn, L = resolve(univ, rule["equity"]), resolve(univ, rule["defensive"]), int(rule["months"])

        def f(i):
            up = pn.above_sma(eq, i, L)
            if up is None:
                return {}
            if up:
                return {eq: 1.0}
            return {a: 1 / len(dfn) for a in dfn if pn.above_sma(a, i, L)}
        return _monthly(pn, f)
    if k == "momtop":
        assets, n, kk = resolve(univ, rule["assets"]), int(rule["days"]), int(univ["momtop_k"])

        def f(i):
            r = {a: pn.ret(a, i, n) for a in assets}
            r = {a: x for a, x in r.items() if np.isfinite(x)}
            top = sorted(r, key=lambda a: -r[a])[:kk]
            return {a: 1 / kk for a in top}
        return _monthly(pn, f)
    if k == "trendidx":
        assets, n, vd = resolve(univ, rule["assets"]), int(rule["days"]), int(rule["vol_days"])

        def f(i):
            ok = [a for a in assets if np.isfinite(pn.vol(a, i, vd)) and pn.beats_cash(a, i, n) is not None]
            if not ok:
                return {}
            iv = {a: 1 / pn.vol(a, i, vd) for a in ok}
            tot = sum(iv.values())
            return {a: iv[a] / tot for a in ok if pn.beats_cash(a, i, n)}
        return _monthly(pn, f)
    if k == "volman_vt":
        a = resolve(univ, rule["asset"])

        def f(i):
            v = pn.vol(a, i, int(rule["days"]))
            return {a: min(1.0, rule["target"] / v)} if np.isfinite(v) and v > 0 else {a: 1.0}
        return _monthly(pn, f)
    if k == "volman_mm":
        return volman_mm(pn, resolve(univ, rule["asset"]), int(rule["min_months"]))
    if k == "dualmom":                 # phase 19: Antonacci GEM — the best risky asset by 12-month return
        risky, safe, n = resolve(univ, rule["risky"]), resolve(univ, rule["safe"]), int(rule["days"])

        def f(i):
            r = {a: pn.ret(a, i, n) for a in risky}
            r = {a: x for a, x in r.items() if np.isfinite(x)}
            if len(r) < len(risky) or pn.beats_cash(max(r, key=r.get), i, n) is None:
                return {}
            best = max(sorted(r), key=r.get)
            return {best: 1.0} if pn.beats_cash(best, i, n) else {safe: 1.0}
        return _monthly(pn, f)
    raise ValueError(f"unknown rule kind {k}")


def volman_mm(pn: Panel, a: str, min_months: int) -> dict:
    """Moreira-Muir weight c_t / RV_t, capped at 1, with the real-time
    constant c_t = std(r_m) / std(r_m / RV_{m-1}) over months <= t."""
    r = pn.R[a]
    ym = r.index.year * 100 + r.index.month
    g = r.groupby(ym)
    rm = g.apply(lambda x: float((1 + x.dropna()).prod() - 1) if x.notna().any() else np.nan)
    rv = g.apply(lambda x: float(((x.dropna() - x.dropna().mean()) ** 2).sum()) if x.notna().sum() > 1 else np.nan)
    out = {}
    for d in pn.me:
        m = d.year * 100 + d.month
        hist_r, hist_rv = rm.loc[:m], rv.loc[:m]
        scaled = hist_r.iloc[1:].values / hist_rv.shift(1).iloc[1:].values
        ok = np.isfinite(scaled) & np.isfinite(hist_r.iloc[1:].values)
        if not np.isfinite(rv.loc[m]) or rv.loc[m] <= 0 or ok.sum() < min_months:
            out[d] = {a: 1.0} if np.isfinite(r.loc[d]) else {}
            continue
        c = float(np.std(hist_r.iloc[1:].values[ok], ddof=1) / np.std(scaled[ok], ddof=1))
        out[d] = {a: float(min(1.0, c / rv.loc[m]))}
    return out


def wf_targets(rule: dict, targets: dict[str, dict], daily: dict[str, pd.Series], cash: pd.Series,
               days: pd.DatetimeIndex, start: pd.Timestamp) -> tuple[dict, dict[int, str]]:
    """Each December's last close: the pool member with the best after-cost
    Sharpe (excess of cash) from `start` to that day; its targets for the
    next calendar year (decisions from that close to next November's)."""
    me = month_ends(days)
    picks, out = {}, {}
    cur = rule["default"]
    for d in me:
        if d.month == 12:
            if (d - pd.Timestamp(start)).days >= 365 * rule["min_years"]:
                sc = {}
                for k in rule["pool"]:
                    x = (daily[k] - cash.reindex(daily[k].index).fillna(0.0))
                    x = x[(x.index >= pd.Timestamp(start)) & (x.index <= d)]
                    sc[k] = float(x.mean() / x.std()) if x.std() > 0 else -np.inf
                cur = sorted(sc, key=lambda k: (-round(sc[k], 12), k != rule["default"]))[0]
            else:
                cur = rule["default"]
            picks[d.year + 1] = cur
        if d in targets[cur]:
            out[d] = targets[cur][d]
    return out, picks


# ---------------------------------------------------------------------------
# regime features (stream 3), point in time


def regimes(eq_level: pd.Series, rates: pd.Series, decision_days: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """trend (above the 10-month SMA of month-end closes), vol bucket (21d
    realised vol), rates (DGS10 change over 126 sessions) at each decision
    close, from data <= that close."""
    days = eq_level.index
    me = month_ends(days)
    me_px = eq_level.reindex(me)
    sma = me_px.rolling(cfg["trend_months"], min_periods=cfg["trend_months"]).mean()
    vol = eq_level.pct_change().rolling(cfg["vol_days"], min_periods=cfg["vol_days"]).std() * math.sqrt(252)
    y = rates.reindex(days).ffill()
    dy = y - y.shift(cfg["rates_days"])
    lo, hi = cfg["vol_buckets"]
    out = []
    for d in decision_days:
        t = "up" if np.isfinite(sma.get(d, np.nan)) and me_px.loc[d] > sma.loc[d] else \
            ("down" if np.isfinite(sma.get(d, np.nan)) else None)
        v = vol.loc[d]
        vb = None if not np.isfinite(v) else ("low" if v < lo else ("mid" if v < hi else "high"))
        r = None if not np.isfinite(dy.loc[d]) else ("up" if dy.loc[d] > 0 else "down")
        out.append({"day": d, "trend": t, "vol": vb, "rates": r})
    return pd.DataFrame(out).set_index("day")


# ---------------------------------------------------------------------------
# bonds from constant-maturity yields


def bond_tr(yld_pct: pd.Series, maturity: float, days: pd.DatetimeIndex) -> pd.Series:
    """Daily total return of a par bond (semi-annual coupon = yesterday's
    yield) held one session and repriced at today's yield with maturity
    shortened by 1/252, plus the accrued coupon. NaN before the series."""
    y = (yld_pct / 100.0).reindex(days).ffill()
    y0, y1 = y.shift(1), y
    n = 2 * (maturity - 1 / 252)
    c = y0 / 2

    def price(cpn, yy):
        z = 1 / (1 + yy / 2)
        return cpn * (1 - z ** n) / (yy / 2) + z ** n
    p = price(c, y1)
    return (p - 1 + y0 / 252).where(y0.notna() & y1.notna())


# ---------------------------------------------------------------------------
# record-only shadow book (configs/meta_services.yaml shadow_book)


def shadow_book(rule: dict, univ: dict, closes: pd.DataFrame, assets: dict, costs: dict, start: pd.Timestamp,
                cash_symbol: str = "BIL") -> pd.DataFrame:
    """A phase-18 rule on real ETF closes (adjusted), simulated with the
    leaderboard cost model from `start`: one row per session (ret, cost,
    nav, weights). Record only — it never sends an order."""
    from quant_research import leaderboard as LB
    if rule["kind"] == "wf":
        raise ValueError("the walk-forward pick has no shadow book (pick a fixed rule)")
    R = closes.sort_index().pct_change().iloc[1:].rename(columns={cash_symbol: CASH})
    pn = Panel(R)
    tg = rule_targets(rule, pn, univ)
    c, er = LB.cost_vectors(list(R.columns), assets, costs)
    sim = LB.simulate(R, tg, c, er * 0, costs["sell_fee_bps"] / 1e4, costs["band"], costs["lag"], start=start)
    W = sim["weights"].round(4)
    return pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in sim["daily"].index],
                         "ret": sim["daily"].values, "cost": sim["cost"].values,
                         "nav": (1 + sim["daily"]).cumprod().values,
                         "weights": [json.dumps({k: v for k, v in row.items() if v > 0}, sort_keys=True)
                                     for row in W.to_dict("records")]})
