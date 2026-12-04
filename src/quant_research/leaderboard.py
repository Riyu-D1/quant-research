"""Phase-18 fair leaderboard: one simulator, one cost model, one scorecard
for every candidate, rival and baseline (configs/experiments/phase18_us.yaml).

simulate   explicit weight targets -> after-cost daily returns. A target
           decided at close t trades at close t + lag (default 1 session).
           Weights drift with returns between trades. A leg trades only if
           |target - actual| >= band or the target is 0 (the repo's 2% band);
           the residual sits in CASH. Cost per side = half-spread + slippage
           (bps of the traded weight); sells also pay a fee; an optional
           expense ratio (per year) is charged daily on each holding.
           Phase 19: `side_cost` may be a (days x assets) DataFrame (costs
           that vary by name and day), and on_missing="cash" moves a held
           asset whose return is missing (its bars ended) to cash at no cost.
score      CAGR, Sharpe (excess of CASH), max DD, IR / tracking error vs a
           benchmark (SPY), turnover and cost paid.
dsr        deflated Sharpe (Bailey & Lopez de Prado 2014) of the excess
           return, n = the running trial count.
judge_*    the predeclared bars (edge, shadow-worthy).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_research import attribution as AT

Targets = dict[pd.Timestamp, dict[str, float]]


def cost_vectors(cols: list[str], assets: dict, costs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-asset (cost per side, expense ratio per year) as decimals."""
    c = np.array([(float(assets.get(a, {}).get("hs_bps", 0.0)) + float(costs["slip_bps"])) / 1e4 for a in cols])
    er = np.array([float(assets.get(a, {}).get("er", 0.0)) for a in cols])
    return c, er


def simulate(R: pd.DataFrame, targets: Targets, side_cost: np.ndarray | pd.DataFrame, er: np.ndarray, sell_fee: float,
             band: float = 0.02, lag: int = 1, cash: str = "CASH", start: pd.Timestamp | None = None,
             on_missing: str = "raise") -> dict:
    """After-cost daily book returns of `targets` on daily returns `R`
    (columns = assets incl. `cash`). The book starts all in cash at `start`
    (default R's first day). Returns {daily, cost, turnover, weights}."""
    cols = list(R.columns)
    ci = cols.index(cash)
    days = R.index if start is None else R.index[R.index >= pd.Timestamp(start)]
    Rv = R.reindex(days).to_numpy(dtype=float)
    SC = side_cost.reindex(index=days, columns=cols).to_numpy(dtype=float) if isinstance(side_cost, pd.DataFrame) \
        else None
    pos = {d: i for i, d in enumerate(days)}
    execs: dict[int, np.ndarray] = {}
    for d, tw in targets.items():
        i = pos.get(pd.Timestamp(d))
        if i is None or i + lag >= len(days):
            continue
        v = np.zeros(len(cols))
        for a, x in tw.items():
            if a != cash and x:
                v[cols.index(a)] = float(x)
        if v.min() < -1e-12 or v.sum() > 1 + 1e-9:
            raise ValueError(f"target on {d.date()} is short or levered: {tw}")
        v[ci] = max(0.0, 1.0 - v.sum())
        execs[i + lag] = v
    w = np.zeros(len(cols))
    w[ci] = 1.0
    out, cst, trn, W = np.zeros(len(days)), np.zeros(len(days)), np.zeros(len(days)), np.zeros((len(days), len(cols)))
    for i in range(len(days)):
        r = np.nan_to_num(Rv[i], nan=0.0)
        held_nan = np.isnan(Rv[i]) & (w > 1e-12)
        if held_nan.any():
            if on_missing != "cash":
                raise ValueError(f"{days[i].date()}: holding {[cols[j] for j in np.where(held_nan)[0]]} without a return")
            w = w.copy()
            w[ci] += float(w[held_nan].sum())
            w[held_nan] = 0.0
        g = float(w @ r)
        drag = float(w @ er) / 252.0
        w = w * (1 + r) / (1 + g) if 1 + g > 0 else w
        c = 0.0
        if i in execs:
            T = execs[i]
            d = T - w
            trade = (np.abs(d) >= band) | ((T == 0) & (w > 1e-12))
            trade[ci] = False
            new = np.where(trade, T, w)
            new[ci] = max(0.0, 1.0 - (new.sum() - new[ci]))
            new = new / new.sum()
            dw = new - w
            sc = side_cost if SC is None else np.nan_to_num(SC[i], nan=0.0)
            c = float(np.abs(dw) @ sc + np.clip(-dw, 0, None).sum() * sell_fee)
            trn[i] = float(np.abs(np.delete(dw, ci)).sum())
            w = new
        out[i] = (1 + g - drag) * (1 - c) - 1
        cst[i] = c
        W[i] = w
    return {"daily": pd.Series(out, index=days), "cost": pd.Series(cst, index=days),
            "turnover": pd.Series(trn, index=days), "weights": pd.DataFrame(W, index=days, columns=cols)}


def window(s: pd.Series, a: str, b: str) -> pd.Series:
    return s[(s.index >= pd.Timestamp(a)) & (s.index <= pd.Timestamp(b))]


def yearly(r: pd.Series) -> dict[str, float]:
    r = r.dropna()
    return {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}


def score(r: pd.Series, cash: pd.Series, bench: pd.Series | None = None, cost: pd.Series | None = None,
          turnover: pd.Series | None = None) -> dict:
    r = r.dropna()
    m = AT.risk_metrics(r, cash, bench)
    m["vol"] = float(r.std() * math.sqrt(252))
    if cost is not None:
        m["cost_ann"] = float(cost.reindex(r.index).fillna(0.0).mean() * 252)
    if turnover is not None:
        m["turnover_ann"] = float(turnover.reindex(r.index).fillna(0.0).mean() * 252)
    m["by_year"] = yearly(r)
    return m


def dsr(r: pd.Series, cash: pd.Series, n_trials: int, trial_srs: list[float]) -> dict | None:
    from quant_research.walkforward import deflated_sharpe
    x = (r - cash.reindex(r.index).fillna(0.0)).dropna()
    if len(x) < 3 or x.std() == 0:
        return None
    return deflated_sharpe(x, n_trials, trial_srs)


def judge_edge(m: dict, spy: dict, bar: dict, hold: dict | None = None, hold_spy: dict | None = None,
               era_b: dict | None = None, era_b_ref: dict | None = None) -> dict:
    """The predeclared edge bar. Parts not yet scored are None (not passed)."""
    e = bar["edge"]
    out = {"dev_ir": m.get("ir", 0.0) > e["dev_ir"],
           "dev_mdd": m["mdd"] >= spy["mdd"] and m["mdd"] > e["mdd_cap"],
           "dev_dsr": (m.get("dsr") or {}).get("DSR", 0.0) >= e["dsr"]}
    if hold is not None:
        out["holdout_ir"] = hold.get("ir", 0.0) > e["holdout_ir"]
        out["holdout_mdd"] = hold["mdd"] >= hold_spy["mdd"] and hold["mdd"] > e["mdd_cap"]
    if era_b is not None:
        out["era_b_beats"] = all(era_b["sharpe"] > era_b_ref[k]["sharpe"] for k in e["era_b_beats"] if k in era_b_ref)
    out["pass"] = bool(all(out.values()) and hold is not None and era_b is not None)
    return out


def judge_shadow(m: dict, spy: dict, r6040: dict, r200: dict, bar: dict, hold: dict | None = None,
                 hold_spy: dict | None = None) -> dict:
    s = bar["shadow"]
    out = {"sharpe": m["sharpe"] >= spy["sharpe"] + s["sharpe_gain"],
           "mdd": abs(m["mdd"]) <= s["mdd_frac"] * abs(spy["mdd"]),
           "cagr": m["ar"] >= spy["ar"] - s["cagr_gap"],
           "beats_6040_200": m["sharpe"] > r6040["sharpe"] and m["sharpe"] > r200["sharpe"]}
    if hold is not None:
        out["holdout_mdd"] = hold["mdd"] >= hold_spy["mdd"]
    out["pass"] = bool(all(out.values()) and hold is not None)
    return out


def haircut(claim: float, decay: float = 0.58) -> float:
    """A published gain read after publication (McLean & Pontiff 2016)."""
    return claim * (1.0 - decay)


def trial_rows(stage: str, spec_tag: str, git_sha: str, summ: dict[str, dict], n: int, prefix: str = "phase18") -> list[dict]:
    import datetime as dt
    ts = dt.datetime.now().isoformat()
    return [{"ts": ts, "market": "us", "git_sha": git_sha, "spec": spec_tag, "stage": stage,
             "candidate": f"{prefix}:{k}", "re_viewed_holdout": stage != "dev",
             **{kk: m.get(kk) for kk in ("ar", "sharpe", "mdd", "ir", "n_days")}, "n_trials": n}
            for k, m in summ.items()]
