"""Phase-15 expert library: daily long-only target weights per expert.

Every builder reads only data known at the decision close `day` (panels are
truncated at `day` before anything is computed) and returns {symbol: equity
fraction}. The experts reuse the phase 11-14 code paths:

  hold        fixed weights (SPY, CASH = BIL)
  paper_book  built in scripts/meta_bot.py from paper_trade.signal_book +
              sleeve_targets — the QV50 and B50 paper bots' own recipe
  etf         multiasset.monthly_book(w_dualmom) on the phase-14 ETF list
  str_lt      phase-14 sector-relative weekly reversal, traded only when the
              expected bounce beats the estimated cost (configs/meta_bot.yaml)
  ml          phase-14 LightGBM walk-forward (mlrank) on price/volume features,
              drift fall-back to QV50p, plus the online-weighted web overlay
  llm         phase-14 LLM_AGENT50 rule on Kaggle 8-K scores (optional)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research import coresat as CS
from quant_research import micro as MC
from quant_research import mlrank as ML
from quant_research import multiasset as MA
from quant_research import xsfeat as X


@dataclass
class Market:
    """Panels (date x symbol) up to the decision close, stocks + ETFs."""
    close: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    members: pd.DataFrame                  # date x stock symbol, bool
    sectors: dict[str, str]
    state_dir: Path = Path("state/live")
    extra: dict = field(default_factory=dict)

    def upto(self, day: pd.Timestamp) -> Market:
        cut = lambda x: x.loc[:day]
        return Market(cut(self.close), cut(self.open), cut(self.volume), cut(self.members),
                      self.sectors, self.state_dir, self.extra)


def cost_rates(close: pd.DataFrame, volume: pd.DataFrame, day: pd.Timestamp, flat_bps: float) -> dict[str, float]:
    """Per-side cost of a fill after `day`: liquidity-bucket half-spread on
    `day`'s dollar volume + flat slippage (the phase-14 model, causal)."""
    dv = (close.loc[day] * volume.loc[day]).dropna()
    return {s: (MC.half_spread_bps(float(v)) + flat_bps) / 1e4 for s, v in dv.items()}


# ---------------------------------------------------------------------------
# ETF expert


def etf_book(cfg: dict, mkt: Market, day: pd.Timestamp, k: int) -> dict[str, float]:
    cols = [c for c in cfg["etf_universe"] if c in mkt.close.columns]
    P = mkt.close[cols + [cfg["cash_symbol"]]].loc[:day]
    ctx = MA.Ctx(P, cfg["est"], cfg["cash_symbol"])
    return MA.monthly_book(ctx, MA.w_dualmom(cols, k), P.index)[P.index[-1]]


# ---------------------------------------------------------------------------
# STR_LT: sector-relative reversal, cost-aware


def srev5(close: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    """phase-14 srev5: -(5-day return minus the sector's same-day median)."""
    return -X.group_demean(X.ret(close, 5), sectors)


def bounce_beta(x: pd.DataFrame, open_: pd.DataFrame, members: pd.DataFrame,
                sectors: dict[str, str], c: dict) -> pd.Series:
    """beta_t: slope through 0 of the realised next-`horizon` sector-relative
    open-to-open return on x, pooled over member cells of the last `win`
    sessions whose label ended >= `embargo` sessions before t."""
    h = c["horizon"]
    fwd = open_.shift(-(h + 1)) / open_.shift(-1) - 1.0
    y = X.group_demean(fwd, sectors)
    xc = x.clip(-c["x_clip"], c["x_clip"])
    ok = members.reindex_like(x).fillna(False).astype(bool) & xc.notna() & y.notna()
    num = (xc * y).where(ok).sum(axis=1)
    den = (xc ** 2).where(ok).sum(axis=1)
    lag = h + 1 + c["embargo"]                     # label of day s is known on s + h + 1
    N = num.shift(lag).rolling(c["win"], min_periods=c["win"] // 2).sum()
    D = den.shift(lag).rolling(c["win"], min_periods=c["win"] // 2).sum()
    return (N / D.where(D > 0)).clip(0.0, c["beta_max"]).fillna(0.0)


def str_lt_picks(prev: list[str], x: pd.Series, beta: float, cost: dict[str, float],
                 core_cost: float, c: dict) -> list[str]:
    """One day of the cost-aware reversal book. `x` = today's srev5 over
    pickable members (priced, member); `prev` = names held."""
    b = (beta * x.clip(-c["x_clip"], c["x_clip"])).dropna()
    cst = lambda s: cost.get(s, 25e-4)
    held = [s for s in prev if s in b.index]
    held = [s for s in held if b[s] >= -(cst(s) + core_cost)]
    cands = [s for s in (b - pd.Series({s: cst(s) for s in b.index})).sort_values(ascending=False).index
             if s not in held]
    while len(held) < c["n"] and cands and b[cands[0]] > cst(cands[0]) + core_cost:
        held.append(cands.pop(0))
    for _ in range(c["max_swaps"]):
        if not held or not cands:
            break
        worst = min(held, key=lambda s: b[s])
        best = cands[0]
        if b[best] - b[worst] <= cst(best) + cst(worst):
            break
        held[held.index(worst)] = cands.pop(0)
    return held


def str_lt_book(close: pd.DataFrame, open_: pd.DataFrame, volume: pd.DataFrame, members: pd.DataFrame,
                sectors: dict[str, str], days: pd.DatetimeIndex, c: dict, flat_bps: float,
                core: str = "SPY", cap: float = 0.2, cost_map: dict | None = None) -> dict:
    """{day: targets} for the replay (one path through `days`, holding state
    in the pick list exactly as the live bot does). cost_map: optional
    {(day, sym): per-side cost} (the phase-14 liquidity map)."""
    stocks = list(members.columns)
    x = srev5(close[stocks], sectors)
    beta = bounce_beta(x, open_[stocks], members, sectors, c)
    out, picks = {}, []
    for d in days:
        row = x.loc[d][members.loc[d].reindex(stocks).fillna(False).values & close.loc[d, stocks].notna().values]
        cost = ({s: cost_map.get((d, s), flat_bps / 1e4) for s in row.index} if cost_map is not None
                else cost_rates(close, volume, d, flat_bps))
        core_cost = cost_map.get((d, core), flat_bps / 1e4) if cost_map is not None \
            else cost_rates(close[[core]], volume[[core]], d, flat_bps).get(core, flat_bps / 1e4)
        picks = str_lt_picks(picks, row, float(beta.loc[d]), cost, core_cost, c)
        out[d] = CS.build_targets(picks, c["core"], core_sym=core, cap=cap)
    return out


def str_lt(cfg: dict, mkt: Market, day: pd.Timestamp, prev: list[str]) -> dict[str, float]:
    c, stocks = cfg["str_lt"], list(mkt.members.columns)
    x = srev5(mkt.close[stocks], mkt.sectors)
    beta = float(bounce_beta(x, mkt.open[stocks], mkt.members, mkt.sectors, c).loc[day])
    ok = mkt.members.loc[day].reindex(stocks).fillna(False).values & mkt.close.loc[day, stocks].notna().values
    cost = cost_rates(mkt.close, mkt.volume, day, cfg["costs"]["flat_bps"])
    core = cfg["core_symbol"]
    picks = str_lt_picks(prev, x.loc[day][ok], beta, cost, cost.get(core, 1e-4), c)
    mkt.extra["str_lt_beta"] = beta
    return CS.build_targets(picks, c["core"], core_sym=core, cap=cfg["max_stock_weight"])


# ---------------------------------------------------------------------------
# ML: phase-14 GBM walk-forward on price/volume features


def price_features(close, open_, volume, spy, sectors) -> dict[str, pd.DataFrame]:
    """The phase-14 price/volume feature panels (scripts/phase14_us.features)."""
    return {"mom12_1": X.ret(close, 252, 21), "mom6_1": X.ret(close, 126, 21), "rev21": -X.ret(close, 21),
            "rev5": -X.ret(close, 5), "vol63": X.vol(close, 63), "beta252": X.beta(close, spy, 252),
            "max21": X.max_ret(close, 21, 5), "hi52": X.hi52(close, 252), "on21": X.overnight(open_, close, 21),
            "id21": X.intraday(open_, close, 21), "dvol": X.dvol_shock(close, volume, 5, 63),
            "srev5": srev5(close, sectors), "on5": X.overnight(open_, close, 5)}


def ml_scores(cfg: dict, mkt: Market, day: pd.Timestamp) -> tuple[pd.Series, dict]:
    """Today's out-of-sample GBM score per member and the drift check.
    One model per month start; the last `fallback.win` sessions are scored
    out of sample so their realised rank IC decides the fall-back."""
    c = cfg["ml"]
    m = mkt.upto(day)
    stocks = list(m.members.columns)
    close, open_ = m.close[stocks], m.open[stocks]
    M = m.members.reindex(index=close.index, columns=stocks).fillna(False).astype(bool)
    f = price_features(close, open_, m.volume[stocks], m.close[cfg["core_symbol"]], m.sectors)
    names = list(c["features"])
    Xr = np.stack([ML.member_rank(f[k], M).values.astype(np.float32) for k in names], axis=-1)
    Y = ML.fwd_open_label(open_, M, c["horizon"]).values
    lin = ML.signed_mean_rank(f, c["features"], M).values
    days = close.index
    p = len(days) - 1
    fits = ML.month_starts(days)
    start = int(fits[fits <= max(0, p - c["fallback"]["win"] - c["horizon"])].max(initial=0))
    S = ML.walk_forward(Xr, M.values, Y, fits, np.arange(0, len(days), c["sample_every"]), c["horizon"],
                        c["embargo"], ML.gbm(c["gbm"]["params"], c["gbm"]["rounds"]), c["min_dates"], lin,
                        start=start)
    ic = ML.rank_ic(S, Y, M.values)
    a = max(start, p - c["fallback"]["win"])
    realised = ic[a:max(a, p - c["horizon"])]
    realised = realised[np.isfinite(realised)]
    mean_ic = float(realised.mean()) if len(realised) else float("nan")
    info = {"mean_ic": mean_ic, "n_ic_days": len(realised),
            "fallback": bool(len(realised) >= c["fallback"]["win"] // 2 and mean_ic <= c["fallback"]["ic_floor"])}
    return pd.Series(S[p], index=stocks).where(M.iloc[p].values).dropna(), info


def ml_book(cfg: dict, mkt: Market, day: pd.Timestamp, qv_targets: dict | None,
            overlay: dict[str, pd.Series], a: pd.Series) -> tuple[dict[str, float], dict]:
    """Top-n by the overlay-weighted score; the QV50p book on fall-back
    months (None from QV50p = keep holding: the caller skips the day)."""
    c = cfg["ml"]
    s, info = ml_scores(cfg, mkt, day)
    if info["fallback"] and qv_targets is not None:
        return qv_targets, {**info, "used": "QV50p fall-back"}
    score = a.get("base", 1.0) * s.rank(pct=True)
    for fam, sig in overlay.items():
        score += a.get(fam, 0.0) * sig.reindex(s.index).rank(pct=True).fillna(0.5)
    picks = CS.pick_top(score, c["n"])
    return CS.build_targets(picks, c["core"], core_sym=cfg["core_symbol"], cap=cfg["max_stock_weight"]), \
        {**info, "used": "gbm+overlay"}


# ---------------------------------------------------------------------------
# optional LLM 8-K expert (phase-14 LLM_AGENT50)


def llm_scores(cfg: dict) -> pd.DataFrame | None:
    p = Path(cfg["llm"]["scores"])
    if not p.exists():
        return None
    sc = pd.read_csv(p)
    sc["accepted"] = pd.to_datetime(sc["accepted"], utc=True)
    return sc


def llm_book(cfg: dict, sc: pd.DataFrame, cal: pd.DatetimeIndex, members: set[str],
             day: pd.Timestamp) -> dict[str, float]:
    """50% SPY + up to n members with a filing in the last `recent`
    sessions and score > 0, ranked by score. A filing at/after 16:00 ET
    belongs to the next session (xsfeat.announcement_day)."""
    c = cfg["llm"]
    s = sc.assign(d0=X.announcement_day(sc["accepted"], cal)).dropna(subset=["d0"])
    lo = cal[max(0, cal.get_loc(day) - c["recent"] + 1)]
    s = s[(s["d0"] >= lo) & (s["d0"] <= day) & (s["score"] > 0) & s["symbol"].isin(members)]
    picks = CS.pick_top(s.groupby("symbol")["score"].last(), c["n"])
    return CS.build_targets(picks, c["core"], core_sym=cfg["core_symbol"], cap=cfg["max_stock_weight"])
