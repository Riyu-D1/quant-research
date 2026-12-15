"""Free multi-asset ETF data and causal trend research."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_research import leaderboard as LB
from quant_research.holdout_guard import assert_frame_before_holdout, clamp_research_end

CASH = "CASH"
PERIODS_PER_YEAR = 252.0

ETF_UNIVERSE = ["SPY", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ", "BIL"]
WIDE_ETF_UNIVERSE = [
    "SPY", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ",
    "TIP", "EMB", "XLE", "XLF", "XLK", "XLV", "XLP", "XLY", "XLI", "XLB",
    "XLU", "EWJ", "EWG", "EWU", "EWC", "EWA", "SLV", "USO", "UUP", "FXE", "FXY", "BIL",
]
RISKY_ASSETS = [x for x in ETF_UNIVERSE if x != "BIL"]


def yahoo_chart_daily(symbol: str, start: pd.Timestamp, end: pd.Timestamp, cache_dir: Path) -> pd.Series:
    """Adjusted-close daily series from Yahoo's public no-key chart endpoint."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"{symbol}.csv"
    want = {"start": str(start.date()), "end": str(end.date())}
    mp = cache_dir / f"{symbol}.json"
    if fp.exists() and mp.exists() and json.loads(mp.read_text()) == want:
        out = pd.read_csv(fp, index_col=0, parse_dates=True)["adjclose"]
        assert_frame_before_holdout(out.to_frame("adjclose"), f"{symbol} Yahoo cache")
        return out
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {
        "period1": int(pd.Timestamp(start).timestamp()), "period2": int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp()),
        "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true",
    }
    r = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    result = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(None).normalize()
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose") or result["indicators"]["quote"][0]["close"]
    out = pd.Series(adj, index=ts, name="adjclose").dropna().groupby(level=0).last()
    out = out[(out.index >= start) & (out.index <= end)]
    assert_frame_before_holdout(out.to_frame("adjclose"), f"{symbol} Yahoo download")
    out.to_frame().to_csv(fp)
    mp.write_text(json.dumps(want))
    time.sleep(0.2)
    return out


def load_etf_panel(start: str | pd.Timestamp, end: str | pd.Timestamp, cache_dir: Path,
                   tickers: list[str] | None = None) -> pd.DataFrame:
    end = clamp_research_end(end)
    tickers = tickers or ETF_UNIVERSE
    cols = {}
    for sym in tickers:
        cols[sym] = yahoo_chart_daily(sym, pd.Timestamp(start), pd.Timestamp(end), cache_dir)
    close = pd.concat(cols, axis=1).sort_index()
    # Use common trading days and do not forward-fill risky ETFs: a missing day
    # is not tradable evidence. BIL may have short gaps and is only cash-like.
    close["BIL"] = close["BIL"].ffill(limit=3)
    ret = close.pct_change()
    ret[CASH] = ret["BIL"]
    ret = ret.drop(columns=["BIL"])
    cols_order = [CASH] + [c for c in ret.columns if c != CASH]
    return ret[cols_order]


def month_end_decisions(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().values)


def trailing_levels(ret: pd.DataFrame) -> pd.DataFrame:
    first = ret.notna().cumsum() > 0
    return (1.0 + ret.fillna(0.0)).cumprod().where(first)


def trend_vote_targets(ret: pd.DataFrame, assets: list[str], horizons: tuple[int, ...] = (63, 126, 252),
                       vol_days: int = 42, target_vol: float = 0.10) -> dict:
    """Monthly causal multi-horizon trend, inverse-vol weights and vol targeting."""
    P = trailing_levels(ret)
    daily_vol = ret[assets].rolling(vol_days, min_periods=vol_days).std() * math.sqrt(PERIODS_PER_YEAR)
    targets = {}
    for day in month_end_decisions(ret.index):
        i = ret.index.get_loc(day)
        row = {}
        for a in assets:
            if not np.isfinite(daily_vol.loc[day, a]) or daily_vol.loc[day, a] <= 0:
                continue
            votes = []
            for h in horizons:
                if i - h < 0 or not np.isfinite(P.iloc[i][a]) or not np.isfinite(P.iloc[i - h][a]):
                    votes.append(False)
                else:
                    votes.append(P.iloc[i][a] / P.iloc[i - h][a] - 1.0 > 0.0)
            if any(votes):
                row[a] = (sum(votes) / len(votes)) / daily_vol.loc[day, a]
        if not row:
            targets[day] = {}
            continue
        w = pd.Series(row)
        w = w / w.sum()
        port_vol = float((w * daily_vol.loc[day, w.index]).sum())
        scale = min(1.0, target_vol / port_vol) if port_vol > 0 else 0.0
        targets[day] = {a: float(x * scale) for a, x in w.items() if x * scale > 1e-8}
    return targets


def tsmom_targets(ret: pd.DataFrame, assets: list[str], lookback: int = 252,
                  vol_days: int = 42, target_vol: float = 0.10) -> dict:
    """Monthly 12-month time-series momentum with inverse-vol sizing."""
    P = trailing_levels(ret)
    daily_vol = ret[assets].rolling(vol_days, min_periods=vol_days).std() * math.sqrt(PERIODS_PER_YEAR)
    targets = {}
    for day in month_end_decisions(ret.index):
        i = ret.index.get_loc(day)
        row = {}
        for a in assets:
            if i - lookback < 0 or not np.isfinite(daily_vol.loc[day, a]) or daily_vol.loc[day, a] <= 0:
                continue
            r = P.iloc[i][a] / P.iloc[i - lookback][a] - 1.0
            cashr = P.iloc[i][CASH] / P.iloc[i - lookback][CASH] - 1.0
            if np.isfinite(r) and np.isfinite(cashr) and r > cashr:
                row[a] = 1.0 / daily_vol.loc[day, a]
        if not row:
            targets[day] = {}
            continue
        w = pd.Series(row)
        w = w / w.sum()
        port_vol = float((w * daily_vol.loc[day, w.index]).sum())
        scale = min(1.0, target_vol / port_vol) if port_vol > 0 else 0.0
        targets[day] = {a: float(x * scale) for a, x in w.items()}
    return targets


def sharpe252(r: pd.Series) -> float:
    r = r.dropna()
    sd = float(r.std())
    return float(r.mean() / sd * math.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 and sd > 0 else 0.0


def beta_to(r: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v else float("nan")


def evaluate_etf_book(ret: pd.DataFrame, targets: dict, *, cost_bps: float = 7.5) -> dict:
    cols = list(ret.columns)
    side = np.array([0.0 if c == CASH else cost_bps / 1e4 for c in cols])
    er = np.zeros(len(cols))
    sim = LB.simulate(ret.fillna(0.0), targets, side, er, 0.00003, band=0.02, lag=1,
                      cash=CASH, on_missing="cash")
    r = sim["daily"].dropna()
    if r.empty:
        raise RuntimeError("empty ETF evaluation")
    eq = (1.0 + r).cumprod()
    contrib = sim["weights"].shift(1).fillna(0.0).drop(columns=[CASH], errors="ignore") * ret.drop(columns=[CASH], errors="ignore").fillna(0.0)
    positive = contrib.sum().clip(lower=0.0)
    possum = float(positive.sum())
    yearly = {str(y): sharpe252(g) for y, g in r.groupby(r.index.year)}
    best = max(yearly, key=yearly.get) if yearly else None
    ex = r[r.index.year != int(best)] if best else r
    cash = ret[CASH].reindex(r.index).fillna(0.0)
    excess = r - cash
    gross = r + sim["cost"].reindex(r.index).fillna(0.0)
    gross_excess = gross - cash
    yearly_x = {str(y): sharpe252(g - cash.reindex(g.index).fillna(0.0)) for y, g in excess.groupby(excess.index.year)}
    best_x = max(yearly_x, key=yearly_x.get) if yearly_x else None
    ex = excess[excess.index.year != int(best_x)] if best_x else excess
    return {
        "daily": pd.DataFrame({"net": r, "cost": sim["cost"], "turnover": sim["turnover"]}),
        "net_sharpe": sharpe252(excess), "net_sharpe_rf0": sharpe252(r),
        "gross_sharpe": sharpe252(gross_excess), "gross_sharpe_rf0": sharpe252(gross),
        "sharpe_ex_best_year": sharpe252(ex), "best_year": best_x, "yearly_sharpe": yearly_x,
        "mdd": float((eq / eq.cummax() - 1.0).min()), "turnover_ann": float(sim["turnover"].mean() * PERIODS_PER_YEAR),
        "costs": float(sim["cost"].sum()), "beta_spy": beta_to(r, ret["SPY"]),
        "top_symbol_pnl_share": float(positive.max() / possum) if possum > 0 else float("nan"),
        "n_days": len(r), "start": str(r.index.min().date()), "end": str(r.index.max().date()),
    }


def kill_result(base: dict, stress: dict) -> list[str]:
    kills = []
    if base["net_sharpe"] < 0.7:
        kills.append("net Sharpe < 0.7 on walk-forward")
    if base["sharpe_ex_best_year"] < 0.5:
        kills.append("Sharpe < 0.5 excluding the single best year")
    if stress["net_sharpe"] <= 0.0:
        kills.append("edge disappears at 2x costs")
    if not np.isfinite(base["beta_spy"]) or abs(base["beta_spy"]) > 0.3:
        kills.append("|beta| > 0.3 to SPY")
    if not np.isfinite(base["top_symbol_pnl_share"]) or base["top_symbol_pnl_share"] > 0.5:
        kills.append("more than 50% of P&L from one symbol")
    return kills


def run_etf_trend(ret: pd.DataFrame, kind: str) -> dict:
    assert_frame_before_holdout(ret, "multi-asset trend returns")
    assets = [c for c in ret.columns if c != CASH]
    if kind in {"etf_trend_vote_voltarget", "etf_trend_vote_wide"}:
        targets = trend_vote_targets(ret, assets)
    elif kind == "etf_tsmom12_voltarget":
        targets = tsmom_targets(ret, assets)
    else:
        raise ValueError(kind)
    base = evaluate_etf_book(ret, targets, cost_bps=7.5)
    stress = evaluate_etf_book(ret, targets, cost_bps=15.0)
    kills = kill_result(base, stress)
    return {"base": base, "stress_2x": stress, "kill_rules": kills, "passed": not kills, "targets": targets}
