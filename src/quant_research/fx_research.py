"""Free FX carry/trend research using Yahoo FX closes and lagged FRED rates."""
from __future__ import annotations

import io
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_research.holdout_guard import assert_frame_before_holdout, clamp_research_end
from quant_research.multiasset_research import sharpe252, yahoo_chart_daily

PERIODS_PER_YEAR = 252.0
FX_RATES = {
    "EUR": "IR3TIB01EZM156N", "JPY": "IR3TIB01JPM156N", "GBP": "IR3TIB01GBM156N",
    "AUD": "IR3TIB01AUM156N", "CAD": "IR3TIB01CAM156N", "CHF": "IR3TIB01CHM156N",
    "NZD": "IR3TIB01NZM156N", "USD": "IR3TIB01USM156N",
}
FX_TICKERS = {ccy: f"{ccy}USD=X" for ccy in FX_RATES if ccy != "USD"}


def fred_series(series_id: str, cache_dir: Path) -> pd.Series:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"{series_id}.csv"
    if fp.exists():
        out = pd.read_csv(fp, index_col=0, parse_dates=True).iloc[:, 0]
        assert_frame_before_holdout(out.to_frame("rate"), f"FRED {series_id} cache")
        return out
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text = None
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            text = r.text
            break
        except requests.RequestException:
            time.sleep(0.5 + attempt)
    if text is None:
        # Python HTTPS connections to FRED intermittently stall on this VM while
        # curl succeeds; keep the same public endpoint and fail loudly if both do.
        cp = subprocess.run(["curl", "-L", "--max-time", "60", "-sS", url], check=True,
                            capture_output=True, text=True, timeout=70)
        text = cp.stdout
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", "rate"]
    df["date"] = pd.to_datetime(df["date"])
    out = pd.to_numeric(df["rate"], errors="coerce").dropna()
    out.index = pd.DatetimeIndex(df.loc[out.index, "date"])
    out = out / 100.0
    # The series may extend into the sealed window; truncate before caching/use.
    out = out[out.index < pd.Timestamp("2026-06-01")]
    assert_frame_before_holdout(out.to_frame("rate"), f"FRED {series_id}")
    out.to_frame("rate").to_csv(fp)
    return out


def load_fx_data(start: str | pd.Timestamp, end: str | pd.Timestamp, cache_dir: Path) -> dict:
    end = clamp_research_end(end)
    start = pd.Timestamp(start)
    prices = {}
    for ccy, ticker in FX_TICKERS.items():
        prices[ccy] = yahoo_chart_daily(ticker, start, end, Path(cache_dir) / "yahoo_fx")
    px = pd.concat(prices, axis=1).sort_index().ffill(limit=2)
    spot_ret = px.pct_change(fill_method=None)
    monthly = {}
    for ccy, sid in FX_RATES.items():
        monthly[ccy] = fred_series(sid, Path(cache_dir) / "fred")
    rates_m = pd.concat(monthly, axis=1).sort_index()
    # Monthly averages are published with a lag. Shift two observations so a
    # decision cannot use a rate print before it was public.
    rates_lagged = rates_m.shift(2).reindex(spot_ret.index, method="ffill")
    carry = rates_lagged.drop(columns=["USD"]).sub(rates_lagged["USD"], axis=0)
    spy = yahoo_chart_daily("SPY", start, end, Path(cache_dir) / "yahoo_fx").pct_change().dropna()
    assert_frame_before_holdout(spot_ret, "FX spot returns")
    assert_frame_before_holdout(carry, "lagged FX carry rates")
    return {"spot_ret": spot_ret, "carry": carry, "spy": spy}


def month_end_decisions(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().values)


def fx_targets(spot_ret: pd.DataFrame, carry: pd.DataFrame, *, kind: str,
               lookback: int = 126, vol_days: int = 42, n_side: int = 2) -> dict:
    """Monthly signed FX targets. Positive means long foreign/short USD cash."""
    ccys = list(spot_ret.columns)
    levels = (1.0 + spot_ret.fillna(0.0)).cumprod()
    vol = spot_ret.rolling(vol_days, min_periods=vol_days).std() * math.sqrt(PERIODS_PER_YEAR)
    out = {}
    for day in month_end_decisions(spot_ret.index):
        i = spot_ret.index.get_loc(day)
        if i - lookback < 0:
            out[day] = {}
            continue
        mom = levels.iloc[i] / levels.iloc[i - lookback] - 1.0
        c = carry.loc[day, ccys] if day in carry.index else pd.Series(index=ccys, dtype=float)
        if not c.notna().all():
            out[day] = {}
            continue
        longs, shorts = [], []
        if kind in {"fx_carry", "fx_carry_trend"}:
            ranked = c.sort_values(ascending=False)
            longs, shorts = list(ranked.index[:n_side]), list(ranked.index[-n_side:])
            if kind == "fx_carry_trend":
                longs = [x for x in longs if np.isfinite(mom[x]) and mom[x] > 0]
                shorts = [x for x in shorts if np.isfinite(mom[x]) and mom[x] < 0]
        elif kind == "fx_trend":
            longs = [x for x in ccys if np.isfinite(mom[x]) and mom[x] > 0]
            shorts = [x for x in ccys if np.isfinite(mom[x]) and mom[x] < 0]
        else:
            raise ValueError(kind)
        w = {}
        lv = [1.0 / vol.loc[day, x] for x in longs if np.isfinite(vol.loc[day, x]) and vol.loc[day, x] > 0]
        sv = [1.0 / vol.loc[day, x] for x in shorts if np.isfinite(vol.loc[day, x]) and vol.loc[day, x] > 0]
        if lv and sum(lv) > 0:
            for x in longs:
                if np.isfinite(vol.loc[day, x]) and vol.loc[day, x] > 0:
                    w[x] = 0.5 * (1.0 / vol.loc[day, x]) / sum(lv)
        if sv and sum(sv) > 0:
            for x in shorts:
                if np.isfinite(vol.loc[day, x]) and vol.loc[day, x] > 0:
                    w[x] = -0.5 * (1.0 / vol.loc[day, x]) / sum(sv)
        out[day] = {k: float(v) for k, v in w.items() if abs(v) > 1e-9}
    return out


def beta_to(r: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v else float("nan")


def evaluate_fx(spot_ret: pd.DataFrame, carry: pd.DataFrame, targets: dict, spy: pd.Series,
                *, cost_bps: float = 3.0, band: float = 0.02) -> dict:
    """Excess-of-USD-cash FX returns, one-session execution lag and 2% band."""
    days = spot_ret.index
    ccys = list(spot_ret.columns)
    exec_targets = {}
    pos = {d: i for i, d in enumerate(days)}
    for d, tw in targets.items():
        i = pos.get(pd.Timestamp(d))
        if i is not None and i + 1 < len(days):
            exec_targets[i + 1] = tw
    total_asset_ret = spot_ret.fillna(0.0) + carry.reindex(days).ffill().fillna(0.0) / PERIODS_PER_YEAR
    w = pd.Series(0.0, index=ccys)
    rows, cost_rows, turn_rows, weights = [], [], [], []
    for i, day in enumerate(days):
        asset_r = total_asset_ret.iloc[i]
        gross = float((w * asset_r).sum())
        denom = 1.0 + gross
        if denom > 0:
            w = w * (1.0 + asset_r) / denom
        cost = turnover = 0.0
        if i in exec_targets:
            target = pd.Series(0.0, index=ccys)
            for k, v in exec_targets[i].items():
                if k in target.index:
                    target[k] = v
            delta = target - w
            trade = (delta.abs() >= band) | ((target == 0.0) & (w.abs() > 1e-12))
            new = w.copy()
            new.loc[trade.index[trade]] = target.loc[trade.index[trade]]
            dw = new - w
            turnover = float(dw.abs().sum())
            cost = turnover * cost_bps / 1e4
            w = new
        net = gross - cost
        rows.append(net); cost_rows.append(cost); turn_rows.append(turnover); weights.append(w.copy())
    r = pd.Series(rows, index=days)
    eq = (1.0 + r).cumprod()
    contrib = pd.DataFrame(weights, index=days).shift(1).fillna(0.0) * total_asset_ret
    positive = contrib.sum().clip(lower=0.0)
    possum = float(positive.sum())
    yearly = {str(y): sharpe252(g) for y, g in r.groupby(r.index.year)}
    best = max(yearly, key=yearly.get) if yearly else None
    ex = r[r.index.year != int(best)] if best else r
    return {
        "daily": pd.DataFrame({"net": r, "cost": pd.Series(cost_rows, index=days), "turnover": pd.Series(turn_rows, index=days)}),
        "net_sharpe": sharpe252(r), "gross_sharpe": sharpe252(r + pd.Series(cost_rows, index=days)),
        "sharpe_ex_best_year": sharpe252(ex), "best_year": best, "yearly_sharpe": yearly,
        "mdd": float((eq / eq.cummax() - 1.0).min()),
        "turnover_ann": float(np.mean(turn_rows) * PERIODS_PER_YEAR), "costs": float(np.sum(cost_rows)),
        "beta_spy": beta_to(r, spy), "top_symbol_pnl_share": float(positive.max() / possum) if possum > 0 else float("nan"),
        "n_days": len(r), "start": str(days.min().date()), "end": str(days.max().date()),
    }


def fx_kill_result(base: dict, stress: dict) -> list[str]:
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


def run_fx_trial(data: dict, kind: str) -> dict:
    spot, carry, spy = data["spot_ret"], data["carry"], data["spy"]
    target_kind = "fx_carry" if kind == "fx_carry3" else kind
    targets = fx_targets(spot, carry, kind=target_kind, n_side=3 if kind == "fx_carry3" else 2)
    base = evaluate_fx(spot, carry, targets, spy, cost_bps=3.0)
    stress = evaluate_fx(spot, carry, targets, spy, cost_bps=6.0)
    kills = fx_kill_result(base, stress)
    return {"base": base, "stress_2x": stress, "kill_rules": kills, "passed": not kills, "targets": targets}
