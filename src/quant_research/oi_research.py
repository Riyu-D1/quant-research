"""Open-interest/price quadrant research on Binance USD-M perpetuals."""
from __future__ import annotations

import io
import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research import funding_carry as FC
from quant_research.crypto_microstructure import KLINE_COLS, NUMERIC_COLS
from quant_research.holdout_guard import (
    assert_frame_before_holdout,
    assert_research_window,
    clamp_research_end,
)

BARS_PER_YEAR = 6.0 * 365.0


def sharpe4h(r: pd.Series) -> float:
    r = r.dropna()
    sd = float(r.std())
    return float(r.mean() / sd * math.sqrt(BARS_PER_YEAR)) if len(r) > 1 and sd > 0 else 0.0


def beta_to(r: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v else float("nan")


def parse_metrics_zip(content: bytes, symbol: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one metrics csv in zip, got {names}")
        df = pd.read_csv(z.open(names[0]))
    out = pd.DataFrame({
        "time": pd.to_datetime(df["create_time"]).dt.tz_localize(None),
        "symbol": symbol,
        "oi": pd.to_numeric(df["sum_open_interest"], errors="coerce"),
        "oi_value": pd.to_numeric(df["sum_open_interest_value"], errors="coerce"),
    }).dropna(subset=["time", "oi"])
    return out


def metrics_url(symbol: str, day: pd.Timestamp) -> str:
    d = str(day.date())
    return f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"


def download_metrics(symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                     cache_dir: Path, *, family: str, workers: int = 12) -> pd.DataFrame:
    """Download/cache daily metrics ZIPs for a pre-seal window."""
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "Binance metrics download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(start, end, freq="D")

    def one(symbol: str) -> pd.DataFrame:
        fp = cache_dir / f"{symbol}_{start.date()}_{end.date()}.pkl"
        if fp.exists():
            return pd.read_pickle(fp)
        parts = []
        for day in days:
            content = FC.fetch_bytes(metrics_url(symbol, day), 30, 2)
            if content is not None:
                parts.append(parse_metrics_zip(content, symbol))
        if not parts:
            raise RuntimeError(f"no metrics for {symbol}")
        df = pd.concat(parts, ignore_index=True)
        df.to_pickle(fp)
        return df

    with ThreadPoolExecutor(max_workers=min(int(workers), len(symbols))) as pool:
        frames = list(pool.map(one, symbols))
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["time"] >= start) & (out["time"] < end + pd.Timedelta(days=1))].copy()
    assert_frame_before_holdout(out, "Binance open-interest metrics", date_col="time", family=family)
    return out.reset_index(drop=True)


def parse_perp_4h_zip(content: bytes, symbol: str) -> pd.DataFrame:
    raw = FC.zip_csv_bytes(content)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLS, dtype=str)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "quote_volume"])
    out = pd.DataFrame({
        "time": FC.epoch_to_utc_naive(df["open_time"]),
        "symbol": symbol,
        "open": df["open"],
        "quote_volume": df["quote_volume"],
    })
    return out.dropna(subset=["time"])


def download_perp_4h(symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                     cache_dir: Path, *, family: str, workers: int = 8) -> pd.DataFrame:
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "Binance 4h perp download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = FC.month_range(start, end)

    def one(symbol: str) -> pd.DataFrame:
        fp = cache_dir / f"{symbol}_{start.date()}_{end.date()}.pkl"
        if fp.exists():
            return pd.read_pickle(fp)
        parts = []
        for month in months:
            url = FC.kline_url("futures/um", symbol, month, "https://data.binance.vision", "4h")
            content = FC.fetch_bytes(url, 30, 2)
            if content is not None:
                parts.append(parse_perp_4h_zip(content, symbol))
        if not parts:
            raise RuntimeError(f"no 4h perp klines for {symbol}")
        df = pd.concat(parts, ignore_index=True)
        df.to_pickle(fp)
        return df

    with ThreadPoolExecutor(max_workers=min(int(workers), len(symbols))) as pool:
        frames = list(pool.map(one, symbols))
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["time"] >= start) & (out["time"] < end + pd.Timedelta(days=1))].copy()
    assert_frame_before_holdout(out, "Binance 4h perp klines", date_col="time", family=family)
    return out.reset_index(drop=True)


def download_funding(symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                     cache_dir: Path, *, family: str, workers: int = 8) -> pd.DataFrame:
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "Binance funding download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = FC.month_range(start, end)

    def one(symbol: str) -> pd.DataFrame:
        fp = cache_dir / f"{symbol}_{start.date()}_{end.date()}.pkl"
        if fp.exists():
            return pd.read_pickle(fp)
        parts = []
        for month in months:
            content = FC.fetch_bytes(FC.funding_url(symbol, month, "https://data.binance.vision"), 30, 2)
            if content is not None:
                parts.append(FC.parse_funding_zip(content, symbol))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["time", "rate", "interval_hours", "perp"])
        df.to_pickle(fp)
        return df

    with ThreadPoolExecutor(max_workers=min(int(workers), len(symbols))) as pool:
        frames = list(pool.map(one, symbols))
    out = pd.concat(frames, ignore_index=True)
    assert_frame_before_holdout(out, "Binance funding events", date_col="time", family=family)
    return out.reset_index(drop=True)


def build_quadrant_frame(prices: pd.DataFrame, metrics: pd.DataFrame, funding: pd.DataFrame, *,
                         eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                         min_adv20_usd: float = 5.0e6) -> pd.DataFrame:
    """Build causal 4h quadrant rows.

    At bar-open time T, inputs are the just-completed open-to-open return and
    the open-interest change ending at the latest 5-minute metric timestamp no
    later than T. The forward open-to-open return is outcome-only.
    """
    assert_frame_before_holdout(prices, "OI price input", date_col="time", family="crypto_open_interest_cross_section")
    assert_frame_before_holdout(metrics, "OI metrics input", date_col="time", family="crypto_open_interest_cross_section")
    frames = []
    f = funding.copy()
    if len(f):
        f["date"] = pd.to_datetime(f["time"]).dt.floor("D")
        f["symbol"] = f["perp"]
        fdaily = f.groupby(["symbol", "date"])["rate"].sum().rename("funding_day").reset_index()
    else:
        fdaily = pd.DataFrame(columns=["symbol", "date", "funding_day"])
    for symbol, g in prices.groupby("symbol", sort=True):
        g = g.set_index("time").sort_index()
        m = metrics[metrics["symbol"] == symbol].set_index("time").sort_index()["oi"]
        # Metrics are five-minute snapshots. Using asof means a snapshot is
        # never taken from the future; stale snapshots are rejected after 10m.
        oi_now = m.reindex(g.index, method="ffill", tolerance=pd.Timedelta(minutes=10))
        out = pd.DataFrame(index=g.index)
        out["symbol"] = symbol
        out["open"] = g["open"].astype(float)
        out["ret4"] = out["open"] / out["open"].shift(1) - 1.0
        out["oi"] = oi_now
        out["oi_chg4"] = oi_now / oi_now.shift(1) - 1.0
        out["adv20"] = g["quote_volume"].astype(float).shift(1).rolling(20, min_periods=20).mean()
        out["fwd_ret"] = out["open"].shift(-1) / out["open"] - 1.0
        frames.append(out.reset_index())
    frame = pd.concat(frames, ignore_index=True)
    frame["time"] = pd.to_datetime(frame["time"])
    frame["date"] = frame["time"].dt.floor("D")
    frame = frame.merge(fdaily, on=["symbol", "date"], how="left")
    frame["funding_bar"] = frame["funding_day"].fillna(0.0) / 6.0
    frame = frame[(frame["time"] >= pd.Timestamp(eval_start)) & (frame["time"] < pd.Timestamp(eval_end) + pd.Timedelta(days=1))].copy()
    frame["eligible"] = (
        (frame["adv20"] >= float(min_adv20_usd)) & frame["ret4"].notna()
        & frame["oi_chg4"].notna() & np.isfinite(frame["oi_chg4"]) & frame["fwd_ret"].notna()
    )
    up_down = (frame["ret4"] < 0.0) & (frame["oi_chg4"] < 0.0)
    down_up = (frame["ret4"] > 0.0) & (frame["oi_chg4"] > 0.0)
    frame["score"] = np.select([up_down, down_up], [1.0, -1.0], default=0.0)
    frame.loc[~frame["eligible"], "score"] = 0.0

    def weights(g: pd.DataFrame) -> pd.Series:
        longs = g["score"] > 0.0
        shorts = g["score"] < 0.0
        out = pd.Series(0.0, index=g.index)
        if longs.sum() >= 3 and shorts.sum() >= 3:
            out.loc[longs] = 0.5 / float(longs.sum())
            out.loc[shorts] = -0.5 / float(shorts.sum())
        return out

    frame["weight"] = frame.groupby("time", group_keys=False).apply(weights, include_groups=False)
    return frame


def build_reversal_frame(prices: pd.DataFrame, funding: pd.DataFrame, *,
                         eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                         lookback_days: int = 30, losers: int = 3, winners: int = 3,
                         min_adv20_usd: float = 5.0e6, rebalance_weekday: int = 0) -> pd.DataFrame:
    """Build a fixed weekly loser-minus-winner daily perpetual book."""
    assert_frame_before_holdout(prices, "reversal price input", date_col="date", family="crypto_cross_section")
    frames = []
    for symbol, g in prices.groupby("perp", sort=True):
        g = g.set_index("date").sort_index()
        out = pd.DataFrame(index=g.index)
        out["symbol"] = symbol
        out["open"] = g["open"].astype(float)
        out["adv20"] = g["quote_volume"].astype(float).shift(1).rolling(20, min_periods=20).mean()
        out["past_ret"] = out["open"] / out["open"].shift(int(lookback_days)) - 1.0
        out["fwd_ret"] = out["open"].shift(-1) / out["open"] - 1.0
        frames.append(out.reset_index())
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"])
    f = funding.copy()
    if len(f):
        f["date"] = pd.to_datetime(f["time"]).dt.floor("D")
        f = f.groupby(["perp", "date"], as_index=False)["rate"].sum().rename(columns={"rate": "funding_day"})
    else:
        f = pd.DataFrame(columns=["perp", "date", "funding_day"])
    frame = frame.merge(f, on=["perp", "date"], how="left") if "perp" in frame else frame
    if "perp" not in frame:
        frame["perp"] = frame["symbol"]
        frame = frame.drop(columns=["funding_day"], errors="ignore").merge(f, on=["perp", "date"], how="left")
    frame["funding_day"] = pd.to_numeric(frame["funding_day"], errors="coerce").fillna(0.0)
    frame = frame[(frame["date"] >= pd.Timestamp(eval_start)) & (frame["date"] <= pd.Timestamp(eval_end))].copy()
    frame["eligible"] = (frame["adv20"] >= float(min_adv20_usd)) & frame["past_ret"].notna() & frame["fwd_ret"].notna()
    frame["weight"] = 0.0
    for day, idx in frame.groupby("date").groups.items():
        if pd.Timestamp(day).weekday() != int(rebalance_weekday):
            continue
        g = frame.loc[idx]
        valid = g[g["eligible"]].sort_values("past_ret")
        if len(valid) < int(losers) + int(winners):
            continue
        frame.loc[valid.head(int(losers)).index, "weight"] = 0.5 / int(losers)
        frame.loc[valid.tail(int(winners)).index, "weight"] = -0.5 / int(winners)
    frame["weight"] = frame.groupby("symbol")["weight"].ffill().fillna(0.0)
    return frame


def build_pair_frame(prices: pd.DataFrame, funding: pd.DataFrame, *,
                     eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                     lookback_days: int = 60, entry_z: float = 1.5, exit_z: float = 0.5) -> pd.DataFrame:
    """Build a fixed BTC/ETH daily spread mean-reversion book."""
    assert_frame_before_holdout(prices, "pair price input", date_col="date", family="crypto_cross_section")
    x = prices[prices["perp"].isin(["BTCUSDT", "ETHUSDT"])].pivot(index="date", columns="perp", values="open").sort_index()
    ratio = np.log(x["BTCUSDT"] / x["ETHUSDT"])
    z = (ratio - ratio.shift(1).rolling(int(lookback_days), min_periods=int(lookback_days)).mean()) / ratio.shift(1).rolling(int(lookback_days), min_periods=int(lookback_days)).std()
    state = 0
    states = []
    for value in z:
        if np.isfinite(value):
            if value >= float(entry_z):
                state = -1
            elif value <= -float(entry_z):
                state = 1
            elif abs(value) <= float(exit_z):
                state = 0
        states.append(state)
    daily = pd.DataFrame({"date": x.index, "z": z, "state": states})
    daily = daily[(daily.date >= pd.Timestamp(eval_start)) & (daily.date <= pd.Timestamp(eval_end))].copy()
    fwd = x.shift(-1) / x - 1.0
    funding_map = funding.copy()
    if len(funding_map):
        funding_map["date"] = pd.to_datetime(funding_map["time"]).dt.floor("D")
        funding_map = funding_map.groupby(["date", "perp"], as_index=False)["rate"].sum()
    rows = []
    for _, row in daily.iterrows():
        d = row["date"]
        fund = funding_map[funding_map.date == d].set_index("perp")["rate"] if len(funding_map) else pd.Series(dtype=float)
        for symbol in ("BTCUSDT", "ETHUSDT"):
            direction = float(row["state"] if symbol == "BTCUSDT" else -row["state"])
            rows.append({"date": d, "symbol": symbol, "open": x.loc[d, symbol], "adv20": 1.0e8,
                         "past_ret": row["z"], "fwd_ret": fwd.loc[d, symbol],
                         "funding_day": float(fund.get(symbol, 0.0)), "weight": 0.5 * direction})
    return pd.DataFrame(rows)


def build_dvol_frame(prices: pd.DataFrame, funding: pd.DataFrame, dvol: pd.DataFrame, *,
                     eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                     realized_lookback_days: int = 20, entry_spread_vol_points: float = 5.0,
                     exit_spread_vol_points: float = 2.0) -> pd.DataFrame:
    """Build a fixed causal DVOL-minus-realized BTC/ETH hedge."""
    assert_frame_before_holdout(prices, "DVOL price input", date_col="date", family="crypto_volatility_risk_premium")
    x = prices[prices["perp"].isin(["BTCUSDT", "ETHUSDT"])].pivot(index="date", columns="perp", values="open").sort_index()
    btc_ret = x["BTCUSDT"].pct_change()
    realized = btc_ret.shift(1).rolling(int(realized_lookback_days), min_periods=int(realized_lookback_days)).std() * np.sqrt(365.0) * 100.0
    v = dvol.copy()
    v["date"] = pd.to_datetime(v["date"]).dt.floor("D")
    signal = v.set_index("date")["close"].shift(1).reindex(x.index) - realized
    state = 0
    states = []
    for value in signal:
        if np.isfinite(value):
            if value >= float(entry_spread_vol_points):
                state = -1
            elif value <= -float(entry_spread_vol_points):
                state = 1
            elif abs(value) <= float(exit_spread_vol_points):
                state = 0
        states.append(state)
    daily = pd.DataFrame({"date": x.index, "signal": signal, "state": states})
    daily = daily[(daily.date >= pd.Timestamp(eval_start)) & (daily.date <= pd.Timestamp(eval_end))].copy()
    fwd = x.shift(-1) / x - 1.0
    daily = daily[daily["date"].map(lambda d: fwd.loc[d].notna().all())].copy()
    funding_map = funding.copy()
    if len(funding_map):
        funding_map["date"] = pd.to_datetime(funding_map["time"]).dt.floor("D")
        funding_map = funding_map.groupby(["date", "perp"], as_index=False)["rate"].sum()
    rows = []
    for _, row in daily.iterrows():
        d = row["date"]
        fund = funding_map[funding_map.date == d].set_index("perp")["rate"] if len(funding_map) else pd.Series(dtype=float)
        for symbol in ("BTCUSDT", "ETHUSDT"):
            direction = float(row["state"] if symbol == "BTCUSDT" else -row["state"])
            rows.append({"date": d, "symbol": symbol, "open": x.loc[d, symbol], "adv20": 1.0e8,
                         "past_ret": row["signal"], "fwd_ret": fwd.loc[d, symbol],
                         "funding_day": float(fund.get(symbol, 0.0)), "weight": 0.5 * direction})
    return pd.DataFrame(rows)


def evaluate_reversal(frame: pd.DataFrame, *, cost_multiplier: float = 1.0) -> dict:
    """Evaluate drifting weekly targets with daily perp costs and funding."""
    rows, contrib_parts, weight_parts = [], [], []
    cur_w = pd.Series(dtype=float)
    for day, g in frame.groupby("date", sort=True):
        g = g.set_index("symbol").sort_index()
        target = g["weight"].astype(float)
        idx = target.index.union(cur_w.index)
        before = cur_w.reindex(idx).fillna(0.0)
        target = target.reindex(idx).fillna(0.0)
        delta = target - before
        adv = g["adv20"].reindex(idx).fillna(5.0e6)
        cost = float((delta.abs() * tiered_perp_cost(adv, cost_multiplier)).sum())
        fwd = g["fwd_ret"].reindex(idx).fillna(0.0)
        fund = g["funding_day"].reindex(idx).fillna(0.0)
        gross = float((target * (fwd - fund)).sum())
        net = gross - cost
        rows.append({"date": pd.Timestamp(day), "gross": gross, "net": net, "costs": cost,
                     "turnover": float(delta.abs().sum()), "funding": float((-target * fund).sum()),
                     "active": float((target.abs() > 0).any())})
        contrib_parts.append((target * (fwd - fund)).rename(pd.Timestamp(day)))
        weight_parts.append(target.rename(pd.Timestamp(day)))
        denom = 1.0 + net
        cur_w = target * (1.0 + fwd) / denom if denom > 0 else target
        cur_w = cur_w[cur_w.abs() > 1e-12]
    daily = pd.DataFrame(rows).set_index("date")
    contrib = pd.DataFrame(contrib_parts).fillna(0.0)
    weights = pd.DataFrame(weight_parts).fillna(0.0)
    btc = frame[frame["symbol"] == "BTCUSDT"].set_index("date")["fwd_ret"].reindex(daily.index)
    ret = daily["net"]
    eq = (1.0 + ret).cumprod()
    positive = contrib.sum().clip(lower=0.0)
    yearly = {str(y): sharpe4h(x) / math.sqrt(6.0) for y, x in ret.groupby(ret.index.year)}
    best_year = max(yearly, key=yearly.get) if yearly else None
    ex = ret[ret.index.year != int(best_year)] if best_year else ret
    return {"daily": daily, "contrib": contrib, "weights": weights,
            "net_sharpe": float(ret.mean() / ret.std() * math.sqrt(365.0)),
            "gross_sharpe": float(daily["gross"].mean() / daily["gross"].std() * math.sqrt(365.0)),
            "sharpe_ex_best_year": float(ex.mean() / ex.std() * math.sqrt(365.0)),
            "best_year": best_year, "yearly_sharpe": yearly,
            "mdd": float((eq / eq.cummax() - 1.0).min()),
            "turnover_ann": float(daily["turnover"].mean() * 365.0),
            "costs": float(daily["costs"].sum()), "funding_total": float(daily["funding"].sum()),
            "beta_btc": beta_to(ret, btc),
            "top_symbol_pnl_share": float(positive.max() / positive.sum()) if positive.sum() > 0 else float("nan"),
            "n_days": len(ret), "start": str(ret.index.min().date()), "end": str(ret.index.max().date()),
            "time_in_market": float(daily["active"].mean()),
            "mean_gross_exposure": float(weights.abs().sum(axis=1).mean())}


def tiered_perp_cost(adv: pd.Series, multiplier: float = 1.0) -> pd.Series:
    slip = np.select([adv >= 1.0e8, adv >= 5.0e7], [2.0, 5.0], default=10.0)
    return pd.Series((5.0 + slip) / 1e4, index=adv.index) * float(multiplier)


def evaluate_quadrant(frame: pd.DataFrame, *, cost_multiplier: float = 1.0) -> dict:
    rows, contrib_parts, weight_parts = [], [], []
    cur_w = pd.Series(dtype=float)
    for ts, g in frame.groupby("time", sort=True):
        g = g.set_index("symbol").sort_index()
        desired = g["weight"].astype(float)
        desired = desired[desired.abs() > 0.0]
        idx = desired.index.union(cur_w.index)
        before = cur_w.reindex(idx).fillna(0.0)
        target = desired.reindex(idx).fillna(0.0)
        delta = target - before
        adv = g["adv20"].reindex(idx).fillna(5.0e6)
        cost = float((delta.abs() * tiered_perp_cost(adv, cost_multiplier)).sum())
        turnover = float(delta.abs().sum())
        fwd = g["fwd_ret"].reindex(idx).fillna(0.0)
        frate = g["funding_bar"].reindex(idx).fillna(0.0)
        w = target
        price_pl = float((w * fwd).sum())
        funding_pl = float((-w * frate).sum())
        gross = price_pl + funding_pl
        net = gross - cost
        rows.append({"time": pd.Timestamp(ts), "gross": gross, "net": net, "costs": cost,
                     "turnover": turnover, "funding": funding_pl, "active": float((w != 0).any())})
        contrib_parts.append((w * (fwd - frate)).rename(pd.Timestamp(ts)))
        weight_parts.append(w.rename(pd.Timestamp(ts)))
        denom = 1.0 + net
        cur_w = (w * (1.0 + fwd) / denom) if denom > 0 else w
        cur_w = cur_w[cur_w.abs() > 1e-12]
    if not rows:
        raise RuntimeError("no OI evaluation rows")
    daily = pd.DataFrame(rows).set_index("time")
    contrib = pd.DataFrame(contrib_parts).fillna(0.0)
    weights = pd.DataFrame(weight_parts).fillna(0.0)
    btc = frame[frame["symbol"] == "BTCUSDT"].set_index("time")["fwd_ret"].reindex(daily.index)
    ret = daily["net"]
    eq = (1.0 + ret).cumprod()
    positive = contrib.sum().clip(lower=0.0)
    pos_sum = float(positive.sum())
    yearly = {str(y): sharpe4h(x) for y, x in ret.groupby(ret.index.year)}
    best_year = max(yearly, key=yearly.get) if yearly else None
    ex = ret[ret.index.year != int(best_year)] if best_year else ret
    return {
        "daily": daily, "contrib": contrib, "weights": weights,
        "net_sharpe": sharpe4h(ret), "gross_sharpe": sharpe4h(daily["gross"]),
        "sharpe_ex_best_year": sharpe4h(ex), "best_year": best_year, "yearly_sharpe": yearly,
        "mdd": float((eq / eq.cummax() - 1.0).min()),
        "turnover_ann": float(daily["turnover"].mean() * BARS_PER_YEAR),
        "costs": float(daily["costs"].sum()), "funding_total": float(daily["funding"].sum()),
        "beta_btc": beta_to(ret, btc),
        "top_symbol_pnl_share": float(positive.max() / pos_sum) if pos_sum > 0 else float("nan"),
        "n_bars": len(ret), "start": str(ret.index.min()), "end": str(ret.index.max()),
        "time_in_market": float(daily["active"].mean()),
        "mean_gross_exposure": float(weights.abs().sum(axis=1).mean()),
    }


def kill_result(base: dict, stress: dict) -> list[str]:
    kills = []
    if base["net_sharpe"] < 0.7:
        kills.append("net Sharpe < 0.7 on walk-forward")
    if base["sharpe_ex_best_year"] < 0.5:
        kills.append("Sharpe < 0.5 excluding the single best year")
    if stress["net_sharpe"] <= 0.0:
        kills.append("edge disappears at 2x costs")
    if not np.isfinite(base["beta_btc"]) or abs(base["beta_btc"]) > 0.3:
        kills.append("|beta| > 0.3 to BTC")
    if not np.isfinite(base["top_symbol_pnl_share"]) or base["top_symbol_pnl_share"] > 0.5:
        kills.append("more than 50% of P&L from one symbol")
    return kills


def artifact_metrics(result: dict) -> dict:
    return {k: v for k, v in result.items() if not isinstance(v, pd.DataFrame)}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
