"""CoinMetrics on-chain valuation timing research.

The first deep-loop family is deliberately slow and simple: lagged MVRV bands
size a diversified spot crypto basket.  All feature values are shifted two
calendar days before use because community daily metrics are end-of-day network
measurements, not values knowable at the same day's open.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_research import funding_carry as FC
from quant_research.crypto_microstructure import parse_daily_kline_zip
from quant_research.holdout_guard import (
    assert_frame_before_holdout,
    assert_research_window,
    clamp_research_end,
)

PERIODS_PER_YEAR = 365.0
ONCHAIN_ASSETS = {
    "btc": "BTCUSDT",
    "eth": "ETHUSDT",
    "ltc": "LTCUSDT",
    "bch": "BCHUSDT",
    "xrp": "XRPUSDT",
    "doge": "DOGEUSDT",
    "etc": "ETCUSDT",
}
METRIC = "CapMVRVCur"
PIT_CAP_METRIC = "CapMrktCurUSD"


def sharpe365(r: pd.Series) -> float:
    r = r.dropna()
    sd = float(r.std())
    return float(r.mean() / sd * math.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 and sd > 0 else 0.0


def beta_to(r: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v else float("nan")


def fetch_coinmetrics_mvrv(assets: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                           cache_dir: Path, *, family: str) -> pd.DataFrame:
    """Download keyless community daily MVRV, one asset per request."""
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "CoinMetrics MVRV download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for asset in assets:
        fp = cache_dir / f"{asset}_{METRIC}_{start.date()}_{end.date()}.csv"
        if fp.exists():
            df = pd.read_csv(fp, parse_dates=["time"])
        else:
            params = {
                "assets": asset,
                "metrics": METRIC,
                "frequency": "1d",
                "start_time": str(start.date()),
                "end_time": str(end.date()),
                "page_size": 10000,
            }
            r = requests.get("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
                             params=params, timeout=30)
            r.raise_for_status()
            rows = r.json().get("data", [])
            df = pd.DataFrame(rows)
            if df.empty:
                raise RuntimeError(f"CoinMetrics returned no {METRIC} rows for {asset}")
            df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
            df.to_csv(fp, index=False)
            time.sleep(0.7)
        out = df[["time", METRIC]].copy()
        out["asset"] = asset
        out[METRIC] = pd.to_numeric(out[METRIC], errors="coerce")
        frames.append(out.rename(columns={"time": "date", METRIC: "mvrv"}))
    data = pd.concat(frames, ignore_index=True)
    data = data[(data["date"] >= start) & (data["date"] <= end)].copy()
    assert_frame_before_holdout(data, "CoinMetrics MVRV", date_col="date", family=family)
    return data.reset_index(drop=True)


def fetch_coinmetrics_pit_universe(assets: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                                   cache_dir: Path, *, family: str) -> pd.DataFrame:
    """Load lagged MVRV plus contemporaneous market cap for PIT ranking.

    The ranking is computed from the full free CoinMetrics asset catalogue, not
    from today's survivors.  Assets without a plain ticker are retained in the
    ranking data but are filtered when mapping to executable Binance symbols.
    """
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "CoinMetrics PIT universe download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"pit_v2_{start.date()}_{end.date()}.csv"
    if fp.exists():
        data = pd.read_csv(fp, parse_dates=["date"])
    else:
        params = {
            "assets": ",".join(assets),
            "metrics": f"{METRIC},{PIT_CAP_METRIC}",
            "frequency": "1d",
            "start_time": str(start.date()),
            "end_time": str(end.date()),
            "page_size": 10000,
        }
        url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
        rows = []
        while url:
            r = requests.get(url, params=params if url.endswith("asset-metrics") else None, timeout=90)
            r.raise_for_status()
            payload = r.json()
            rows.extend(payload.get("data", []))
            url = payload.get("next_page_url")
            params = None
        if not rows:
            raise RuntimeError("CoinMetrics returned no PIT universe rows")
        data = pd.DataFrame(rows).rename(columns={"time": "date"})
        data["date"] = pd.to_datetime(data["date"]).dt.tz_localize(None)
        for col in (METRIC, PIT_CAP_METRIC):
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data.to_csv(fp, index=False)
    data = data[(data["date"] >= start) & (data["date"] <= end)].copy()
    data = data.rename(columns={METRIC: "mvrv", PIT_CAP_METRIC: "market_cap_usd"})
    assert_frame_before_holdout(data, "CoinMetrics PIT universe", date_col="date", family=family)
    return data.reset_index(drop=True)


def pit_top_assets(metrics: pd.DataFrame, *, top_n: int) -> pd.DataFrame:
    """Return the daily top-N market-cap assets with usable MVRV values."""
    cap_col = "market_cap_usd" if "market_cap_usd" in metrics else PIT_CAP_METRIC
    mvrv_col = "mvrv" if "mvrv" in metrics else METRIC
    x = metrics.dropna(subset=[mvrv_col, cap_col]).copy()
    x["rank"] = x.groupby("date")[cap_col].rank(method="first", ascending=False)
    return x[x["rank"] <= int(top_n)][["date", "asset", mvrv_col, cap_col]].copy()


def load_spot_daily(symbols: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp,
                    cache_dir: Path, *, family: str) -> pd.DataFrame:
    """Download Binance spot daily klines for a pre-seal research window."""
    end = clamp_research_end(end, family=family)
    start = pd.Timestamp(start)
    assert_research_window(start, end, "Binance spot daily download", family=family)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = FC.month_range(start, end)

    def one_symbol(symbol: str) -> pd.DataFrame:
        fp = cache_dir / f"{symbol}_{start.date()}_{end.date()}.pkl"
        if fp.exists():
            return pd.read_pickle(fp)
        parts = []
        for month in months:
            url = FC.kline_url("spot", symbol, month, "https://data.binance.vision", "1d")
            content = FC.fetch_bytes(url, 30, 2)
            if content is not None:
                x = parse_daily_kline_zip(content, symbol).rename(columns={"perp": "symbol"})
                parts.append(x)
        if not parts:
            raise RuntimeError(f"no spot daily klines for {symbol}")
        df = pd.concat(parts, ignore_index=True)
        df.to_pickle(fp)
        return df

    with ThreadPoolExecutor(max_workers=min(7, len(symbols))) as pool:
        frames = list(pool.map(one_symbol, symbols))
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["date"] >= start) & (out["date"] <= end)].copy()
    assert_frame_before_holdout(out, "Binance spot daily", date_col="date", family=family)
    return out.reset_index(drop=True)


def mvrv_score(x: float) -> int:
    """Predeclared valuation score: cheaper measured value means larger allocation."""
    if not np.isfinite(x):
        return 0
    if x < 1.0:
        return 3
    if x < 2.0:
        return 2
    if x < 3.0:
        return 1
    return 0


def build_mvrv_targets(prices: pd.DataFrame, metrics: pd.DataFrame, *,
                       eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                       min_adv30_usd: float = 1.0e7,
                       volatility_target: float | None = None,
                       volatility_lookback: int = 60,
                       pit_assets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Construct causal decision-date rows and target weights.

    Metric date T is first used on decision date T+2.  Returns are open-to-open;
    the return for decision date D is not used as an input, only as the outcome.
    """
    assert_frame_before_holdout(prices, "on-chain price input", date_col="date", family="crypto_onchain_timing")
    assert_frame_before_holdout(metrics, "on-chain metric input", date_col="date", family="crypto_onchain_timing")
    frames = []
    inv = {v: k for k, v in ONCHAIN_ASSETS.items()}
    for symbol, g in prices.groupby("symbol", sort=True):
        asset = inv.get(symbol, symbol.removesuffix("USDT").lower())
        g = g.set_index("date").sort_index()
        m = metrics[metrics["asset"] == asset].set_index("date").sort_index()["mvrv"]
        daily_m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="D")).ffill()
        known = daily_m.shift(2).reindex(g.index).ffill()
        out = pd.DataFrame(index=g.index)
        out["symbol"] = symbol
        out["asset"] = asset
        out["open"] = g["open"].astype(float)
        out["mvrv_known"] = known
        out["score"] = [mvrv_score(x) for x in known]
        if pit_assets is not None:
            selected = pit_assets[pit_assets["asset"] == asset].set_index("date").index
            out["pit_selected"] = out.index.isin(selected)
        else:
            out["pit_selected"] = True
        quote = g["quote_volume"].astype(float)
        out["adv30"] = quote.shift(1).rolling(30, min_periods=30).mean()
        out["fwd_ret"] = out["open"].shift(-1) / out["open"] - 1.0
        known_ret = out["fwd_ret"].shift(1)
        out["vol60_ann"] = known_ret.rolling(int(volatility_lookback), min_periods=int(volatility_lookback)).std() * math.sqrt(PERIODS_PER_YEAR)
        if volatility_target is None:
            out["vol_scale"] = 1.0
        else:
            scale = float(volatility_target) / out["vol60_ann"]
            out["vol_scale"] = scale.clip(upper=1.0).fillna(0.0)
        frames.append(out.reset_index())
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[(frame["date"] >= pd.Timestamp(eval_start)) & (frame["date"] <= pd.Timestamp(eval_end))].copy()
    frame["eligible"] = (frame["adv30"] >= float(min_adv30_usd)) & frame["mvrv_known"].notna() & frame["fwd_ret"].notna() & frame["pit_selected"]
    frame["raw_weight"] = 0.05 * frame["score"].astype(float) * frame["vol_scale"].astype(float)
    frame.loc[~frame["eligible"], "raw_weight"] = 0.0
    total = frame.groupby("date")["raw_weight"].transform("sum")
    scale = np.minimum(1.0, 0.30 / total.replace(0.0, np.nan))
    frame["weight"] = frame["raw_weight"] * pd.Series(scale, index=frame.index).fillna(1.0)
    return frame


def spot_cost_rate(adv30: pd.Series, multiplier: float = 1.0) -> pd.Series:
    slip = np.select([adv30 >= 1.0e8, adv30 >= 5.0e7], [2.0, 5.0], default=10.0)
    return pd.Series((10.0 + slip) / 1e4, index=adv30.index) * float(multiplier)


def evaluate_mvrv_targets(frame: pd.DataFrame, *, cost_multiplier: float = 1.0,
                          rebalance_weekday: int | None = None) -> dict:
    """Evaluate drifting long/cash spot weights with execution at decision opens.

    If ``rebalance_weekday`` is set, target changes execute only on that weekday;
    positions drift without cost on other days.
    """
    rows, contrib_parts, weight_parts = [], [], []
    cur_w = pd.Series(dtype=float)
    for day, g in frame.groupby("date", sort=True):
        g = g.set_index("symbol").sort_index()
        desired = g["weight"].astype(float)
        desired = desired[desired.abs() > 0.0]
        idx = desired.index.union(cur_w.index)
        before = cur_w.reindex(idx).fillna(0.0)
        target = desired.reindex(idx).fillna(0.0)
        if rebalance_weekday is not None and pd.Timestamp(day).weekday() != int(rebalance_weekday):
            target = before.copy()
        delta = target - before
        adv = g["adv30"].reindex(idx).fillna(1.0e7)
        cost = float((delta.abs() * spot_cost_rate(adv, cost_multiplier)).sum())
        turnover = float(delta.abs().sum())
        fwd = g["fwd_ret"].reindex(idx).fillna(0.0)
        w = target
        gross = float((w * fwd).sum())
        net = gross - cost
        rows.append({"date": pd.Timestamp(day), "gross": gross, "net": net, "costs": cost, "turnover": turnover})
        contrib_parts.append((w * fwd).rename(pd.Timestamp(day)))
        weight_parts.append(w.rename(pd.Timestamp(day)))
        denom = 1.0 + net
        cur_w = (w * (1.0 + fwd) / denom) if denom > 0 else w
        cur_w = cur_w[cur_w.abs() > 1e-12]
    if not rows:
        raise RuntimeError("no on-chain evaluation rows")
    daily = pd.DataFrame(rows).set_index("date")
    contrib = pd.DataFrame(contrib_parts).fillna(0.0)
    weights = pd.DataFrame(weight_parts).fillna(0.0)
    btc = frame[frame["symbol"] == "BTCUSDT"].set_index("date")["fwd_ret"].reindex(daily.index)
    ret = daily["net"]
    eq = (1.0 + ret).cumprod()
    positive = contrib.sum().clip(lower=0.0)
    pos_sum = float(positive.sum())
    yearly = {str(y): sharpe365(x) for y, x in ret.groupby(ret.index.year)}
    best_year = max(yearly, key=yearly.get) if yearly else None
    ex = ret[ret.index.year != int(best_year)] if best_year else ret
    return {
        "daily": daily, "contrib": contrib, "weights": weights,
        "net_sharpe": sharpe365(ret), "gross_sharpe": sharpe365(daily["gross"]),
        "sharpe_ex_best_year": sharpe365(ex), "best_year": best_year, "yearly_sharpe": yearly,
        "mdd": float((eq / eq.cummax() - 1.0).min()),
        "turnover_ann": float(daily["turnover"].mean() * PERIODS_PER_YEAR),
        "costs": float(daily["costs"].sum()), "beta_btc": beta_to(ret, btc),
        "top_symbol_pnl_share": float(positive.max() / pos_sum) if pos_sum > 0 else float("nan"),
        "n_days": len(ret), "start": str(ret.index.min().date()), "end": str(ret.index.max().date()),
        "mean_gross_exposure": float(weights.abs().sum(axis=1).mean()),
    }


def mvrv_kill_result(base: dict, stress: dict) -> list[str]:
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
    out = {}
    for k, v in result.items():
        if isinstance(v, pd.DataFrame):
            continue
        if isinstance(v, (dict, int, float, str)) or v is None:
            out[k] = v
    return out


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")

