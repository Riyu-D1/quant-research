"""Purged, embargoed walk-forward crypto microstructure strategy research."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_research.holdout_guard import assert_frame_before_holdout

PERIODS_PER_YEAR = 365.0

FEATURES = [
    "ret_1", "ret_3", "ret_7", "ret_30", "vol_20", "taker_ratio", "taker_z30",
    "volume_z30", "count_z30", "funding_1", "funding_3", "funding_7", "adv_log",
]


@dataclass(frozen=True)
class MicroConfig:
    hypothesis: str
    feature_set: tuple[str, ...]
    horizon_days: int = 1
    train_start: str = "2020-01-01"
    test_start: str = "2023-01-01"
    test_end: str = "2026-05-31"
    min_train_days: int = 365
    refit_every_days: int = 365
    embargo_days: int = 2
    top_bottom: int = 5
    rebalance_days: int = 1
    min_adv30_usd: float = 5.0e7
    train_min_adv30_usd: float = 2.0e7
    cost_multiplier: float = 1.0
    lgbm_params: dict | None = None


def _roll(s: pd.Series, window: int, fn: str) -> pd.Series:
    r = s.rolling(window, min_periods=window)
    return getattr(r, fn)()


def build_feature_frame(daily: pd.DataFrame, horizon_days: int = 1) -> pd.DataFrame:
    """Return decision-date rows using only information available at that open.

    Price/volume features are shifted one completed daily bar. Funding is
    end-labelled, so the funding row dated D is known immediately after the
    D 00:00Z settlement decision point but is not income to a new position.
    """
    assert_frame_before_holdout(daily, "microstructure feature input", date_col="date")
    df = daily.sort_values(["perp", "date"]).copy()
    pieces = []
    for sym, g in df.groupby("perp", sort=False):
        g = g.set_index("date").sort_index().copy()
        open_ = g["open"].astype(float)
        ret1 = open_ / open_.shift(1) - 1.0
        quote = g["quote_volume"].astype(float)
        taker = g["taker_buy_quote_volume"].astype(float) / quote.replace(0.0, np.nan)
        count = g["count"].astype(float)
        funding = g.get("funding", pd.Series(np.nan, index=g.index)).astype(float)
        out = pd.DataFrame(index=g.index)
        out["perp"] = sym
        out["ret_1"] = ret1
        for n in (3, 7, 30):
            out[f"ret_{n}"] = (1.0 + ret1).rolling(n, min_periods=n).apply(np.prod, raw=True) - 1.0
        out["vol_20"] = ret1.rolling(20, min_periods=20).std()
        out["taker_ratio"] = taker.shift(1)
        tm = taker.rolling(30, min_periods=30).mean().shift(1)
        ts = taker.rolling(30, min_periods=30).std().shift(1)
        out["taker_z30"] = (taker.shift(1) - tm) / ts.replace(0.0, np.nan)
        vm = quote.rolling(30, min_periods=30).mean().shift(1)
        out["volume_z30"] = quote.shift(1) / vm - 1.0
        cm = count.rolling(30, min_periods=30).mean().shift(1)
        out["count_z30"] = count.shift(1) / cm - 1.0
        funding_known = funding.shift(1)
        out["funding_1"] = funding_known
        out["funding_3"] = funding_known.rolling(3, min_periods=3).mean()
        out["funding_7"] = funding_known.rolling(7, min_periods=7).mean()
        adv = quote.shift(1).rolling(30, min_periods=30).mean()
        out["adv30"] = adv
        out["adv_log"] = np.log10(adv.replace(0.0, np.nan))
        out["fwd_ret"] = open_.shift(-1) / open_ - 1.0
        out["fwd_funding"] = funding.shift(-1)
        h = max(1, int(horizon_days))
        label_price = open_.shift(-h) / open_ - 1.0
        label_funding = pd.concat([funding.shift(-j) for j in range(1, h + 1)], axis=1).sum(axis=1, min_count=h)
        # Ranking is for a long position: positive funding is paid by longs,
        # so it lowers long-side total return and makes the short more attractive.
        out["label_ret"] = label_price - label_funding
        out["open"] = open_
        pieces.append(out.reset_index())
    return pd.concat(pieces, ignore_index=True)


def feature_columns(cfg: MicroConfig) -> list[str]:
    return list(cfg.feature_set)


def walk_forward_splits(days: pd.DatetimeIndex, cfg: MicroConfig) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Expanding train windows and roughly annual test windows.

    Returns train_start, train_end, test_start, test_end. Train rows near the
    test boundary are additionally purged by horizon+embargo in `fit_predict`.
    """
    test_start = pd.Timestamp(cfg.test_start)
    final_end = min(pd.Timestamp(cfg.test_end), days.max())
    splits = []
    while test_start <= final_end:
        test_end = min(test_start + pd.Timedelta(days=int(cfg.refit_every_days)) - pd.Timedelta(days=1), final_end)
        train_end = test_start - pd.Timedelta(days=1)
        if train_end >= pd.Timestamp(cfg.train_start) + pd.Timedelta(days=int(cfg.min_train_days)):
            splits.append((pd.Timestamp(cfg.train_start), train_end, test_start, test_end))
        test_start = test_end + pd.Timedelta(days=1)
    return splits


def fit_predict(frame: pd.DataFrame, cfg: MicroConfig) -> pd.DataFrame:
    from lightgbm import LGBMRegressor

    cols = feature_columns(cfg)
    df = frame.dropna(subset=["label_ret"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    params = {
        "n_estimators": 120, "learning_rate": 0.05, "num_leaves": 15,
        "min_child_samples": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambda_l2": 5.0, "n_jobs": -1, "verbose": -1,
    }
    if cfg.lgbm_params:
        params.update(cfg.lgbm_params)
    preds = []
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    for tr0, tr1, te0, te1 in walk_forward_splits(days, cfg):
        purge_start = te0 - pd.Timedelta(days=int(cfg.horizon_days) + int(cfg.embargo_days))
        train = df[(df["date"] >= tr0) & (df["date"] < purge_start)].copy()
        train = train[train["adv30"] >= float(cfg.train_min_adv30_usd)]
        test = df[(df["date"] >= te0) & (df["date"] <= te1)].copy()
        train = train.dropna(subset=cols)
        test = test.dropna(subset=cols)
        if train.empty or test.empty:
            continue
        # Cross-sectionally de-mean the forward return so the model learns
        # relative, not market-directional, crypto exposure.
        train["y"] = train["label_ret"] - train.groupby("date")["label_ret"].transform("mean")
        model = LGBMRegressor(**params)
        model.fit(train[cols], train["y"])
        test["prediction"] = model.predict(test[cols])
        preds.append(test[["date", "perp", "prediction", "fwd_ret", "fwd_funding", "adv30", *cols]])
    if not preds:
        raise RuntimeError("no walk-forward prediction rows")
    return pd.concat(preds, ignore_index=True)


def tiered_perp_cost(adv: pd.Series, multiplier: float = 1.0) -> pd.Series:
    slip = np.select([adv >= 1.0e8, adv >= 5.0e7], [2.0, 5.0], default=10.0)
    return ((5.0 + slip) / 1e4) * float(multiplier)


def sharpe365(r: pd.Series) -> float:
    r = r.dropna()
    sd = float(r.std())
    return float(r.mean() / sd * math.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 and sd > 0 else 0.0


def beta(r: pd.Series, bench: pd.Series) -> float:
    d = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    v = float(d["b"].var()) if len(d) > 1 else 0.0
    return float(d["r"].cov(d["b"]) / v) if v else float("nan")


def evaluate_predictions(pred: pd.DataFrame, cfg: MicroConfig, *, cost_multiplier: float = 1.0) -> dict:
    q = int(cfg.top_bottom)
    rows, contrib_parts = [], []
    prev_w = pd.Series(dtype=float)
    last_adv = {}
    for day, g in pred.groupby("date", sort=True):
        g = g.dropna(subset=["prediction", "adv30", "fwd_funding"]).copy()
        g = g[g["adv30"] >= float(cfg.min_adv30_usd)]
        if len(g) < 2 * q:
            prev_w = pd.Series(dtype=float)
            continue
        g = g.sort_values("prediction")
        shorts = g.head(q).copy()
        longs = g.tail(q).copy()
        shorts["weight"] = -0.5 / q
        longs["weight"] = 0.5 / q
        book = pd.concat([shorts, longs])
        w = book.set_index("perp")["weight"]
        all_idx = w.index.union(prev_w.index)
        target_delta = w.reindex(all_idx).fillna(0.0) - prev_w.reindex(all_idx).fillna(0.0)
        fwd = book.set_index("perp")["fwd_ret"].fillna(0.0)
        ffun = book.set_index("perp")["fwd_funding"].fillna(0.0)
        # Daily band-zero rebalancing also undoes notional drift inside a
        # position. Use the first-order dollar move |w*r| for both long and
        # short notionals; this is approximate but materially more honest than
        # charging only name/weight changes.
        drift = (w * fwd).abs()
        for sym, val in book.set_index("perp")["adv30"].items():
            last_adv[sym] = float(val)
        adv_vals = pd.Series({sym: last_adv.get(sym, float(cfg.min_adv30_usd)) for sym in all_idx})
        turnover_vec = target_delta.abs()
        turnover_vec.loc[drift.index] = turnover_vec.loc[drift.index].fillna(0.0) + drift
        adv = adv_vals.reindex(turnover_vec.index).fillna(float(cfg.min_adv30_usd))
        costs = float((turnover_vec * tiered_perp_cost(adv, cost_multiplier)).sum())
        price_pl = float((w * fwd).sum())
        funding_pl = float((-w * ffun).sum())
        gross = price_pl + funding_pl
        net = gross - costs
        rows.append({"date": pd.Timestamp(day), "gross": gross, "net": net, "costs": costs,
                     "turnover": float(turnover_vec.sum()), "price_pl": price_pl, "funding_pl": funding_pl})
        contrib_parts.append((w * (fwd.fillna(0.0) - ffun.fillna(0.0))).rename(pd.Timestamp(day)))
        prev_w = w
    if not rows:
        raise RuntimeError("no investable prediction days")
    daily = pd.DataFrame(rows).set_index("date")
    contrib = pd.DataFrame(contrib_parts).fillna(0.0)
    btc = pred[pred["perp"] == "BTCUSDT"].set_index("date")["fwd_ret"].reindex(daily.index)
    ret = daily["net"]
    eq = (1.0 + ret).cumprod()
    positive = contrib.sum().clip(lower=0.0)
    pos_sum = float(positive.sum())
    top_share = float(positive.max() / pos_sum) if pos_sum > 0 else float("nan")
    yearly = {str(y): sharpe365(g) for y, g in ret.groupby(ret.index.year)}
    if yearly:
        best_year = max(yearly, key=yearly.get)
        ex = ret[ret.index.year != int(best_year)]
    else:
        best_year, ex = None, ret
    return {
        "daily": daily, "contrib": contrib, "net_sharpe": sharpe365(ret),
        "gross_sharpe": sharpe365(daily["gross"]), "sharpe_ex_best_year": sharpe365(ex),
        "best_year": best_year, "yearly_sharpe": yearly, "mdd": float((eq / eq.cummax() - 1.0).min()),
        "turnover_ann": float(daily["turnover"].mean() * PERIODS_PER_YEAR),
        "costs": float(daily["costs"].sum()), "funding": float(daily["funding_pl"].sum()),
        "beta_btc": beta(ret, btc), "top_symbol_pnl_share": top_share,
        "n_days": len(ret), "start": str(ret.index.min().date()), "end": str(ret.index.max().date()),
    }


def evaluate_predictions_holding(pred: pd.DataFrame, cfg: MicroConfig, *, cost_multiplier: float = 1.0) -> dict:
    """Evaluate signed targets with positions allowed to drift between rebalances.

    A rebalance at day D uses information available at that open and is charged
    for the full delta from the drifted book. No hedge resizing cost is charged
    on non-rebalance days. Symbols missing on a day are frozen at zero forward
    return until the next rebalance; this is a documented approximation for
    rare sudden delistings inside a short holding interval.
    """
    q = int(cfg.top_bottom)
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(pred["date"].unique())))
    if len(dates) == 0:
        raise RuntimeError("no prediction rows")
    rebalance_every = max(1, int(cfg.rebalance_days))
    rows, contrib_parts = [], []
    cur_w = pd.Series(dtype=float)
    last_adv = {}
    first = dates[0]
    for day in dates:
        g = pred[pred["date"] == day].dropna(subset=["prediction", "adv30", "fwd_funding"]).copy()
        g = g[g["adv30"] >= float(cfg.min_adv30_usd)]
        target = cur_w.copy()
        if (pd.Timestamp(day) - first).days % rebalance_every == 0 and len(g) >= 2 * q:
            ranked = g.sort_values("prediction")
            shorts = ranked.head(q).copy()
            longs = ranked.tail(q).copy()
            shorts["weight"] = -0.5 / q
            longs["weight"] = 0.5 / q
            target = pd.concat([shorts, longs]).set_index("perp")["weight"]
        all_idx = target.index.union(cur_w.index)
        desired = target.reindex(all_idx).fillna(0.0)
        before = cur_w.reindex(all_idx).fillna(0.0)
        bysym = g.set_index("perp")
        for sym, val in bysym["adv30"].items():
            last_adv[sym] = float(val)
        adv = pd.Series({sym: last_adv.get(sym, float(cfg.min_adv30_usd)) for sym in all_idx})
        delta = desired - before
        turnover_vec = delta.abs()
        costs = float((turnover_vec * tiered_perp_cost(adv, cost_multiplier)).sum())
        fwd = bysym["fwd_ret"].reindex(all_idx).fillna(0.0)
        ffun = bysym["fwd_funding"].reindex(all_idx).fillna(0.0)
        w = desired
        price_pl = float((w * fwd).sum())
        funding_pl = float((-w * ffun).sum())
        gross = price_pl + funding_pl
        net = gross - costs
        rows.append({"date": pd.Timestamp(day), "gross": gross, "net": net, "costs": costs,
                     "turnover": float(turnover_vec.sum()), "price_pl": price_pl, "funding_pl": funding_pl})
        contrib_parts.append((w * (fwd - ffun)).rename(pd.Timestamp(day)))
        # Drift signed notionals relative to equity after the day's price move.
        # Funding and costs affect cash equity but not contract quantity; using
        # gross in the denominator is a first-order approximation.
        denom = 1.0 + gross
        cur_w = (w * (1.0 + fwd) / denom) if denom > 0 else w
        cur_w = cur_w[cur_w.abs() > 1e-12]
    daily = pd.DataFrame(rows).set_index("date")
    contrib = pd.DataFrame(contrib_parts).fillna(0.0)
    btc = pred[pred["perp"] == "BTCUSDT"].set_index("date")["fwd_ret"].reindex(daily.index)
    ret = daily["net"]
    eq = (1.0 + ret).cumprod()
    positive = contrib.sum().clip(lower=0.0)
    pos_sum = float(positive.sum())
    yearly = {str(y): sharpe365(g) for y, g in ret.groupby(ret.index.year)}
    best_year = max(yearly, key=yearly.get) if yearly else None
    ex = ret[ret.index.year != int(best_year)] if best_year else ret
    return {
        "daily": daily, "contrib": contrib, "net_sharpe": sharpe365(ret),
        "gross_sharpe": sharpe365(daily["gross"]), "sharpe_ex_best_year": sharpe365(ex),
        "best_year": best_year, "yearly_sharpe": yearly, "mdd": float((eq / eq.cummax() - 1.0).min()),
        "turnover_ann": float(daily["turnover"].mean() * PERIODS_PER_YEAR),
        "costs": float(daily["costs"].sum()), "funding": float(daily["funding_pl"].sum()),
        "beta_btc": beta(ret, btc), "top_symbol_pnl_share": float(positive.max() / pos_sum) if pos_sum > 0 else float("nan"),
        "n_days": len(ret), "start": str(ret.index.min().date()), "end": str(ret.index.max().date()),
    }


def run_micro_factor_trial(daily: pd.DataFrame, cfg: MicroConfig, factor: str, direction: int) -> dict:
    """Causal fixed-factor long/short trial on the same dates, universe and costs as the ML trials."""
    frame = build_feature_frame(daily)
    frame["date"] = pd.to_datetime(frame["date"])
    pred = frame[(frame["date"] >= pd.Timestamp(cfg.test_start)) & (frame["date"] <= pd.Timestamp(cfg.test_end))].copy()
    pred = pred.dropna(subset=[factor, "fwd_ret", "adv30"])
    if pred.empty:
        raise RuntimeError("no fixed-factor prediction rows")
    pred["prediction"] = float(direction) * pred[factor].astype(float)
    evaluator = evaluate_predictions_holding if int(cfg.rebalance_days) > 1 else evaluate_predictions
    base = evaluator(pred, cfg, cost_multiplier=1.0)
    stress = evaluator(pred, cfg, cost_multiplier=2.0)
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
    return {"config": {**cfg.__dict__, "factor": factor, "direction": direction}, "base": base,
            "stress_2x": stress, "kill_rules": kills, "passed": not kills, "predictions": pred}


def run_microstructure_trial(daily: pd.DataFrame, cfg: MicroConfig) -> dict:
    frame = build_feature_frame(daily, cfg.horizon_days)
    pred = fit_predict(frame, cfg)
    evaluator = evaluate_predictions_holding if int(cfg.rebalance_days) > 1 else evaluate_predictions
    base = evaluator(pred, cfg, cost_multiplier=1.0)
    stress = evaluator(pred, cfg, cost_multiplier=2.0)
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
    return {"config": cfg.__dict__, "base": base, "stress_2x": stress, "kill_rules": kills,
            "passed": not kills, "predictions": pred}
