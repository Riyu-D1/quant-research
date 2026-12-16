from __future__ import annotations

import pandas as pd
import pytest

from quant_research import onchain_research as oc
from quant_research.holdout_guard import clamp_research_end


def synthetic_prices(days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rows = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for i, d in enumerate(dates):
            rows.append({
                "symbol": symbol, "date": d, "open": 100.0 + i, "high": 101.0 + i,
                "low": 99.0 + i, "close": 100.0 + i, "volume": 100.0,
                "quote_volume": 2.0e7, "trades": 1000,
            })
    return pd.DataFrame(rows)


def synthetic_metrics(days: int = 40, spike_day: pd.Timestamp | None = None) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rows = []
    for asset in ("btc", "eth"):
        for d in dates:
            val = 1.5
            if spike_day is not None and d == spike_day and asset == "btc":
                val = 9.0
            rows.append({"asset": asset, "date": d, "mvrv": val})
    return pd.DataFrame(rows)


def test_mvrv_feature_has_two_day_publication_lag():
    prices = synthetic_prices()
    metrics = synthetic_metrics(spike_day=pd.Timestamp("2020-01-05"))
    x = oc.build_mvrv_targets(prices, metrics, eval_start="2020-01-01", eval_end="2020-01-31")
    btc = x[x.symbol == "BTCUSDT"].set_index("date")
    assert btc.loc[pd.Timestamp("2020-01-06"), "mvrv_known"] == pytest.approx(1.5)
    assert btc.loc[pd.Timestamp("2020-01-07"), "mvrv_known"] == pytest.approx(9.0)


def test_mvrv_metric_gaps_are_lagged_by_calendar_days_not_rows():
    prices = synthetic_prices()
    metrics = synthetic_metrics()
    metrics = metrics[~((metrics.asset == "btc") & (metrics.date == pd.Timestamp("2020-01-05")))]
    metrics.loc[(metrics.asset == "btc") & (metrics.date == pd.Timestamp("2020-01-04")), "mvrv"] = 9.0
    x = oc.build_mvrv_targets(prices, metrics, eval_start="2020-01-01", eval_end="2020-01-31")
    btc = x[x.symbol == "BTCUSDT"].set_index("date")
    assert btc.loc[pd.Timestamp("2020-01-06"), "mvrv_known"] == pytest.approx(9.0)
    assert btc.loc[pd.Timestamp("2020-01-08"), "mvrv_known"] == pytest.approx(1.5)


def test_mvrv_targets_are_capped_and_ineligible_rows_are_flat():
    prices = synthetic_prices()
    metrics = synthetic_metrics()
    metrics.loc[metrics.asset == "btc", "mvrv"] = 0.5
    x = oc.build_mvrv_targets(prices, metrics, eval_start="2020-01-01", eval_end="2020-01-31")
    assert x.groupby("date")["weight"].sum().max() <= 0.30 + 1e-12
    assert (x[x.score == 0].weight == 0.0).all()


def test_onchain_family_research_end_is_clamped_before_seal():
    assert clamp_research_end("2025-12-31", family="crypto_onchain_timing") == pd.Timestamp("2025-12-14")


def test_volatility_scaling_uses_only_completed_returns():
    prices = synthetic_prices(days=80)
    metrics = synthetic_metrics(days=80)
    x = oc.build_mvrv_targets(
        prices, metrics, eval_start="2020-01-01", eval_end="2020-03-20",
        volatility_target=0.20, volatility_lookback=60,
    )
    btc = x[x.symbol == "BTCUSDT"].set_index("date")
    first = btc["vol60_ann"].first_valid_index()
    assert first == pd.Timestamp("2020-03-01")
    assert btc.loc[first, "vol_scale"] <= 1.0
    assert (btc["vol_scale"] >= 0.0).all()


def test_weekly_rebalance_blocks_nonMonday_trades():
    dates = pd.date_range("2020-01-05", periods=3, freq="D")  # Sunday, Monday, Tuesday
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "date": d, "symbol": "BTCUSDT", "asset": "btc", "open": 100.0, "mvrv_known": 1.5,
            "score": 2, "adv30": 2e8, "fwd_ret": 0.0, "eligible": True,
            "raw_weight": 0.1, "weight": 0.1 if i != 2 else 0.0,
        })
    result = oc.evaluate_mvrv_targets(pd.DataFrame(rows), rebalance_weekday=0)
    assert result["daily"].iloc[0]["turnover"] == 0.0  # Sunday is not a rebalance day
    assert result["daily"].iloc[1]["turnover"] > 0.0   # Monday entry
    assert result["daily"].iloc[2]["turnover"] == 0.0  # Tuesday exit signal is deferred



def test_pit_top_assets_ranks_each_date_without_current_survivor_bias():
    metrics = pd.DataFrame([
        {"date": pd.Timestamp("2020-01-01"), "asset": "old", "mvrv": 1.0, "market_cap_usd": 200.0},
        {"date": pd.Timestamp("2020-01-01"), "asset": "new", "mvrv": 1.0, "market_cap_usd": 100.0},
        {"date": pd.Timestamp("2020-01-02"), "asset": "old", "mvrv": 1.0, "market_cap_usd": 50.0},
        {"date": pd.Timestamp("2020-01-02"), "asset": "new", "mvrv": 1.0, "market_cap_usd": 300.0},
    ])
    selected = oc.pit_top_assets(metrics, top_n=1)
    assert list(selected.asset) == ["old", "new"]
    assert list(selected.date) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")]


def test_position_drift_denominator_includes_costs():
    dates = pd.date_range("2020-01-06", periods=2, freq="D")
    rows = []
    for d in dates:
        rows.append({
            "date": d, "symbol": "BTCUSDT", "asset": "btc", "open": 100.0, "mvrv_known": 1.5,
            "score": 2, "adv30": 2e8, "fwd_ret": 0.0, "eligible": True,
            "raw_weight": 0.1, "weight": 0.1,
        })
    frame = pd.DataFrame(rows)
    result = oc.evaluate_mvrv_targets(frame)
    cost = result["daily"].iloc[0]["costs"]
    assert cost > 0.0
    # With zero asset return, the position is a slightly larger fraction of
    # post-cost equity than the pre-cost target.
    # The tiny cost payment reduces cash and therefore makes next day's
    # fixed-target rebalance nonzero even though the asset return is zero.
    assert result["daily"].iloc[1]["costs"] > 0.0
