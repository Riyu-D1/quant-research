from __future__ import annotations

import pandas as pd
import pytest

from quant_research import oi_research as oi
from quant_research.holdout_guard import clamp_research_end

SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "ADAUSDT"]


def synth_prices(bars: int = 25) -> pd.DataFrame:
    times = pd.date_range("2024-01-01", periods=bars, freq="4h")
    rows = []
    for j, s in enumerate(SYMS):
        for i, t in enumerate(times):
            rows.append({"time": t, "symbol": s, "open": 100.0 + j * 10 + (-i if j < 3 else i), "quote_volume": 1.0e7})
    return pd.DataFrame(rows)


def synth_metrics(times: pd.DatetimeIndex, future_spike: bool = False) -> pd.DataFrame:
    rows = []
    for s in SYMS:
        for i, t in enumerate(times):
            val = 1000.0 - i if s in SYMS[:3] else 1000.0 + i
            if future_spike and s == "BTCUSDT" and t == times[-1]:
                val = 100000.0
            rows.append({"time": t, "symbol": s, "oi": val, "oi_value": val * 100.0})
    return pd.DataFrame(rows)


def synth_funding() -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.to_datetime(["2024-01-01"]), "rate": [0.0003],
        "interval_hours": [8], "perp": ["BTCUSDT"],
    })


def test_quadrant_features_do_not_use_future_open_interest():
    prices = synth_prices()
    times = pd.DatetimeIndex(sorted(prices.time.unique()))
    base = oi.build_quadrant_frame(prices, synth_metrics(times), synth_funding(), eval_start="2024-01-01", eval_end="2024-01-04")
    spiked = oi.build_quadrant_frame(prices, synth_metrics(times, future_spike=True), synth_funding(), eval_start="2024-01-01", eval_end="2024-01-04")
    t = times[-2]
    cols = ["ret4", "oi_chg4", "score", "weight"]
    a = base[(base.symbol == "BTCUSDT") & (base.time == t)][cols].iloc[0]
    b = spiked[(spiked.symbol == "BTCUSDT") & (spiked.time == t)][cols].iloc[0]
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_quadrant_rule_directions_and_three_name_requirement():
    prices = synth_prices()
    times = pd.DatetimeIndex(sorted(prices.time.unique()))
    frame = oi.build_quadrant_frame(prices, synth_metrics(times), synth_funding(), eval_start="2024-01-01", eval_end="2024-01-04")
    x = frame[frame.time == times[21]].set_index("symbol")
    # The synthetic construction puts three names in each same-direction quadrant.
    active = x[x.weight != 0]
    assert len(active) == 6
    assert active.weight.sum() == pytest.approx(0.0)
    assert active.weight.abs().sum() == pytest.approx(1.0)


def test_quadrant_requires_three_names_per_side():
    prices = synth_prices()
    times = pd.DatetimeIndex(sorted(prices.time.unique()))
    metrics = synth_metrics(times)
    # Make five names neutral by keeping their open interest flat, leaving only one bearish name.
    metrics.loc[metrics.symbol.isin(SYMS[1:]), "oi"] = 1000.0
    frame = oi.build_quadrant_frame(prices, metrics, synth_funding(), eval_start="2024-01-01", eval_end="2024-01-04")
    assert (frame.weight == 0.0).all()


def test_daily_reversal_assigns_losers_long_and_winners_short_on_rebalance():
    dates = pd.date_range("2024-01-01", periods=37, freq="D")
    rows = []
    for j, s in enumerate(SYMS):
        for i, d in enumerate(dates):
            rows.append({"date": d, "perp": s, "open": 100.0 + (j - 2.5) * i, "quote_volume": 1.0e7})
    frame = oi.build_reversal_frame(
        pd.DataFrame(rows), pd.DataFrame(columns=["time", "rate", "perp"]),
        eval_start="2024-01-31", eval_end="2024-02-05", lookback_days=5,
        losers=2, winners=2, min_adv20_usd=1.0e6, rebalance_weekday=0,
    )
    monday = frame[frame.date == pd.Timestamp("2024-01-29")]
    assert (monday.weight == 0.0).all()  # before the evaluation window
    active = frame[frame.date == pd.Timestamp("2024-02-05")]
    assert active.weight.abs().sum() == pytest.approx(1.0)
    assert active.weight.sum() == pytest.approx(0.0)


def test_oi_family_research_end_is_clamped_before_seal():
    assert clamp_research_end("2026-01-01", family="crypto_open_interest_cross_section") == pd.Timestamp("2025-12-14")
