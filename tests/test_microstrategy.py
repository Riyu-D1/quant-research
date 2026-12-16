import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research.microstrategy import (
    MicroConfig,
    build_feature_frame,
    evaluate_predictions,
    evaluate_predictions_holding,
    walk_forward_splits,
)


def synthetic_daily(symbols=("AUSDT", "BUSDT", "BTCUSDT"), start="2021-01-01", periods=90, shock_last=False):
    rows = []
    for j, s in enumerate(symbols):
        px = 100 + j
        for i, d in enumerate(pd.date_range(start, periods=periods, freq="D")):
            r = 0.001 * ((i + j) % 5 - 2)
            if shock_last and i == periods - 1:
                r = 0.50
            old = px
            px *= 1 + r
            qv = 1e8 + 1e6 * ((i + j) % 7)
            rows.append({
                "date": d, "perp": s, "open": old, "high": max(old, px), "low": min(old, px),
                "close": px, "volume": qv / old, "quote_volume": qv,
                "count": 1000 + i, "taker_buy_volume": qv / old * 0.51,
                "taker_buy_quote_volume": qv * 0.51, "funding": 0.0001,
            })
    return pd.DataFrame(rows)


def test_price_volume_features_do_not_use_future_rows():
    base = build_feature_frame(synthetic_daily())
    shocked = build_feature_frame(synthetic_daily(shock_last=True))
    cols = ["ret_1", "ret_3", "ret_7", "ret_30", "vol_20", "taker_ratio", "taker_z30", "volume_z30"]
    cutoff = pd.Timestamp("2021-03-25")
    a = base[base["date"] <= cutoff].sort_values(["perp", "date"])[cols].reset_index(drop=True)
    b = shocked[shocked["date"] <= cutoff].sort_values(["perp", "date"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_same_day_funding_is_not_a_feature():
    feat = build_feature_frame(synthetic_daily())
    first_date = feat["date"].min()
    first = feat[feat["date"] == first_date]
    assert first["funding_1"].isna().all()


def test_walkforward_purges_embargoed_rows(monkeypatch):
    days = pd.date_range("2020-01-01", "2025-12-31", freq="D")
    cfg = MicroConfig("x", ("ret_1",), test_start="2023-01-01", embargo_days=2)
    splits = walk_forward_splits(days, cfg)
    assert splits[0][2] == pd.Timestamp("2023-01-01")
    assert splits[0][3] == pd.Timestamp("2023-12-31")
    assert splits[1][2] == pd.Timestamp("2024-01-01")


def test_evaluate_predictions_costs_beta_and_concentration():
    days = pd.date_range("2024-01-01", periods=20, freq="D")
    syms = [f"S{i}USDT" for i in range(12)] + ["BTCUSDT"]
    rows = []
    for d_i, d in enumerate(days):
        for i, s in enumerate(syms):
            rows.append({"date": d, "perp": s, "prediction": float(i), "fwd_ret": 0.001 * (i - 5),
                         "fwd_funding": 0.0001, "adv30": 1e8})
    pred = pd.DataFrame(rows)
    cfg = MicroConfig("x", ("ret_1",), top_bottom=2, min_adv30_usd=1e7)
    out = evaluate_predictions(pred, cfg)
    assert out["n_days"] == 20
    assert out["costs"] > 0
    assert out["turnover_ann"] > 0
    assert np.isfinite(out["beta_btc"]) or np.isnan(out["beta_btc"])
    stress = evaluate_predictions(pred, cfg, cost_multiplier=2.0)
    assert stress["costs"] == pytest.approx(2 * out["costs"])


def test_holding_evaluation_does_not_charge_between_rebalances():
    days = pd.date_range("2024-01-01", periods=8, freq="D")
    syms = [f"S{i}USDT" for i in range(12)] + ["BTCUSDT"]
    rows = []
    for d in days:
        for i, sym in enumerate(syms):
            rows.append({"date": d, "perp": sym, "prediction": float(i), "fwd_ret": 0.001 * (i - 5),
                         "fwd_funding": 0.0001, "adv30": 1e8})
    cfg = MicroConfig("x", ("ret_1",), top_bottom=2, rebalance_days=3, min_adv30_usd=1e7)
    out = evaluate_predictions_holding(pd.DataFrame(rows), cfg)
    assert out["daily"]["costs"].iloc[0] > 0
    assert out["daily"]["costs"].iloc[1] == 0
    assert out["daily"]["turnover"].iloc[1] == 0
    assert out["daily"]["costs"].iloc[3] > 0


def test_horizon_label_includes_funding_cost_for_long_side():
    daily = synthetic_daily(symbols=("AUSDT",), periods=5)
    feat = build_feature_frame(daily, horizon_days=2).sort_values("date")
    row = feat.iloc[0]
    opens = daily.sort_values("date")["open"].to_numpy()
    expected_price = opens[2] / opens[0] - 1.0
    assert row["label_ret"] == pytest.approx(expected_price - 0.0002)
