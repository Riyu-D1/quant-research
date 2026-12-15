import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research.fx_research import evaluate_fx, fx_targets


def synthetic_fx(days=360, shock_last=False):
    idx = pd.bdate_range("2024-01-01", periods=days)
    rng = np.random.default_rng(8)
    ccys = ["EUR", "JPY", "GBP", "AUD"]
    spot = pd.DataFrame({c: rng.normal(0.00005, 0.004, days) for c in ccys}, index=idx)
    if shock_last:
        spot.iloc[-1] += 0.2
    carry = pd.DataFrame({c: np.linspace(0.01, 0.04, days) + i * 0.001 for i, c in enumerate(ccys)}, index=idx)
    return spot, carry


def test_fx_targets_ignore_future_spot_rows():
    spot, carry = synthetic_fx()
    base = fx_targets(spot, carry, kind="fx_carry_trend", lookback=60, vol_days=20, n_side=1)
    shocked_spot, _ = synthetic_fx(shock_last=True)
    shocked = fx_targets(shocked_spot, carry, kind="fx_carry_trend", lookback=60, vol_days=20, n_side=1)
    common = sorted(set(base) & set(shocked))[:-1]
    assert common
    for d in common:
        assert base[d] == shocked[d]


def test_fx_evaluation_costed_and_lagged():
    spot, carry = synthetic_fx(days=180)
    targets = fx_targets(spot, carry, kind="fx_carry", lookback=40, vol_days=20, n_side=1)
    assert any(targets.values())
    spy = pd.Series(0.0001, index=spot.index)
    out = evaluate_fx(spot, carry, targets, spy)
    assert out["n_days"] == len(spot)
    assert out["costs"] > 0
    assert np.isfinite(out["net_sharpe"])
