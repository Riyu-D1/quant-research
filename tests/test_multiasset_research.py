import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research.multiasset_research import CASH, evaluate_etf_book, trend_vote_targets, tsmom_targets


def synthetic_ret(days=320, shock_last=False):
    idx = pd.bdate_range("2024-01-01", periods=days)
    rng = np.random.default_rng(3)
    data = {CASH: np.full(days, 0.00002)}
    for i, s in enumerate(["SPY", "TLT", "GLD"]):
        r = rng.normal(0.0002 + i * 0.00003, 0.01, days)
        if shock_last:
            r[-1] += 0.5
        data[s] = r
    return pd.DataFrame(data, index=idx)


def test_trend_targets_use_only_completed_decision_day_history():
    base = trend_vote_targets(synthetic_ret(), ["SPY", "TLT", "GLD"], horizons=(20, 60), vol_days=20)
    shocked = trend_vote_targets(synthetic_ret(shock_last=True), ["SPY", "TLT", "GLD"], horizons=(20, 60), vol_days=20)
    common = sorted(set(base) & set(shocked))[:-1]
    assert common
    for d in common:
        assert base[d] == shocked[d]


def test_tsmom_and_evaluation_produce_costed_book():
    ret = synthetic_ret(days=500)
    targets = tsmom_targets(ret, ["SPY", "TLT", "GLD"], lookback=120, vol_days=20)
    assert any(targets.values())
    out = evaluate_etf_book(ret, targets)
    assert out["n_days"] > 100
    assert out["costs"] > 0
    assert np.isfinite(out["net_sharpe"])
