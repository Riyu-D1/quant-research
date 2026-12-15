import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research.auto_loop import TrialLedger, prior_trial_count
from quant_research.holdout_guard import (
    FINAL_HOLDOUT_START,
    FinalHoldoutViolation,
    assert_frame_before_holdout,
    assert_research_window,
)


def test_research_window_rejects_sealed_final_holdout():
    with pytest.raises(FinalHoldoutViolation):
        assert_research_window("2026-05-01", "2026-06-01", "unit test")
    assert_research_window("2026-05-01", "2026-05-31", "unit test")
    assert_research_window("2026-06-01", "2026-06-15", "final only", final_holdout=True)


def test_frame_guard_checks_index_and_date_column():
    df = pd.DataFrame({"x": [1]}, index=[FINAL_HOLDOUT_START])
    with pytest.raises(FinalHoldoutViolation):
        assert_frame_before_holdout(df, "indexed frame")
    df2 = pd.DataFrame({"date": [pd.Timestamp("2026-06-02")], "x": [1]})
    with pytest.raises(FinalHoldoutViolation):
        assert_frame_before_holdout(df2, "column frame", date_col="date")


def test_trial_ledger_preregisters_before_results_and_never_rewrites(tmp_path):
    path = tmp_path / "trials.csv"
    ledger = TrialLedger(path, prior_trials=1915)
    tid = ledger.preregister("unit hypothesis", {"x": 1}, "2024-01-01", "2024-12-31")
    before = path.read_text()
    assert tid in before and "registered_before_run" in before
    ledger.complete(tid, {"net_sharpe": 0.8, "mdd": -0.1, "turnover_ann": 2.0})
    after = path.read_text()
    assert after.startswith(before)
    assert after.count(tid) >= 2
    assert ledger.total_trials() == 1916
    assert ledger.completed_sharpes() == [0.8]
    with pytest.raises(FinalHoldoutViolation):
        ledger.preregister("bad", {}, "2026-01-01", "2026-06-01")


def test_prior_trial_count_reads_existing_jsonl(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "holdout_log.jsonl").write_text(
        json.dumps({"n_trials": 12}) + "\n" + json.dumps({"n_trials": 19}) + "\n"
    )
    assert prior_trial_count(tmp_path) == 19
