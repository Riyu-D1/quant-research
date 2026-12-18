import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import auto_loop
from quant_research.auto_loop import TrialLedger, prior_trial_count
from quant_research.holdout_guard import (
    FinalHoldoutViolation,
    add_family_seal,
    assert_frame_before_holdout,
    assert_research_window,
    clamp_research_end,
)


def test_consumed_auto_loop_window_is_research_data_without_family():
    assert_research_window("2026-05-01", "2026-06-01", "unit test")
    assert_research_window("2026-06-01", "2026-12-14", "unit test")


def test_family_seal_rejects_overlap_but_not_prior_window(tmp_path):
    seal_path = tmp_path / "seals.json"
    add_family_seal("unit_family", "2026-01-01", "2026-12-31", reason="unit", path=seal_path)
    with pytest.raises(FinalHoldoutViolation):
        assert_research_window("2025-12-01", "2026-01-01", "unit test", family="unit_family", seal_path=seal_path)
    assert_research_window("2025-01-01", "2025-12-31", "unit test", family="unit_family", seal_path=seal_path)
    assert_research_window("2026-01-01", "2026-12-31", "final only", final_holdout=True,
                           family="unit_family", seal_path=seal_path)
    assert clamp_research_end("2026-06-30", family="unit_family", seal_path=seal_path) == pd.Timestamp("2025-12-31")


def test_frame_guard_checks_family_index_and_date_column(tmp_path):
    seal_path = tmp_path / "seals.json"
    add_family_seal("unit_family", "2026-06-01", "2026-12-31", reason="unit", path=seal_path)
    df = pd.DataFrame({"x": [1]}, index=[pd.Timestamp("2026-06-01")])
    with pytest.raises(FinalHoldoutViolation):
        assert_frame_before_holdout(df, "indexed frame", family="unit_family", seal_path=seal_path)
    df2 = pd.DataFrame({"date": [pd.Timestamp("2026-06-02")], "x": [1]})
    with pytest.raises(FinalHoldoutViolation):
        assert_frame_before_holdout(df2, "column frame", date_col="date", family="unit_family", seal_path=seal_path)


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
    seal_path = tmp_path / "seals.json"
    add_family_seal("unit_family", "2026-01-01", "2026-12-31", reason="unit", path=seal_path)
    with pytest.raises(FinalHoldoutViolation):
        ledger.preregister("bad", {}, "2026-01-01", "2026-06-01", family="unit_family", seal_path=seal_path)
    ledger.record_seal("unit_family", "2026-01-01", "2026-12-31")
    assert ledger.total_trials() == 1916


def test_preregister_skips_reserved_open_pr_ids(tmp_path, monkeypatch):
    path = tmp_path / "trials.csv"
    ledger = TrialLedger(path, prior_trials=1915)
    monkeypatch.setattr(auto_loop, "RESERVED_TRIAL_IDS", {"AL0001", "AL0002"})
    assert ledger.preregister("unit hypothesis", {"x": 1}, "2024-01-01", "2024-12-31") == "AL0003"


def test_prior_trial_count_reads_existing_jsonl(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "holdout_log.jsonl").write_text(
        json.dumps({"n_trials": 12}) + "\n" + json.dumps({"n_trials": 19}) + "\n"
    )
    assert prior_trial_count(tmp_path) == 19
