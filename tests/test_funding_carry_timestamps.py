import pandas as pd

from quant_research.funding_carry import canonical_settlement_times


def test_canonical_settlement_times_snaps_near_eight_hour_boundary():
    times = pd.Series(pd.to_datetime(["2024-01-01 00:00:01", "2024-01-01 07:59:59"]))
    intervals = pd.Series([8.0, 8.0])
    out = canonical_settlement_times(times, intervals)
    assert list(out) == list(pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 08:00:00"]))


def test_canonical_settlement_times_preserves_legitimate_two_hour_schedule():
    times = pd.Series(pd.to_datetime(["2024-01-01 02:00:00", "2024-01-01 04:00:01"]))
    intervals = pd.Series([2.0, 2.0])
    out = canonical_settlement_times(times, intervals)
    assert list(out) == list(pd.to_datetime(["2024-01-01 02:00:00", "2024-01-01 04:00:00"]))
