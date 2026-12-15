"""Sealed final hold-out guard for the auto-research loop.

Research code must call these checks before loading or evaluating any data.
The final hold-out starts at 2026-06-01 inclusive.  It may be read only by
the explicitly marked final evaluation path, once per surviving candidate.
"""
from __future__ import annotations

import pandas as pd

FINAL_HOLDOUT_START = pd.Timestamp("2026-06-01")
LAST_RESEARCH_DATE = FINAL_HOLDOUT_START - pd.Timedelta(days=1)


class FinalHoldoutViolation(RuntimeError):
    """Raised when research touches the sealed final hold-out window."""


def assert_research_window(start: str | pd.Timestamp, end: str | pd.Timestamp,
                           context: str, *, final_holdout: bool = False) -> None:
    """Raise if [start, end] intersects the sealed final hold-out.

    `final_holdout=True` is reserved for the final one-shot evaluation runner;
    ordinary research, validation, feature tests and walk-forward code must
    never pass it.
    """
    a = pd.Timestamp(start)
    b = pd.Timestamp(end)
    if b < a:
        raise ValueError(f"{context}: empty data window {a.date()}..{b.date()}")
    if not final_holdout and b >= FINAL_HOLDOUT_START:
        raise FinalHoldoutViolation(
            f"{context}: research window {a.date()}..{b.date()} touches sealed "
            f"final hold-out starting {FINAL_HOLDOUT_START.date()}"
        )


def assert_frame_before_holdout(frame: pd.DataFrame, context: str, *, date_col: str | None = None,
                                final_holdout: bool = False) -> None:
    """Raise if a data frame contains timestamps in the sealed window."""
    if frame.empty:
        return
    if date_col is None:
        dates = pd.to_datetime(frame.index)
    else:
        dates = pd.to_datetime(frame[date_col])
    if len(dates) == 0:
        return
    lo, hi = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
    assert_research_window(lo, hi, context, final_holdout=final_holdout)


def clamp_research_end(requested_end: str | pd.Timestamp) -> pd.Timestamp:
    """Latest permissible end date for a research-only download/cache."""
    return min(pd.Timestamp(requested_end), LAST_RESEARCH_DATE)
