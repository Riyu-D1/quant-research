"""Sealed hold-out guards for honest research.

The original auto-loop final window (2026-06-01 onward) was consumed once and,
by explicit instruction, is now ordinary research data.  New strategy families
or markets instead get family-specific last-12-month seals recorded in
``configs/holdout_seals.json``.  Research code must pass the family name when
loading or evaluating data for one of those families.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

FINAL_HOLDOUT_START = pd.Timestamp("2026-06-01")
LAST_RESEARCH_DATE = FINAL_HOLDOUT_START - pd.Timedelta(days=1)
DEFAULT_SEAL_PATH = Path(__file__).resolve().parents[2] / "configs" / "holdout_seals.json"


class FinalHoldoutViolation(RuntimeError):
    """Raised when research touches a sealed hold-out window."""


def _intervals_overlap(a0: pd.Timestamp, a1: pd.Timestamp, b0: pd.Timestamp, b1: pd.Timestamp) -> bool:
    return a0 <= b1 and b0 <= a1


def load_family_seals(path: str | Path | None = None) -> list[dict]:
    """Read active family seal metadata; missing file means no family seals."""
    p = Path(path) if path is not None else DEFAULT_SEAL_PATH
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    return list(data.get("seals", []))


def write_family_seals(seals: list[dict], path: str | Path | None = None) -> None:
    p = Path(path) if path is not None else DEFAULT_SEAL_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": 1, "seals": seals}, indent=2, sort_keys=True) + "\n")


def add_family_seal(family: str, start: str | pd.Timestamp, end: str | pd.Timestamp,
                    *, reason: str, path: str | Path | None = None) -> dict:
    """Add one immutable active seal definition to the JSON registry."""
    seals = load_family_seals(path)
    if any(s.get("family") == family and s.get("status", "active") == "active" for s in seals):
        raise ValueError(f"active hold-out seal already exists for family {family!r}")
    row = {
        "family": family,
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "status": "active",
        "reason": reason,
        "created_at": pd.Timestamp.now().isoformat(),
    }
    seals.append(row)
    write_family_seals(seals, path)
    return row


def _check_family_seal(a: pd.Timestamp, b: pd.Timestamp, context: str, family: str | None,
                       seal_path: str | Path | None) -> None:
    if not family:
        return
    for seal in load_family_seals(seal_path):
        if seal.get("family") != family or seal.get("status", "active") != "active":
            continue
        s0, s1 = pd.Timestamp(seal["start"]), pd.Timestamp(seal["end"])
        if _intervals_overlap(a, b, s0, s1):
            raise FinalHoldoutViolation(
                f"{context}: research window {a.date()}..{b.date()} touches sealed "
                f"{family!r} hold-out {s0.date()}..{s1.date()}"
            )


def assert_research_window(start: str | pd.Timestamp, end: str | pd.Timestamp,
                           context: str, *, final_holdout: bool = False,
                           family: str | None = None,
                           seal_path: str | Path | None = None) -> None:
    """Raise if [start, end] intersects the relevant sealed family hold-out.

    ``final_holdout=True`` is reserved for a explicitly controlled one-shot
    final evaluation runner; ordinary research, validation, feature tests and
    walk-forward code must never pass it.
    """
    a = pd.Timestamp(start)
    b = pd.Timestamp(end)
    if b < a:
        raise ValueError(f"{context}: empty data window {a.date()}..{b.date()}")
    if not final_holdout:
        _check_family_seal(a, b, context, family, seal_path)


def assert_frame_before_holdout(frame: pd.DataFrame, context: str, *, date_col: str | None = None,
                                final_holdout: bool = False, family: str | None = None,
                                seal_path: str | Path | None = None) -> None:
    """Raise if a data frame contains timestamps in the relevant sealed window."""
    if frame.empty:
        return
    if date_col is None:
        dates = pd.to_datetime(frame.index)
    else:
        dates = pd.to_datetime(frame[date_col])
    if len(dates) == 0:
        return
    lo, hi = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
    assert_research_window(lo, hi, context, final_holdout=final_holdout,
                           family=family, seal_path=seal_path)


def clamp_research_end(requested_end: str | pd.Timestamp, *, family: str | None = None,
                       seal_path: str | Path | None = None) -> pd.Timestamp:
    """Latest permissible end date for a research-only download/cache.

    Without a family seal this is simply the requested end: the old auto-loop
    window is consumed. With an active family seal, research data must stop the
    day before that seal begins.
    """
    end = pd.Timestamp(requested_end)
    if family:
        for seal in load_family_seals(seal_path):
            if seal.get("family") == family and seal.get("status", "active") == "active":
                end = min(end, pd.Timestamp(seal["start"]) - pd.Timedelta(days=1))
    return end
