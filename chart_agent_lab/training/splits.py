"""Strict chronological train / val / sealed-test split with purge gaps (computed before any labelling)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from chart_agent_lab.backend.engine import Candle

from .config import DistillConfig

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class Window:
    name: str
    start_ms: int  # inclusive bar open time
    end_ms: int  # exclusive: a bar belongs to the window only if it CLOSES at or before end_ms

    def contains(self, open_time: int, interval_ms: int) -> bool:
        return self.start_ms <= open_time and open_time + interval_ms <= self.end_ms


def _ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)


def compute_windows(cfg: DistillConfig) -> dict[str, Window]:
    """One global set of boundaries shared by every symbol and interval.

    [train 70%] [purge] [val] [purge] [sealed test]; each purge gap is cut from the head of the
    following window, so no bar inside a purge gap is labelled, trained on or scored.
    """
    start, end = _ms(cfg.data.start), _ms(cfg.data.end)
    span = end - start
    purge = cfg.purge_ms()
    train_end = start + int(span * cfg.split.train_frac)
    val_end = start + int(span * (cfg.split.train_frac + cfg.split.val_frac))
    windows = {
        "train": Window("train", start, train_end),
        "val": Window("val", train_end + purge, val_end),
        "test": Window("test", val_end + purge, end),
    }
    if not windows["val"].start_ms < windows["val"].end_ms:
        raise ValueError("purge gap swallows the validation window")
    if not windows["test"].start_ms < windows["test"].end_ms:
        raise ValueError("purge gap swallows the test window")
    return windows


def split_candles(
    candles: list[Candle], windows: dict[str, Window], interval_ms: int
) -> dict[str, list[Candle]]:
    out: dict[str, list[Candle]] = {name: [] for name in SPLIT_NAMES}
    for c in candles:
        for name in SPLIT_NAMES:
            if windows[name].contains(c.open_time, interval_ms):
                out[name].append(c)
                break
    return out


def history_before(candles: list[Candle], start_ms: int, bars: int) -> list[Candle]:
    """Causal warm-up history: the last ``bars`` candles that opened strictly before ``start_ms``."""
    prior = [c for c in candles if c.open_time < start_ms]
    return prior[-bars:]


def candles_sha256(candles: list[Candle]) -> str:
    h = hashlib.sha256()
    for c in candles:
        h.update(f"{c.open_time},{c.open},{c.high},{c.low},{c.close},{c.volume}\n".encode())
    return h.hexdigest()


def windows_manifest(windows: dict[str, Window]) -> dict[str, Any]:
    def iso(ms: int) -> str:
        return datetime.fromtimestamp(ms / 1000, tz=UTC).isoformat()

    return {
        name: {**asdict(w), "start": iso(w.start_ms), "end": iso(w.end_ms)} for name, w in windows.items()
    }


def assert_no_leakage(rows: list[dict[str, Any]], window: Window) -> None:
    """Every trajectory's decision bar AND its whole hindsight-label horizon must sit inside ``window``."""
    for row in rows:
        meta = row["meta"]
        if not (window.start_ms <= meta["decision_time"] and meta["label_end_time"] <= window.end_ms):
            raise AssertionError(f"leak: {json.dumps(meta)} outside {window}")
