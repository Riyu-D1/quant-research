"""Append-only preregistered trial ledger for the auto-research loop."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from quant_research.holdout_guard import assert_research_window

AUTO_LOOP_BASE_TRIALS = 1915
# IDs already preregistered on the open DVOL PR must not be reused here.
RESERVED_TRIAL_IDS = {"AL0052", "AL0053"}


FIELDS = [
    "event", "trial_id", "timestamp", "hypothesis", "params_json", "data_start", "data_end",
    "final_holdout", "status", "net_sharpe", "gross_sharpe", "max_drawdown", "turnover",
    "costs", "beta", "top_symbol_pnl_share", "trial_count", "error", "results_json",
]


def prior_trial_count(repo: Path) -> int:
    """Running true trial count inherited from the repository's older logs."""
    path = repo / "results" / "holdout_log.jsonl"
    n = 0
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                n = max(n, int(row.get("n_trials") or 0))
            except (TypeError, ValueError):
                pass
    return n


class TrialLedger:
    """Event-sourced CSV ledger: rows are appended, never edited or deleted."""

    def __init__(self, path: Path, prior_trials: int):
        self.path = Path(path)
        self.prior_trials = int(prior_trials)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def _append(self, row: dict) -> None:
        clean = {k: row.get(k, "") for k in FIELDS}
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(clean)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(newline="") as f:
            return list(csv.DictReader(f))

    def trial_ids(self) -> list[str]:
        seen = []
        for r in self.rows():
            tid = r.get("trial_id", "")
            if tid and tid not in seen:
                seen.append(tid)
        return seen

    def total_trials(self) -> int:
        return self.prior_trials + len(self.trial_ids())

    def preregister(self, hypothesis: str, params: dict, data_start: str | pd.Timestamp,
                    data_end: str | pd.Timestamp, *, final_holdout: bool = False,
                    family: str | None = None, seal_path: str | Path | None = None) -> str:
        assert_research_window(data_start, data_end, f"trial preregistration: {hypothesis}",
                               final_holdout=final_holdout, family=family, seal_path=seal_path)
        n = len(self.trial_ids()) + 1
        while f"AL{n:04d}" in RESERVED_TRIAL_IDS or f"AL{n:04d}" in self.trial_ids():
            n += 1
        tid = f"AL{n:04d}"
        self._append({
            "event": "preregistered", "trial_id": tid, "timestamp": pd.Timestamp.now().isoformat(),
            "hypothesis": hypothesis, "params_json": json.dumps(params, sort_keys=True),
            "data_start": str(pd.Timestamp(data_start).date()), "data_end": str(pd.Timestamp(data_end).date()),
            "final_holdout": str(bool(final_holdout)).lower(), "status": "registered_before_run",
            "trial_count": self.prior_trials + n,
        })
        return tid

    def record_seal(self, family: str, start: str | pd.Timestamp, end: str | pd.Timestamp,
                    metadata: dict | None = None) -> None:
        """Append a non-scoring seal event; it is audit evidence, not a trial."""
        params = {"family": family, **(metadata or {})}
        self._append({
            "event": "holdout_seal", "trial_id": "", "timestamp": pd.Timestamp.now().isoformat(),
            "hypothesis": "family-specific sealed hold-out recorded before any family evaluation",
            "params_json": json.dumps(params, sort_keys=True),
            "data_start": str(pd.Timestamp(start).date()), "data_end": str(pd.Timestamp(end).date()),
            "final_holdout": "true", "status": "sealed", "trial_count": self.total_trials(),
        })

    def complete(self, trial_id: str, results: dict, *, status: str = "completed") -> None:
        metrics = {
            "net_sharpe": results.get("net_sharpe", results.get("sharpe", "")),
            "gross_sharpe": results.get("gross_sharpe", ""),
            "max_drawdown": results.get("max_drawdown", results.get("mdd", "")),
            "turnover": results.get("turnover", results.get("turnover_ann", "")),
            "costs": results.get("costs", ""),
            "beta": results.get("beta", results.get("beta_btc", "")),
            "top_symbol_pnl_share": results.get("top_symbol_pnl_share", results.get("top1_abs_pl_share", "")),
        }
        self._append({
            "event": "result", "trial_id": trial_id, "timestamp": pd.Timestamp.now().isoformat(),
            "status": status, "trial_count": self.total_trials(),
            "results_json": json.dumps(results, sort_keys=True, default=str),
            **metrics,
        })

    def fail(self, trial_id: str, error: BaseException | str) -> None:
        self._append({
            "event": "result", "trial_id": trial_id, "timestamp": pd.Timestamp.now().isoformat(),
            "status": "failed", "trial_count": self.total_trials(), "error": str(error),
        })

    def latest(self) -> dict[str, dict]:
        out = {}
        for r in self.rows():
            if r.get("trial_id"):
                out[r["trial_id"]] = r
        return out

    def completed_sharpes(self) -> list[float]:
        vals = []
        for r in self.latest().values():
            if r.get("event") != "result" or r.get("status") != "completed":
                continue
            try:
                vals.append(float(r.get("net_sharpe") or 0.0))
            except (TypeError, ValueError):
                pass
        return vals
