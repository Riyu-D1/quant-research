#!/usr/bin/env python3
"""Phase 20 — Binance perp funding carry.

    uv run python scripts/phase20_funding_carry.py download
    uv run python scripts/phase20_funding_carry.py run
    uv run python scripts/phase20_funding_carry.py report
    uv run python scripts/phase20_funding_carry.py all

Heavy data pulls and scoring are for the manual GitHub Actions workflow, not
the laptop. `run` scores the dev and holdout windows once and refuses when
results/phase20/scores.json already exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quant_research import funding_carry as FC
from quant_research.auto_loop import AUTO_LOOP_BASE_TRIALS, TrialLedger

SPEC_PATH = REPO / "configs" / "experiments" / "phase20_funding_carry.yaml"
DATA_DIR = REPO / "data" / "phase20"
OUT_DIR = REPO / "results" / "phase20"
LOG_PATH = REPO / "results" / "holdout_log.jsonl"
DOC_PATH = REPO / "docs" / "PHASE20_FUNDING_CARRY.md"


def log(msg: str) -> None:
    print(f"[phase20 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec(path: Path = SPEC_PATH) -> dict:
    raw = path.read_bytes()
    return {**yaml.safe_load(raw), "_sha256": hashlib.sha256(raw).hexdigest()}


def once(path: Path) -> None:
    if path.exists():
        sys.exit(f"{path} exists — phase 20 scores are once-only (predeclared)")


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    try:
        x = float(obj)
    except (TypeError, ValueError):
        return str(obj)
    return x if math.isfinite(x) else None


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False))
    tmp.replace(path)


def load_panels(data_dir: Path, spec: dict) -> FC.Panels:
    daily = pd.read_parquet(data_dir / "daily.parquet")
    funding = pd.read_parquet(data_dir / "funding.parquet")
    return FC.build_panels(daily, funding, spec)


def load_manifest(data_dir: Path) -> dict:
    return json.loads((data_dir / "manifest.json").read_text())


def run_experiment(spec: dict, data_dir: Path, out_dir: Path, log_path: Path,
                   score_name: str = "scores.json", trial_ledger_path: Path | None = None) -> dict:
    score_path = out_dir / score_name
    once(score_path)
    panels = load_panels(data_dir, spec)
    log(f"panels: {len(panels.funding.columns)} pairs, {len(panels.funding)} end-days")
    manifest = load_manifest(data_dir)
    ledger = TrialLedger(Path(trial_ledger_path), AUTO_LOOP_BASE_TRIALS) if trial_ledger_path else None
    prereg = []
    if ledger:
        data_start, data_end = manifest.get("start", "2020-01-01"), manifest.get("end")
        for mult in (1.0, float(spec["costs"]["stress_multiplier"])):
            for L in spec["strategy"]["lookbacks"]:
                prereg.append((ledger.preregister(
                    "phase20 funding carry dev candidate",
                    {"spec": spec["spec_tag"], "lookback": int(L), "cost_multiplier": mult},
                    data_start, data_end), "dev", int(L), mult))
            prereg.append((ledger.preregister(
                "phase20 funding carry holdout selected lookback",
                {"spec": spec["spec_tag"], "lookback": "selected_on_dev_only", "cost_multiplier": mult},
                data_start, data_end), "holdout", None, mult))
    try:
        base = FC.run_validation(panels, spec, 1.0)
        log("base-cost validation done; running 2x-cost validation")
        stress2 = FC.run_validation(panels, spec, float(spec["costs"]["stress_multiplier"]))
    except Exception as e:
        if ledger:
            for tid, _, _, _ in prereg:
                ledger.fail(tid, e)
        raise
    verdict = FC.judge(base, stress2, spec)
    stress = FC.stress_intraday(base["holdout_eval"], spec, 1.0)
    output = {
        "spec_sha256": spec["_sha256"],
        "data_end": base["data_end"],
        "data_coverage": {k: v for k, v in manifest.items() if k not in {"errors", "spots"}},
        "base": FC.serialise_run(base),
        "stress_2x": FC.serialise_run(stress2),
        "stress_intraday": stress,
        "verdict": verdict,
    }
    pending_path = score_path.with_name("scores.pending.json")
    write_json(pending_path, output)
    dev_candidates = {f"L{L}": m for L, m in base["full_dev_candidates"].items()}
    n_dev = FC.append_scored_trials(log_path, spec, "dev", dev_candidates, REPO)
    holdout_candidate = {f"L{base['holdout_lookback']}": base["holdout"]}
    n_hold = FC.append_scored_trials(log_path, spec, "holdout", holdout_candidate, REPO,
                                     fresh_window=True)
    output["trial_counts"] = {"dev": n_dev, "holdout": n_hold}
    write_json(pending_path, output)
    pending_path.replace(score_path)
    if ledger:
        for tid, stage, L, mult in prereg:
            run = base if mult == 1.0 else stress2
            if stage == "dev":
                metrics = dict(run["full_dev_candidates"][int(L)])
                metrics.update({"stage": stage, "lookback": int(L), "cost_multiplier": mult})
            else:
                metrics = dict(run["holdout"])
                metrics.update({"stage": stage, "lookback": int(run["holdout_lookback"]), "cost_multiplier": mult})
            ledger.complete(tid, metrics)
    log(f"scored; verdict {verdict['verdict']}")
    return output


def cmd_download(args, spec: dict) -> None:
    stats = FC.download_dataset(spec, Path(args.data_dir), end=spec["data"].get("end"))
    log(json.dumps({k: v for k, v in stats.items() if k != "errors" and k != "spots"}, default=str))


def cmd_run(args, spec: dict) -> dict:
    ledger = Path(args.trial_ledger) if args.trial_ledger else None
    return run_experiment(spec, Path(args.data_dir), Path(args.out_dir), Path(args.log_path),
                          args.score_name, ledger)


def cmd_report(args, spec: dict) -> None:
    score_path = Path(args.out_dir) / getattr(args, "score_name", "scores.json")
    output = json.loads(score_path.read_text())
    if output.get("spec_sha256") != spec["_sha256"]:
        sys.exit("phase20 spec hash changed after scoring; refusing to render stale results")
    report_name = "report.md" if getattr(args, "score_name", "scores.json") == "scores.json" else Path(args.score_name).with_suffix(".md").name
    FC.write_report(output, DOC_PATH, Path(args.out_dir) / report_name)
    log(f"report written to {Path(args.out_dir) / report_name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["download", "run", "report", "all"])
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--log-path", default=str(LOG_PATH))
    p.add_argument("--score-name", default="scores.json")
    p.add_argument("--trial-ledger", default=str(REPO / "results" / "auto_loop" / "trials.csv"))
    args = p.parse_args()
    spec = load_spec()
    if args.command == "download":
        cmd_download(args, spec)
    elif args.command == "run":
        cmd_run(args, spec)
        cmd_report(args, spec)
    elif args.command == "report":
        cmd_report(args, spec)
    else:
        once(Path(args.out_dir) / args.score_name)
        cmd_download(args, spec)
        cmd_run(args, spec)
        cmd_report(args, spec)


if __name__ == "__main__":
    main()
