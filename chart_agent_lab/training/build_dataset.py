"""Step 1 CLI: download candles, split by time FIRST, then label Train/Val trajectories into SFT/DPO JSONL.

The sealed test window (+ causal warm-up history) is only written to ``artifacts/sealed/`` with a sha256;
nothing here labels, inspects or summarises it.

    python -m chart_agent_lab.training.build_dataset [--config cfg.json] [--workers 6]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

from .config import INTERVAL_MS, TRAINING_DIR, DistillConfig
from .data import load_candles, write_csv
from .schema import validate_dpo_row, validate_sft_row
from .splits import (
    assert_no_leakage,
    candles_sha256,
    compute_windows,
    history_before,
    split_candles,
    windows_manifest,
)
from .trajectories import generate_series, select_examples


def _job(args: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    raw, symbol, interval = args
    cfg = DistillConfig.from_dict(raw)
    iv = INTERVAL_MS[interval]
    candles, source = load_candles(cfg, symbol, interval)
    windows = compute_windows(cfg)
    parts = split_candles(candles, windows, iv)
    test = parts["test"]
    sealed = history_before(candles, windows["test"].start_ms, cfg.traj.history_bars) + test
    sealed_path = cfg.artifacts / "sealed" / f"{symbol}_{interval}.csv"
    write_csv(sealed_path, sealed, source)
    sealed_info = {
        "path": str(sealed_path),
        "test_bars": len(test),
        "warmup_bars": len(sealed) - len(test),
        "sha256": candles_sha256(test),
    }
    # Everything below sees ONLY bars that close before the sealed test window starts.
    visible = [c for c in candles if c.open_time + iv <= windows["test"].start_ms]
    del candles, test, sealed, parts["test"]
    t0 = time.time()
    gen = generate_series(visible, symbol, interval, windows, cfg)
    result: dict[str, Any] = {
        "symbol": symbol,
        "interval": interval,
        "source": source,
        "sealed": sealed_info,
        "bars": {k: len(v) for k, v in parts.items()},
        "rows": {},
        "stats": {},
    }
    for split in ("train", "val"):
        sft, dpo, stats = select_examples(gen["decisions"][split], cfg, split)
        assert_no_leakage(sft + dpo, windows[split])
        result["rows"][split] = {"sft": sft, "dpo": dpo}
        result["stats"][split] = stats
    mem_path = cfg.artifacts / "memory" / f"{symbol}_{interval}.json"
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    mem_path.write_text(json.dumps(gen["memory"]), encoding="utf-8")
    result["seconds"] = round(time.time() - t0, 1)
    return result


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = DistillConfig.load(args.config)
    errors = cfg.validate()
    if errors:
        raise SystemExit("invalid config: " + "; ".join(errors))
    for s in cfg.data.symbols:  # download sequentially (polite to the public API), then label in parallel
        for iv in cfg.data.intervals:
            load_candles(cfg, s, iv)
    jobs = [(cfg.to_dict(), s, iv) for s in cfg.data.symbols for iv in cfg.data.intervals]
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(_job, jobs)
    out_dir = cfg.artifacts / "datasets"
    summary: dict[str, Any] = {"windows": windows_manifest(compute_windows(cfg)), "series": [], "files": {}}
    for split in ("train", "val"):
        for kind, validator in (("sft", validate_sft_row), ("dpo", validate_dpo_row)):
            rows = [r for res in results for r in res["rows"][split][kind]]
            bad = [e for r in rows for e in validator(r)]
            if bad:
                raise SystemExit(f"{kind}_{split}: {len(bad)} schema errors, first: {bad[0]}")
            rows.sort(key=lambda r: (r["meta"]["decision_time"], r["meta"]["symbol"], r["meta"]["interval"]))
            path = out_dir / f"{kind}_{split}.jsonl"
            write_jsonl(path, rows)
            summary["files"][path.name] = len(rows)
    for res in results:
        summary["series"].append(
            {k: res[k] for k in ("symbol", "interval", "source", "bars", "stats", "sealed", "seconds")}
        )
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = TRAINING_DIR / "reports" / "dataset_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    public = json.loads(json.dumps(summary))
    for s in public["series"]:
        s["sealed"].pop("path", None)
    report.write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["files"], indent=2))
    return summary


if __name__ == "__main__":
    main()
