"""Tests for the isolated chart_agent_lab.training distillation pipeline (no network, no GPU)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from chart_agent_lab.backend.engine import Candle
from chart_agent_lab.training.build_dataset import write_jsonl
from chart_agent_lab.training.config import (
    INTERVAL_MS,
    DataConfig,
    DistillConfig,
    SplitConfig,
    TrajectoryConfig,
)
from chart_agent_lab.training.schema import parse_reply, validate_dpo_row, validate_reply, validate_sft_row
from chart_agent_lab.training.splits import assert_no_leakage, compute_windows, split_candles
from chart_agent_lab.training.train import dry_run
from chart_agent_lab.training.trajectories import generate_series, select_examples

DAY = 86_400_000


def _cfg(tmp_path: Path, days: int = 60) -> DistillConfig:
    cfg = DistillConfig(artifacts_dir=str(tmp_path))
    cfg.data = DataConfig(
        symbols=["BTCUSDT"], intervals=["15m"], start="2026-01-01", end=f"2026-{1 + days // 30:02d}-01"
    )
    cfg.traj = TrajectoryConfig(
        history_bars=120,
        stride={"15m": 4},
        horizon_bars={"15m": 16},
        min_win_r=0.5,
        max_sft_train=200,
        max_sft_val=60,
        max_dpo_train=200,
        max_dpo_val=60,
    )
    return cfg


def _candles(cfg: DistillConfig, interval: str = "15m") -> list[Candle]:
    import math
    import random

    rng = random.Random(3)
    iv = INTERVAL_MS[interval]
    start = compute_windows(cfg)["train"].start_ms
    end = compute_windows(cfg)["test"].end_ms
    out, px = [], 100.0
    for k in range((end - start) // iv):
        drift = 0.004 * math.sin(k / 40) + rng.gauss(0, 0.004)
        op, cl = px, px * (1 + drift)
        hi, lo = max(op, cl) * (1 + abs(rng.gauss(0, 0.002))), min(op, cl) * (1 - abs(rng.gauss(0, 0.002)))
        out.append(Candle(start + k * iv, op, hi, lo, cl, 100 + 50 * rng.random()))
        px = cl
    return out


def test_split_is_chronological_with_purge_gaps(tmp_path):
    cfg = _cfg(tmp_path)
    w = compute_windows(cfg)
    purge = cfg.purge_ms()
    assert purge >= 50 * INTERVAL_MS["15m"]
    assert w["train"].end_ms + purge == w["val"].start_ms
    assert w["val"].end_ms + purge == w["test"].start_ms
    span = w["test"].end_ms - w["train"].start_ms
    assert abs((w["train"].end_ms - w["train"].start_ms) / span - 0.70) < 1e-6
    candles = _candles(cfg)
    parts = split_candles(candles, w, INTERVAL_MS["15m"])
    tr, va, te = parts["train"], parts["val"], parts["test"]
    assert tr and va and te
    assert tr[-1].open_time < va[0].open_time < va[-1].open_time < te[0].open_time
    gap_tv = (va[0].open_time - tr[-1].open_time) // INTERVAL_MS["15m"] - 1
    gap_vt = (te[0].open_time - va[-1].open_time) // INTERVAL_MS["15m"] - 1
    assert gap_tv >= 50 and gap_vt >= 50
    assert not (
        {c.open_time for c in tr} & {c.open_time for c in va}
        | {c.open_time for c in va} & {c.open_time for c in te}
    )


def test_trajectories_never_touch_future_or_test(tmp_path):
    cfg = _cfg(tmp_path)
    w = compute_windows(cfg)
    iv = INTERVAL_MS["15m"]
    candles = _candles(cfg)
    with pytest.raises(ValueError):
        generate_series(candles, "BTCUSDT", "15m", w, cfg)
    visible = [c for c in candles if c.open_time + iv <= w["test"].start_ms]
    gen = generate_series(visible, "BTCUSDT", "15m", w, cfg)
    for split in ("train", "val"):
        decisions = gen["decisions"][split]
        assert decisions
        for d in decisions:
            # Observation window ends exactly at the decision bar: nothing after it is visible.
            assert d["ctx"].window[-1].open_time == d["decision_time"]
            assert max(c.open_time for c in d["ctx"].window) == d["decision_time"]
            assert d["ctx"].obs["bar_open_time"] == d["decision_time"]
            assert w[split].start_ms <= d["decision_time"] and d["label_end_time"] <= w[split].end_ms
        sft, dpo, _ = select_examples(decisions, cfg, split)
        assert_no_leakage(sft + dpo, w[split])
        assert all(r["meta"]["label_end_time"] <= w["test"].start_ms for r in sft + dpo)


def test_observation_is_invariant_to_future_bars(tmp_path):
    """Changing every bar after the decision bar must not change the observation."""
    from chart_agent_lab.backend.engine import AuditLog
    from chart_agent_lab.training.trajectories import CausalMemory, build_context

    cfg = _cfg(tmp_path)
    candles = _candles(cfg)[:400]
    i = 300
    a = build_context(candles[i - 119 : i + 1], "BTCUSDT", "15m", CausalMemory(), AuditLog(":memory:")).obs
    shocked = candles[: i + 1] + [replace(c, close=c.close * 3, high=c.high * 3) for c in candles[i + 1 :]]
    b = build_context(shocked[i - 119 : i + 1], "BTCUSDT", "15m", CausalMemory(), AuditLog(":memory:")).obs
    assert a == b
    assert a["orderflow"]["source"] == "Estimated OHLCV Delta" and a["orderflow"]["is_real"] is False


def _rows(tmp_path: Path):
    cfg = _cfg(tmp_path)
    w = compute_windows(cfg)
    visible = [c for c in _candles(cfg) if c.open_time + INTERVAL_MS["15m"] <= w["test"].start_ms]
    gen = generate_series(visible, "BTCUSDT", "15m", w, cfg)
    out = {}
    for split in ("train", "val"):
        sft, dpo, _ = select_examples(gen["decisions"][split], cfg, split)
        out[split] = (sft, dpo)
    return cfg, out


def test_sft_and_dpo_jsonl_schema(tmp_path):
    cfg, rows = _rows(tmp_path)
    sft, dpo = rows["train"]
    assert sft and dpo
    for r in sft:
        assert validate_sft_row(r) == []
        assert json.loads(json.dumps(r)) == r
    labels = {r["meta"]["label"] for r in sft}
    assert "hold" in labels and any(lbl.startswith("win_") or lbl != "hold" for lbl in labels)
    for r in sft:
        if r["meta"]["label"] != "hold":
            assert r["meta"]["net_ret"] > 0 and r["meta"]["r"] >= cfg.traj.min_win_r
    for r in dpo:
        assert validate_dpo_row(r) == []
        assert r["meta"]["chosen_net_ret"] >= r["meta"]["rejected_net_ret"]
        assert r["meta"]["rejected_net_ret"] <= 0


def test_reply_validator_rejects_bad_outputs():
    ok = {
        "analysis": "x",
        "tool_calls": [
            {"name": "draw_level", "arguments": {"price": 99.0, "label": "SL"}},
            {
                "name": "open_paper_trade",
                "arguments": {
                    "side": "long",
                    "size_pct": 0.2,
                    "stop_loss": 99.0,
                    "take_profit": 103.0,
                    "reason": "r",
                },
            },
        ],
    }
    assert validate_reply(ok, 100.0) == []
    assert parse_reply("```json\n" + json.dumps(ok) + "\n```", 100.0)[0]["action"] == "long"
    bad_side = json.loads(json.dumps(ok))
    bad_side["tool_calls"][-1]["arguments"]["stop_loss"] = 101.0
    assert validate_reply(bad_side, 100.0)
    no_terminal = {"analysis": "x", "tool_calls": ok["tool_calls"][:1]}
    assert validate_reply(no_terminal, 100.0)
    live = {"analysis": "x", "tool_calls": [{"name": "place_live_order", "arguments": {}}]}
    assert validate_reply(live, 100.0)
    assert parse_reply("I think we should buy", 100.0) == (None, ["not valid JSON"])


def test_dry_run_config_validation(tmp_path):
    cfg, rows = _rows(tmp_path)
    data_dir = tmp_path / "datasets"
    for split in ("train", "val"):
        write_jsonl(data_dir / f"sft_{split}.jsonl", rows[split][0])
        write_jsonl(data_dir / f"dpo_{split}.jsonl", rows[split][1])
    plan = dry_run(cfg, data_dir)
    assert plan["base_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert plan["gradient_checkpointing"] is True and plan["datasets"]["sft_train"] == len(rows["train"][0])
    assert DistillConfig().validate() == []
    bad = DistillConfig(split=SplitConfig(purge_bars=10))
    assert any("purge" in e for e in bad.validate())
    assert DistillConfig(split=SplitConfig(train_frac=0.8)).validate()
    leaky = DistillConfig()
    leaky.traj.horizon_bars["15m"] = 500
    assert any("exceeds the purge gap" in e for e in leaky.validate())
    (data_dir / "dpo_val.jsonl").unlink()
    with pytest.raises(ValueError, match="missing"):
        dry_run(cfg, data_dir)
    roundtrip = DistillConfig.from_dict(json.loads(json.dumps(DistillConfig().to_dict())))
    assert roundtrip == DistillConfig()
