"""Single source of truth for the distillation pipeline: data window, temporal split, costs, training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = TRAINING_DIR / "artifacts"

INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}


@dataclass
class DataConfig:
    symbols: list[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    intervals: list[str] = field(default_factory=lambda: ["5m", "15m"])
    # Fixed, reproducible 12-month window (UTC, end exclusive).
    start: str = "2025-12-01"
    end: str = "2026-12-01"
    source: str = "auto"  # "auto" (Binance, Coinbase fallback) | "binance" | "coinbase"


@dataclass
class SplitConfig:
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    purge_bars: int = 50  # measured in bars of the COARSEST interval, so every interval gets >= 50 bars


@dataclass
class CostConfig:
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    stress_multiplier: float = 2.0

    @property
    def round_trip(self) -> float:
        return 2.0 * (self.fee_bps + self.slippage_bps) / 10_000


@dataclass
class TrajectoryConfig:
    history_bars: int = 300  # causal look-back window handed to the extractors
    stride: dict[str, int] = field(default_factory=lambda: {"5m": 3, "15m": 1})
    horizon_bars: dict[str, int] = field(default_factory=lambda: {"5m": 48, "15m": 32})
    min_win_r: float = 1.0  # SFT winners must clear +1R net of costs
    top_win_frac: float = 0.5  # keep the top half of qualifying winners by R
    hold_per_win: float = 1.0  # disciplined holds kept per winning trade
    max_sft_train: int = 700
    max_sft_val: int = 100
    max_dpo_train: int = 200
    max_dpo_val: int = 50
    seed: int = 7


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    output_name: str = "Qwen2.5-7B-Trading"
    load_in_4bit: bool = True
    max_seq_len: int = 1408
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    gradient_checkpointing: bool = True
    per_device_batch: int = 1
    grad_accum: int = 16
    sft_epochs: float = 1.0
    sft_lr: float = 2e-4
    dpo_epochs: float = 1.0
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1
    max_prompt_len: int = 1152
    eval_validity_samples: int = 48
    eval_subset: int = 240  # val rows used for the periodic in-training eval (full val set at the end)
    seed: int = 7


@dataclass
class BenchConfig:
    decision_stride: dict[str, int] = field(default_factory=lambda: {"5m": 24, "15m": 8})
    max_new_tokens: int = 256
    swarm_preset: str = "smc_orderflow_5"
    batch_size: int = 16


@dataclass
class DistillConfig:
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    traj: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    artifacts_dir: str = str(ARTIFACTS_DIR)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DistillConfig:
        sections = {
            "data": DataConfig,
            "split": SplitConfig,
            "costs": CostConfig,
            "traj": TrajectoryConfig,
            "train": TrainConfig,
            "bench": BenchConfig,
        }
        kwargs: dict[str, Any] = {k: sections[k](**raw[k]) for k in sections if k in raw}
        if "artifacts_dir" in raw:
            kwargs["artifacts_dir"] = raw["artifacts_dir"]
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path | None) -> DistillConfig:
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def artifacts(self) -> Path:
        return Path(self.artifacts_dir)

    def validate(self) -> list[str]:
        """Return a list of configuration errors (empty list = valid)."""
        errors: list[str] = []
        s = self.split
        if abs(s.train_frac + s.val_frac + s.test_frac - 1.0) > 1e-9:
            errors.append("split fractions must sum to 1.0")
        if min(s.train_frac, s.val_frac, s.test_frac) <= 0:
            errors.append("split fractions must be positive")
        if s.purge_bars < 50:
            errors.append("purge_bars must be >= 50")
        for iv in self.data.intervals:
            if iv not in INTERVAL_MS:
                errors.append(f"unsupported interval {iv}")
                continue
            h = self.traj.horizon_bars.get(iv)
            if h is None or h <= 0:
                errors.append(f"missing horizon_bars for {iv}")
            elif h * INTERVAL_MS[iv] > self.purge_ms():
                errors.append(
                    f"label horizon for {iv} exceeds the purge gap (labels could leak across a boundary)"
                )
            if self.traj.stride.get(iv, 0) <= 0 or self.bench.decision_stride.get(iv, 0) <= 0:
                errors.append(f"missing stride for {iv}")
        if not self.data.symbols:
            errors.append("no symbols")
        if self.data.start >= self.data.end:
            errors.append("data.start must be before data.end")
        if self.costs.fee_bps != 10.0 or self.costs.slippage_bps != 5.0:
            errors.append("benchmark costs are fixed at 10 bps/side fee + 5 bps/side slippage")
        if self.costs.stress_multiplier < 2.0:
            errors.append("stress_multiplier must be >= 2.0")
        t = self.train
        if t.max_prompt_len >= t.max_seq_len:
            errors.append("max_prompt_len must be < max_seq_len")
        if t.lora_r <= 0 or t.lora_alpha <= 0 or not (0.0 <= t.lora_dropout < 1.0):
            errors.append("invalid LoRA hyper-parameters")
        if t.per_device_batch <= 0 or t.grad_accum <= 0:
            errors.append("batch sizes must be positive")
        if t.dpo_beta <= 0:
            errors.append("dpo_beta must be positive")
        if not t.base_model:
            errors.append("base_model missing")
        return errors

    def purge_ms(self) -> int:
        coarsest = max(INTERVAL_MS[iv] for iv in self.data.intervals if iv in INTERVAL_MS)
        return self.split.purge_bars * coarsest
