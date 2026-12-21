"""Step 2 CLI: 4-bit QLoRA SFT, then DPO continuing the SFT adapter (T4-safe: fp16, grad checkpointing).

python -m chart_agent_lab.training.train --dry-run          # no GPU needed: validates config + datasets
python -m chart_agent_lab.training.train --stage all        # on the GPU box
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .config import TRAINING_DIR, DistillConfig
from .schema import validate_dpo_row, validate_sft_row

DATASETS = ("sft_train", "sft_val", "dpo_train", "dpo_val")


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def dry_run(cfg: DistillConfig, data_dir: Path | None = None) -> dict[str, Any]:
    """Validate config + every dataset row without importing torch. Raises ValueError on any problem."""
    errors = cfg.validate()
    data_dir = data_dir or cfg.artifacts / "datasets"
    counts: dict[str, int] = {}
    for name in DATASETS:
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            errors.append(f"missing {path}")
            continue
        rows = _read(path)
        counts[name] = len(rows)
        validator = validate_sft_row if name.startswith("sft") else validate_dpo_row
        split = name.split("_")[1]
        for i, r in enumerate(rows):
            errs = validator(r)
            if r.get("meta", {}).get("split") != split:
                errs.append(f"row split {r.get('meta', {}).get('split')} != {split}")
            if errs:
                errors.append(f"{name}[{i}]: {errs[0]}")
                break
        if not rows:
            errors.append(f"{name} is empty")
    t = cfg.train
    eff_batch = t.per_device_batch * t.grad_accum
    plan = {
        "base_model": t.base_model,
        "quantization": "4-bit NF4 (bitsandbytes, double quant)" if t.load_in_4bit else "none",
        "lora": {
            "r": t.lora_r,
            "alpha": t.lora_alpha,
            "dropout": t.lora_dropout,
            "targets": t.target_modules,
        },
        "effective_batch": eff_batch,
        "gradient_checkpointing": t.gradient_checkpointing,
        "sft_steps": int(counts.get("sft_train", 0) * t.sft_epochs // eff_batch),
        "dpo_steps": int(counts.get("dpo_train", 0) * t.dpo_epochs // eff_batch),
        "datasets": counts,
        "artifacts": str(cfg.artifacts),
    }
    if errors:
        raise ValueError("; ".join(errors))
    return plan


def _peft_kbit(model, cfg: DistillConfig):
    from peft import prepare_model_for_kbit_training

    return prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )


def _common_args(cfg: DistillConfig, gpu: dict[str, Any], steps: int) -> dict[str, Any]:
    t = cfg.train
    return {
        "per_device_train_batch_size": t.per_device_batch,
        "per_device_eval_batch_size": t.per_device_batch,
        "gradient_accumulation_steps": t.grad_accum,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "logging_steps": 5,
        "eval_strategy": "steps",
        "eval_steps": max(10, steps // 6),
        "save_strategy": "no",
        "report_to": [],
        "seed": t.seed,
        "fp16": not gpu["bf16"],
        "bf16": gpu["bf16"],
        "gradient_checkpointing": t.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "max_grad_norm": 0.3,
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
    }


def _stats(trainer, t0: float, gpu: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    import torch

    hist = trainer.state.log_history
    return {
        "gpu": gpu,
        "runtime_min": round((time.time() - t0) / 60, 2),
        "global_steps": trainer.state.global_step,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "train_loss_curve": [round(h["loss"], 4) for h in hist if "loss" in h],
        "eval_curve": [
            {k: round(v, 4) for k, v in h.items() if k.startswith("eval_") and isinstance(v, float)}
            | {"step": h["step"]}
            for h in hist
            if "eval_loss" in h
        ],
        **extra,
    }


def run_sft(cfg: DistillConfig, gpu: dict[str, Any]) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    from .train_common import PadCollator, load_4bit_base, load_tokenizer, tokenize_sft, validity_rate

    t, art = cfg.train, cfg.artifacts
    tok = load_tokenizer(cfg)
    train_rows, val_rows = _read(art / "datasets/sft_train.jsonl"), _read(art / "datasets/sft_val.jsonl")
    train_tok, drop_t = tokenize_sft(train_rows, tok, t.max_seq_len)
    val_tok, drop_v = tokenize_sft(val_rows, tok, t.max_seq_len)
    model = _peft_kbit(load_4bit_base(cfg, gpu), cfg)
    model = get_peft_model(
        model,
        LoraConfig(
            r=t.lora_r,
            lora_alpha=t.lora_alpha,
            lora_dropout=t.lora_dropout,
            target_modules=t.target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    steps = int(len(train_tok) * t.sft_epochs // (t.per_device_batch * t.grad_accum))
    args = TrainingArguments(
        output_dir=str(art / "ckpt_sft"),
        num_train_epochs=t.sft_epochs,
        learning_rate=t.sft_lr,
        **_common_args(cfg, gpu, steps),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_tok),
        eval_dataset=Dataset.from_list(val_tok[: t.eval_subset]),
        data_collator=PadCollator(tok.pad_token_id),
    )
    t0 = time.time()
    out = trainer.train()
    final_eval = trainer.evaluate(eval_dataset=Dataset.from_list(val_tok))
    out_dir = art / "adapters" / "sft"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    validity = validity_rate(model, tok, val_rows, cfg.bench.max_new_tokens, t.eval_validity_samples)
    return _stats(
        trainer,
        t0,
        gpu,
        {
            "stage": "sft",
            "train_rows": len(train_tok),
            "val_rows": len(val_tok),
            "dropped_too_long": drop_t + drop_v,
            "train_loss": round(out.training_loss, 4),
            "final_eval_loss": round(final_eval["eval_loss"], 4),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "val_validity": validity,
            "adapter": str(out_dir),
        },
    )


def _flatten_adapter(out_dir: Path, name: str) -> None:
    """PEFT saves a non-default adapter into ``out_dir/name``; move it to ``out_dir`` for plain loading."""
    sub = out_dir / name
    if sub.is_dir():
        for f in sub.iterdir():
            shutil.move(str(f), out_dir / f.name)
        sub.rmdir()


def run_dpo(cfg: DistillConfig, gpu: dict[str, Any]) -> dict[str, Any]:
    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer

    from .train_common import load_4bit_base, load_tokenizer, validity_rate

    t, art = cfg.train, cfg.artifacts
    sft_dir = art / "adapters" / "sft"
    if not (sft_dir / "adapter_config.json").exists():
        raise SystemExit("SFT adapter missing: run --stage sft first")
    tok = load_tokenizer(cfg)
    model = _peft_kbit(load_4bit_base(cfg, gpu), cfg)
    # Policy = trainable copy of the SFT adapter; reference = frozen copy of the same SFT adapter.
    model = PeftModel.from_pretrained(model, sft_dir, is_trainable=True, adapter_name="train")
    model.load_adapter(str(sft_dir), adapter_name="reference")
    model.set_adapter("train")

    def ds(name: str):
        rows = _read(art / "datasets" / f"{name}.jsonl")
        return Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]
        )

    train_ds, val_ds = ds("dpo_train"), ds("dpo_val")
    steps = int(len(train_ds) * t.dpo_epochs // (t.per_device_batch * t.grad_accum))
    args = DPOConfig(
        output_dir=str(art / "ckpt_dpo"),
        num_train_epochs=t.dpo_epochs,
        learning_rate=t.dpo_lr,
        beta=t.dpo_beta,
        max_length=t.max_seq_len,
        max_prompt_length=t.max_prompt_len,
        model_adapter_name="train",
        ref_adapter_name="reference",
        **_common_args(cfg, gpu, steps),
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds.select(range(min(len(val_ds), t.eval_subset))),
        processing_class=tok,
    )
    t0 = time.time()
    out = trainer.train()
    final_eval = trainer.evaluate(eval_dataset=val_ds)
    out_dir = art / "adapters" / "dpo"
    model.save_pretrained(out_dir, selected_adapters=["train"])
    _flatten_adapter(out_dir, "train")
    tok.save_pretrained(out_dir)
    model.set_adapter("train")
    validity = validity_rate(
        model, tok, _read(art / "datasets/sft_val.jsonl"), cfg.bench.max_new_tokens, t.eval_validity_samples
    )
    keep = (
        "eval_loss",
        "eval_rewards/accuracies",
        "eval_rewards/margins",
        "eval_rewards/chosen",
        "eval_rewards/rejected",
    )
    return _stats(
        trainer,
        t0,
        gpu,
        {
            "stage": "dpo",
            "train_pairs": len(train_ds),
            "val_pairs": len(val_ds),
            "train_loss": round(out.training_loss, 4),
            "final_eval": {k: round(final_eval[k], 4) for k in keep if k in final_eval},
            "val_validity": validity,
            "adapter": str(out_dir),
        },
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--stage", choices=["sft", "dpo", "all"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = DistillConfig.load(args.config)
    plan = dry_run(cfg)
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return
    from .train_common import gpu_report

    gpu = gpu_report()
    print("GPU:", json.dumps(gpu))
    reports = TRAINING_DIR / "reports"
    reports.mkdir(exist_ok=True)
    for stage, fn in (("sft", run_sft), ("dpo", run_dpo)):
        if args.stage in (stage, "all"):
            stats = fn(cfg, gpu)
            text = json.dumps(stats, indent=2) + "\n"
            (cfg.artifacts / f"train_{stage}.json").write_text(text, encoding="utf-8")
            public = json.loads(text)
            public.pop("adapter", None)
            (reports / f"train_{stage}.json").write_text(
                json.dumps(public, indent=2) + "\n", encoding="utf-8"
            )
            print(stage, "done:", json.dumps({k: v for k, v in stats.items() if not k.endswith("curve")}))


if __name__ == "__main__":
    main()
