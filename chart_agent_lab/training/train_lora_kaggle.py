"""Free-tier Kaggle T4 QLoRA SFT + DPO training script and zero-GPU dataset validator.

Usage (zero-GPU dry-run validator):
    python chart_agent_lab/training/train_lora_kaggle.py \\
        --dataset path/to/BTCUSDT_5m_winners_sft.jsonl \\
        --format sft --dry-run --emit-modelfile

Usage (Kaggle T4 16GB GPU):
    python chart_agent_lab/training/train_lora_kaggle.py \\
        --dataset /kaggle/input/chart-lab/BTCUSDT_5m_winners_sft.jsonl \\
        --format sft --base-model Qwen/Qwen2.5-3B-Instruct \\
        --output-dir /kaggle/working/chart-agent-lora
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

DEFAULT_SYSTEM_PROMPT = (
    "You are a paper-only Chart Agent Lab trading analyst. "
    "Inspect causal candles, SMC structure, orderflow delta/CVD, volume profile, and retrieved memory. "
    "Respond ONLY with valid JSON tool calls or action decisions (long, short, close, hold) with clear risk limits."
)


class DatasetValidationError(ValueError):
    """Raised when an exported training JSONL violates schema or formatting rules."""


class TemporalLeakageError(DatasetValidationError):
    """Raised when future timestamps leak into the training split."""


def extract_row_timestamp(row: dict[str, Any], fmt: str) -> float | None:
    """Extract a causal numeric timestamp or bar index from an SFT/DPO row."""
    for key in ("timestamp", "open_time", "bar_time", "bar_index"):
        val = row.get(key)
        if isinstance(val, (int, float)):
            return float(val)

    raw_obs: Any = None
    if fmt == "sft":
        messages = row.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    raw_obs = msg.get("content")
                    break
    elif fmt == "dpo":
        raw_obs = row.get("prompt")

    if isinstance(raw_obs, str):
        try:
            parsed = json.loads(raw_obs)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for key in ("open_time", "time", "timestamp", "bar_time", "bar_index", "index"):
                val = parsed.get(key)
                if isinstance(val, (int, float)):
                    return float(val)
    return None


def validate_row_schema(row: dict[str, Any], fmt: str, line_no: int) -> None:
    """Validate one SFT or DPO JSONL row and check assistant/chosen JSON formatting."""
    if not isinstance(row, dict):
        raise DatasetValidationError(f"Line {line_no}: expected JSON object")

    if fmt == "sft":
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise DatasetValidationError(f"Line {line_no}: SFT row must have at least 2 messages")
        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if "user" not in roles or "assistant" not in roles:
            raise DatasetValidationError(f"Line {line_no}: SFT row requires 'user' and 'assistant' roles")
        for msg in messages:
            if not isinstance(msg.get("content"), str) or not msg["content"].strip():
                raise DatasetValidationError(f"Line {line_no}: message content must be a non-empty string")
        assistant_msg = next(m["content"] for m in messages if m.get("role") == "assistant")
        try:
            action_obj = json.loads(assistant_msg)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Line {line_no}: assistant response must be valid JSON action/tool call") from exc
        if not isinstance(action_obj, dict):
            raise DatasetValidationError(f"Line {line_no}: assistant JSON must be an object")
    elif fmt == "dpo":
        for field in ("prompt", "chosen", "rejected"):
            val = row.get(field)
            if not isinstance(val, str) or not val.strip():
                raise DatasetValidationError(f"Line {line_no}: DPO row missing non-empty '{field}'")
        if row["chosen"] == row["rejected"]:
            raise DatasetValidationError(f"Line {line_no}: DPO 'chosen' and 'rejected' must differ")
    else:
        raise DatasetValidationError(f"Unsupported format '{fmt}'; expected 'sft' or 'dpo'")


def verify_temporal_split(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    fmt: str,
) -> dict[str, Any]:
    """Assert strict chronological separation: every train timestamp < every val timestamp."""
    train_ts = [ts for r in train_rows if (ts := extract_row_timestamp(r, fmt)) is not None]
    val_ts = [ts for r in val_rows if (ts := extract_row_timestamp(r, fmt)) is not None]
    if train_ts and val_ts:
        max_train = max(train_ts)
        min_val = min(val_ts)
        if max_train >= min_val:
            raise TemporalLeakageError(
                f"Temporal leakage detected: max(train_ts)={max_train} >= min(val_ts)={min_val}. "
                "Never shuffle future bars into the training split."
            )
        return {"max_train_ts": max_train, "min_val_ts": min_val, "leakage_free": True}
    return {"max_train_ts": None, "min_val_ts": None, "leakage_free": True}


def load_and_split_dataset(
    dataset_path: str | Path,
    fmt: str = "sft",
    val_ratio: float = 0.2,
    enforce_input_chronology: bool = True,
) -> dict[str, Any]:
    """Load JSONL, validate schema + chronology, and build a strictly causal train/val split."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    rows: list[dict[str, Any]] = []
    timestamps: list[float] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"Line {line_no}: invalid JSON ({exc})") from exc
            validate_row_schema(obj, fmt, line_no)
            ts = extract_row_timestamp(obj, fmt)
            if ts is not None:
                if enforce_input_chronology and timestamps and ts < timestamps[-1]:
                    raise TemporalLeakageError(
                        f"Line {line_no}: out-of-order timestamp {ts} < previous {timestamps[-1]}; "
                        "input dataset is not chronologically ordered."
                    )
                timestamps.append(ts)
            rows.append(obj)

    if len(rows) < 2:
        raise DatasetValidationError(f"Need at least 2 rows for train/val split, got {len(rows)}")

    val_count = max(1, round(len(rows) * max(0.05, min(0.5, val_ratio))))
    split_idx = max(1, len(rows) - val_count)
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]
    temporal_check = verify_temporal_split(train_rows, val_rows, fmt)

    return {
        "ok": True,
        "format": fmt,
        "total_rows": len(rows),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "temporal_check": temporal_check,
    }


def generate_modelfile(
    gguf_path: str | Path,
    *,
    output_path: str | Path | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    temperature: float = 0.15,
    num_ctx: int = 4096,
) -> str:
    """Generate an Ollama Modelfile for importing a fine-tuned GGUF chart-agent model."""
    content = (
        f"FROM {Path(gguf_path)}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER top_p 0.9\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f'SYSTEM """{system_prompt}"""\n'
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return content


def run_qlora_training(
    *,
    dataset_path: str | Path,
    fmt: str,
    base_model: str,
    output_dir: str | Path,
    val_ratio: float = 0.2,
    epochs: int = 2,
    lora_r: int = 16,
    learning_rate: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
) -> dict[str, Any]:
    """Run 4-bit QLoRA SFT or DPO fine-tuning on a free 16GB Kaggle T4 GPU."""
    split = load_and_split_dataset(dataset_path, fmt=fmt, val_ratio=val_ratio)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lazy GPU imports so --dry-run runs anywhere with zero ML dependencies
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from trl import DPOConfig, DPOTrainer, SFTTrainer  # type: ignore[import-not-found]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    train_ds = Dataset.from_list(split["train_rows"])
    val_ds = Dataset.from_list(split["val_rows"])

    if fmt == "sft":
        args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            peft_config=peft_config,
            processing_class=tokenizer,
        )
    else:
        dpo_args = DPOConfig(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate * 0.25,
            fp16=True,
            beta=0.1,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            report_to="none",
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            peft_config=peft_config,
            processing_class=tokenizer,
        )

    trainer.train()
    adapter_dir = out_dir / "lora_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    modelfile_path = out_dir / "Modelfile"
    generate_modelfile(out_dir / "chart-agent-q4_k_m.gguf", output_path=modelfile_path)

    return {
        "ok": True,
        "format": fmt,
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "modelfile": str(modelfile_path),
        "train_count": split["train_count"],
        "val_count": split["val_count"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chart Agent Lab Kaggle T4 QLoRA SFT/DPO trainer & validator")
    parser.add_argument("--dataset", required=True, help="Path to exported SFT or DPO JSONL file")
    parser.add_argument("--format", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", default="chart_agent_lora_out")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Zero-GPU schema + temporal split validator")
    parser.add_argument("--emit-modelfile", action="store_true", help="Write Ollama Modelfile into output-dir")
    args = parser.parse_args(argv)

    if args.dry_run:
        split = load_and_split_dataset(args.dataset, fmt=args.format, val_ratio=args.val_ratio)
        summary: dict[str, Any] = {
            "dry_run": True,
            "ok": True,
            "format": split["format"],
            "base_model": args.base_model,
            "total_rows": split["total_rows"],
            "train_count": split["train_count"],
            "val_count": split["val_count"],
            "temporal_check": split["temporal_check"],
        }
        if args.emit_modelfile:
            mf_path = Path(args.output_dir) / "Modelfile"
            generate_modelfile(Path(args.output_dir) / "chart-agent-q4_k_m.gguf", output_path=mf_path)
            summary["modelfile"] = str(mf_path)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    result = run_qlora_training(
        dataset_path=args.dataset,
        fmt=args.format,
        base_model=args.base_model,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        lora_r=args.lora_r,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
