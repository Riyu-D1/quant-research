"""Shared GPU / model / tokenisation helpers for SFT and DPO (imported only on the GPU box)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import DistillConfig
from .schema import parse_reply


def gpu_report() -> dict[str, Any]:
    """`nvidia-smi` + torch view of the GPU; raises if no CUDA device is present."""
    import torch

    info: dict[str, Any] = {"nvidia_smi": None}
    if shutil.which("nvidia-smi"):
        q = "name,memory.total,driver_version,compute_cap"
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        info["nvidia_smi"] = out.stdout.strip()
    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU visible (nvidia-smi: {}). Run this stage on a T4/GPU box.".format(info["nvidia_smi"])
        )
    props = torch.cuda.get_device_properties(0)
    info.update(
        {
            "device": props.name,
            "vram_gb": round(props.total_memory / 2**30, 2),
            "capability": f"{props.major}.{props.minor}",
            "device_count": torch.cuda.device_count(),
            "bf16": bool(torch.cuda.is_bf16_supported()) and props.major >= 8,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    )
    return info


def compute_dtype(gpu: dict[str, Any]):
    import torch

    # T4 (sm_75) has no native bf16: use fp16 autocast with fp32 master LoRA weights.
    return torch.bfloat16 if gpu["bf16"] else torch.float16


def load_tokenizer(cfg: DistillConfig):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.train.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_4bit_base(cfg: DistillConfig, gpu: dict[str, Any]):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = compute_dtype(gpu)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.train.base_model,
        quantization_config=bnb,
        torch_dtype=dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    return model


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize_sft(rows: list[dict[str, Any]], tok, max_len: int) -> tuple[list[dict[str, list[int]]], int]:
    """Chat-template tokenisation with loss ONLY on the assistant reply (prompt tokens masked to -100)."""
    out, dropped = [], 0
    for r in rows:
        prompt_ids = tok.apply_chat_template(r["messages"][:2], add_generation_prompt=True, tokenize=True)
        full_ids = tok.apply_chat_template(r["messages"], tokenize=True)
        if len(full_ids) > max_len or full_ids[: len(prompt_ids)] != prompt_ids:
            dropped += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        out.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels})
    return out, dropped


class PadCollator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, feats: list[dict[str, list[int]]]):
        import torch

        n = max(len(f["input_ids"]) for f in feats)
        batch = {
            "input_ids": [f["input_ids"] + [self.pad_id] * (n - len(f["input_ids"])) for f in feats],
            "attention_mask": [f["attention_mask"] + [0] * (n - len(f["attention_mask"])) for f in feats],
            "labels": [f["labels"] + [-100] * (n - len(f["labels"])) for f in feats],
        }
        return {k: torch.tensor(v) for k, v in batch.items()}


def generate_replies(
    model, tok, prompts: list[list[dict[str, str]]], max_new_tokens: int, batch_size: int = 8
) -> list[str]:
    """Greedy decoding (deterministic) with left padding."""
    import torch

    tok.padding_side = "left"
    texts = [tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts]
    out: list[str] = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    tok.padding_side = "right"
    return out


def validity_rate(model, tok, rows: list[dict[str, Any]], max_new_tokens: int, n: int) -> dict[str, Any]:
    """JSON/tool-call schema validity on validation prompts (never on the sealed test window)."""
    sample = rows[:n]
    prompts = [r["messages"][:2] if "messages" in r else r["prompt"] for r in sample]
    prices = [json.loads(p[1]["content"]).get("price") for p in prompts]
    replies = generate_replies(model, tok, prompts, max_new_tokens)
    ok = sum(1 for text, px in zip(replies, prices, strict=True) if not parse_reply(text, px)[1])
    holds = sum(
        1
        for text, px in zip(replies, prices, strict=True)
        if (parse_reply(text, px)[0] or {}).get("action") == "hold"
    )
    return {
        "samples": len(sample),
        "valid": ok,
        "validity_rate": round(ok / max(1, len(sample)), 4),
        "hold_rate": round(holds / max(1, len(sample)), 4),
        "example": replies[0] if replies else None,
    }
