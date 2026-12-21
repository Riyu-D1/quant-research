"""Write the Ollama Modelfile + llama.cpp Q4_K_M conversion script for the trained adapter.

    python -m chart_agent_lab.training.export           # writes artifacts/export/{Modelfile,convert_to_gguf.sh,merge_adapter.py}

The merge + GGUF conversion itself runs wherever the adapter is (GPU box or an Apple Silicon Mac with ~32 GB RAM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DistillConfig
from .schema import SYSTEM_PROMPT

MERGE_PY = '''"""Merge the DPO LoRA adapter into fp16 Qwen2.5-7B-Instruct (CPU is fine, needs ~32 GB RAM)."""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
print("merged ->", out)
'''

CONVERT_SH = """#!/usr/bin/env bash
# Adapter -> merged fp16 HF model -> GGUF f16 -> GGUF Q4_K_M (~4.7 GB) -> Ollama model.
# Usage: bash convert_to_gguf.sh [ADAPTER_DIR]   (defaults to ../adapters/dpo next to this script)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ADAPTER="${{1:-$HERE/../adapters/dpo}}"
BASE="${{BASE_MODEL:-{base}}}"
WORK="${{WORK_DIR:-$HERE/work}}"
mkdir -p "$WORK"
python "$HERE/merge_adapter.py" "$BASE" "$ADAPTER" "$WORK/merged"
if [ ! -d "$WORK/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
fi
python -m pip install -q -r "$WORK/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
cmake --build "$WORK/llama.cpp/build" --target llama-quantize -j >/dev/null
python "$WORK/llama.cpp/convert_hf_to_gguf.py" "$WORK/merged" --outtype f16 --outfile "$WORK/{name}-f16.gguf"
"$WORK/llama.cpp/build/bin/llama-quantize" "$WORK/{name}-f16.gguf" "$HERE/{name}-Q4_K_M.gguf" Q4_K_M
rm -f "$WORK/{name}-f16.gguf"
ls -lh "$HERE/{name}-Q4_K_M.gguf"
if command -v ollama >/dev/null; then
  (cd "$HERE" && ollama create {tag} -f Modelfile) && echo "ollama run {tag}"
fi
"""


def modelfile(name: str) -> str:
    sys_prompt = SYSTEM_PROMPT.replace('"""', "'''")
    return (
        f"FROM ./{name}-Q4_K_M.gguf\n"
        'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}'
        "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}"
        '<|im_start|>assistant\n"""\n'
        f'SYSTEM """{sys_prompt}"""\n'
        "PARAMETER temperature 0\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER num_predict 256\n"
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
    )


def write_export(cfg: DistillConfig, out_dir: Path | None = None) -> Path:
    name, tag = cfg.train.output_name, cfg.train.output_name.lower().replace(".", "")
    out = out_dir or cfg.artifacts / "export"
    out.mkdir(parents=True, exist_ok=True)
    (out / "Modelfile").write_text(modelfile(name), encoding="utf-8", newline="\n")
    (out / "merge_adapter.py").write_text(MERGE_PY, encoding="utf-8", newline="\n")
    (out / "convert_to_gguf.sh").write_text(
        CONVERT_SH.format(base=cfg.train.base_model, name=name, tag=tag), encoding="utf-8", newline="\n"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument(
        "--out", help="defaults to artifacts/export; the committed copy lives in training/ollama/"
    )
    args = ap.parse_args(argv)
    cfg = DistillConfig.load(args.config)
    out = write_export(cfg, Path(args.out) if args.out else None)
    print(json.dumps({"export_dir": str(out), "files": sorted(p.name for p in out.iterdir())}))


if __name__ == "__main__":
    main()
