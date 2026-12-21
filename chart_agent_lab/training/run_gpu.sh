#!/usr/bin/env bash
# End-to-end GPU run on a Linux CUDA box (T4 16 GB or better), from the repo root:
#   bash chart_agent_lab/training/run_gpu.sh
# Paper-only research: nothing here places orders or talks to an exchange account.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
nvidia-smi
python -m pip install -q -r chart_agent_lab/training/requirements-train.txt
ART=chart_agent_lab/training/artifacts
if [ ! -f "$ART/datasets/manifest.json" ]; then
  python -m chart_agent_lab.training.build_dataset --workers "$(nproc)"
fi
[ -f "$ART/bench/prompts.jsonl" ] || python -m chart_agent_lab.training.benchmark prompts
python -m chart_agent_lab.training.train --dry-run
python -m chart_agent_lab.training.train --stage all 2>&1 | tee "$ART/train.log"
python -m chart_agent_lab.training.benchmark generate --model base 2>&1 | tee "$ART/generate_base.log"
python -m chart_agent_lab.training.benchmark generate --model ft 2>&1 | tee "$ART/generate_ft.log"
python -m chart_agent_lab.training.benchmark score
python -m chart_agent_lab.training.export
tar -czf "$ART/qwen25-7b-trading-adapter.tgz" -C "$ART/adapters" dpo sft
echo "adapter bundle: $ART/qwen25-7b-trading-adapter.tgz"
