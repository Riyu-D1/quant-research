# Chart Agent Lab v5 — Free-Tier Kaggle T4 QLoRA Training & Local Ollama Pipeline

Fine-tune a small local open model (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA) on **only** out-of-sample profitable trajectories exported from the Walk-Forward Swarm Tournament, then run it locally in Ollama and benchmark it head-to-head against the base LLM and algo swarm.

## 1. Export Winning Out-of-Sample Trajectories
1. Open the **Tournament** tab in Chart Agent Lab.
2. Run a purged walk-forward tournament on 1,000–3,000 historical candles.
3. Click **Export Winning Trajectories (JSONL)** (exports `*_sft.jsonl` and `*_dpo.jsonl` to `CHART_LAB_DATA_DIR/datasets/`).

## 2. Validate Locally (Zero-GPU Dry Run)
Verify JSONL schema, tool-call formatting, and strict chronological train/val separation (fails immediately if future timestamps leak into training):

```bash
python chart_agent_lab/training/train_lora_kaggle.py \
  --dataset /path/to/BTCUSDT_5m_winners_sft.jsonl \
  --format sft \
  --dry-run \
  --emit-modelfile \
  --output-dir /tmp/chart_agent_check
```

## 3. Train on Free Kaggle T4 GPU (16 GB VRAM)
Create a free Kaggle Notebook with **Accelerator: GPU T4 x1**, upload your exported `*_sft.jsonl` (and optionally `*_dpo.jsonl`), and run:

```bash
pip install -q "transformers>=4.45" "peft>=0.13" "trl>=0.11" "bitsandbytes>=0.44" datasets accelerate

python train_lora_kaggle.py \
  --dataset /kaggle/input/chart-lab/BTCUSDT_5m_winners_sft.jsonl \
  --format sft \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --output-dir /kaggle/working/chart-agent-lora \
  --epochs 2 \
  --lora-r 16
```

Optional DPO preference pass on `*_dpo.jsonl`:
```bash
python train_lora_kaggle.py \
  --dataset /kaggle/input/chart-lab/BTCUSDT_5m_winners_dpo.jsonl \
  --format dpo \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --output-dir /kaggle/working/chart-agent-dpo \
  --epochs 1
```

## 4. Convert to GGUF & Import into Local Ollama
Merge the LoRA adapter and quantize to `Q4_K_M` using `llama.cpp`:

```bash
# 1. Merge LoRA weights into base model (on Kaggle or Mac)
python -c "
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
m = AutoPeftModelForCausalLM.from_pretrained('chart-agent-lora/lora_adapter').merge_and_unload()
m.save_pretrained('merged-chart-agent')
AutoTokenizer.from_pretrained('chart-agent-lora/lora_adapter').save_pretrained('merged-chart-agent')
"

# 2. Convert to GGUF Q4_K_M with llama.cpp
python llama.cpp/convert_hf_to_gguf.py merged-chart-agent --outfile chart-agent-f16.gguf
./llama.cpp/build/bin/llama-quantize chart-agent-f16.gguf chart-agent-q4_k_m.gguf Q4_K_M

# 3. Register in local Ollama using the generated Modelfile
ollama create chart-agent-v5 -f chart-agent-lora/Modelfile
```

## 5. Auto-Discover & Benchmark in Chart Agent Lab
1. Open **Settings** in Chart Agent Lab → click **Refresh Ollama Models** → select `chart-agent-v5`.
2. Open the **Tournament** tab → enable **Compare Local Models** (`chart-agent-v5` vs base model `qwen2.5:3b` vs algo swarms + Buy-and-Hold) on identical out-of-sample bars with 1x & 2x-cost stress Sharpe.
