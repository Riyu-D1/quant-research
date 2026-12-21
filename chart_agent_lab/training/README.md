# chart_agent_lab/training — causal Qwen2.5-7B trading distillation (paper only)

Isolated pipeline that distils the lab's causal tool stack into `Qwen/Qwen2.5-7B-Instruct` with 4-bit QLoRA
SFT → DPO and benchmarks it on a sealed out-of-sample window. Nothing here can place an order: the model's only
actions are `chart_agent_lab` drawing tools, `hold` and `open_paper_trade` executed by `PaperBroker`.

| Step | Command | Where |
|---|---|---|
| 1. Data + trajectories | `python -m chart_agent_lab.training.build_dataset` | CPU |
| 1b. Sealed-test prompts | `python -m chart_agent_lab.training.benchmark prompts` | CPU |
| 2. Validate | `python -m chart_agent_lab.training.train --dry-run` | CPU |
| 2. SFT + DPO | `python -m chart_agent_lab.training.train --stage all` | GPU (T4 16 GB) |
| 3. LLM replies | `python -m chart_agent_lab.training.benchmark generate --model base` / `--model ft` | GPU |
| 3. Score | `python -m chart_agent_lab.training.benchmark score` → `BENCHMARK.md` | CPU |
| 4. Export | `python -m chart_agent_lab.training.export` → Modelfile + `convert_to_gguf.sh` | any |

`run_gpu.sh` runs steps 1–4 on a Linux CUDA box. All outputs go to the gitignored `artifacts/`; only
`BENCHMARK.md` and the small JSON summaries in `reports/` are committed.

## Leakage controls

- **Split first.** One global timeline (`config.DataConfig`, 2025-12-01 → 2026-12-01 UTC) is cut 70/15/15 before
  anything is labelled; each boundary is followed by a purge of 50 bars of the coarsest interval (50 × 15m, i.e.
  150 × 5m bars). `build_dataset` writes the test bars only to `artifacts/sealed/` with a sha256, and
  `generate_series` raises if any test bar is passed in.
- **Causal observations.** The observation at bar *t* is computed by the lab's own extractors
  (`analyze_bar`, `AgentTools.get_indicators`, `compute_orderflow_at`, `TradeMemory.retrieve`) on the trailing
  window ending at *t*. OHLCV delta is labelled `"Estimated OHLCV Delta"`, `is_real: false`.
- **Causal memory.** A trade enters recall memory only after the bar on which it closed; the sealed benchmark uses a
  frozen Train/Val memory snapshot.
- **Hindsight labels stay offline.** Labels simulate each candidate through `PaperBroker` (next-bar-open fill,
  10 + 5 bps per side) over the next 32 × 15m / 48 × 5m bars, which must lie inside the same split
  (`config.validate` rejects horizons longer than the purge). The assistant rationale is written only from
  observation fields.

## Teacher and datasets

No free 32B/34B teacher was used: labels come from the lab's three deterministic personas (`structure_smc`,
`orderflow_momentum`, `mean_reversion_vol`) plus a tight-target scalp, scored in hindsight on Train/Val.

- `sft_*.jsonl`: chat `messages` (system, observation, assistant JSON). The top half of trades that cleared
  ≥ 1R net of costs, plus an equal number of disciplined holds on bars where every candidate lost after costs.
- `dpo_*.jsonl`: `prompt`/`chosen`/`rejected` on the same bar (so the same regime): winner vs losing trade,
  or hold vs the losing persona trade / fee-bleeding scalp.

Reply contract (`schema.py`): `{"analysis": str, "tool_calls": [...drawings, hold | open_paper_trade]}`, validated
against the lab's tool JSON schemas plus stop/target side checks.

## Running in Ollama on Apple Silicon

```bash
tar -xzf qwen25-7b-trading-adapter.tgz -C chart_agent_lab/training/artifacts/adapters
python -m chart_agent_lab.training.export
bash chart_agent_lab/training/artifacts/export/convert_to_gguf.sh   # merge -> GGUF f16 -> Q4_K_M (~4.7 GB) -> ollama create
ollama run qwen25-7b-trading
```

Point ChartAgentLab's OpenAI-compatible LLM setting at `http://localhost:11434/v1` with model `qwen25-7b-trading`.
