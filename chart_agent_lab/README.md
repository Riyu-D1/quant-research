# Chart Agent Lab v1

A replay-first, paper-only multi-agent crypto chart arena. Everything in this lab is isolated under `chart_agent_lab/`; it does not touch the existing quant-research ledger, strategies, or trading workflows.

## One-command run

From the repository root:

```bash
./chart_agent_lab/run.sh
```

Then run the frontend in a second terminal:

```bash
cd chart_agent_lab/frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

Open `http://localhost:4173`. The demo works without credentials or model calls.

## Data and modes

- Binance Vision REST is the primary source for BTCUSDT, ETHUSDT, and SOLUSDT 1m/5m/15m candles.
- Coinbase public candles are the fallback when Binance is unavailable.
- Synthetic candles are used only as an explicit offline demo fallback and are labeled `synthetic_demo`.
- Replay exposes only closed candles through the current bar; orders fill at the next bar open.
- The downstream `/ws/live` endpoint streams closed-candle updates from the same Binance/Coinbase fallback chain.

## LLM mode

The deterministic mock agents are the default and cost zero. An OpenAI-compatible async client is available for local Ollama or hosted compatible endpoints:

```bash
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_API_KEY=...
export LLM_MODEL=llama-3.1-8b-instant
```

`LLM_API_KEY` is required for non-local endpoints. Missing credentials raise a clear configuration error; there is no silent fallback from requested LLM mode. The client supports native OpenAI tool calls, strict JSON fallback parsing, per-agent model overrides, a six-turn cap, and per-request timeouts.

## External headless agent API

Set `LAB_API_TOKEN` to require bearer authentication. Without it, local development is unauthenticated.

```bash
curl -X POST http://localhost:8000/api/agents/register \
  -H 'content-type: application/json' \
  -d '{"name":"my-agent","persona":"structure"}'

curl http://localhost:8000/api/agents/state
curl -X POST http://localhost:8000/api/agents/<id>/drawings \
  -H 'content-type: application/json' \
  -d '{"kind":"level","price":100,"label":"support"}'
```

The API supports registration, state reads, cursor updates, persisted drawings, clearing an agent's drawings, and paper-trade submissions.

## Memory and dataset export

Trades are stored as local SQLite episodes with regime features, setup, lesson, PnL, R-multiple, and fee drag. Retrieval uses pure-Python cosine similarity with configurable recency forgetting. `SelfHealingGuard` pauses or reduces size after a drawdown or losing-streak breach.

Export replay logs:

```bash
.venv/bin/python -m chart_agent_lab.backend.export_dataset run.sqlite decisions.sft.jsonl --format sft
.venv/bin/python -m chart_agent_lab.backend.export_dataset run.sqlite decisions.dpo.jsonl --format dpo
```

The API also exposes `POST /api/dataset/export` for in-memory event lists.

## Verification

```bash
.venv/bin/python -m pytest chart_agent_lab/tests -q
.venv/bin/ruff check chart_agent_lab/backend chart_agent_lab/tests
cd chart_agent_lab/frontend && npm run build
```

The suite covers no-lookahead and higher-timeframe alignment, next-bar fills, costs and stress metrics, stop/take logic, baseline replay, LLM configuration/JSON parsing, memory retrieval/forgetting, self-healing, and external-agent routes.

## Safety boundary

This lab has no real-order path. It never enables `paper_trade.yml`, `meta_bot.yml`, or `live_trade.yml`; all executions are paper broker objects. Never commit `.env`, API keys, SQLite databases, `node_modules`, or build output.
