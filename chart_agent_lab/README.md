# Chart Agent Lab v1

A paper-only, replay-first multi-agent crypto chart arena. The implementation is isolated under `chart_agent_lab/` and does not touch the existing quant-research ledger or trading workflows.

## Run the backend

```bash
uvicorn chart_agent_lab.backend.app:app --reload --port 8000
```

The backend uses Binance public REST candles when available and falls back to deterministic synthetic candles for offline demos. No API key is needed. Replay decisions only receive candles through the current closed bar; orders fill on the next bar open.

## Run the frontend

```bash
cd chart_agent_lab/frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

Open the Vite URL shown in the terminal. The UI displays the shared candlestick chart, replay controls, mock-agent layers, reasoning, paper trades, and a fee/stress leaderboard.

## Optional LLM configuration

A future compatible agent may use these environment variables, but the v1 demo never requires an API call:

- `LLM_BASE_URL`
- `LLM_API_KEY`
- `LLM_MODEL`

Never commit `.env` files or credentials.

## Verification

```bash
.venv/bin/python -m pytest chart_agent_lab/tests -q
cd chart_agent_lab/frontend && npm run build
```

The tests cover strict no-lookahead reads, fee/slippage fills and stress metrics, stop-loss/take-profit handling, and an end-to-end deterministic replay.

## Safety boundary

This lab has no live order path. It does not enable `paper_trade`, `meta_bot`, or `live_trade`, and every execution object is an in-memory paper broker trade. SQLite audit paths can be supplied by the backend caller and should remain gitignored if used for local runs.
