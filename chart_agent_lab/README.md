# Chart Agent Lab v2

A real-time & replay-first, paper-only multi-agent crypto charting, pattern-recognition, and online-learning lab. Everything lives strictly inside `chart_agent_lab/`; it does not touch the existing `quant_research/` ledger, strategies, or trading workflows.

## One-command run (single port)

From the repository root:

```bash
./chart_agent_lab/run.sh
```

`run.sh` builds `chart_agent_lab/frontend/dist` automatically if missing and serves both the FastAPI backend and the interactive React UI on **`http://localhost:8000`**.

For frontend hot-reload development:

```bash
cd chart_agent_lab/frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

## What's in v2

- **Causal Pattern & Structure Engine (`backend/patterns.py`)**: Strictly operates on bars `<= t` (zero lookahead). Detects candlestick patterns (bullish/bearish engulfing, hammer/pin bar, shooting star, doji, morning/evening star, inside-bar breakout), market structure (swings, BOS, CHoCH, Fair Value Gaps, Order Blocks, liquidity sweeps, S/R clusters, Bollinger/Keltner volatility squeeze, VWAP deviation, volume delta spikes), and strictly completed Higher-Timeframe (HTF) context.
- **Online Learning & Episodic Memory (`backend/learner.py`, `backend/memory.py`)**: Per-agent, per-pattern, per-regime Bayesian/EWMA tracker updated only after trade close. Dynamically adapts confidence and Kelly-capped position sizing, down-weighting losing-after-fee setups. Stores rich episodic trade memories with cosine + recency-decay retrieval and a `SelfHealingGuard` that halves size or pauses on drawdown/loss-streak breaches.
- **Real Risk/Veto Committee (`backend/engine.py`)**: Evaluates every agent trade proposal against learned expectancy, agent conflicts, guard state, and portfolio exposure; approves (with optional sizing adjustments) or vetoes with logged reasons, executing approved trades through the same paper broker with real equity curves and metrics.
- **Real-Time WebSocket Feed (`/ws/live`)**: Streams live Binance public klines (`wss://data-stream.binance.vision/ws/<symbol>@kline_<tf>`) including in-progress candle ticks and closed-candle agent triggers, with automatic fallback to Coinbase/Binance REST polling.
- **Interactive Multiplayer Chart UI (`frontend/src/`)**: Renders candlesticks (`lightweight-charts`) plus a synchronized SVG overlay for horizontal levels, shaded FVG/OB zones, trendlines, Fibonacci retracements, RR measurement boxes, pattern notes, buy/sell/SL/TP markers, and live multiplayer agent cursors. Includes Replay/Live switching, symbol & timeframe selectors, Play/Pause/Step/Reset/Speed controls, Fee/Slippage inputs, per-agent visibility toggles, SFT/DPO JSONL export, and 4 side-panel tabs (Feed, Leaderboard + Equity Curve, Learning & Memory, Headless API).

## External headless agent API

Set `LAB_API_TOKEN` to require bearer authentication. Without it, local development is unauthenticated.

```bash
curl -X POST http://localhost:8000/api/agents/register \
  -H 'content-type: application/json' \
  -d '{"name":"my-agent","persona":"structure"}'

curl http://localhost:8000/api/agents/patterns
curl http://localhost:8000/api/agents/state
curl -X POST http://localhost:8000/api/agents/<id>/cursor \
  -H 'content-type: application/json' \
  -d '{"price":65000,"action":"scan","pattern":"bos_bull"}'
curl -X POST http://localhost:8000/api/agents/<id>/drawings \
  -H 'content-type: application/json' \
  -d '{"kind":"level","price":65000,"label":"support"}'
```

## Verification

```bash
.venv/bin/python -m pytest chart_agent_lab/tests -v
.venv/bin/ruff check chart_agent_lab/
cd chart_agent_lab/frontend && npm run build
```

## Safety boundary

This lab has no real-order path. It never enables `paper_trade.yml`, `meta_bot.yml`, or `live_trade.yml`; all executions are paper broker objects with next-bar-open fills and stop-first tie-breaking. Never commit `.env`, API keys, SQLite databases, `node_modules`, or `dist`.
