# Chart Agent Lab v8 (Ship-Ready Mac App — Background Stop-Poller, Autopilot Paper Desk, Zero-Config Onboarding & Diagnostics)

A standalone, downloadable macOS desktop app and web lab for real-time & replay-first, paper-only multi-asset charting (**Crypto + US Stocks/ETFs + FX/Metals**), **deduplicated background stop-poller**, **Autonomous Paper-Trading Desk with Tournament-to-Paper honesty gates & Live Drift Monitor**, **zero-config onboarding & System Diagnostics**, **causal multi-timeframe confluence**, **bar-by-bar historical chart replay**, **SQLite-persisted Pro Paper Broker**, **session & volatility regime-aware online learning**, **AST-validated strategy sandbox**, **edge analytics & alerts**, **native local MCP**, **causal orderflow**, **Trade Autopsy**, and **purged walk-forward swarm tournaments**. Everything lives strictly inside `chart_agent_lab/`; it does not touch the existing `quant_research/` ledger, strategies, or trading workflows.

## Autopilot reliability (paper-only)

- A background Autopilot runner evaluates the promoted symbol on every newly closed bar, even when no chart pane or `/ws/live` client is connected. Overnight paper sessions no longer depend on the UI staying open.
- Every evaluated bar writes a SQLite decision row (`trade` / `skip` / `hold` / `error`) with consensus, conviction, and the skip reason. Missed bars after a restart are logged and never backfilled as trades.
- Autopilot refuses synthetic demo candles, shares one bar-claim with the live WebSocket path, and persists the last processed bar across restarts.
- Paper broker snapshots now include peak equity, current/max drawdown, UTC-day realized P&L, win rate, and closed-trade count. Order notes (for example `autopilot:<id>`) persist on the position.
- LLM calls retry HTTP 429/5xx and timeouts; remote providers default to a 30s timeout. Failures still fall back to the causal algo persona.
- Live chart and Autopilot swarm evaluation call LLM agents only on the latest closed bar. Historical warmup bars use the causal algo persona so a remote model cannot stall overnight paper trading. Lab swarm replay still evaluates LLM agents on every bar.
- `/api/regime/context` reports causal trend/vol/chop features plus free Binance Futures funding and open interest when available. Autopilot logs an explicit `NO TRADE` skip in chop or high-cost regimes.
- Tournament also scores three slower-horizon rule strategies (`htf_trend_funding`, `vol_targeted_breakout`, `slow_pullback_trend`) with the same purged walk-forward, 2x-cost, DSR, and PASS/KILL gates. Failed candidates stay `KILL`.

## What's new in v8

- **Background Price & Stop Poller (`backend/price_poller.py`)**:
  - Lightweight background monitor tracking every symbol with an open paper position or working limit / stop-limit / bracket / trailing-stop order even when no chart pane displays that symbol.
  - Deduplicates against active live WebSocket chart feeds and per-bar timestamps so watched symbols are never double-polled and closed bars are processed at most once.
- **Autonomous Paper-Trading Desk & Live Drift Monitor (`chart_agent_lab/autopilot.py`, `backend/autopilot.py`, `AutopilotPanel.tsx`)**:
  - Runs purged walk-forward + 2x-cost + DSR tournaments, ranks strategies, and gates promotion behind strict honesty checks (`PASS` verdict, positive 2x-cost Sharpe, drawdown within limit; paper-only manual override displays an explicit warning badge).
  - Continuously compares live paper performance against OOS expectations and auto-pauses + fires an alert if live drawdown or drift breaches the Global Risk Guard threshold. All state persists in SQLite (`autopilot.db`).
- **Zero-Config Onboarding, System Diagnostics & Pro Keyboard Shortcuts (`OnboardingModal.tsx`, `DiagnosticsDrawer.tsx`, `main.tsx`)**:
  - First-run onboarding auto-detects free public feeds (Binance/Coinbase, Yahoo Stocks/ETFs/FX) and local Ollama models — zero API keys required.
  - System Diagnostics drawer reports live backend health, SQLite DBs, background stop-poller, live WS latency, orderbook depth, local MCP server, and Ollama models.
  - Keyboard shortcuts: `Space` (replay play/pause), `→` (step +1 bar), `1`/`2`/`4` (chart grid layout), `Cmd/Ctrl+K` (quick symbol switcher), `Cmd/Ctrl+Shift+F` (Flatten All with confirmation).
- **v8.0.0 Desktop Cold-Start Verification (`desktop/verify_bundle.py`, `RELEASE_CHECKLIST.md`)**:
  - Hardened Electron shutdown prevents orphan backend processes; automated `verify_bundle.py` tests cold-start from an empty user-data directory through clean shutdown.

## What's new in v7

- **Causal Multi-Timeframe Confluence Engine (`chart_agent_lab/mtf.py`, `backend/mtf.py`, `ChartCanvas.tsx`)**:
  - Causally aggregates or aligns higher-timeframe candles (`1h`, `4h`, `1d`) from execution bars (`1m`, `5m`, `15m`) using **ONLY closed HTF bars** at or before the current execution bar timestamp (zero lookahead).
  - Computes HTF trend direction, swing support/resistance levels, HTF fair value gaps (FVGs), HTF order blocks, and a normalized MTF alignment score (`-1` to `+1`).
  - Exposed as `get_higher_timeframe_context` for all chart agents and MCP clients, with a toggleable **HTF Zones** overlay and MTF alignment pill on `ChartCanvas.tsx`.
- **Bar-by-Bar Chart Replay Mode (`chart_agent_lab/replay.py`, `backend/replay.py`)**:
  - Load any supported symbol/timeframe and optional historical date range and step through bar-by-bar (**Play / Pause / Step +1 / Reset**, speeds **1x, 2x, 5x, 10x, 25x, 50x**) over REST & WebSocket (`/ws/replay/{session_id}`).
  - Feeds ONLY bars up to `t` to agents/swarm with a live **Replay Summary Strip** (PnL, win rate, drawdown, trades taken vs Buy-and-Hold).
- **Pro Paper Broker & SQLite Persistence (`chart_agent_lab/paper_broker.py`, `backend/paper_broker.py`, `PositionsOrdersPanel.tsx`)**:
  - Supports **Market**, **Limit**, **Stop-Limit**, **Bracket (entry + TP + SL)**, **Trailing Stops**, and **Partial Scale-Outs** across multiple symbols simultaneously, with maker/taker fees and orderbook-depth slippage (or deterministic bps fallback in replay/offline mode).
  - Persists open positions, working orders, closed trades, equity curve, and learner weights in local SQLite (`pro_broker.db`) under the app data directory, integrated with the Global Risk Guard & **Flatten All** kill-switch via the **Positions** dock tab.
- **Session & Volatility Regime-Aware Online Learning (`chart_agent_lab/regimes.py`, `backend/regimes.py`, `backend/learner.py`)**:
  - Causally tags every bar and trade with UTC Market Session (`Asia` / `London` / `New York` / `Off-hours`) and Volatility/Trend Regime (`Low-Vol Range`, `High-Vol Range`, `Trending Up`, `Trending Down`) using trailing ATR/ADX/returns only.
  - Upgrades `PatternRegimeLearner` to adapt weights per `(session, regime)` bucket with decay & Bayesian shrinkage toward `1.0`, surfaced via a live chart header **Regime Badge** and **Session × Regime** breakdown table in Edge Analytics.

## What's new in v6

- **Multi-Market Free Data Engine (`backend/markets.py`, `SymbolSearchBar.tsx`)**:
  - Searchable, grouped Symbol Search bar across **Crypto (24/7)** (Binance Vision + Coinbase fallback, 10 bps fee + 5 bps slippage), **US Stocks & ETFs** (`SPY`, `QQQ`, `NVDA`, `AAPL`, `TSLA`, plus any custom ticker via Yahoo Finance public chart API, 2 bps fee + 3 bps slippage, US session-aware), and **FX & Metals** (`EURUSD=X`, `GBPUSD=X`, `GC=F` via Yahoo Finance, 0 bps fee + 1.5 bps spread/slippage).
  - Selecting a symbol automatically configures the market fee/slippage profile; synthetic demo fallback is always explicitly labeled with a warning and never presented as real market data.
- **Safe Custom Indicator & Strategy Sandbox (`backend/strategy_sandbox.py`, `StrategySandboxPanel.tsx`)**:
  - Strictly AST-validated Python DSL sandbox (no `eval`/`exec`, no imports, no file/network/attribute/dunder escapes, and no negative/future `shift()` lookahead).
  - Causal indicator whitelist (`ema`, `sma`, `rsi`, `atr`, `vwap`, `bbands`, `crossover`, `crossunder`, `shift`, `rolling_max`, `rolling_min`, `plot`, plus candle OHLCV and orderflow `delta`/`cvd`) with 4 built-in templates (**VWAP + RSI Mean-Reversion**, **EMA Trend + ATR Stop**, **Orderflow CVD Divergence**, **Opening Range Breakout**).
  - Plots custom indicators directly onto `ChartCanvas.tsx` (overlays & sub-panes), runs 1-click purged walk-forward paper backtests (1x & 2x cost stress, Buy-and-Hold benchmark, Deflated Sharpe, `PASS`/`BORDERLINE`/`KILL` badge), and exposes `create_custom_indicator` & `backtest_custom_strategy` via MCP.
- **Edge Analytics & Real-Time Alerts (`backend/alerts.py`, `EdgeAnalyticsPanel.tsx`, `AlertsPanel.tsx`)**:
  - **Edge** tab renders an Underwater Drawdown chart alongside Equity vs Buy-and-Hold, a UTC **Trading Session Heatmap** (Asia / London / New York / Rollover win rate & net expectancy), and **Pattern/Regime PnL Attribution**.
  - **Alerts** tab supports SQLite-backed Price Cross, Pattern/Orderflow, and Swarm Consensus conviction rules with per-bar deduplication, cooldowns, in-app toast banners, and native macOS notifications in Electron.
- **Custom macOS App Icon & v6 Packaging (`desktop/assets/icon.png`, `desktop/assets/icon.icns`)**:
  - Custom dark-slate candlestick macOS app icon wired in `desktop/package.json` (`version: 6.0.0`), with all v1–v6 backend modules (`markets`, `strategy_sandbox`, `alerts`) bundled in `chart_lab_backend.spec`.

## What's new in v5

- **Native Local MCP Server (`backend/mcp_server.py`)**:
  - JSON-RPC 2.0 over SSE (`/mcp/sse` + `/mcp/messages` + `/mcp/tools` + `/mcp/status`) on the running FastAPI backend, plus a thin stdio bridge (`python -m chart_agent_lab.backend.mcp_server`) for Cursor, Claude Desktop, and Codex.
  - Exposes 20 tools across **Read** (`get_candles`, `get_htf_context`, `get_indicators`, `get_patterns`, `get_orderflow_state`, `get_orderbook_walls`, `recall_memory`, `get_swarm_status`, `get_account_state`), **Draw** (`draw_level`, `draw_zone`, `draw_trendline`, `draw_fib`, `draw_measure`, `draw_note`, `move_cursor`, `clear_my_drawings`), and **Paper Trade** (`open_paper_trade`, `close_paper_trade`, `hold`) routed through the honest paper broker and global risk guard.
  - Respects `LAB_API_TOKEN` when configured; the **Headless API** tab provides live MCP session status and one-click copyable configs for Cursor, Claude Desktop, and Codex.
- **Free-Tier Kaggle T4 QLoRA Training & Local Ollama Benchmark (`training/train_lora_kaggle.py`, `training/README.md`)**:
  - Loads exported `sft` / `dpo` JSONL datasets with strict chronological train/val splitting (never shuffles future bars into training), 4-bit QLoRA fine-tuning for `Qwen/Qwen2.5-3B-Instruct`, Ollama `Modelfile` generation, and a zero-GPU `--dry-run` validator.
  - **Local Ollama Auto-Discovery** (`GET /api/settings/ollama-models`) inside `SettingsModal.tsx` plus **Model Comparison** in `TournamentPanel.tsx` to benchmark your fine-tuned local model head-to-head against a base LLM, algo swarms, and Buy-and-Hold on identical OOS bars.
- **Visual Trade Autopsy Debugger & Global Portfolio Risk Kill-Switch (`backend/risk_guard.py`, `TradeAutopsyCard.tsx`)**:
  - Click any closed trade in Leaderboard, Feed, or Tournament to jump `ChartCanvas.tsx` to the trade window and inspect exact decision-time patterns, drawings, orderflow delta/CVD, retrieved memories, committee decision, and fee drag.
  - Top-bar **Global Portfolio Risk & Kill-Switch** enforces configurable max daily drawdown %, max concurrent open positions, and max per-trade risk %, with one-click **Flatten All & Emergency Pause** logged to SQLite.
- **macOS Desktop Packaging Hardening**: All v1–v5 backend modules (`app`, `api`, `config_store`, `engine`, `export_dataset`, `learner`, `llm`, `mcp_server`, `memory`, `orderflow`, `patterns`, `risk_guard`, `swarm`, `tournament`) are explicitly bundled in `chart_lab_backend.spec`.

## What's new in v4

- **Real Executed-Trade Orderflow Engine (`backend/orderflow.py`)**:
  - Connects to free Binance public streams (`@aggTrade` + `@depth20@100ms`) in Live WS mode (`Real Trade Orderflow`) with clean, explicitly labeled fallback to `Estimated OHLCV Delta` in Replay / Synthetic Demo mode.
  - Strictly causal (bars `<= t`) **Delta & Cumulative Volume Delta (CVD)** + price/CVD divergence, **Candle Footprint Clusters** (bid/ask per price bucket, stacked imbalances, candle POC), **Session Volume Profile** (POC, VAH, VAL, HVN/LVN), and **Top-20 Orderbook Wall Detector**.
  - Headless agent tools `GET /api/agents/orderflow` and `GET /api/agents/orderbook-walls` (plus `AgentTools.get_orderflow_state()` / `get_orderbook_walls()` wired into built-in swarm personas and LLM tool calls).
- **Orderflow Chart Layers & Multi-Chart Synced Desktop Workspace (`ChartCanvas.tsx`, `MultiChartTile.tsx`)**:
  - Toggleable right-edge **Session Volume Profile histogram** (POC/VAH/VAL), synchronized **CVD & Bar Delta sub-pane**, and **Footprint Imbalance & Orderbook Wall** overlays.
  - **`1x1`, `1x2`, `2x2` Multi-Chart Layout Switcher** with synchronized crosshairs, independent live/replay feeds, and per-chart swarm assignment.
  - Top-bar **Connection Health & Stream Latency** indicator plus toggleable **native desktop notifications** (Electron / Web Notification API) for high-conviction swarm consensus trades and Self-Healing Guard pauses.
- **Honest Walk-Forward Swarm Tournament (`backend/tournament.py`, `TournamentPanel.tsx`)**:
  - 5th side-panel tab **Tournament** benchmarks swarm presets, individual top agents, and Buy-and-Hold over historical Binance REST candles (up to 3,000 bars) with **purged walk-forward splits** (zero lookahead).
  - Scores 1x net Sharpe, **2x-cost stress Sharpe**, max drawdown, win rate, profit factor, fee drag, trade count, and **Deflated Sharpe Ratio** with honest **PASS / BORDERLINE / KILL** badges.
  - One-click **Export Winning Trajectories (JSONL)** writes only profitable out-of-sample trajectories (`sft` and `dpo`) into `CHART_LAB_DATA_DIR/datasets/`.

## Download & Install on macOS (Zero Python/Node Setup)

1. Go to GitHub **Actions -> Build Chart Agent Lab macOS App** (run via `workflow_dispatch`) or **Releases** (published automatically for `chart-lab-v*` tags).
2. Download `ChartAgentLab-3.0.0-arm64.dmg` (or `.zip`), open it, and drag **ChartAgentLab.app** into `/Applications`.
3. Because the app is ad-hoc signed (`identity: null`, no paid Apple Developer certificate required), open it the first time using either:
   - **Right-click -> Open** on `ChartAgentLab.app` in Finder, **or**
   - Run in Terminal:
     ```bash
     xattr -cr /Applications/ChartAgentLab.app
     ```
4. Launch **ChartAgentLab.app**. It automatically boots the bundled local FastAPI engine on a free localhost port, opens the chart UI, and persists your SQLite memory, exports, and `config.json` in `~/Library/Application Support/ChartAgentLab/` (accessible from **ChartAgentLab -> Open Data Folder** in the macOS menu bar).

## What's new in v3

- **Live-Time Multi-Agent Swarms (`backend/swarm.py`, `frontend/src/SwarmPanel.tsx`)**: Run 3–16 concurrent agents in Replay or Live WebSocket mode using `asyncio.gather` + configurable concurrency semaphore and LLM rate-limit/timeout guards.
  - Built-in presets: **Scalping Swarm (6 agents)**, **SMC + Orderflow Swarm (5 agents)**, **Full Hybrid LLM + Algo Swarm (8 agents)**, plus **Custom Swarm** (choose agent count, Algo/LLM mix, and optional model override).
  - Live lifecycle controls: **Pause/Resume All**, per-agent **Pause/Resume**, **Clone**, **Add**, and **Remove**.
  - **Expectancy-Weighted Swarm Consensus Banner**: Live bullish/bearish/neutral direction, conviction %, participating agent count, vote breakdown, and top patterns weighted by each agent's online learned setup expectancy; consensus proposals flow through the Risk/Veto Committee.
  - **Chart Overlay Filter**: Switch instantly between **Top 3 Performers**, **Show All**, and **Selected Only** so 10+ swarm agents stay crisp and readable on the chart.
- **In-App Settings & Persistent Config (`backend/config_store.py`, `frontend/src/SettingsModal.tsx`)**: Click **Settings** in the top bar to configure `LLM_BASE_URL` (OpenAI, OpenRouter, Ollama, Groq, LM Studio), masked `LLM_API_KEY`, `LLM_MODEL`, optional `LAB_API_TOKEN`, swarm concurrency, and default fees/slippage — plus a live **Test LLM Connection** button. Secrets are masked in all API responses and stored locally with `0600` permissions.
- **Standalone Desktop Packaging (`backend/desktop_entry.py`, `backend/chart_lab_backend.spec`, `desktop/`)**: Electron wrapper + PyInstaller backend sidecar with splash screen, native macOS menu bar, `/api/health` readiness polling, and clean child-process shutdown.

## One-command run (local dev, single port)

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
