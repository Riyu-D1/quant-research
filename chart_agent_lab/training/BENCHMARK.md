# Sealed OOS benchmark — Qwen2.5-7B trading distillation

**Verdict: NOT RUN** — fine-tuned and/or base model replies are missing (GPU stage not executed)

Sealed test window: 2026-10-07T18:30:00+00:00 → 2026-12-01T00:00:00+00:00 (final 15% of the timeline, after a 50-bar purge; never used for training, labelling or hyper-parameter selection). BTCUSDT/ETHUSDT/SOLUSDT × 5m/15m, Binance public REST candles.
Execution: `chart_agent_lab` PaperBroker, next-bar-open fills, 10 bps/side fee + 5 bps/side slippage; the 2x column re-runs every subject with 20 bps fee + 10 bps slippage per side. Portfolio = equal-weight six sub-accounts, daily marks, Sharpe annualised with √365. Invalid LLM output is counted as a hold (no order).

| Subject | Net return % | Net Sharpe | 2x-cost Sharpe | Max DD % | Win rate % | Profit factor | Trades | Fee drag % | JSON/tool-call validity % |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Trading (SFT+DPO) | not run | | | | | | | | |
| Qwen2.5-7B-Instruct (zero-shot) | not run | | | | | | | | |
| Algorithmic Swarm | -0.381 | -4.153 | -3.769 | -0.381 | 24.24 | 0.429 | 33 | 0.219 | n/a (deterministic) |
| Buy-and-Hold | -33.885 | -5.748 | -5.804 | -35.658 | 0.0 | 0.0 | 6 | 0.2 | n/a (deterministic) |

## Per series (lab `PaperBroker.metrics()`, Sharpe is the lab's per-bar ×√252 convention)

| Series | Subject | Net return % | Sharpe | 2x Sharpe | Max DD % | Trades |
|---|---|---|---|---|---|---|
| BTCUSDT_5m | Algorithmic Swarm | -0.393 | -0.2533 | -0.3498 | -0.393 | 5 |
| BTCUSDT_5m | Buy-and-Hold | -28.689 | -0.2217 | -0.224 | -34.348 | 1 |
| BTCUSDT_15m | Algorithmic Swarm | -0.737 | -0.4552 | -0.6116 | -0.737 | 8 |
| BTCUSDT_15m | Buy-and-Hold | -28.689 | -0.3932 | -0.3972 | -34.316 | 1 |
| ETHUSDT_5m | Algorithmic Swarm | -0.448 | -0.2942 | -0.3626 | -0.448 | 5 |
| ETHUSDT_5m | Buy-and-Hold | -35.088 | -0.2181 | -0.22 | -40.281 | 1 |
| ETHUSDT_15m | Algorithmic Swarm | -0.372 | -0.5116 | -0.5533 | -0.386 | 3 |
| ETHUSDT_15m | Buy-and-Hold | -35.134 | -0.3925 | -0.3958 | -40.054 | 1 |
| SOLUSDT_5m | Algorithmic Swarm | -0.399 | -0.3368 | -0.3485 | -0.399 | 3 |
| SOLUSDT_5m | Buy-and-Hold | -37.89 | -0.2178 | -0.2195 | -44.025 | 1 |
| SOLUSDT_15m | Algorithmic Swarm | 0.064 | 0.0154 | -0.13 | -0.936 | 9 |
| SOLUSDT_15m | Buy-and-Hold | -37.82 | -0.386 | -0.3891 | -43.991 | 1 |

Raw numbers: `reports/benchmark_metrics.json`.
