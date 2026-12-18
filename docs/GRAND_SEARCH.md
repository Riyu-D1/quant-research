# Grand-search scoreboard

Updated: 2026-12-18. This scoreboard compares research-window results only. It is not a paper-trading recommendation and does not authorize live or paper trading. The current branch starts from merged master; AL0052/AL0053 remain pending in PR #32 and are listed as a reviewed negative screen, not as merged master history.

**Ledger count:** 1969 true trials = `AUTO_LOOP_BASE_TRIALS` 1915 + 54 unique trial IDs in the append-only ledger. The appended AL0055/AL0056 correction rows settle the later ordinal-count metadata; historical rows remain unchanged.

## Current best overall

**AL0049, the point-in-time top-20 market-cap MVRV basket, is the current deep-loop best:** net Sharpe 0.746, 2x-cost net Sharpe 0.719, base ex-best-year Sharpe 0.5001, BTC beta 0.199, and top-symbol positive-P&L share 20.2%. It is borderline: the ex-best-year result is only a pass at base cost and falls to 0.473 under 2x costs, so it is not robust to the stress interpretation. Its sealed 2025-12-15 through 2026-12-14 holdout remains unread; no retuning is justified.

The inherited auto-loop leader AL0039 has a higher reported walk-forward Sharpe (3.041), but its later validation/holdout evidence and the broader auto-loop record make it unsuitable as an unqualified winner. The scoreboard keeps inherited results for completeness while applying the same caution to all of them.

## Head-to-head table

| rank | trial | workflow / market | net Sharpe | 2x-cost Sharpe | ex-best-year | DSR @1969 | PBO | max drawdown | turnover | beta | status | complexity / capacity note |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | AL0049 | PIT top-20 CoinMetrics MVRV / Binance spot | 0.746 | 0.719 | 0.500 | pending raw returns | pending | -22.6% | 2.66 | 0.199 | research-window survivor, borderline | base ex-best-year 0.5001; 2x-cost ex-best-year 0.473; no retuning |
| 2 | AL0044 | weekly volatility-scaled MVRV basket / Binance spot | 0.963 | 0.945 | 0.767 | pending raw returns | pending | -23.7% | 1.71 | 0.175 | research-window survivor; static-universe limitation | slow, low turnover; sealed holdout untouched |
| 3 | AL0039 | amortized monthly crypto funding carry | 3.041 | pending | pending | pending | pending | -2.3% | n/a | 0.00 | inherited candidate, not accepted winner | depends on amortized-cost assumption; later evidence killed the family |
| 4 | AL0042 | lagged MVRV seven-asset basket | 1.029 | 0.993 | 0.696 | pending | pending | -34.6% | 6.50 | 0.327 | KILL | beta cap failure |
| 5 | AL0050 | 30-day weekly crypto reversal | -0.364 | -1.052 | -0.488 | pending | pending | n/a | 104.28 | 0.007 | KILL | cost drag dominates |
| 6 | AL0051 | fixed BTC/ETH 60-day spread reversal | -0.585 | -0.654 | -0.747 | pending | pending | -54.0% | 19.56 | 0.009 | KILL | pair signal negative; concentration failure |
| 7 | AL0054 | fixed 90-day weekly crypto reversal | -0.075 | -0.768 | -0.178 | pending | pending | -19.9% | 103.36 | 0.001 | KILL | gross Sharpe 0.617; slower horizon still cost-negative |
| 8 | AL0055 | CPU Chronos tiny one-day BTC benchmark | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | feasibility pass, not alpha | 20 forecasts; 65% directional accuracy; no costed trading claim |
| 9 | AL0056 | interval-aware funding-clock descriptive screen | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | descriptive complete, not alpha | 94,070 events; valid 2h/4h/8h intervals; no costed return score |
| 9 | AL0045 | 4h price/OI quadrant cross-section | -9.558 | -16.30 | n/a | pending | pending | -82.7% | 740.3 | near 0 | KILL | gross edge negative; execution uneconomic |
| 9 | AL0032 | hedged weekly funding carry | 2.005 | pending | pending | pending | pending | -0.4% | n/a | 0.00 | KILL | best-year dependence / cost stress |
| 10 | AL0003 | ETF vote trend / inverse-vol target | 0.515 | pending | pending | pending | pending | -15.1% | n/a | 0.13 | KILL | inherited broad-market screen |
| 11 | AL0010 | daily crypto order-flow LightGBM | -0.660 | pending | pending | pending | pending | -97.7% | n/a | -0.04 | KILL | ML complexity with severe drawdown |

## Decision rules

- Net Sharpe below 0.7, ex-best-year Sharpe below 0.5, failed 2x costs, absolute market beta above 0.3, or positive P&L concentration above 50% kills a candidate.
- DSR and PBO columns are present now. They remain `pending` where committed summary artifacts intentionally omit raw daily returns; no fabricated statistic is substituted. Once raw returns exist in a session-local analysis, calculate DSR with `n_trials=1969`; estimate PBO only from a documented combinatorial in-sample/out-of-sample matrix.
- Combinations are tested only after their component candidates survive alone. No LLM, memory, self-healing, or meta layer is allowed to rescue a killed bare strategy.
- At most three finalists per family may read their sealed holdout, and only when the queue is exhausted or the session is actually ending.

## Current trial accounting

The merged master ledger contains the deep-loop registrations through AL0051 plus inherited trials. PR #32 contains pending AL0052/AL0053 DVOL screens; do not duplicate them here. AL0054 is the distinct 90-day reversal screen from this branch. The true current count is **1969**, derived from 1915 inherited trials plus 54 unique IDs; correction metadata is appended rather than rewriting old rows. The workflow map currently has 90 cells: 25 tested, 37 untested, 8 impossible, 0 blocked, and 20 not applicable. A free-data probe found no historical quarterly BTCUSD contract objects for the expected Binance lifecycle symbols, so no basis trial was registered. New grand-search trials will append to the ledger after their family seal and config are committed.

## Next research block

1. Fixed-expiry crypto basis is currently marked impossible for the tested window: Binance Vision probes found no historical quarterly BTCUSD lifecycle objects at the expected symbols. Reopen only with a different free source.
2. Test one fixed long-horizon reversal screen with a new written reason, not a tune of AL0050.
3. Funding timestamps are now interval-aware and covered by focused tests; preregister one fixed clock screen before scoring seasonality.
4. AL0055 confirms free CPU Chronos execution, but it is feasibility-only; do not promote its directional score to a trading claim.
5. AL0056 validates interval-aware funding timestamps descriptively across 94,070 events; no costed seasonality strategy is claimed.
5. Treat inherited slow/fast trend cells as exhausted unless a new market or causal feature creates a non-duplicate trial; otherwise add the next genuinely distinct workflow cell and checkpoint after ten iterations.
