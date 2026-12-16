# Grand-search scoreboard

Updated: 2026-12-16. This scoreboard compares research-window results only. It is not a paper-trading recommendation and does not authorize live or paper trading. The current branch starts from merged master; AL0052/AL0053 remain pending in PR #32 and are listed as a reviewed negative screen, not as merged master history.

## Current best overall

**AL0049, the point-in-time top-20 market-cap MVRV basket, is the current deep-loop best that survives the fixed research-window gates:** net Sharpe 0.746, 2x-cost net Sharpe 0.719, ex-best-year Sharpe 0.500, BTC beta 0.199, and top-symbol positive-P&L share 20.2%. Its sealed 2025-12-15 through 2026-12-14 holdout remains unread. It is therefore a research-window survivor, not a final verdict.

The inherited auto-loop leader AL0039 has a higher reported walk-forward Sharpe (3.041), but its later validation/holdout evidence and the broader auto-loop record make it unsuitable as an unqualified winner. The scoreboard keeps inherited results for completeness while applying the same caution to all of them.

## Head-to-head table

| rank | trial | workflow / market | net Sharpe | 2x-cost Sharpe | ex-best-year | max drawdown | turnover | beta | status | complexity / capacity note |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | AL0049 | PIT top-20 CoinMetrics MVRV / Binance spot | 0.746 | 0.719 | 0.500 | n/a in summary | 2.66 | 0.199 | research-window survivor | slow daily/weekly; universe and data-revision risk |
| 2 | AL0044 | weekly volatility-scaled MVRV basket / Binance spot | 0.963 | 0.945 | 0.767 | -23.7% | 1.71 | 0.175 | research-window survivor; static-universe limitation | slow, low turnover; sealed holdout untouched |
| 3 | AL0039 | amortized monthly crypto funding carry | 3.041 | not comparable in deep-loop summary | n/a | -2.3% | n/a | 0.00 | inherited candidate, not accepted winner | depends on amortized-cost assumption; later evidence killed the family |
| 4 | AL0042 | lagged MVRV seven-asset basket | 1.029 | 0.993 | 0.696 | -34.6% | 6.50 | 0.327 | KILL | beta cap failure |
| 5 | AL0050 | 30-day weekly crypto reversal | -0.364 | -1.052 | -0.488 | n/a | 104.28 | 0.007 | KILL | cost drag dominates |
| 6 | AL0051 | fixed BTC/ETH 60-day spread reversal | -0.585 | -0.654 | -0.747 | -54.0% | 19.56 | 0.009 | KILL | pair signal negative; concentration failure |
| 7 | AL0054 | fixed 90-day weekly crypto reversal | -0.075 | -0.768 | -0.178 | -19.9% | 103.36 | 0.001 | KILL | gross Sharpe 0.617; slower horizon still cost-negative |
| 8 | AL0045 | 4h price/OI quadrant cross-section | -9.558 | -16.30 | n/a | -82.7% | 740.3 | near 0 | KILL | gross edge negative; execution uneconomic |
| 9 | AL0032 | hedged weekly funding carry | 2.005 | failed fixed gates | n/a | -0.4% | n/a | 0.00 | KILL | best-year dependence / cost stress |
| 10 | AL0003 | ETF vote trend / inverse-vol target | 0.515 | n/a | n/a | -15.1% | n/a | 0.13 | KILL | inherited broad-market screen |
| 11 | AL0010 | daily crypto order-flow LightGBM | -0.660 | n/a | n/a | -97.7% | n/a | -0.04 | KILL | ML complexity with severe drawdown |

## Decision rules

- Net Sharpe below 0.7, ex-best-year Sharpe below 0.5, failed 2x costs, absolute market beta above 0.3, or positive P&L concentration above 50% kills a candidate.
- Deflated Sharpe and PBO are required for final comparison after the trial queue is exhausted; this table does not pretend the current sample is independent.
- Combinations are tested only after their component candidates survive alone. No LLM, memory, self-healing, or meta layer is allowed to rescue a killed bare strategy.
- At most three finalists per family may read their sealed holdout, and only when the queue is exhausted or the session is actually ending.

## Current trial accounting

The merged master ledger contains the deep-loop registrations through AL0051 plus inherited trials. PR #32 contains the subsequent DVOL screen and corrected rerun; its AL0053 result is net Sharpe 0.085 and remains a kill. AL0054 is the distinct 90-day reversal screen from this branch; its ID skips the pending PR #32 IDs so append-only ledgers remain globally unique when both branches land. A free-data probe found no historical quarterly BTCUSD contract objects for the expected Binance lifecycle symbols, so no basis trial was registered. New grand-search trials will append to the ledger after their family seal and config are committed.

## Next research block

1. Fixed-expiry crypto basis is currently marked impossible for the tested window: Binance Vision probes found no historical quarterly BTCUSD lifecycle objects at the expected symbols. Reopen only with a different free source.
2. Test one fixed long-horizon reversal screen with a new written reason, not a tune of AL0050.
3. Repair/validate the sparse funding timestamp source before any seasonality score; no hour effect is registered from malformed rows.
4. Treat inherited slow/fast trend cells as exhausted unless a new market or causal feature creates a non-duplicate trial; otherwise add the next genuinely distinct workflow cell and checkpoint after ten iterations.
