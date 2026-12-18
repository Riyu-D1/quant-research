# Grand-search scoreboard

Updated: 2026-12-18. This scoreboard compares research-window results only. It is not a paper-trading recommendation and does not authorize live or paper trading. The current branch starts from merged master; AL0052/AL0053 remain pending in PR #32 and are listed as a reviewed negative screen, not as merged master history.

**Ledger count:** 1969 true trials = `AUTO_LOOP_BASE_TRIALS` 1915 + 54 unique trial IDs in the append-only ledger. The appended AL0055/AL0056 correction rows settle the later ordinal-count metadata; historical rows remain unchanged.

## Current best overall

**AL0049, the point-in-time top-20 market-cap MVRV basket, is the current deep-loop best:** net Sharpe 0.746, 2x-cost net Sharpe 0.719, base ex-best-year Sharpe 0.5001, BTC beta 0.199, and top-symbol positive-P&L share 20.2%. It is borderline: the ex-best-year result is only a pass at base cost and falls to 0.473 under 2x costs, so it is not robust to the stress interpretation. Its sealed 2025-12-15 through 2026-12-14 holdout remains unread; no retuning is justified.

The inherited auto-loop leader AL0039 has a higher reported walk-forward Sharpe (3.041), but its later validation/holdout evidence and the broader auto-loop record make it unsuitable as an unqualified winner. The scoreboard keeps inherited results for completeness while applying the same caution to all of them.

## Head-to-head table

| rank | trial | workflow / market | net Sharpe | 2x-cost Sharpe | ex-best-year | DSR @1973 | PBO | max drawdown | turnover | beta | status | complexity / capacity note |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | AL0049 | PIT top-20 CoinMetrics MVRV / Binance spot | 0.746 | 0.719 | 0.500 | not computable: raw daily series absent | not computable: no reconstructable matrix | -22.6% | 2.66 | 0.199 | research-window survivor, borderline | base ex-best-year 0.5001; 2x-cost ex-best-year 0.473; no retuning |
| 2 | AL0044 | weekly volatility-scaled MVRV basket / Binance spot | 0.963 | 0.945 | 0.767 | 1.49e-73 | PBO unavailable: not selected in two-half test | -23.7% | 1.71 | 0.175 | research-window survivor; static-universe limitation | slow, low turnover; sealed holdout untouched |
| 3 | AL0039 | amortized monthly crypto funding carry | 3.041 | not computable: legacy cost model | not computable: legacy window | not computable: no raw series | not computable: no matrix | -2.3% | n/a | 0.00 | inherited candidate, not accepted winner | depends on amortized-cost assumption; later evidence killed the family |
| 4 | AL0042 | lagged MVRV seven-asset basket | 1.029 | 0.993 | 0.696 | 1.98e-75 | PBO unavailable: not selected in two-half test | -34.6% | 6.50 | 0.327 | KILL | beta cap failure |
| 5 | AL0050 | 30-day weekly crypto reversal | -0.364 | -1.052 | -0.488 | not computable: raw daily series absent | not computable: no reconstructable matrix | n/a | 104.28 | 0.007 | KILL | cost drag dominates |
| 6 | AL0051 | fixed BTC/ETH 60-day spread reversal | -0.585 | -0.654 | -0.747 | not computable: raw daily series absent | not computable: no reconstructable matrix | -54.0% | 19.56 | 0.009 | KILL | pair signal negative; concentration failure |
| 7 | AL0054 | fixed 90-day weekly crypto reversal | -0.075 | -0.768 | -0.178 | not computable: raw daily series absent | not computable: no reconstructable matrix | -19.9% | 103.36 | 0.001 | KILL | gross Sharpe 0.617; slower horizon still cost-negative |
| 8 | AL0055 | CPU Chronos tiny one-day BTC benchmark | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | feasibility pass, not alpha | 20 forecasts; 65% directional accuracy; no costed trading claim |
| 9 | AL0056 | interval-aware funding-clock descriptive screen | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | descriptive complete, not alpha | 94,070 events; valid 2h/4h/8h intervals; no costed return score |
| 10 | AL0057 | CPU Chronos tiny one-day BTC costed direction | -1.034 | -1.364 | -1.203 | not computable: stochastic seed absent from prereg | not computable: rerun changed series | -99.5% | 231.66 | 1.000* | KILL | gross -0.702; beta self-proxy; drawdown and costs fail |
| 11 | AL0058 | fixed 00 UTC BTC funding direction | -0.351 | -0.457 | -0.736 | 1.05e-20 | PBO unavailable: not selected in two-half test | -97.4% | 78.17 | 1.000 | KILL | corrected position application; beta and concentration fail |
| 12 | AL0059 | fixed CPU TCN BTC direction | 0.098 | 0.096 | n/a | not computable: one-year test | not computable: no matrix | -40.6% | 0.76 | 1.000 | KILL | 2025-only ex-best-year unavailable; beta/concentration fail |
| 9 | AL0045 | 4h price/OI quadrant cross-section | -9.558 | -16.30 | n/a | 2.53e-156 | PBO unavailable: not selected in two-half test | -82.7% | 740.3 | near 0 | KILL | gross edge negative; execution uneconomic |
| 12 | AL0032 | hedged weekly funding carry | 2.005 | not computable: no raw series | not computable | not computable | -0.4% | n/a | 0.00 | KILL | best-year dependence / cost stress |
| 10 | AL0003 | ETF vote trend / inverse-vol target | 0.515 | not computable: legacy artifact | not computable | not computable: no raw series | not computable: no matrix | -15.1% | n/a | 0.13 | KILL | inherited broad-market screen |
| 11 | AL0010 | daily crypto order-flow LightGBM | -0.660 | not computable: legacy artifact | not computable | not computable: no raw series | not computable: no matrix | -97.7% | n/a | -0.04 | KILL | ML complexity with severe drawdown |

## Decision rules

- Net Sharpe below 0.7, ex-best-year Sharpe below 0.5, failed 2x costs, absolute market beta above 0.3, or positive P&L concentration above 50% kills a candidate.
- DSR and PBO are computed where committed or reconstructable daily series exist. Rows marked `not computable` identify an explicit data or preregistration reproducibility failure; no statistic is fabricated. Computed values use the current unique-ID count (`n_trials=1973`); PBO uses the documented chronological two-half matrix.
- Combinations are tested only after their component candidates survive alone. No LLM, memory, self-healing, or meta layer is allowed to rescue a killed bare strategy.
- At most three finalists per family may read their sealed holdout, and only when the queue is exhausted or the session is actually ending.

## Current trial accounting

The merged master ledger contains the deep-loop registrations through AL0051 plus inherited trials. PR #32 contains pending AL0052/AL0053 DVOL screens; do not duplicate them here. AL0054 is the distinct 90-day reversal screen from this branch. The true current count is **1973**, defined as `AUTO_LOOP_BASE_TRIALS` 1915 plus 58 unique nonempty trial IDs in `trials.csv`; correction metadata is appended rather than rewriting old rows. AL0060 is retained in the ledger but corrected as an invalid duplicate of the already-tested funding-clock cell. The workflow map currently has 90 cells: 26 tested, 33 untested, 11 impossible, 0 blocked, and 20 not applicable; these are counted directly from its five market-status columns. A free-data probe found no historical quarterly BTCUSD contract objects for the expected Binance lifecycle symbols, so no basis trial was registered. New grand-search trials will append to the ledger after their family seal and config are committed.

## Next research block

1. Fixed-expiry crypto basis, Polymarket execution, and market making are impossible for the documented free-data windows; do not fabricate missing histories.
2. AL0057, AL0058, and the invalid duplicate AL0060 do not create survivors; no layer combination is currently justified.
3. Continue with the remaining matrix cells in queue order, beginning with genuinely distinct free-data markets/workflows; keep inherited duplicates and unavailable execution cells explicitly untested or impossible.
4. Refresh this ranking after each cell and checkpoint every ten new trials.
