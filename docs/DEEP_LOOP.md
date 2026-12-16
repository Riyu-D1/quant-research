# Deep-loop research ledger

Started: 2026-12-15, branch `research/deep-loop`, continuing the immutable auto-loop ledger at true total **1,956 trials**.

## Fixed rules

- Never merge this research branch, never push to `master`, never enable paper/meta/live workflows, never place real or paper orders, and never commit secrets or large data files.
- Free data, papers and tools only; no paid APIs. Nothing runs on the user's laptop.
- The auto-loop 2026-06-01+ window was consumed once and now counts as research data, not a hold-out.
- Each genuinely new strategy family or market gets its own last-12-months seal before evaluation. A sealed family hold-out may be read once per finalist, at most three finalists per family.
- Every backtest/config is preregistered in `results/auto_loop/trials.csv` before it runs; rows are never deleted. Seal records are ledger events but do not count as strategy trials.
- Purged, embargoed walk-forward, point-in-time universes including delisted symbols, realistic venue costs/spread/slippage, 2x-cost stress, no-lookahead feature tests.
- Kill rules are fixed: net Sharpe below 0.7; Sharpe below 0.5 excluding the best year; edge gone at 2x costs; |beta| above 0.3 to BTC for crypto or SPY otherwise; or more than 50% of P&L from one symbol.

## Environment

- NVIDIA driver installed session-only using the pinned `setup-nvidia-driver` action scripts: Tesla T4, driver 580.196.07, `nvidia-smi` healthy.
- PyTorch 2.6.0+cu124 sees the GPU (`torch.cuda.is_available() == True`); CUDA 12.4 user-space is within the driver's CUDA 13.0 support.
- No blueprint change was made, per the session-only instruction.

## Literature and queue

Initial literature review: `docs/research/LITERATURE.md`.
Ranked queue: `docs/research/QUEUE.md`.

High-level reading: most repeatable published edges either are already dead in this repo, are cost/capacity constrained, or rely on data not freely available with enough history. The best remaining lanes are slow crypto valuation/positioning, open-interest-aware crypto cross-sections, a skeptical prediction-market execution test, and genuinely different horizons/architectures rather than reparameterisations.

## Leaderboard

Inherited auto-loop results are in `docs/AUTO_LOOP.md`; the only auto-loop survivor failed its sealed hold-out and is not a candidate for paper trading.

| rank | trial | family | research net Sharpe | status | notes |
|---:|---|---|---:|---|---|
| 1 | AL0044 | crypto_onchain_timing | 0.963 | SURVIVES RESEARCH WINDOW | corrected rerun; 2x-cost Sharpe 0.945, beta 0.175, ex-best-year 0.767; limitations below |
| 2 | AL0042 | crypto_onchain_timing | 1.029 | KILL | 2x-cost Sharpe 0.993 and ex-best-year 0.696, but BTC beta 0.327 exceeded the fixed 0.30 cap |
| 3 | AL0049 | crypto_onchain_timing | 0.746 | SURVIVES RESEARCH WINDOW | PIT top-20 rerun; 2x-cost Sharpe 0.719, beta 0.199; sealed holdout remains untested |
| 4 | AL0045 | crypto_open_interest_cross_section | -9.558 | KILL | gross Sharpe -1.038 before costs; annualized turnover 740; cost-sensitive 4h quadrant edge is absent |
| 5 | AL0047 | crypto_onchain_timing | 0.239 | KILL | invalid pre-pagination PIT slice; retained as an immutable diagnostic, superseded by AL0049 |
| 6 | AL0050 | crypto_cross_section | -0.364 | KILL | fixed 30-day weekly reversal; gross Sharpe 0.326, annualized turnover 104, cost drag dominates |
| 7 | AL0051 | crypto_cross_section | -0.585 | KILL | fixed BTC/ETH 60-day spread rule; gross Sharpe -0.515 and concentration fails |
| 8 | AL0053 | crypto_volatility_risk_premium | 0.085 | KILL | corrected lagged DVOL-minus-realized BTC/ETH hedge; gross Sharpe 0.213, 2x-cost net Sharpe -0.043, concentration fails |



## Iteration log

- 2026-12-15: deep-loop branch and draft PR opened; prior phase/auto-loop dead ends reviewed; initial literature review and queue written; GPU driver verified.
- 2026-12-15 AL0042 (`crypto_onchain_timing`): sealed family hold-out remained untouched. The predeclared seven-asset lagged-MVRV spot basket had net Sharpe **1.029**, gross Sharpe 1.066, max drawdown -34.55%, annualized turnover 6.50, costs 5.61% of capital over about six years, 2x-cost net Sharpe **0.993**, ex-best-year Sharpe **0.696**, and top-symbol positive-P&L share 21.8%. It nevertheless failed because BTC beta was **0.327**, above the fixed 0.30 kill threshold. Failure mechanism: the long/cash valuation basket still carries a little too much outright crypto market beta; this is the exact predeclared trigger for one volatility-scaled low-exposure follow-up, not a survivor. The harness also rebalanced drifted weights more often than its config wording implied, so AL0042 is retained as a counted kill but is not decision-useful beyond the beta-failure trigger.
- 2026-12-15 AL0043: exactly one predeclared volatility-scaled/weekly MVRV follow-up initially passed all research-window kill rules, but a post-cost position-drift accounting issue was then found in the evaluator. AL0043 remains immutable and counted, but is superseded for decision purposes by the corrected rerun.
- 2026-12-15 AL0044: corrected rerun of the identical predeclared vol-scaled config. Net Sharpe **0.963**, gross Sharpe 0.981, max drawdown -23.74%, annualized turnover 1.71, costs 1.51% of capital over about six years, 2x-cost net Sharpe **0.945**, ex-best-year Sharpe **0.767**, BTC beta **0.175**, top-symbol positive-P&L share 29.7%. It **survives the research-window kill rules**. This is not yet a trading verdict: the sealed 2025-12-15..2026-12-14 family hold-out is untouched, the static seven-asset universe has survivorship/selection limitations, CoinMetrics history is assumed not to be materially revised, and the strategy is a fixed rule rather than a fitted walk-forward model.
- 2026-12-15 AL0045 (`crypto_open_interest_cross_section`): sealed family hold-out remained untouched. The predeclared 15-name 4h price/open-interest quadrant book had gross Sharpe **-1.038 before costs**, net Sharpe **-9.558**, max drawdown -82.7%, time in market 18.0%, annualized turnover 740.3, and costs 156.2% of initial capital over 23 months. Beta was near zero and concentration passed, but the signal itself was negative; 2x costs made net Sharpe -16.30. Because the gross effect was negative, there is no economically honest slower-rebalancing follow-up from this trial.
- 2026-12-16 AL0046: harness failure before evaluation because the predeclared PIT config omitted `rebalance_weekday`; retained in the ledger without reading the holdout.
- 2026-12-16 AL0047: corrected harness run against a truncated first API page; retained as an immutable diagnostic, not decision-eligible. It selected only six executable symbols and failed the fixed rules; the loader was then corrected to follow CoinMetrics pagination.
- 2026-12-16 AL0048: preregistered but cancelled before evaluation after serial Binance archive downloads proved too slow; the ledger records the failure and no result was used.
- 2026-12-16 AL0049: corrected AL0044 survivorship rerun using the daily top-20 CoinMetrics market-cap universe, one-day universe-information lag, and available historical Binance spot archives. Thirty-four of 42 candidate symbols were executable. Net Sharpe **0.746**, 2x-cost net Sharpe **0.719**, ex-best-year Sharpe **0.500**, BTC beta **0.199**, top-symbol positive-P&L share **20.2%**; it survives the fixed research-window kill rules. The sealed holdout remains untouched and this is not a paper-trading verdict.
- 2026-12-16 AL0050 (`crypto_cross_section`): the predeclared 30-day loser-minus-winner weekly perpetual book failed with gross Sharpe **0.326**, net Sharpe **-0.364**, 2x-cost net Sharpe **-1.052**, annualized turnover **104.3**, and costs **48.3%** of capital. Beta was near zero and concentration passed, but the fixed kill rules failed on net Sharpe, ex-best-year Sharpe, and cost stress. No shorter-horizon or slower-rebalance tuning is justified by this negative result.
- 2026-12-16 AL0051 (`crypto_cross_section`): the predeclared BTC/ETH 60-day log-spread rule failed with gross Sharpe **-0.515**, net Sharpe **-0.585**, 2x-cost net Sharpe **-0.654**, annualized turnover **19.6**, funding cost **1.6%**, and top-symbol P&L share **100%**. The pair signal itself was negative; no parameter tuning is justified.
- 2026-12-16 next-lane data probe: Deribit’s public `get_volatility_index_data` endpoint returns daily BTC volatility-index OHLC history beginning in 2023-03, so the DVOL/realized-volatility lane is feasible with free data.
- 2026-12-16 AL0052 (`crypto_volatility_risk_premium`): the first implementation was retained as an immutable diagnostic after review found same-day DVOL-close look-ahead, terminal-day zero-return/cost contamination, and a missing family seal; it is not decision-eligible.
- 2026-12-16 AL0053 (`crypto_volatility_risk_premium`): corrected rerun after adding the family seal, lagging DVOL close by one day, and excluding the terminal day without both forward opens. It failed with gross Sharpe **0.213**, net Sharpe **0.085**, 2x-cost net Sharpe **-0.043**, annualized turnover **34.9**, and top-symbol P&L share **100%**. Beta was **0.054**; no threshold tuning is justified.


## Blocked or skipped paid/unfree work

- Polymarket execution test: Gamma's free closed-market endpoint exposes terminal outcome prices and metadata, but the public CLOB `prices-history` probe returned HTTP 410 for a pre-seal market. Without point-in-time quotes or trades, a favorite-longshot backtest would be fabricated, so no strategy trial was registered. Recheck only if a free historical source becomes available; the family seal remains untouched.

## Next planned items

1. Keep AL0049 as a research-window survivor only; do not read its sealed holdout until final finalist selection.
2. Move to the next genuinely different market or architecture from the literature queue; do not tune around AL0050, AL0051, or AL0052. The queued GPU TCN is skipped for now because this session has no GPU; no paid compute or child session will be used.
3. After ten further iterations, checkpoint this ledger and refill the queue from new literature and markets before it runs low.
4. Commit/push every iteration and update this file plus the queue; commit summary JSON/MD only, never raw daily series.
