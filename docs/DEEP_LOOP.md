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
| 1 | AL0042 | crypto_onchain_timing | 1.029 | KILL | 2x-cost Sharpe 0.993 and ex-best-year 0.696, but BTC beta 0.327 exceeded the fixed 0.30 cap |

## Iteration log

- 2026-12-15: deep-loop branch and draft PR opened; prior phase/auto-loop dead ends reviewed; initial literature review and queue written; GPU driver verified.
- 2026-12-15 AL0042 (`crypto_onchain_timing`): sealed family hold-out remained untouched. The predeclared seven-asset lagged-MVRV spot basket had net Sharpe **1.029**, gross Sharpe 1.066, max drawdown -34.55%, annualized turnover 6.50, costs 5.61% of capital over about six years, 2x-cost net Sharpe **0.993**, ex-best-year Sharpe **0.696**, and top-symbol positive-P&L share 21.8%. It nevertheless failed because BTC beta was **0.327**, above the fixed 0.30 kill threshold. Failure mechanism: the long/cash valuation basket still carries a little too much outright crypto market beta; this is the exact predeclared trigger for one volatility-scaled low-exposure follow-up, not a survivor.


## Blocked or skipped paid/unfree work

None yet.

## Next planned items

1. Predeclare and run the single volatility-scaled low-exposure MVRV follow-up justified by AL0042's beta-only failure.
2. If that fails, do not keep reparameterising MVRV; move to the open-interest cross-section family.
3. Commit/push every iteration and update this file plus the queue.
