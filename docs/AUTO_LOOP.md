# Auto-loop research ledger

Started: 2026-12-15, branch `research/auto-loop`.

## Fixed rules

- Final hold-out is sealed from **2026-06-01 inclusive** through the latest available data.
- Research, training, walk-forward selection and feature exploration end no later than **2026-05-31**.
- Only the final one-shot evaluation may read the sealed window, once per candidate, for at most three candidates.
- Every backtest/configuration is appended to `results/auto_loop/trials.csv` before it runs; rows are never deleted.
- Inherited trial count before this loop: **1,915**. Current true total including this loop: **1919**.
- Kill rules: net Sharpe < 0.7; Sharpe < 0.5 excluding the best year; edge gone at 2x costs; |beta| > 0.3; or >50% of P&L from one symbol.
- No paper trading, meta bot, live trading, real orders, paper orders, paid data, or workflow enablement.

## Leaderboard

| rank | trial | idea | walk-forward net Sharpe | status | notes |
|---:|---|---|---:|---|---|
| 1 | AL0003 | Multi-asset vote trend with inverse-vol sizing and 10% vol target survives ETF trading cos… | 0.515 | completed | mdd -15.1%, beta 0.13 |
| 2 | AL0004 | Multi-asset 12-month time-series momentum with inverse-vol sizing and 10% vol target survi… | 0.445 | completed | mdd -17.4%, beta 0.15 |

## Plain-English running notes

The sealed 2026-06-01+ hold-out has not been read. Results above are walk-forward research-window results only.
Registered but unfinished trials: AL0001.
Non-decision trials: AL0001 failed in the reporting harness; AL0002 used raw rather than cash-excess multi-asset Sharpe and is superseded by AL0003.

## Final verdict

Not reached. The sealed 2026-06-01+ hold-out has not been read.
