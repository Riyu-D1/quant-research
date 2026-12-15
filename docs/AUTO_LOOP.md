# Auto-loop research ledger

Started: 2026-12-15, branch `research/auto-loop`.

## Fixed rules

- Final hold-out is sealed from **2026-06-01 inclusive** through the latest available data.
- Research, training, walk-forward selection and feature exploration must end no later than **2026-05-31**.
- Only the final one-shot evaluation may read the sealed window, once per candidate, for at most three candidates.
- Every backtest/configuration is appended to `results/auto_loop/trials.csv` before it runs; result rows are appended afterward and rows are never deleted.
- The inherited trial count from `results/holdout_log.jsonl` is **1,915** before this loop. New ledger trial IDs increment the true count used for deflated Sharpe reporting.
- Kill rules are fixed: walk-forward net Sharpe below 0.7; Sharpe below 0.5 excluding the single best year; edge gone at 2x costs; absolute beta above 0.3 to BTC for crypto or SPY otherwise; or more than half of P&L from one symbol.
- No paper trading, meta bot, live trading, real orders, paper orders, paid data, or workflow enablement.

## Leaderboard

No auto-loop trials have completed yet.

| rank | trial | idea | walk-forward net Sharpe | status | notes |
|---|---|---|---:|---|---|
| — | — | — | — | — | infrastructure and phase-20 bug fix in progress |

## Plain-English running notes

The first task is not a new alpha trial: phase 20 produced an impossible/bug-shaped result in which the predeclared funding-carry books effectively never held positions. The immediate work is to reproduce the data pipeline, identify the implementation defect, prove position opening with a regression test, and rerun exactly the declared phase-20 lookbacks and kill rules. That rerun is logged as trials because every run counts, even when it repairs a bug.

The GPU was requested because this session image started without one despite the task brief expecting a T4. CPU-only work is proceeding while that approval is pending.

## Final verdict

Not reached. The sealed 2026-06-01+ hold-out has not been read.
