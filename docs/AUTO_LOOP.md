# Auto-loop research ledger

Started: 2026-12-15, branch `research/auto-loop`.

## Fixed rules

- Final hold-out is sealed from **2026-06-01 inclusive** through the latest available data.
- Research, training, walk-forward selection and feature exploration end no later than **2026-05-31**.
- Only the final one-shot evaluation may read the sealed window, once per candidate, for at most three candidates.
- Every backtest/configuration is appended to `results/auto_loop/trials.csv` before it runs; rows are never deleted.
- Inherited trial count before this loop: **1,915**. Current true total including this loop: **1932**.
- Kill rules: net Sharpe < 0.7; Sharpe < 0.5 excluding the best year; edge gone at 2x costs; |beta| > 0.3; or >50% of P&L from one symbol.
- No paper trading, meta bot, live trading, real orders, paper orders, paid data, or workflow enablement.
- GPU status: the T4 is attached but the NVIDIA driver is not installed; no GPU model has run because the user has not yet chosen session-only installation versus a blueprint update.

## Leaderboard

| rank | trial | idea | walk-forward net Sharpe | status | notes |
|---:|---|---|---:|---|---|
| 1 | AL0003 | Multi-asset vote trend with inverse-vol sizing and 10% vol target survives ETF trading cos… | 0.515 | completed | mdd -15.1%, beta 0.13 |
| 2 | AL0004 | Multi-asset 12-month time-series momentum with inverse-vol sizing and 10% vol target survi… | 0.445 | completed | mdd -17.4%, beta 0.15 |
| 3 | AL0007 | Publication-lagged FX carry top-vs-bottom basket survives 3bps execution costs | 0.327 | completed | mdd -15.0%, beta 0.09 |
| 4 | AL0016 | Weekly rebalancing lets positive gross crypto thirty-day momentum survive lower turnover c… | 0.190 | completed | mdd -51.9%, beta -0.02 |
| 5 | AL0014 | Crypto thirty-day momentum persists cross-sectionally after liquidity and cost filters | 0.188 | completed | mdd -69.3%, beta -0.03 |
| 6 | AL0008 | Publication-lagged FX carry filtered by six-month momentum survives 3bps execution costs | 0.098 | completed | mdd -27.7%, beta 0.03 |
| 7 | AL0009 | Six-month FX time-series momentum without carry survives 3bps execution costs | -0.020 | completed | mdd -26.2%, beta -0.04 |
| 8 | AL0017 | A wider weekly crypto momentum basket reduces concentration and turnover while retaining g… | -0.096 | completed | mdd -43.6%, beta -0.02 |
| 9 | AL0015 | Weekly rebalancing lets positive gross crypto taker-flow momentum survive lower turnover c… | -0.133 | completed | mdd -74.0%, beta 0.00 |
| 10 | AL0010 | Crypto daily order-flow/microstructure features predict next-day cross-sectional returns w… | -0.660 | completed | mdd -97.7%, beta -0.04 |
| 11 | AL0013 | Crypto seven-day winners and losers mean-revert cross-sectionally after liquidity and cost… | -0.934 | completed | mdd -95.6%, beta 0.06 |
| 12 | AL0012 | Crypto taker-flow imbalance persists cross-sectionally after liquidity and cost filters | -0.961 | completed | mdd -80.3%, beta -0.02 |
| 13 | AL0011 | Crypto taker-flow extremes mean-revert cross-sectionally after liquidity and cost filters | -2.015 | completed | mdd -93.8%, beta 0.02 |

## Plain-English running notes

The sealed 2026-06-01+ hold-out has not been read. Results above are walk-forward research-window results only.
Best-candidate deflated Sharpe probability: 0.000 (benchmark Sharpe 2.481, true total trials 1932).
Registered but unfinished trials: AL0001, AL0005, AL0006.
Non-decision trials: AL0001 failed in the reporting harness; AL0002 used raw rather than cash-excess multi-asset Sharpe and is superseded by AL0003.

## Final verdict

Not reached. The sealed 2026-06-01+ hold-out has not been read.
