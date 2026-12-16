# Auto-loop research ledger

Started: 2026-12-15, branch `research/auto-loop`.

## Fixed rules

- Final hold-out is sealed from **2026-06-01 inclusive** through the latest available data.
- Research, training, walk-forward selection and feature exploration end no later than **2026-05-31**.
- Only the final one-shot evaluation may read the sealed window, once per candidate, for at most three candidates.
- Every backtest/configuration is appended to `results/auto_loop/trials.csv` before it runs; rows are never deleted.
- Inherited trial count before this loop: **1,915**. Current true total including this loop: **1956**.
- Kill rules: net Sharpe < 0.7; Sharpe < 0.5 excluding the best year; edge gone at 2x costs; |beta| > 0.3; or >50% of P&L from one symbol.
- No paper trading, meta bot, live trading, real orders, paper orders, paid data, or workflow enablement.
- GPU status: the T4 is attached but the NVIDIA driver is not installed; no GPU model has run because the user has not yet chosen session-only installation versus a blueprint update.

## Leaderboard

| rank | trial | idea | walk-forward net Sharpe | status | notes |
|---:|---|---|---:|---|---|
| 1 | AL0039 | Amortizing round-trip cost over the monthly holding period selects economically positive f… | 3.041 | passed walk-forward kills | candidate; mdd -2.3%, beta 0.00 |
| 2 | AL0032 | The hedged funding-carry structure trades often enough at the still cost-aware 2x one-way … | 2.005 | killed | Sharpe < 0.5 excluding the single best year; mdd -0.4%, beta 0.00 |
| 3 | AL0037 | Monthly rotation of thirty-day hedged funding-carry rankings cuts membership turnover enou… | 1.474 | killed | Sharpe < 0.5 excluding the single best year; edge disappears at 2x costs; mdd -10.0%, beta 0.00 |
| 4 | AL0036 | Top-five entry with top-ten exit hysteresis cuts funding-carry membership churn enough for… | 1.045 | killed | Sharpe < 0.5 excluding the single best year; edge disappears at 2x costs; mdd -16.3%, beta 0.00 |
| 5 | AL0019 | phase20 funding carry dev candidate | 0.780 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd -0.1%, beta 0.00 |
| 6 | AL0020 | phase20 funding carry dev candidate | 0.704 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd -0.1%, beta 0.00 |
| 7 | AL0018 | phase20 funding carry dev candidate | 0.542 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd -0.2%, beta 0.00 |
| 8 | AL0003 | Multi-asset vote trend with inverse-vol sizing and 10% vol target survives ETF trading cos… | 0.515 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -15.1%, beta 0.13 |
| 9 | AL0004 | Multi-asset 12-month time-series momentum with inverse-vol sizing and 10% vol target survi… | 0.445 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -17.4%, beta 0.15 |
| 10 | AL0040 | A wider pre-2008-inception multi-asset ETF universe adds enough breadth for vote trend to … | 0.440 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -16.9%, beta 0.20 |
| 11 | AL0027 | A smaller top/bottom basket raises conviction but may concentrate the crypto microstructur… | 0.358 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -92.4%, beta -0.06 |
| 12 | AL0007 | Publication-lagged FX carry top-vs-bottom basket survives 3bps execution costs | 0.327 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -15.0%, beta 0.09 |
| 13 | AL0016 | Weekly rebalancing lets positive gross crypto thirty-day momentum survive lower turnover c… | 0.190 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -51.9%, beta -0.02 |
| 14 | AL0014 | Crypto thirty-day momentum persists cross-sectionally after liquidity and cost filters | 0.188 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -69.3%, beta -0.03 |
| 15 | AL0038 | A broader three-versus-three publication-lagged FX carry basket diversifies crash risk eno… | 0.130 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -14.8%, beta 0.06 |
| 16 | AL0008 | Publication-lagged FX carry filtered by six-month momentum survives 3bps execution costs | 0.098 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -27.7%, beta 0.03 |
| 17 | AL0021 | phase20 funding carry holdout selected lookback | 0.000 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd 0.0%, beta 0.00 |
| 18 | AL0022 | phase20 funding carry dev candidate | 0.000 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd 0.0%, beta 0.00 |
| 19 | AL0023 | phase20 funding carry dev candidate | 0.000 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd 0.0%, beta 0.00 |
| 20 | AL0024 | phase20 funding carry dev candidate | 0.000 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd 0.0%, beta 0.00 |
| 21 | AL0025 | phase20 funding carry holdout selected lookback | 0.000 | phase20 KILL | frozen spec mostly flat; validation/holdout zero; mdd 0.0%, beta 0.00 |
| 22 | AL0009 | Six-month FX time-series momentum without carry survives 3bps execution costs | -0.020 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -26.2%, beta -0.04 |
| 23 | AL0030 | The stronger concentrated daily crypto order-flow signal persists enough over weekly holdi… | -0.053 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -95.6%, beta -0.01 |
| 24 | AL0017 | A wider weekly crypto momentum basket reduces concentration and turnover while retaining g… | -0.096 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -43.6%, beta -0.02 |
| 25 | AL0015 | Weekly rebalancing lets positive gross crypto taker-flow momentum survive lower turnover c… | -0.133 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -74.0%, beta 0.00 |
| 26 | AL0031 | Shorting high-funding perps and long low-funding perps captures weekly cross-sectional fun… | -0.162 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -86.2%, beta -0.13 |
| 27 | AL0028 | A seven-day funding-aware crypto order-flow LightGBM label with weekly holding reduces tur… | -0.346 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -83.7%, beta -0.09 |
| 28 | AL0029 | Funding features improve a seven-day funding-aware crypto order-flow LightGBM label with w… | -0.350 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -87.1%, beta -0.11 |
| 29 | AL0010 | Crypto daily order-flow/microstructure features predict next-day cross-sectional returns w… | -0.660 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -97.7%, beta -0.04 |
| 30 | AL0026 | Adding settled funding history improves daily crypto microstructure cross-sectional predic… | -0.698 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -96.9%, beta -0.02 |
| 31 | AL0013 | Crypto seven-day winners and losers mean-revert cross-sectionally after liquidity and cost… | -0.934 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -95.6%, beta 0.06 |
| 32 | AL0012 | Crypto taker-flow imbalance persists cross-sectionally after liquidity and cost filters | -0.961 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -80.3%, beta -0.02 |
| 33 | AL0011 | Crypto taker-flow extremes mean-revert cross-sectionally after liquidity and cost filters | -2.015 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -93.8%, beta 0.02 |
| 34 | AL0034 | A fourteen-day funding ranking stabilizes continuous hedged funding-carry positions enough… | -3.594 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -51.5%, beta 0.00 |
| 35 | AL0035 | A 2% rebalance band cuts economically unnecessary daily hedge rebalancing enough for conti… | -3.617 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -51.5%, beta 0.00 |
| 36 | AL0033 | Continuously holding the highest-ranked hedged funding-carry pairs captures a persistent c… | -5.570 | killed | net Sharpe < 0.7 on walk-forward; Sharpe < 0.5 excluding the single best year; mdd -71.9%, beta 0.00 |

## Plain-English running notes

The sealed 2026-06-01+ hold-out was read once, only for final candidate evaluation. Results above the final verdict are causal research-window results, but candidates were adapted across counted iterations, so they are not pristine out-of-sample evidence.
Best-candidate deflated Sharpe probability: 2.311e-11 (benchmark Sharpe 5.878, true total trials 1956; trial-Sharpe dispersion uses this loop's completed candidates because inherited per-trial Sharpes are unavailable).
Preregistered trials that failed before evaluation: AL0001, AL0005, AL0006.
Phase-20 repaired verdict: KILL under the unchanged predeclared spec. The original all-flat bug is fixed (positions opened on six 2021 decision days), but the strict funding/cost entry threshold left 2022-2024 and the 2025+ validation window flat. See docs/PHASE20_FUNDING_CARRY.md.
Non-decision trials: AL0001 failed in the reporting harness; AL0002 used raw rather than cash-excess multi-asset Sharpe and is superseded by AL0003.

## Final verdict

**Verdict: no tested model is worth paper trading.** The only walk-forward survivor failed the sealed hold-out; the result is reported as-is and was not tuned or rerun.

| candidate | walk-forward net Sharpe | hold-out net Sharpe | hold-out return | hold-out max drawdown | annualized turnover | hold-out costs | hold-out funding |
|---|---:|---:|---:|---:|---:|---:|---:|
| AL0039 | 3.041 | -2.820 | -1.34% | -1.45% | 21.15 | 2.20% | 0.49% |

Hold-out window: 2026-06-01 through 2026-11-30 (183 end-labelled days). Gross Sharpe before trading costs was 3.441, but net Sharpe was -2.820; costs were 2.20% of capital while funding collected was only 0.49%. BTC beta was 0.0006, time in market 93.4%, and top-symbol positive-P&L share 23.1%. Holdout data download had 0 symbols with errors.

Research-window companion metrics for AL0039: max drawdown -2.30%, annualized turnover 17.43, costs 19.00%, funding 44.25%, 2x-cost net Sharpe 1.879, and ex-best-year net Sharpe 1.424.

The research-window pass was therefore not confirmed out of sample. Combined with the near-zero deflated Sharpe probability after the true trial count, the honest conclusion is that this loop did **not** find a genuinely good after-cost trading model. No paper-bot wiring or order path was created.
