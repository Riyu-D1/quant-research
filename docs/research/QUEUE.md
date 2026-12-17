# Deep-loop research queue

Updated: 2026-12-17. The top item is always the next trial. Items are predeclared narrowly; exact parameters may be refined only before the trial row is written. Once a row exists, the config is immutable.

For a new family/market, seal the last 12 months before evaluation. Current latest complete public-data day is treated as 2026-12-14 unless the source ends earlier; therefore the default new-family seal is **2025-12-15 through 2026-12-14 inclusive**. The old 2026-06-01+ auto-loop window is consumed and now counts as research data, exactly as instructed.

## Queue

1. **Open-interest/price quadrant cross-sectional crypto** — family `crypto_open_interest_cross_section`; seal 2025-12-15..2026-12-14. Predeclared top liquid USD-M perp universe; 4h or daily causal quadrant/momentum features; market-neutral cross-sectional book.
3. **Polymarket calibration/favorite-longshot execution test** — family `prediction_market_calibration`; seal the last 12 months available in the selected dataset/API. Conservative spread/fees, volume/liquidity constraints, resolved point-in-time universe. Expected result is negative; run because it is a genuinely new market.
4. **Crypto long-horizon reversal** — family already partially explored as `crypto_cross_section`; because the old 2026-06+ window is consumed there is no untouched holdout for this family. Research-only trial: 30-90 day loser-minus-winner reversal, market-neutral, existing Binance archive, explicit new reason = literature horizon differs from failed 7-day tests.
5. ~~**Daily crypto cointegration/pairs**~~ — completed as AL0051; fixed BTC/ETH 60-day spread reversal failed all core gates.
6. **GPU TCN sequence model on crypto microstructure** — same consumed crypto family, research-only. Explicit new reason = GPU sequence architecture unavailable before. Predeclared small TCN, purged/embargoed walk-forward, causal features, no hyperparameter sweep beyond one documented config. Currently skipped because this free VM has no GPU.
7. ~~**Fixed-expiry crypto basis/cash-and-carry**~~ — free Binance Vision probe found no historical quarterly BTCUSD lifecycle objects at expected symbols; marked impossible for the tested window, no trial registered.
8. ~~**Deribit DVOL/realized-volatility risk-premium timing**~~ — completed as AL0052/AL0053 in PR #32; corrected lagged result failed with net Sharpe 0.085 and concentration failure. No threshold tuning is justified.
9. **Zero-shot time-series foundation model benchmark** — research-only in a consumed family or sealed only if applied to a new market. One predeclared Chronos/TimesFM/Moirai comparison, primarily as a falsification benchmark; verify free CPU feasibility before registering.
10. **Slow/fast multi-asset trend speed ensemble** — consumed ETF/futures-proxy family, research-only. Explicit new reason = Man speed diversification; must not repeat auto-loop vote/12m configs.
11. **Funding-clock volatility/liquidity seasonality** — timestamp root cause resolved: Binance rows carry per-symbol funding intervals (mostly 8h, with legitimate 2h/4h schedules); normalize each event against its row interval before a scored rule. Coverage is in `tests/test_funding_carry_timestamps.py`; next step is one fixed clock screen.
12. **Self-healing/drift layer ablation** — only after a bare candidate has positive gross or near-passing net performance. Counted separately against the bare strategy.
13. **Memory/case-based regime layer ablation** — same rule: only against a bare candidate.
14. **Meta-allocation layer** — only if at least two independent candidates survive research-window kills.
15. **Market making/RL** — currently blocked on adequate free current book/queue data. Do not run candle-based pseudo-market-making.

## Follow-up triggers

- If on-chain timing fails only because of beta, test a volatility-scaled low-exposure variant only if that variant was predeclared as a new trial and the failure mechanism is documented.
- Open-interest cross-section AL0045 failed with negative gross Sharpe, not merely costs; therefore no slower quadrant variant is justified. Any future OI idea must be a genuinely different signal with its own preregistration.
- If Polymarket statistical mispricing exists but execution is impossible, record the capacity/execution finding and do not tune around it.
- If a bare candidate passes all research-window kill rules, then and only then consider system-layer ablations and a single family holdout finalist.
