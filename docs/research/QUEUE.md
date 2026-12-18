# Deep-loop research queue

Updated: 2026-12-17. The top item is always the next trial. Items are predeclared narrowly; exact parameters may be refined only before the trial row is written. Once a row exists, the config is immutable.

For a new family/market, seal the last 12 months before evaluation. Current latest complete public-data day is treated as 2026-12-14 unless the source ends earlier; therefore the default new-family seal is **2025-12-15 through 2026-12-14 inclusive**. The old 2026-06-01+ auto-loop window is consumed and now counts as research data, exactly as instructed.

## Queue

1. ~~**Open-interest/price quadrant cross-sectional crypto**~~ — completed as AL0045; gross edge was negative and no slower variant is justified.
3. ~~**Polymarket calibration/favorite-longshot execution test**~~ — impossible for the tested window: free Gamma metadata is terminal-only and the public CLOB history endpoint returned HTTP 410; no execution backtest can be reconstructed.
4. ~~**Crypto long-horizon reversal**~~ — completed as AL0054; 90-day reversal failed after costs and no horizon rescue is justified.
5. ~~**Daily crypto cointegration/pairs**~~ — completed as AL0051; fixed BTC/ETH 60-day spread reversal failed all core gates.
6. ~~**GPU TCN sequence model on crypto microstructure**~~ — completed as AL0059 with a fixed CPU tiny TCN feasibility screen; killed on net Sharpe 0.098 and beta/concentration gates. No GPU tuning or holdout.
7. ~~**Fixed-expiry crypto basis/cash-and-carry**~~ — free Binance Vision probe found no historical quarterly BTCUSD lifecycle objects at expected symbols; marked impossible for the tested window, no trial registered.
8. ~~**Deribit DVOL/realized-volatility risk-premium timing**~~ — completed as AL0052/AL0053 in PR #32; corrected lagged result failed with net Sharpe 0.085 and concentration failure. No threshold tuning is justified.
9. ~~**Zero-shot time-series foundation model benchmark**~~ — completed as AL0055: free CPU Chronos tiny loaded and ran 20 fixed one-day BTC forecasts. Feasibility only; no costed alpha claim.
10. ~~**Slow/fast multi-asset trend speed ensemble**~~ — no distinct causal feature or market remains after inherited trend screens; marked not applicable rather than retuned.
11. ~~**Funding-clock volatility/liquidity seasonality**~~ — completed as AL0056: interval-aware descriptive screen over 94,070 events, with valid 2h/4h/8h schedules. No costed strategy claim.
12. ~~**Self-healing/drift layer ablation**~~ — not applicable: no bare candidate currently survives the required research-window gates.
13. ~~**Memory/case-based regime layer ablation**~~ — not applicable: no bare candidate currently survives the required research-window gates.
14. ~~**Meta-allocation layer**~~ — not applicable: fewer than two independent candidates survive the research-window gates.
15. ~~**Market making/RL**~~ — impossible for this free-data window: no historical order-book/queue data is available, and candle-based pseudo-market-making would be invalid.

## Follow-up triggers

- If on-chain timing fails only because of beta, test a volatility-scaled low-exposure variant only if that variant was predeclared as a new trial and the failure mechanism is documented.
- Open-interest cross-section AL0045 failed with negative gross Sharpe, not merely costs; therefore no slower quadrant variant is justified. Any future OI idea must be a genuinely different signal with its own preregistration.
- If Polymarket statistical mispricing exists but execution is impossible, record the capacity/execution finding and do not tune around it.
- If a bare candidate passes all research-window kill rules, then and only then consider system-layer ablations and a single family holdout finalist.
