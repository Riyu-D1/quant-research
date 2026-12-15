# Deep-loop research queue

Updated: 2026-12-15. The top item is always the next trial. Items are predeclared narrowly; exact parameters may be refined only before the trial row is written. Once a row exists, the config is immutable.

For a new family/market, seal the last 12 months before evaluation. Current latest complete public-data day is treated as 2026-12-14 unless the source ends earlier; therefore the default new-family seal is **2025-12-15 through 2026-12-14 inclusive**. The old 2026-06-01+ auto-loop window is consumed and now counts as research data, exactly as instructed.

## Queue

1. **Volatility-scaled low-exposure MVRV follow-up** — family `crypto_onchain_timing` already sealed. Exactly one follow-up is allowed by the predeclared trigger below because AL0042 failed only on BTC beta; document the mechanism, predeclare exact sizing/rebalancing, then no further MVRV reparameterisations if it fails.
2. **Open-interest/price quadrant cross-sectional crypto** — family `crypto_open_interest_cross_section`; seal 2025-12-15..2026-12-14. Predeclared top liquid USD-M perp universe; 4h or daily causal quadrant/momentum features; market-neutral cross-sectional book.
3. **Polymarket calibration/favorite-longshot execution test** — family `prediction_market_calibration`; seal the last 12 months available in the selected dataset/API. Conservative spread/fees, volume/liquidity constraints, resolved point-in-time universe. Expected result is negative; run because it is a genuinely new market.
4. **Crypto long-horizon reversal** — family already partially explored as `crypto_cross_section`; because the old 2026-06+ window is consumed there is no untouched holdout for this family. Research-only trial: 30-90 day loser-minus-winner reversal, market-neutral, existing Binance archive, explicit new reason = literature horizon differs from failed 7-day tests.
5. **Daily crypto cointegration/pairs** — same consumed crypto family, research-only. Predeclared BTC/ETH/major-pair distance or cointegration rule, slow daily z-score entry/exit, realistic perp costs.
6. **GPU TCN sequence model on crypto microstructure** — same consumed crypto family, research-only. Explicit new reason = GPU sequence architecture unavailable before. Predeclared small TCN, purged/embargoed walk-forward, causal features, no hyperparameter sweep beyond one documented config.
7. **Fixed-expiry crypto basis/cash-and-carry** — family `crypto_fixed_expiry_basis`; seal last 12 months of reconstructed contract data. Include margin/liquidation stress and roll costs; not just funding carry.
8. **Deribit DVOL/realized-volatility risk-premium timing** — family `crypto_volatility_risk_premium`; seal last 12 months. First test only whether DVOL-realized spread predicts BTC/perp cross-sectional positioning; option selling itself requires a separately justified chain reconstruction.
9. **Zero-shot time-series foundation model benchmark** — research-only in a consumed family or sealed only if applied to a new market. One predeclared Chronos/TimesFM/Moirai comparison, primarily as a falsification benchmark.
10. **Slow/fast multi-asset trend speed ensemble** — consumed ETF/futures-proxy family, research-only. Explicit new reason = Man speed diversification; must not repeat auto-loop vote/12m configs.
11. **Funding-clock volatility/liquidity seasonality** — consumed crypto family, research-only. Descriptive first; a taker strategy must clear full costs.
12. **Self-healing/drift layer ablation** — only after a bare candidate has positive gross or near-passing net performance. Counted separately against the bare strategy.
13. **Memory/case-based regime layer ablation** — same rule: only against a bare candidate.
14. **Meta-allocation layer** — only if at least two independent candidates survive research-window kills.
15. **Market making/RL** — currently blocked on adequate free current book/queue data. Do not run candle-based pseudo-market-making.

## Follow-up triggers

- If on-chain timing fails only because of beta, test a volatility-scaled low-exposure variant only if that variant was predeclared as a new trial and the failure mechanism is documented.
- If open-interest cross-section fails at 4h because costs dominate, do not automatically rerun slower; a slower variant must be justified by the observed holding-period decay and preregistered.
- If Polymarket statistical mispricing exists but execution is impossible, record the capacity/execution finding and do not tune around it.
- If a bare candidate passes all research-window kill rules, then and only then consider system-layer ablations and a single family holdout finalist.
