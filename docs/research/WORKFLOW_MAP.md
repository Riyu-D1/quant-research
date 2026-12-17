# Grand-search workflow map

Updated: 2026-12-17. This is a research inventory, not a claim that every cell is executable. A cell is **tested** only when its trial ID exists in the append-only ledger; **impossible** means the free-data limitation is documented; **untested** means it remains in the ranked queue. New families must be sealed before evaluation.

## Map totals

**90 cells:** 23 tested, 39 untested, 8 impossible, 0 blocked, 20 not applicable. Funding-clock timestamp normalization passed tests, and Chronos now imports and constructs on CPU after a free install; both cells moved from blocked to untested. Totals are updated whenever a cell changes status.

## Status matrix

| Workflow family | Crypto spot/perps | On-chain crypto | US ETFs/equities | FX/futures proxies | Prediction markets | Free-data status / next action |
|---|---|---|---|---|---|---|
| Carry / funding | Tested: AL0031, AL0032-0039; killed after costs | Untested | Tested inherited ETF/FX carry; killed | Tested: AL0007-0008, AL0038; killed | Impossible for execution | Do not repeat carry tuning; fixed-expiry basis probe marked impossible |
| Basis / cash-and-carry | Impossible for the tested historical window | N/A | Untested | Untested | N/A | Binance Vision public S3 exposes the perpetual archive used here but no historical BTCUSD quarterly contract objects at the probed lifecycle symbols; do not fabricate a basis backtest |
| Trend / TSMOM | Tested inherited crypto momentum; killed | Untested | Tested: AL0002-0004, AL0040; killed | Tested AL0009; killed | N/A | No distinct slow/fast cell can be scored without repeating inherited vote/12m configurations; no new trial registered |
| Cross-sectional momentum | Tested: AL0014, AL0016-0017, AL0027; killed | Untested | Tested inherited; killed | Untested | N/A | No tuning without a new market or causal feature |
| Mean reversion / reversal | Tested: AL0050, AL0054; killed | Untested | Tested inherited; killed | Untested | N/A | 90-day screen AL0054 was gross-positive but cost-negative; no horizon tuning justified |
| Pairs / stat-arb / cointegration | Tested: AL0051; killed | N/A | Untested | Untested | N/A | Major-pair alternatives are untested; no tuning of BTC/ETH |
| Volatility risk premium | Tested: AL0052/AL0053 in PR #32; corrected result killed | Untested | Untested | Untested | N/A | DVOL lane screened negative; option-chain execution not reconstructed |
| Seasonality / calendar / event | Untested after timestamp fix | Untested | Untested | Untested | Untested | Funding intervals legitimately changed for some symbols; normalize by each row's interval, then preregister one simple clock screen |
| Valuation / on-chain | Tested: AL0042, AL0044, AL0047, AL0049; AL0049 survives research window | Tested through same trials | N/A | N/A | N/A | AL0049 sealed holdout remains untouched |
| Linear / regularised ML | Tested inherited phases; generally killed | Untested | Tested inherited; killed | Untested | N/A | New cell requires a clearly different market or label |
| GBDT / LightGBM | Tested: AL0010, AL0026, AL0028-0030; killed | Untested | Tested inherited; killed | Untested | N/A | Do not rerun without a written new reason |
| TCN / transformer sequence model | Untested | Untested | Untested | Untested | N/A | Skipped in this free GPU-less session; record as unavailable, not as a result |
| Foundation time-series model | Untested after free CPU feasibility check | Untested | Untested | Untested | N/A | `chronos-forecasting` installed from the free package index; Chronos imported and `amazon/chronos-t5-tiny` constructed on CPU with no token or paid service |
| RL / online adaptive | Impossible for honest current candle data | Impossible | Untested | Untested | Impossible | Queue only if free queue/book and point-in-time labels exist |
| LLM feature / filter / generator | Tested inherited repo phases; negative or decayed | Untested | Tested inherited; killed | Untested | Untested | Local/free-model ablations only after a bare candidate survives |
| Memory / self-healing / regime layers | Untested as counted ablations on deep-loop survivors | Untested | Tested as prior product layers, not this ledger | N/A | N/A | Only combine with a bare research-window survivor |
| Meta allocation / ensembles | Tested inherited phases; no qualifying independent deep-loop pair yet | N/A | Tested inherited; killed | N/A | N/A | Block until at least two independent candidates survive |
| Maker / market making | Impossible: inadequate free queue/position history | Impossible | Untested | Untested | Impossible | Do not use candle pseudo-market-making |

## Ranking of remaining cells

1. Fixed-expiry crypto basis with explicit contract lifecycle, roll, margin, and liquidation stress.
2. Crypto long-horizon reversal at a genuinely slower horizon than AL0050.
3. Funding-clock seasonality as a low-cost descriptive screen followed by a full-cost strategy only if gross edge exists.
4. Zero-shot foundation-model benchmark as a falsification test, not an alpha claim.
5. Cross-market slow/fast trend diversification using already available free proxies.
6. LLM, memory, self-healing, and meta ablations only on candidates that survive alone.

## Accounting rules

- Every scored cell is preregistered before data evaluation in `results/auto_loop/trials.csv`.
- The true trial count includes failed harness attempts and diagnostic reruns; no row is deleted.
- Raw daily series are session-local or gitignored; committed artifacts are summary JSON/MD only.
- Sealed family holdouts are never read during this map-building phase.
