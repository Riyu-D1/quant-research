# Grand-search workflow map

Updated: 2026-12-17. This is a research inventory, not a claim that every cell is executable. A cell is **tested** only when its trial ID exists in the append-only ledger; **impossible** means the free-data limitation is documented; **untested** means it remains in the ranked queue. New families must be sealed before evaluation.

## Map totals

**90 cells:** 26 tested, 33 untested, 11 impossible, 0 blocked, 20 not applicable. These totals are counted directly from the five market-status columns below; inherited trials count as tested only when the cell names a trial ID. AL0059 completed the fixed CPU TCN screen; totals are updated whenever a cell changes status.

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
| Seasonality / calendar / event | Tested: AL0056 descriptive; AL0058 fixed 00 UTC BTC costed screen | Untested | Untested | Untested | Untested | AL0058 killed after costs; AL0060 was corrected as a duplicate and is not a new map cell |

| Valuation / on-chain | Tested: AL0042, AL0044, AL0047, AL0049; AL0049 survives research window | Tested through same trials | N/A | N/A | N/A | AL0049 sealed holdout remains untouched |
| Linear / regularised ML | Tested inherited phases; generally killed | Untested | Tested inherited; killed | Untested | N/A | New cell requires a clearly different market or label |
| GBDT / LightGBM | Tested: AL0010, AL0026, AL0028-0030; killed | Untested | Tested inherited; killed | Untested | N/A | Do not rerun without a written new reason |
| TCN / transformer sequence model | Tested: AL0059 fixed CPU BTC TCN | Untested | Untested | Untested | N/A | AL0059 killed: net Sharpe 0.098, beta/concentration fail; ex-best-year unavailable because the test window is 2025 only |
| Foundation time-series model | Tested: AL0055 feasibility; AL0057 costed Chronos screen | Untested | Untested | Untested | N/A | AL0057 killed after costs and drawdown; no model tuning or holdout |

| RL / online adaptive | Impossible for honest current candle data | Impossible | Untested | Untested | Impossible | Queue only if free queue/book and point-in-time labels exist |
| LLM feature / filter / generator | Tested inherited repo phases; negative or decayed | Untested | Tested inherited; killed | Untested | Impossible | Local/free-model ablations only after a bare candidate survives; Polymarket execution history unavailable |
| Memory / self-healing / regime layers | Untested as counted ablations on deep-loop survivors | Untested | Tested as prior product layers, not this ledger | N/A | N/A | Only combine with a bare research-window survivor |
| Meta allocation / ensembles | Tested inherited phases; no qualifying independent deep-loop pair yet | N/A | Tested inherited; killed | N/A | N/A | Block until at least two independent candidates survive |
| Maker / market making | Impossible: inadequate free queue/position history | Impossible | Impossible: no free historical queue/position history | Impossible: no free historical queue/position history | Impossible | Do not use candle pseudo-market-making |

## Ranking of remaining cells

1. Point-in-time non-crypto market/workflow cells with a free executable history and no inherited duplicate.
2. On-chain, linear-ML, and GBDT cells in markets not already consumed, with a predeclared causal label.
3. Distinct cross-market trend or carry screens only when the data source and execution model are genuinely new.
4. LLM, memory, self-healing, and meta layers remain ineligible until a bare candidate passes every kill rule.
5. Market making/RL and Polymarket execution remain impossible under the documented free-data limitations; no candle pseudo-market-making.

## Accounting rules

- Every scored cell is preregistered before data evaluation in `results/auto_loop/trials.csv`.
- The true trial count includes failed harness attempts and diagnostic reruns; no row is deleted.
- Raw daily series are session-local or gitignored; committed artifacts are summary JSON/MD only.
- Sealed family holdouts are never read during this map-building phase.
