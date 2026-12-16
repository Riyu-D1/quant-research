# Phase 20: Binance perp funding carry

> Status: **declared before any result was computed.** This document and
> `configs/experiments/phase20_funding_carry.yaml` were committed before the
> experiment runner was allowed to touch real Binance data. Synthetic unit-test
> data is not a trial and does not count as a result.
>
> Spec sha256 at declaration:
> `5b63033646b0a54904bc0f44002a7820e9a51acdea891b6c38d6b9ce4b5db8d7`

## In plain English

Positive Binance USDT-perpetual funding means longs pay shorts. The candidate
is therefore simple: short a small basket of high-funding perpetuals and buy
the same dollar amount of the underlying spot, so directional coin risk mostly
cancels and the short side collects funding. The question is not whether this
can gross money — funding is visible to everyone — but whether the very high
round-trip cost of trading both legs leaves anything after liquidity costs,
daily hedge resizing, delistings and leverage risk.

This is a research experiment only. It does not connect to the equity paper
bot, does not use Alpaca, does not use an exchange key, and does not enable
paper, meta or live trading.

## Data and universe

- Source: immutable public ZIP-of-CSV files under `data.binance.vision`; no
  account key and no authenticated API.
- Series: USD-M futures `fundingRate` monthly archives, USD-M futures 1-hour
  klines, and spot 1-hour klines, from 2020-01 onward.
- Funding rates are Binance's own settled rates (`last_funding_rate`), never a
  predicted/current API rate. Positive funding is income to a short perp.
- Binance publishes funding archives monthly after the month is complete. The
  data end is therefore the latest complete month published when the workflow
  runs; the current unpublished month is not padded, guessed or treated as
  zero. The exact end date is written into the report.
- The starting symbol list is every symbol directory ever present in the
  funding archive, not a current-exchange-info list. Dead and delisted contracts
  therefore remain in the historical universe. Only plain USDT perpetual names
  are kept (`*USDT`, no underscore/quarterly contract suffix).
- A perp is hedged with the same spot symbol when that exact spot pair exists.
  Otherwise multiplier contracts are mapped by stripping one leading contract
  prefix among `1000000`, `10000`, `1000` — for example `1000PEPEUSDT` maps to
  `PEPEUSDT` when no exact `1000PEPEUSDT` spot pair exists. Returns are scale
  invariant, so the multiplier changes the contract unit but not the percentage
  return calculation. A perp with neither an exact nor mapped spot pair is
  dropped, as required, because it cannot be hedged on Binance spot.
- At each decision time a pair is eligible only when its trailing 30-calendar-day
  mean USD-M perp quote volume is at least $50 million, computed only from
  completed days already ended at that decision time. Both perp and spot price
  series must be present. This rule is point in time: a pair can enter, leave
  and re-enter; delisted pairs are not removed retroactively.

## Exact funding timestamp alignment

Backtest rows are labelled by their UTC end date. Row `D` covers the interval
immediately after `D-1 00:00Z` through `D 00:00Z` inclusive. A decision and
rebalance happen immediately after the `D 00:00Z` funding settlement. This
convention makes a funding event exactly at midnight belong to the position
held before the rebalance, not to a position entered after it.

The funding archive's `calc_time` sometimes carries a few milliseconds of
calculation jitter (for example `00:00:00.001Z`) around the nominal settlement
grid. A timestamp within two seconds of its row's `funding_interval_hours`
grid is snapped to that nominal grid point; other timestamps are used exactly.
The two-second tolerance is fixed here, not fitted. Funding cash flows are then
summed per end-labelled day. A one-bar shift test is part of the unit suite.

Daily perp and spot returns use the first 1-hour bar open at one UTC midnight
to the first 1-hour bar open at the next UTC midnight, matching the funding
row exactly. Incomplete 24-bar days are not used as ordinary trading days.

## Signal and positions

For lookback `L` in the exactly three predeclared values `{3, 7, 14}`:

1. compute each eligible pair's mean funding per day over the trailing `L`
   end-labelled days — a sum of that day's variable 1h/4h/8h settlements,
   never a mean per settlement;
2. subtract the same day's cross-sectional median mean funding across the
   eligible universe to form the score;
3. rank descending and consider at most the top `k=5`;
4. enter only when the score is positive and expected one-day funding (the
   uncentered trailing mean) exceeds **2 x round-trip cost**;
5. exit when the score is no longer positive or that threshold fails;
6. hold at most five equal-capital slots. Each slot is 20% of book capital,
   even if fewer than five pairs qualify; unused capital earns the fixed cash
   return of zero.

There is no long-perp / short-spot leg. There is no model fitting. The only
parameter choice is the deterministic yearly choice among the three declared
lookbacks below.

The synthetic asset passed to `quant_research.leaderboard.simulate` is one
fully collateralised hedged pair, so the simulator's long-only/no-short target
validation remains intact. Its days x assets `side_cost` frame carries the
combined perp + spot cost by pair and day.

## Leverage and capital

The isolated short-perp leverage is fixed at the allowed cap, 3x. For `q`
dollars of perp notional, the spot leg also holds `q` dollars and the perp
margin posting is `q/3`; pair capital is therefore `q + q/3`. Consequently
`q / capital = 3/4`, and the pair-capital return before entry/exit trading
costs is

```
0.75 x (spot return - perp return + funding collected)
```

Portfolio-level gross exposure is deliberately lower than 3x because cash for
the spot leg is counted as capital. The 3x statement is the leverage on the
isolated perp margin, and it is never exceeded.

## Costs

Base costs per side are:

- perp taker fee: 5 bps;
- spot taker fee: 10 bps;
- slippage on each leg: 2 bps for top-liquidity names, otherwise 5-10 bps.

The public kline archives do not contain historical order-book depth. The
fixed, unfitted volume proxy is trailing 30-day ADV measured separately for the
leg being traded: at least $100M/day is treated as top liquidity and charged
2 bps; $50M-$100M/day is charged 5 bps; below $50M/day is charged 10 bps. The
rationale is only qualitative — a name with under roughly $1M of depth within
±1% of mid is normally also in the lower-volume buckets — so this proxy is a
documented approximation, not a measured depth reconstruction. The 2x stress
doubles fees and slippage alike.

One-way cost per notional is the sum of the relevant perp and spot fees plus
their slippages. Round-trip cost is twice that sum. The entry threshold is
twice the round-trip cost, exactly as declared above.

Two cost components are modelled separately:

- **Allocation trades:** entering, exiting and resizing pair-capital weights
  pay the days x assets combined cost in `leaderboard.simulate`. Rebalancing is
  daily with band 0, so even small weight resets are charged.
- **Internal hedge resizing:** after spot and perp notionals drift apart, the
  hedge is restored to equal notional at the midpoint. Each leg trades half
  the notional difference, so the daily cost as a fraction of pair capital is
  `0.75 x |spot return - perp return| / 2 x combined one-way cost`. This cost
  is embedded in the synthetic pair return and included in cost accounting.

Cash interest, borrow income, margin interest, funding latency, and exchange
liquidation penalties outside the stress test are all set to zero/none because
no consistent free history is available. Funding cash flow is applied to the
start-of-day notional implied by the daily book; intraday mark-price movement
in the notional funding base is not reconstructed. These are limitations, not
edge sources.

## Delisting and archive-end treatment

A pair is not tradable when either leg or its funding series is absent. A held
pair is forced flat on its last complete aligned settlement day in the archive
and pays the normal exit cost. This uses archive end as a proxy for mandatory
delisting settlement, not as a discretionary timing signal. The partial final
session is not represented; that approximation can cut either way and is part
of the reason delisted names remain visible in the report.

## Walk-forward and hold-out

- Development years: 2021, 2022, 2023 and 2024. The dev walk-forward book is
  continuous across those year boundaries even though the lookback used for
  new decisions changes by year.
- 2021 uses `L=7` because no prior development year exists.
- Each later development year uses the lookback with the highest net Sharpe
  over prior development years only. Ties are broken by lower annual turnover,
  then by the longer lookback. Candidate calibration windows start in cash at
  the first dev year.
- The hold-out starts 2025-01-01 and ends at the latest published funding data.
  Its lookback is selected using 2021-2024 only. It is scored once, starting
  in cash at the hold-out boundary.
- The combined scores JSON is once-only: the runner refuses to score the
  experiment when `results/phase20/scores.json` already exists.

Stress tests are sensitivity checks, not new strategy trials:

1. the entire walk-forward and hold-out pipeline is rerun at 2x costs,
   including the cost-dependent entry threshold and parameter selection;
2. a +50% intraday adverse move is applied to the largest held pair in the
   latest non-flat base-cost holdout book. The report states the estimated
   liquidation threshold under a fixed 5% maintenance-margin approximation,
   whether the 3x isolated short is liquidated, the isolated margin at risk,
   forced-close friction, and an operational-loss total (margin at risk plus
   forced-close friction). The mark-to-market gain on the long spot leg is
   not hidden: a simultaneous equal spot move offsets the directional perp
   loss, so the meaningful risk is forced liquidation, margin segregation and
   friction, not ordinary directional exposure.

## Trials

There are exactly three predeclared strategy trials: `L=3`, `L=7` and `L=14`.
When dev is scored, all three rows are appended to `results/holdout_log.jsonl`;
starting from the prior count 1,911, that stage ends at n=1,914. The single
selected holdout scoring window is then appended as one additional scored
window (n=1,915), marked as a fresh, never-reviewed window. Stress reruns are
not additional trials.

## Kill criteria

Kill the experiment if **any** of these is true:

1. dev walk-forward net Sharpe < 0.5, or net Sharpe is negative in at least
   two of the four dev years;
2. dev net Sharpe excluding 2021 < 0.5;
3. funding captured < 1.5 x costs paid at base costs or at 2x costs;
4. |beta| > 0.2 against BTC or against the equal-weight alt index (a beta
   that cannot be computed is treated as a failure of the check, not a pass);
5. hold-out net Sharpe <= 0. If 0 < hold-out net Sharpe < 0.3, that is not an
   automatic kill but must be flagged as weak.

Unless a rule explicitly names a window, the quantity is measured over the
concatenated dev-plus-holdout evaluation. Net funding captured means signed
funding cash flow actually collected while in positions; costs mean allocation
costs plus internal hedge-resizing costs. If a ratio is undefined because the
book never trades, the funding/cost rule fails. Beta is the ordinary
covariance/variance slope of daily net returns. The alt index is the
equal-weight mean spot return of eligible non-BTC pairs on days with at least
five such pairs.

Daily Sharpe ratios annualise with 365 periods because the crypto market is
open every calendar day; the repo's equity 252-day convention is not used for
that statistic. The report must include, for every dev year and for the
hold-out: net Sharpe, funding captured / costs paid, beta vs BTC and vs the
alt index, worst month, annual turnover, concentration of absolute pair-level
P&L in the top one, three and five names, and the stress outputs. The final
verdict is PASS only if no kill rule fires; otherwise KILL with the rule(s)
named.

## Repair and honest rerun verdict

The original all-flat run was a bug, not evidence: an isolated missing post-launch spot-volume day made the trailing 30-day spot ADV NaN, so otherwise eligible pairs were locked out for a month. The repair preserves pre-start NaNs but zero-fills only later isolated spot-volume gaps; the regression test proves positions open on real-shaped data.

The repaired real-data rerun does open positions — six decision days in early 2021 — so the execution path is no longer completely broken. Nevertheless the unchanged predeclared entry rule is extremely strict: it requires expected one-day funding above roughly 4x the combined one-way trading cost, about 1.1% per day for a typical eligible pair. Among eligible pairs, the maximum trailing 7-day mean funding was about 0.41% in 2024, 0.33% in 2025 and 0.15% in 2026 before the sealed final hold-out. The book was therefore flat in 2022-2024 and throughout the predeclared 2025+ validation window. That is an economic kill under the frozen spec, not a repeat of the original join/alignment bug.

## Results

Data end: **2026-05-31**. Coverage: {"start": "2020-01-01", "end": "2026-05-31", "latest_funding_month": "2026-11", "symbols_mapped": 482, "symbols_downloaded": 475, "daily_rows": 464564, "funding_rows": 1835347, "pairs_with_errors": 0, "rebuilt_from_pair_cache": true, "funding_max": "2026-05-31 23:00:00"}. Base-cost dev lookbacks by year: 2021=L7, 2022=L7, 2023=L7, 2024=L7; holdout L=7.

### Main table

| window | net Sharpe | funding captured | costs paid | funding/costs | beta BTC | beta alt | worst month | turnover/yr | top1 | top3 | top5 | time in market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev 2021 | 1.56 | 1.4% | 0.4% | 3.77 | 0.00 | -0.00 | 2021-01 (0.0%) | 240.5% | 28.2% | 77.8% | 100.0% | 1.6% |
| dev 2022 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2022-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2023 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2023-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2024 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2024-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| holdout | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2025-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |

Combined dev+holdout diagnostics used by the kill rules: base funding/costs 3.77, 2x funding/costs NA, beta BTC 0.00, beta alt -0.00.

### Cost stress (2x costs)

| window | net Sharpe | funding captured | costs paid | funding/costs | beta BTC | beta alt | worst month | turnover/yr | top1 | top3 | top5 | time in market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev 2021 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2021-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2022 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2022-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2023 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2023-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2024 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2024-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| holdout | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2025-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |

### +50% intraday stress

No non-flat holdout position was available for the intraday stress.

### Verdict

**KILL**: dev net Sharpe excluding 2021 < 0.5; funding captured < 1.5x costs paid at 2x costs; hold-out net Sharpe <= 0
