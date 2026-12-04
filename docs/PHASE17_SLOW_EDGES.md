# Phase 17: slow edges, a risk-off switch, a filing reader, memory that forgets, and a day-trading test

## In plain English

**The question.** Can this system honestly earn more than a market-like
return (about 8% a year), slowly and hands-off, on paper, with no
leverage, no shorting and no paid data? And can day trading work?

**What phase 16 already showed.** Fast news has no edge here. By the next
open the news is in the price, and the round trip costs more than what is
left. So phase 17 looks only at **slow** ideas (days to months) and tests
each one the same way: rules written down first, then one out-of-sample
run on GitHub's computers, after costs, against SPY and against the
current books.

**What phase 17 built.**

1. **A short research note** (below): what can raise returns above the
   market and what cannot, each with the test that would kill it.
2. **A risk-off switch test.** When the market is below its 10-month
   average, move half the book to T-bills (BIL). Tested on 100 years of
   market data and on every current book.
3. **A filing reader.** Plain rules read every 10-K and 10-Q of the S&P
   500 since 2014 and measure how much the wording changed from a year
   earlier ("Lazy Prices"). Tested as a filter on the quality/value
   sleeve.
4. **Memory that forgets.** The bot's memory now has two tiers. Raw items
   (flags, actions, outcomes, day-trade records) expire after 180 days, or
   sooner if the memory grows past 50 MB. What they taught is kept for
   good as small "lessons". Pruning is logged, never changes what the bot
   trusts, and fails loudly if anything goes wrong.
5. **A paper day-trading test.** Three common intraday setups on the 20
   most-traded names, with realistic spreads and fees. History is tested
   once; a record-only recorder (off by default) can log them every day.
   It never places an order.

**Nothing here changes what the bots trade.** The day-trade recorder is
off. The memory only exists once event flags or the recorder are switched
on, and pruning cannot change a trust value. B50, QV50 and META, their
configs and their secrets are untouched.

**What the tests found: nothing beats the market, and that is the
honest answer.**

| idea | result (out of sample, after costs) | verdict |
|---|---|---|
| Risk-off switch (half to T-bills below the 10-month average) | Cuts the worst fall by 10-12 points on every book, but costs about **3 points a year** of return on every current book since 2017. On the whole US market it was a fair trade: −0.1 pt/yr for an 18-point shallower fall in 1928-2006, −0.9 pt/yr for 22 points in 2007-2026. | **Not adopted** (fails on 4 of 4 books). A comfort dial, not a return booster. |
| Filing reader ("Lazy Prices") on QV50p | QV50p minus the most-changed filers: **13.0% vs 14.1% a year**, won 2 of 10 years; the main text signal has no predictive power here (IC t 0.4). | **Killed.** No live feature built. |
| Paper day trading (3 setups, 2019-2026) | All three **lose money after costs** (−3% to −8% a year) while SPY made **+16.3%**. Before costs they make about zero. | **No edge.** Recorder stays off. |
| Memory that forgets | Built and tested: raw items expire, lessons stay, trust is unchanged by pruning. | Ready; inert until event flags or the recorder are switched on. |

**Can it beat ~8%?** The market itself has averaged about 9.6% a year
since 1928 (14% in the last ten years). Owning it cheaply is already
"beating 8%" in most decades, with no skill needed. Beating the *market*
after costs is the hard part, and nothing tested here, in this phase or
before, does it reliably. See [the honest answer](#the-honest-answer).

## 1. Can returns beat the market? (research, written before any test)

What the repo has already measured, honestly (point-in-time members,
point-in-time market caps, costs in):

| book | 2017-2026 CAGR | vs SPY | source |
|---|---|---|---|
| SPY | +14.3% | — | phase 13 |
| QV50p (quality/value, the QV50 recipe with honest caps) | +14.1% | FF alpha +0.3%/yr, t 0.2 | phase 13 |
| B50p (momentum + value, honest caps) | +12.1% | −1.4%/yr alpha | phase 13 |
| META (the learner over all books), 2021-2026 | +12.0% | SPY +13.4% | phases 15-16 |

So far, **no book beats SPY after costs.** The last ten years were also
unusually good for the index itself: 14% a year is well above the long-run
average.

### What could raise returns, and what cannot

| lever | what the evidence says | can it beat the market here? | test in this repo, and what kills it |
|---|---|---|---|
| **Quality / value / momentum tilts** | Real but small premia in long-short, small-cap portfolios. Published anomaly returns are 26% lower out of sample and 58% lower after publication ([McLean & Pontiff 2016](https://doi.org/10.1111/jofi.12365)); long-only large-cap versions keep the least of them ([Israel & Moskowitz 2013](https://doi.org/10.1016/j.jfineco.2012.11.005)); trading costs eat high-turnover ones ([Novy-Marx & Velikov 2016](https://doi.org/10.1093/rfs/hhv063)). | **Maybe 0-1 point a year, not reliably.** QV50p ≈ SPY (alpha t 0.2), B50p below it. | Already tested (phases 11-14). Killed as an alpha source at this size. |
| **Trend following with a risk-off switch** | Time-series trend has worked across a century in long-short futures ([Hurst, Ooi & Pedersen 2017](https://doi.org/10.3905/jpm.2017.44.1.015)). Long-only on one index it mostly cuts deep drawdowns and whipsaws in fast markets ([Faber 2007](https://doi.org/10.3905/jwm.2007.674809)). Phase 13: the switch on the SPY core of one sleeve cut max DD from −38% to −29% and CAGR from 12.7% to 9.7%. | **A drawdown dial, not a return booster.** Lower risk can be worth some return. | **Stream 2:** 10-month SMA, half the book to BIL, on the FF market 1928-2026 and on SPY / B50p / QV50p / META. Kill: max DD not ≥ 5 points better, or CAGR more than 1 point a year worse. |
| **Drawdown / volatility control** | Volatility-managed portfolios look good in sample ([Moreira & Muir 2017](https://doi.org/10.1111/jofi.12513)); much of it fails out of sample ([Cederburg et al. 2020](https://doi.org/10.1016/j.jfineco.2020.04.015)). META already has a drawdown brake. | **No** extra return; less pain. | Covered by stream 2 (same mechanics) and the phase-15 brake. |
| **Text / filing signals ("Lazy Prices")** | Firms that change their 10-K / 10-Q wording a lot underperform for months ([Cohen, Malloy & Nguyen 2020](https://doi.org/10.1111/jofi.12885)); strongest in small caps and long-short. Phase 11's embedding version hurt a 6-name sleeve. | **Unlikely above 0.5 point a year** in S&P 500 long-only. Worth one clean test with the paper's own measure. | **Stream 3:** word-count similarity of each filing vs the same filing a year earlier, known only after the EDGAR acceptance time; drop the 20% most-changed names from QV50p. Kill: no win on CAGR and Sharpe with max DD no worse in ≥ 6 of 10 years, or IC t ≤ 2. |
| **Cost control and rebalance frequency** | Phase 12: B50 lost 1.9 points a year to costs; weekly refresh halves its turnover at the same return; the choice of rebalance day alone moves B50's CAGR by ±1.5 points ([Hoffstein, Faber & Braun 2020](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3673910)). QV50 turns over 3× a year (0.5 point cost). | **Saves return, cannot create it.** Already applied (2% band, slow sleeves). | No new test: measured in phase 12. |
| **Day trading** | Fewer than 1% of day traders are predictably profitable after fees ([Barber, Lee, Liu & Odean 2014](https://doi.org/10.1016/j.finmar.2013.05.006)); 97% of those who kept at it for over 300 days lost money ([Chague, De-Losso & Giovannetti 2019](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101)). The one published market-level intraday effect, last-half-hour momentum ([Gao, Han, Li & Zhou 2018](https://doi.org/10.1016/j.jfineco.2018.05.009)), is a few basis points a day before costs. | **Expected: no.** | **Stream 5:** three rule-based setups on liquid names, 2019-2026, record only. Kill: mean net per trade not > 0 at t > 2, or positive in < 6 of 8 years, or account CAGR below SPY's. |
| **Leverage, shorting, options, CFDs** | The only reliable way to raise *expected* return above the market's is to take more market risk. | Out of scope: the rules forbid it. | — |
| **Tax wrappers** | Matter a lot in practice. | Ignored here, as asked. | — |

**Expectation, stated before the tests:** none of streams 2, 3 or 5 lifts
CAGR above SPY's. The risk-off switch probably lowers drawdowns at a
cost in CAGR; the filing reader is probably noise in large caps; day
trading probably loses after costs.

## 2-5. The predeclared tests

Spec: `configs/experiments/phase17_us.yaml`. Day-trade rules:
`configs/meta_services.yaml` (one rule for the backtest and the live
recorder). Each scoring stage runs once on Actions and refuses a second
run.

| stream | what is scored | primary rule | pass rule | trials |
|---|---|---|---|---|
| 2. risk-off switch | FF market 1928-2006 and 2007-2026; SPY, B50p, QV50p (2017-2026) and META (2019-2026), from their committed after-cost records | T10_50: market below its 10-month average at a month-end → half the book in BIL; traded one session late; 6-7 bps per side per switch. Also T10_100 (all to BIL) and TWF_50 (the window 6/8/10/12 months picked each January from past FF data only) | max DD ≥ 5 points better **and** CAGR ≤ 1 point worse. Adopt as a default-off META option only if T10_50 passes on the FF market 2007-2026 **and** on ≥ 3 of the 4 books | 18 |
| 3. filing reader | QV50p rebuilt (must reproduce phase 13 exactly), QV50p_LP, LP50; monthly ICs of 5 features; 2017-2026 | QV50p minus the 20% of members whose latest 10-K / 10-Q is least similar to the same filing a year earlier | QV50p_LP beats QV50p on CAGR and Sharpe, max DD no worse (1 pt), ≥ 6 of 10 years, **and** sim_doc IC t > 2. Else the stream stops (no live feature) | 25 |
| 5. day trading | ORB30, VWAP_RC, IMOM on SPY, QQQ + the 18 most-traded S&P 500 members (picked each year from the year before), 2019-2026 | long only, market orders at 1-minute bar opens; half-spread bucket + 1 bp slippage per side + 0.3 bp sell fees; 5 bp stress | net per trade > 0 at day-clustered t > 2, positive in ≥ 6 of 8 years, account CAGR > SPY's | 24 |

**No look-ahead.** Book records and costs come from the committed phase
13/15 simulators. The trend state at a close is traded at the next close.
A filing counts from the first 16:00 ET close strictly after its EDGAR
acceptance time. Day-trade symbols are picked from the year before.
**An LLM is not used on history.** There is no free bulk route, and an
open model trained on later text would know the outcomes.

## Results 2: the risk-off switch (run [47223088441](https://github.com/Riyu-D1/quant-research/actions/runs/47223088441))

Tables: `results/phase17/tables.md`; numbers: `trend.json`; daily returns:
`trend_daily.csv`. After costs. n = 1,760 trials.

| series | CAGR | Sharpe | max DD | with T10_50 (half to BIL): CAGR / Sharpe / max DD | passes? |
|---|---|---|---|---|---|
| US market 1928-2006 (FF) | +9.3% | 0.42 | −84.1% | +9.2% / 0.48 / −65.8% | yes |
| **US market 2007-2026 (FF, after publication)** | +11.1% | 0.55 | −54.6% | +10.2% / 0.62 / −32.9% | **yes** |
| SPY 2017-2026 | +14.3% | 0.70 | −33.8% | +11.4% / 0.66 / −22.8% | no (−2.9 pt/yr) |
| B50p 2017-2026 | +12.1% | 0.55 | −41.6% | +9.2% / 0.47 / −33.3% | no (−2.9 pt/yr) |
| QV50p 2017-2026 | +14.1% | 0.68 | −34.8% | +11.3% / 0.66 / −22.4% | no (−2.7 pt/yr) |
| META 2019-2026 | +14.5% | 0.71 | −31.3% | +11.3% / 0.65 / −20.3% | no (−3.2 pt/yr) |

- **Verdict (predeclared rule): not adopted.** T10_50 passes on the
  long market history but on **none** of the 4 current books (it needs 3).
  The other variants are worse: all-to-cash (T10_100) costs 6-9 points a
  year on the books, and the walk-forward window (TWF_50, which picked 12
  months every year) passes only on B50p.
- **What it does.** It cut the worst fall by 10-12 points on every book.
  But since 2017 the falls were fast and the rebounds faster (2018 Q4,
  2020, 2022-23, April 2025). The switch was half out for the rebounds:
  2019 +19.6% vs +32.0%, 2023 +16.9% vs +25.9%. Costs are small (0.1 point
  a year); the loss is the timing.
- **Over 100 years it is a fair trade** (0.1-0.9 points of CAGR for an
  18-22 point shallower worst fall, and a higher Sharpe), which matches
  Faber (2007). It
  is a way to sleep better, not a way to earn more. Not wired into the
  bot (no dead code). If Riyansh ever prefers smaller falls over return,
  this is the evidence; it would go behind a new default-off key.
- **The long-run market itself:** about 9.6% a year nominal 1928-2026
  (FF total market, before fees), with an 84% fall in 1929-32 and 55% in
  2007-09.

## Results 3: the filing reader (run [47242976112](https://github.com/Riyu-D1/quant-research/actions/runs/47242976112))

30,941 10-K / 10-Q filings of 709 S&P 500 issuers (2014-06 to 2026-11),
all read; 28,064 have a same-form filing a year earlier. The feature
covers 95-99% of member-days (the risk-factor section 63-70%). Numbers:
`results/phase17/fdev.json`; daily returns: `fdev_daily.csv`; coverage:
`filings_coverage.json`. n = 1,809 trials.

| book, 2017-2026 | CAGR | Sharpe | max DD | FF5+MOM alpha (t) | DSR |
|---|---|---|---|---|---|
| QV50p (rebuilt; reproduces phase 13 to 4.7e-11) | +14.1% | 0.68 | −34.8% | +0.3% (+0.2) | 0.24 |
| **QV50p_LP** (minus the 20% most-changed filers) | **+13.0%** | 0.62 | −35.2% | −0.6% (−0.4) | 0.19 |
| LP50 (50% SPY + the 20 least-changed filers) | +11.8% | 0.56 | −40.8% | −1.7% (−1.3) | 0.14 |
| SPY | +14.3% | 0.70 | −33.8% | | |

| year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|---|---|
| QV50p | +23.8% | −6.5% | +34.0% | +13.3% | +35.2% | −16.5% | +24.6% | +19.5% | +13.6% | +8.6% |
| QV50p_LP | +21.4% | **−1.2%** | +31.4% | +9.5% | +33.2% | −17.6% | +21.5% | +15.4% | **+16.0%** | +7.4% |

\*to 2026-11-23.

| feature (sign) | months | mean monthly IC | t |
|---|---|---|---|
| **sim_doc** (+, the predeclared signal) | 117 | +0.003 | +0.43 |
| sim_rf (+, risk-factor section only) | 117 | +0.022 | +3.15 |
| d_neg (−) | 117 | −0.002 | −0.31 |
| d_unc (−) | 117 | −0.003 | −0.66 |
| size_chg (−) | 117 | −0.008 | −1.44 |

- **Verdict (predeclared rule): killed.** QV50p_LP loses on CAGR and
  Sharpe and wins only 2018 and 2025. The whole-document change score has
  no predictive power among S&P 500 names (IC +0.003, t 0.4). This
  agrees with phase 11's embedding version: the paper's effect lives in
  small caps and long-short books. No live feature is built.
- **One lead, not a result.** Risk-factor-section similarity (sim_rf) has
  an IC of +0.022, t 3.15. Treat it with care. It was one of five
  features, on a 2017-2026 window the repo has looked at many times, and
  it covers only two thirds of member-days. A 0.02 IC is also small for a
  20-name long-only sleeve (LP50 on the whole-document score lost 2.1
  points a year). It earns a new, predeclared test on **future** filings
  only. It does not earn a place in the bot.
- **The LLM was not used,** on purpose: no free bulk route, and an open
  model trained on later text knows how these companies did (look-ahead).
  The rules version is the honest test, and it failed.

## Results 5: paper day trading (run [47228108312](https://github.com/Riyu-D1/quant-research/actions/runs/47228108312))

2019-01-02 to 2026-11-23, 1-minute SIP bars (about 2 million a year),
SPY, QQQ and the 18 most-traded S&P 500 members of the year before.
Record only. Numbers: `results/phase17/daytrade.json`; account returns:
`daytrade_daily.csv`; every trade: artifact `phase17-daytrade-trades`.
n = 1,784 trials.

| setup | trades | gross / trade | net / trade | net at 5 bp slippage | day-clustered t (net) | net > 0 in | account CAGR | Sharpe | max DD | passes? |
|---|---|---|---|---|---|---|---|---|---|---|
| ORB30 (opening-range breakout) | 21,912 | +0.024% | −0.022% | −0.102% | −8.8 | 3 of 8 years | −3.4% | −0.66 | −29.7% | **no** |
| VWAP_RC (VWAP reclaim) | 27,016 | +0.001% | −0.046% | −0.126% | −10.7 | 0 of 8 | −7.5% | −5.98 | −46.1% | **no** |
| IMOM (last-half-hour momentum, SPY / QQQ) | 2,241 | −0.003% | −0.046% | −0.126% | −5.0 | 1 of 8 | −6.4% | −2.56 | −44.2% | **no** |
| SPY, buy and hold | | | | | | | **+16.3%** | 0.75 | −33.8% | |
| BIL (T-bills) | | | | | | | +2.7% | | | |

- **No edge, as expected.** Before costs the three setups make about
  zero per trade. The round trip costs about 4.5 bps even at the tight
  1-bp slippage assumption, and that is the whole loss. At the repo's
  standard 5 bps a side they lose 13-19% a year.
- **ORB's small gross gain is the market, not skill.** Weighted by trade
  it makes +2.4 bps before costs. That comes from a few broad rally days,
  when many names break out at once (on 2025-04-09, 20 breakouts gained
  up to +17%). Weighted by day, the predeclared test, it loses 12 bps
  before costs. On most days the few breakouts fail.
- **The published intraday-momentum effect (IMOM) is gone after
  2020.** Its only positive year was 2020, the most volatile one. That
  fits the paper, which found it strongest on volatile days.
- **Data note.** FB was picked for 2022 but became META in June 2022, so
  its slot sat idle for the second half of that year (idle cash earns 0
  in this test). This cannot turn any result positive.
- **Verdict:** day trading these setups does not work here, after
  realistic costs. The live recorder stays **off**. Switching it on costs
  nothing and would only confirm this on new days.

## 4. Memory that forgets (built, not an experiment)

| | what | rule |
|---|---|---|
| short-term | `flags`, `actions`, `outcomes`, `marks`, `daytrade` in `results/meta/memory/` | A flag expires (with its actions, outcomes and marks) once it is older than the cut: the Monday of the week 180 days ago. While the memory is over 50 MB the 180 days halves, never below 30. |
| long-term | `lessons`, `trust_log`, `prune_log` | Lessons: per week and (source, extractor or setup, category or symbol, horizon, side, acted): count, sum, sum of squares, hits, first and last date. Trust log: each change of a category's trust. Prune log: each prune. Deleted only in a size emergency (still over the cap at 30 days); then the oldest weeks go first, it is logged, and the run fails. |
| exact | `eventflags.trust_now` reads both tiers | A test checks trust is identical before and after pruning, and after a crash at either prune step. An expired flag can never be added back. |
| loud | `Memory.verify` | Every collect run checks memory still holds every row `state.json` recorded and fails if not. |
| where it runs | `meta_bot.py collect` (daily 10:40 UTC) | Never inside a trading tick. |
| VAULT (Engram) | `memory.export_markdown`, `memory.vault_dir` | Engram is a local Markdown knowledge base (TypeScript, MCP). The adapter is one function that writes the lessons as a Markdown note it can index. Off by default. The bot never reads it, so it never depends on it. |

## What cannot be tested yet

- **The LLM reading filings.** No free bulk LLM, and an open model knows
  the past. It could only be tested forward, and the rules version it
  would refine has no edge.
- **sim_rf on fresh data.** The one lead (risk-factor changes) needs
  filings that nobody has scored: from 2026-12 on.
- **The day-trading setups on new days, with real fills.** Minute bars
  are not quotes: the real spread and queue position are unknown. The
  record-only recorder (`daytrade.enabled`) would log new days, but
  cannot fix this. Every cost assumption here is on the cheap side.
- **The risk-off switch in a slow bear market** like 2000-02 or 2008.
  Only the FF market covers those; the current books start in 2017.
- **Memory under real load.** Pruning is tested on synthetic tables. It
  runs for the first time live 180 days after event flags are switched on.

## Risks

- **No behaviour change on merge.** `daytrade.enabled: false`,
  `meta_events.yaml` mode stays `"off"`. Memory pruning runs only in the
  daily `collect` job and only if `results/meta/memory/` exists. It
  cannot change a trust value (tests check this, including after a
  crash).
- **State branch.** `state.json` now records memory row counts under
  `memory.rows` (phase 16's `events.rows` was never written live). A
  collect run fails loudly if memory lost rows, or after a size
  emergency. The `meta-state` tree still carries ~370 MB of master files
  copied in before PR #22. Out of scope here; worth a separate clean-up
  by Riyansh.
- **Run-to-run nondeterminism (found here).** The first fdev attempt
  rebuilt QV50p 1.25e-4 (0.0125 points) away from the phase-13 record in
  some year; the identical rerun reproduced it to 4.7e-11 (amendment 1).
  Same code, inputs and lock file, so something in the shared pipeline
  can flip a marginal trade between runs. It is far too small to change
  any verdict, and it may explain phase 16's unexplained B50p gap.
- **Free sources change.** SEC, Alpaca and Ken French all worked. FB → META
  (2022) shows a renamed ticker can drop out of a minute-bar pull.
- **The day-trade recorder, if switched on,** adds one Alpaca minute-bar
  pull (about 20 symbols × 7 days) and 63 days of daily bars once a year
  to the 10:40 UTC collect job. It never trades.

## The honest answer

**Can this realistically beat ~8% a year?** Probably yes, but only
because the market itself usually does. The US market returned about
9.6% a year from 1928 to 2026 and 14% a year from 2017, before fees. A
cheap SPY holding captures that with no skill at all, though with
drawdowns of 34% (2020), 55% (2008) and 84% (1929-32) along the way.
Beating the *market* after costs is a different question. After 17
phases and 1,809 counted trials, nothing in this repo does it reliably:
- quality/value, momentum, ML, LLM text, news flags, filing changes,
  trend switches and day trading have all failed honest out-of-sample
  tests;
- the best books (QV50p, META) roughly match SPY, and the extra work
  mostly buys a slightly different ride, not more return.

The levers that raise *expected* return above the market's (leverage,
concentration in riskier assets) are ruled out here or add risk faster
than return. What does work is boring: low costs, staying invested, and
choosing how much drawdown you can live with. The risk-off switch is the
honest tool for that last one. On the market it gave up 0.1-0.9 points a
year to make the worst fall a fifth (1929-32) to two fifths (2008)
smaller; on the current books since 2017 it cost about 3.

## What was run (Actions only)

| run | what |
|---|---|
| [47222899722](https://github.com/Riyu-D1/quant-research/actions/runs/47222899722) | `[p17:filings]`: 3 SEC shards (~95 min each, 0 errors) + merge → artifact `phase17-filings` |
| [47222959429](https://github.com/Riyu-D1/quant-research/actions/runs/47222959429) | `[p17:minute]`: about 2 million 1-minute bars a year, 2019-2026 → artifact `phase17-minute` |
| [47223088441](https://github.com/Riyu-D1/quant-research/actions/runs/47223088441) | `[p17:trend]`: **the one risk-off switch test** |
| [47228108312](https://github.com/Riyu-D1/quant-research/actions/runs/47228108312) | `[p17:daytrade]`: **the one day-trading test** |
| [47239605537](https://github.com/Riyu-D1/quant-research/actions/runs/47239605537), [47240081645](https://github.com/Riyu-D1/quant-research/actions/runs/47240081645) | `[p17:check]`: filing coverage, PIT-checked targets, minute coverage; no returns (the second is a duplicate from a push GitHub delivered late) |
| [47241658143](https://github.com/Riyu-D1/quant-research/actions/runs/47241658143) | `[p17:fdev]` attempt: stopped at the QV50p reproduction gate, before any filing book (amendment 1) |
| [47242976112](https://github.com/Riyu-D1/quant-research/actions/runs/47242976112) | `[p17:fdev]`: **the one filing-reader test** |

## Declaration (committed before any phase-17 return is scored)

- **Spec:** `configs/experiments/phase17_us.yaml`,
  sha256 `22cf5de7ca53a492ab6d7bcb8aa29843123bc2af48d65f4c446c648b66d37dd6`.
- **Live services:** `configs/meta_services.yaml`,
  sha256 `19de1543b1e4f711413402ed8c362f258e8c4cf8fd063390d2da628f4a28a67e`
  (`daytrade.enabled: false`).
- **Unchanged:** `configs/meta_bot.yaml` `1feb7bca…`, `configs/meta_events.yaml`
  `87013512…` (`mode: "off"`). B50, QV50, META economics and secret names untouched.
- **Trials:** n goes from 1,742 to 1,742 + 18 + 25 + 24 = 1,809.
- **Paper only.** `validated: false`, `live_trading: false`.

## Amendments

1. **2026-12-04, after fdev attempt run 47241658143.** The run stopped at
   the reproduction gate: the rebuilt QV50p differed from
   `results/phase13/dev_daily.csv` by 1.25e-4 in its worst year (tolerance
   1e-6). No filing book was built and nothing was scored or logged; the
   only numbers printed were the base book's yearly returns, which are
   already published. The gate now also prints the yearly and worst-day
   differences when it fires. The spec is **unchanged**. The rerun (run
   47242976112, same code apart from those log lines, same inputs)
   reproduced QV50p to 4.7e-11 and scored. Phase 14's dev run had also
   reproduced it exactly with the same artifacts, so the first attempt's
   gap is run-to-run nondeterminism in the shared pipeline (see Risks),
   not a different book.
