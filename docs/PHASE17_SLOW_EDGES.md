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

Results are in the sections below, filled in after each run.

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

## 4. Memory that forgets (built, not an experiment)

| | what | rule |
|---|---|---|
| short-term | `flags`, `actions`, `outcomes`, `marks`, `daytrade` in `results/meta/memory/` | A flag expires (with its actions, outcomes and marks) once it is older than the cut: the Monday of the week 180 days ago. While the memory is over 50 MB the 180 days halves, never below 30. |
| long-term | `lessons`, `trust_log`, `prune_log` | Lessons: per week and (source, extractor or setup, category or symbol, horizon, side, acted): count, sum, sum of squares, hits, first and last date. Trust log: each change of a category's trust. Prune log: each prune. Deleted only in a size emergency (still over the cap at 30 days); then the oldest weeks go first, it is logged, and the run fails. |
| exact | `eventflags.trust_now` reads both tiers | A test checks trust is identical before and after pruning, and after a crash at either prune step. An expired flag can never be added back. |
| loud | `Memory.verify` | Every collect run checks memory still holds every row `state.json` recorded and fails if not. |
| where it runs | `meta_bot.py collect` (daily 10:40 UTC) | Never inside a trading tick. |
| VAULT (Engram) | `memory.export_markdown`, `memory.vault_dir` | Engram is a local Markdown knowledge base (TypeScript, MCP). The adapter is one function that writes the lessons as a Markdown note it can index. Off by default. The bot never reads it, so it never depends on it. |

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

None yet.
