# Phase 19: an edge where big money cannot go?

> Status: **done. No edge found.** Everything under "Declaration" and "The
> predeclared tests" was committed before any phase-19 score; the results
> were filled in after the once-only runs (sec, bars, text, check, dev,
> dev2 after amendment 3, holdout). Three amendments are listed at the end;
> the third was triggered by a result and is counted.

## In plain English

**The question.** Eighteen phases showed that liquid large-cap and ETF
strategies are priced in: nothing beats SPY after costs (1,866 counted
trials). Our one structural advantage is being small. A $25,000 book can
trade stocks that funds cannot (a $1,250 position is under 1% of the daily
dollar volume of thousands of small and micro caps), and free filings on
those under-covered names can be read by rules for free. **Does that
smallness buy a real, after-cost edge?**

**What "an edge" means here (fixed before any test).** A book passes only
if, after realistic small-cap costs, out of sample:

1. its **information ratio vs SPY is above 0.3** on 2017-2023 (dev),
2. its **worst fall is no worse than SPY's**,
3. its **deflated Sharpe is positive**: its Sharpe beats the best Sharpe
   that luck alone would give after the running trial count (n ≈ 1,877 at
   dev); phase 18's stricter DSR ≥ 0.95 is reported too,
4. for any literature effect (all of them here), it **still beats its
   costs after a 58% publication haircut** of its gross return over SPY
   (McLean & Pontiff 2016),
5. event books also **beat the 95th percentile of their own placebo**
   (the same slots, days and costs on random eligible small caps), so
   small-cap exposure alone cannot pass, and
6. the IR stays **above 0 with every stock cost doubled**;

and then, on a **held-out 2024-2026 window looked at once**, IR above 0
with a drawdown no worse than SPY's. A pass earns only a record-only
shadow book and a 12-month forward-paper plan. Nothing trades real money.

**What the tests found (summary; details below).**

| question | answer (after realistic small-cap costs, out of sample) | verdict |
|---|---|---|
| Do filing events on under-covered small caps (insider buys, going-concern language dropped, 10-K "non-changers", earnings drift) beat SPY? | No. Even **before costs** the event books trail SPY (gross CAGR 0.7-11.7% vs SPY 13.1% on 2017-2023); after 1.7-5.7% a year of spreads, slippage and impact they make −4.4% to +7.6% with 45-78% drawdowns. Event studies: 63-day return vs SPY within ±0.7% gross for every type except going-concern-dropped (−7.8%, t −1.9) | **No edge** |
| Does being small help at all? | It mostly *costs*: random eligible small caps in the same slots (the placebo) have a median Sharpe of 0.04-0.12; IWM made 7.2% vs SPY 13.1% on dev. Small caps were the wrong side of the market for this decade | A headwind, not an edge |
| Structural flows (S&P 500 deletions, December tax-loss losers into January, turn of the month)? | TAXLOSS was the one book that looked alive on dev (+23.3%/yr, IR +0.54, beat its placebo and the haircut, survived 2x costs) but **failed the drawdown and deflated-Sharpe parts** (−43.8% vs SPY −33.8%; DSR 0.44) and **lost on the holdout** (IR −0.29). Deletions and turn of the month: nothing | **No edge** |
| The first dev run's best result? | A **data artefact**: broken adjustment factors in the free price feed made "12-month losers" that "rebounded" 10^3-10^6x. Found, repaired, counted (amendment 3) | The honesty harness worked |
| Who wins the fair benchmark table (2019-2026, same costs)? | Among books with a real record: **SPY** (Sharpe 0.74) ties our JAN_ROT rotation; QV50p 0.71, QUAL 0.71, the multi-asset rules ~0.70 with about 40% less drawdown; AIEQ 0.44, GEM 0.39, ARKK 0.35 (−81%). TAXLOSS tops the Sharpe column (0.85) on a window that includes the dev years it was chosen on, with a −44% fall | Nothing beats holding SPY cheaply |
| LLM layer? | Not testable on history (look-ahead). `llm_shadow` is now **on**, local model only, record-only, so a post-cutoff record starts | Untestable yet |
| Forward clock? | **SPY10** and **RO_DIV** shadow books switched on (record-only); scorecard + API show them as UNVALIDATED forward paper with a 12-month gate | Started |

**Expectation, stated before the tests.** Probably nothing passes. The
published small-cap effects are real in long-short, equal-weighted, gross
studies; after half-spreads of 0.2-1.5% a side, a long-only book keeps
little. The most recent microcap insider study (Zhao 2026) finds the
reaction is mostly on the first day, which a next-close rule cannot
collect, and a calendar-time portfolio that skips day one "earns no
significant alpha". A null result is a result; a fake edge is the only
failure.

## What was looked at first

| source | what it says | how it is used |
|---|---|---|
| Phase 18 (`docs/PHASE18_EDGE_HUNT.md`) | One harness, one cost model; nothing beats SPY; only drawdown dials | Same harness (`leaderboard.simulate`), extended for costs that vary by name and day and for delistings |
| Phase 16 (`docs/PHASE16_EVENT_MONITOR.md`) | S&P 500 flags (8-K, Form 4, news): no edge after a 0.26% round trip | Stream 1 asks the same question where coverage is thin |
| Phase 17 (`docs/PHASE17_SLOW_EDGES.md`) | "Lazy Prices" filing change killed in large caps (IC t ≤ 2) | Re-tested in small caps (where the paper's effect is strongest) |
| `docs/PRODUCT_COMPLIANCE.md`, `PRODUCT_MONETISATION.md` | Read-only, unvalidated, no signals, disclaimer | Stream 6 keeps the same rules |
| Research input (`PHASE18_RESEARCH_INPUT.md`) | Bar, rivals, LLM-agent claims | Only figures re-checked against the papers are used |

**Papers read for stream 4 (free full text; claims checked in the paper
itself):**

| paper | claim checked | used as |
|---|---|---|
| Zhao (2026), *Insider Purchases Far Below the 52-Week High*, arXiv 2602.06198v2 | Microcap ($30-500M) code-P purchases 2018-2024: first-day abnormal return 4.13% in the quintile farthest below the 52-week high vs 0.86% nearest; "the reaction runs for two to three sessions"; calendar-time alpha 2.10%/month falls to 0.68% (t 1.78) when day one is skipped; Corwin-Schultz spread median 1.33%; "at realistic microcap execution costs ... economically marginal" | **Idea N1 (INS_52L)**, tested once; its own evidence predicts no tradeable drift for us. Also calibrates the cost buckets |
| Martineau (2022), *Rest in Peace Post-Earnings Announcement Drift*, Critical Finance Review | "For large stocks, PEAD have been non-existent since 2006 but has only disappeared recently for microcap stocks" | Expectation for the PEAD control (PEAD_S) |
| Lopez-Lira & Tang (2023/2025), arXiv 2304.07619v6 | GPT-4 scores on post-cutoff headlines "predict the subsequent drift, especially for small stocks and negative news"; "strategy returns decline as LLM adoption rises" | Why the LLM layer would target small caps; **not testable on history** without look-ahead (shadow only) |
| Glasserman & Lin (2023), arXiv 2309.17322 | Two biases in LLM backtests: look-ahead and a "distraction effect"; anonymising company names helps | Design of the post-cutoff LLM harness (below) |
| Li, Kim, Cucuringu & Ma (2025), *FINSABER*, arXiv 2505.07078v6 | Over two decades and 100+ symbols, "previously reported LLM advantages deteriorate significantly"; LLM strategies are "overly conservative in bull markets ... and overly aggressive in bear markets" | Stream 3 third-party table; harness design |
| Li et al. (2025), *Profit Mirage*, arXiv 2510.07920 | Re-run after the GPT-4o cutoff, Sharpe decays 51.48% (QuantAgent) to 62.23% (FinCON); total return decays 50.18% (TradingAgents) to 71.85% (FinMem) | Stream 3 third-party table |

Two other candidate ideas were dropped before any test: Beneish &
Markarian's "credible insider purchases" (SSRN only; the full text could
not be read for free here, so the claim could not be checked) and the
neural-embedding "non-changers + momentum" portfolio of Lombardo et al.
(the postprint was not retrievable). Only one stream-4 idea therefore
qualifies (the prompt allowed at most two).

## Data: what is free and allowed (checked 2026-12-04)

- **SEC.** `www.sec.gov` robots.txt allows `/Archives/edgar/data` and the
  DERA bulk files; `data.sec.gov` has no robots.txt (404). **EDGAR
  full-text search (`efts.sec.gov`) answers robots.txt with 403, so it is
  treated as disallowed** (the repo rule for GlobeNewswire / Business
  Wire). Text features therefore come from the 10-K documents themselves,
  and guidance-language changes in 8-K press releases (100,000+ exhibits,
  only reachable one by one) are **not tested** this phase. Fair access:
  a declared User-Agent and ≤ 8-9 requests/s.
- **Insider trades** from the DERA Form 3/4/5 quarterly sets (2015 Q1
  onward; the newest published quarter ends the events). They give the
  filing date but no acceptance time, so an insider event is decided at
  the close of the session **after** the filing date.
- **8-K items with acceptance times** (UTC) and the 10-K list from
  `data.sec.gov/submissions`; **shares outstanding** from the XBRL
  `companyconcept` (dei cover-page shares, known from their `filed` date).
- **Prices.** Alpaca SIP daily bars (2016-01 onward; delisted names
  included; `asof` pins the company behind a recycled ticker). Small and
  micro caps are SEC issuers, not tickers: each issuer's bars are joined
  over its Form 4 symbol spells, so a ticker change keeps one history and
  a recycled ticker never joins two companies. ETFs: SPY, IWM, IJR, BIL,
  AGG, EFA, EEM, IEF, TLT, GLD, DBC, VNQ, MTUM, QUAL, VLUE, USMV, ARKK, AIEQ.
- **No free point-in-time Russell membership** exists, so Russell
  reconstitution is not testable; S&P 500 membership is the phase-11 table.

## The predeclared tests

Spec: `configs/experiments/phase19_us.yaml`. Each scoring stage runs once
on Actions and refuses a second run.

**Universe (point in time, at each close t).** Market cap $30M-$2B
(dei shares filed before t, ≤ 400 days old, times a split-consistent
price), raw close ≥ $1, ADV20 (median dollar volume of 20 sessions) ≥
$100k, ≥ 126 sessions of history, not an S&P 500 member on t, not a blank
check (SIC 6770 / "acquisition corp" names).

**Costs (realistic small-cap model).** Per side, by name and day, from the
liquidity known the session before: half-spread by ADV20 bucket (≥ $50M:
3 bps; $10-50M: 8; $2-10M: 20; $0.5-2M: 45; $0.1-0.5M: 90; below: 150
and no new buys) + 10 bps slippage + square-root impact (σ_daily ×
√(position / ADV20)); sells also pay 0.3 bps. Capital $25,000 in 20
slots of 5%; **a position may not exceed 1% of ADV20**; a capped weight
below the 2% band is skipped. ETFs keep phase 18's 1-2 bps + 5 bps. A
held name whose bars end exits at its last close × (1 − 30%) if its last
price was under $3 or it filed 8-K item 1.03 / 3.01 in the prior year
(Shumway 1997), else at 0. Decisions at close t trade at close t+1.

**Books (all long-only, unlevered; empty slots hold SPY):**

| stream | book | rule | source |
|---|---|---|---|
| 1 | INS_BUY | open-market purchases (Form 4 code P) by directors / officers ≥ $25k per issuer-day; hold 63 sessions | Lakonishok & Lee 2001; Jeng, Metrick & Zeckhauser 2003 |
| 4 (N1) | INS_52L | INS_BUY events in the farthest-below-the-52-week-high fifth of the past year's events | Zhao 2026 |
| 1 (control) | PEAD_S | 8-K item 2.02: earnings-reaction return (day −1 to +1 vs SPY) in the top 10% of the past year's; decided the day after the announcement | Brandt et al. 2008; Martineau 2022 |
| 1 | GC_GONE | the 10-K drops the auditor's going-concern sentence the prior 10-K had (rule below) | going-concern withdrawals |
| 1 | LAZY_S | 10-K word-count similarity to the prior 10-K in the top 20% of the past year's ("non-changers") | Cohen, Malloy & Nguyen 2020 |
| 1 | EV_ALL | INS_BUY + PEAD_S + GC_GONE + LAZY_S in one 20-slot book | — |
| 1 | WF_EV | walk-forward: each January, only the event types whose past events beat SPY net of costs with t > 2 | — |
| 2 | IDX_DEL | names deleted from the S&P 500, bought the session after the exit; no cap bounds | Chen, Noronha & Singal 2004 |
| 2 | TAXLOSS | mid-December: the 20 eligible names with the worst 12-month return, held to the end of January | Reinganum 1983; Roll 1983 |
| 2 | JAN_ROT | IWM from mid-December to the end of January, else SPY | Keim 1983 |
| 2 | TOM_ROT | IWM over the turn of the month (day −1 to +3), else SPY | Lakonishok & Smidt 1988 |

Going-concern rule: a 10-K "has GC" when a sentence says "raise(s)
substantial doubt about (the company's | its | our) ability to continue as
a going concern" not preceded by could / may / might / would, or "there is
substantial doubt about ...", and does not say "alleviated". Events are
known from the first close after the EDGAR acceptance time.

**Controls and benchmarks (not trials):** SPY, IWM, IJR, 60/40
(SPY/AGG), the SPY 200-day rule, QV50p and B50p (committed records), and
50 placebos per event book.

**Windows.** Books start in cash on 2016-12-01. **Dev = 2017-01-03 ..
2023-12-29** (the dev stage drops every day from 2024-01-02 before any
signal is built). **Holdout = 2024-01-02 .. 2026-11-30**, once, after dev
is committed. **Benchmark window = 2019-01-02 .. 2026-11-23** (META's
first day to the committed books' last; phase 18's era B).

**Stream 3, the field on one table** (holdout stage): the 11 phase-19
books; ETF holds SPY, IWM, IJR, MTUM, QUAL, VLUE, USMV, ARKK, AIEQ; GEM
(Antonacci dual momentum: the better of SPY / EFA by 12-month return if it
beats T-bills, else AGG; a trial); and the phase-18 books R6040, R200,
RGTAA, RMOM, RTIDX, TSM, VOTE, RO_DIV, VM_VT, B50p, QV50p, META from their
committed after-cost records. Public LLM agents are **quoted from their
papers, not rerun**.

**Stream 5, the forward clock (configuration, not a trial).** Record-only
shadow books for the best phase-17/18 candidates: **SPY10** (SPY while
above its 10-month average, else T-bills; the "one-line" SPY trend rule)
and **RO_DIV**. `llm_shadow` is switched on only if it can make no paid
call and place no order (local llama.cpp only; enforced in code).

**Trials:** dev 11, holdout 11, benchmark 12 (the 11 books again on the
benchmark window, a re-view, + GEM). n goes from 1,866 to **1,900**
(1,911 after amendment 3's dev2).

## Results

### Data (runs below; no returns)

| stage | what came back |
|---|---|
| sec | 47 Form 345 quarters (2015 Q1 .. 2026 Q3; 2026 Q4 not yet published), 339,066 purchase lines, 15,430 issuer-symbol spells, 12,101 issuers, 788,192 8-Ks, 66,261 10-Ks, dei shares for 9,425 issuers; 25,673 SEC requests, 0 errors |
| bars | 9,797 issuers with bars (2016-01-04 .. 2026-12-03), **4,039 of them stop before the end** (delisted, merged, or gone dark): the universe includes the dead; all 18 ETFs (AIEQ from 2017-10-18) |
| text | 38,266 10-Ks of the 5,133 ever-eligible issuers (6 shards, 0 errors); 33,222 with a prior-year pair; 4,312 carry the going-concern sentence; 942 drop it |
| check | ~1,600-1,850 eligible small / micro caps per day; median half-spread 20 bps (90th pct 90 bps); 2,276 segment ends, 936 at −30% after amendment 2; events INS_BUY 23,437, INS_52L 4,667, PEAD_S 7,101, GC_GONE 443, LAZY_S 3,353, IDX_DEL 158; **every event decided strictly after its information** (PIT check); text covers 93% of eligible issuers |

### Dev v1 (as predeclared; contaminated, kept and counted)

n = 1,877. TAXLOSS +25.0%/yr (IR +0.62, Sharpe 0.91, max DD −42.0%);
every event book negative IR (INS_BUY +5.3%, EV_ALL −2.7%). The audit that
followed (amendment 3) traced TAXLOSS's +88% years to broken adjustment
factors. Full table: `results/phase19/tables.md` ("dev").

### Dev v2 (amendment 3: repaired prices), 2017-01-03 .. 2023-12-29, n = 1,888

| book | CAGR | vol | Sharpe | max DD | IR vs SPY | cost / yr | gross CAGR | DSR |
|---|---|---|---|---|---|---|---|---|
| **SPY** | **+13.1%** | 18.7% | 0.67 | −33.8% | — | 0.02% | | |
| IWM | +7.2% | 23.8% | 0.34 | −41.3% | −0.37 | 0.02% | | |
| IJR | +8.2% | 23.9% | 0.38 | −44.4% | −0.26 | 0.02% | | |
| R6040 (SPY/AGG) | +8.7% | 11.6% | 0.64 | −21.5% | −0.67 | 0.03% | | |
| R200 | +9.1% | 12.0% | 0.65 | −24.4% | −0.33 | 0.84% | | |
| QV50p (record) | +13.9% | 19.9% | 0.68 | −34.8% | +0.17 | — | | |
| B50p (record) | +9.4% | 21.0% | 0.46 | −41.6% | −0.31 | — | | |
| INS_BUY | +2.6% | 30.6% | 0.19 | −62.9% | −0.30 | 5.16% | +8.0% | 0.03 |
| INS_52L (idea N1) | −0.6% | 41.1% | 0.15 | −77.6% | −0.19 | 5.68% | +5.2% | 0.02 |
| PEAD_S | +1.5% | 33.0% | 0.16 | −63.1% | −0.30 | 4.92% | +6.6% | 0.02 |
| GC_GONE | +5.4% | 26.0% | 0.27 | −43.8% | −0.33 | 1.69% | +7.2% | 0.05 |
| LAZY_S | +7.6% | 23.0% | 0.37 | −45.1% | −0.31 | 3.77% | +11.7% | 0.08 |
| EV_ALL | −4.4% | 31.9% | −0.03 | −66.9% | −0.56 | 5.16% | +0.7% | 0.01 |
| WF_EV (all SPY from 2018) | +11.1% | 19.6% | 0.55 | −33.8% | −0.28 | 0.85% | +12.0% | 0.17 |
| IDX_DEL | +12.2% | 20.4% | 0.59 | −37.8% | −0.09 | 0.32% | +12.5% | 0.20 |
| **TAXLOSS** | **+23.3%** | 26.9% | **0.86** | −43.8% | **+0.54** | 1.62% | +25.4% | 0.44 |
| JAN_ROT | +13.7% | 19.2% | 0.68 | −33.9% | +0.15 | 0.25% | +13.9% | 0.27 |
| TOM_ROT | +7.5% | 19.6% | 0.39 | −35.8% | −0.90 | 2.96% | +10.8% | 0.08 |

Pass parts (dev2): **no book passes.** TAXLOSS passes IR, haircut, 2x
costs and placebo (Sharpe 0.86 vs its placebo's 95th percentile 0.83) but
fails the drawdown (−43.8% vs −33.8%) and the deflated Sharpe (0.86 vs
the 0.91 luck would give after 1,888 trials). JAN_ROT passes haircut and
2x costs only; LAZY_S beats its placebo only. Placebo Sharpe (median / 95th
percentile): INS_BUY 0.05 / 0.29, INS_52L 0.05 / 0.29, PEAD_S 0.04 / 0.28,
GC_GONE 0.42 / 0.62, LAZY_S 0.12 / 0.34, EV_ALL 0.05 / 0.34, IDX_DEL 0.55 /
0.65, TAXLOSS 0.71 / 0.83. The walk-forward pick found no event type with
a positive net 63-day return at t > 2 in any year from 2018, so WF_EV held
SPY.

**Event studies (dev2; 63 sessions from the next close, vs SPY):**

| events | n | gross | t | net of round trip | t | round trip | hit (net) |
|---|---|---|---|---|---|---|---|
| INS_BUY | 17,020 | −0.33% | −0.3 | −1.66% | −1.4 | 1.29% | 41% |
| INS_52L | 3,538 | +0.14% | 0.0 | −1.19% | −0.4 | 1.25% | 42% |
| PEAD_S | 4,701 | −0.64% | −0.4 | −1.80% | −1.2 | 1.19% | 42% |
| GC_GONE | 323 | −7.82% | −1.9 | −9.30% | −2.3 | 1.28% | 31% |
| LAZY_S | 2,356 | +0.18% | 0.1 | −1.14% | −0.8 | 1.25% | 35% |
| IDX_DEL | 103 | +0.35% | 0.1 | +0.05% | 0.0 | 0.30% | 41% |

Over 2017-2026 (holdout stage) the picture is the same: gross within
±0.5% for every type but GC_GONE (−3.5%) and LAZY_S (+1.5%, t 0.6; net
+0.2%).

### Holdout, 2024-01-02 .. 2026-11-30 (looked at once, judged on dev2), n = 1,899

| book | CAGR | Sharpe | max DD | IR vs SPY |
|---|---|---|---|---|
| **SPY** | **+17.4%** | **0.81** | −18.8% | — |
| IWM | +12.4% | 0.46 | −27.5% | −0.28 |
| QV50p / B50p (records) | +14.5% / +19.0% | 0.70 / 0.78 | −17.6% / −25.3% | −0.35 / +0.22 |
| INS_BUY | −8.0% | −0.34 | −34.3% | −1.09 |
| INS_52L | +16.4% | 0.48 | −28.1% | +0.15 |
| PEAD_S | −6.3% | −0.19 | −46.2% | −0.80 |
| GC_GONE | +11.8% | 0.41 | −26.9% | −0.24 |
| LAZY_S | +20.9% | 0.69 | −32.7% | +0.23 |
| EV_ALL | +4.5% | 0.16 | −39.1% | −0.32 |
| IDX_DEL | +16.9% | 0.77 | −20.9% | −0.06 |
| TAXLOSS | +11.4% | 0.41 | −21.5% | −0.29 |
| JAN_ROT | +14.8% | 0.65 | −20.0% | −0.58 |
| TOM_ROT | +8.5% | 0.31 | −22.0% | −1.61 |

**Edge: none** (no book passed dev, so none could pass). LAZY_S and
INS_52L show a positive holdout IR with a deeper fall than SPY's; both
failed dev badly, so this is the noise a 3-year window gives.

**What drove TAXLOSS (diagnostic only, `holdout.json` `taxloss_diag`).**
The December picks' window return (trade close to the February exit),
mean / median across the 20 names, vs IWM: 2018-19 +15.9% / +9.4% vs
+9.0%; 2019-20 +17.2% / +13.6% vs −1.4%; **2020-21 +49.7% / +21.9%** vs
+8.6% (one name +381%); 2021-22 −20.6% / −25.0% vs −4.6%; **2022-23
+30.0% / +21.3%** vs +11.5%; 2023-24 +10.3% / −1.0% vs −0.5% (most of it in
late December, given back in January); 2024-25 +0.6% / −10.8%; 2025-26
−4.8% / −5.8% vs +4.9%. The repaired data show real January rebounds in
two strong small-cap years (2021, 2023), concentrated in a few names,
with the median pick much weaker than the mean, and nothing since. That
is the classic January effect with its documented decay (McLean & Pontiff),
not a dependable edge, and its −44% fall alone fails the bar.

## Stream 3: the field on one table (2019-01-02 .. 2026-11-23, after costs)

One harness, same dates, same cost model; ETFs and the rebuilt GEM are run
here, the phase-18 books and B50p / QV50p / META are their committed
after-cost records. Sorted by Sharpe.

| book | CAGR | Sharpe | max DD | IR vs SPY | note |
|---|---|---|---|---|---|
| TAXLOSS | +24.7% | 0.85 | −43.8% | +0.46 | ours; this window contains the dev years it was judged on; failed the holdout |
| **SPY** | **+16.1%** | **0.74** | −33.8% | — | the bar |
| JAN_ROT | +16.3% | 0.74 | −33.9% | +0.08 | ours |
| QV50p (p18 record) | +15.7% | 0.71 | −34.8% | −0.06 | ours |
| RMOM (p18) | +11.8% | 0.71 | −20.2% | −0.27 | rival rebuilt (Composer-style rotation) |
| QUAL | +15.5% | 0.71 | −34.1% | −0.10 | factor ETF |
| META (p18 record) | +14.5% | 0.71 | −31.3% | −0.51 | ours (paper bot replay) |
| VM_VT (p18) | +11.6% | 0.70 | −21.1% | −0.59 | vol-managed |
| R6040 | +10.5% | 0.68 | −21.5% | −0.78 | 60/40 |
| IDX_DEL | +15.0% | 0.65 | −37.8% | −0.11 | ours |
| VLUE | +15.1% | 0.63 | −39.5% | −0.02 | factor ETF |
| B50p (p18 record) | +14.5% | 0.61 | −37.6% | −0.10 | ours |
| R200 | +9.9% | 0.60 | −24.4% | −0.45 | SPY 200-day rule |
| RO_DIV (p18) | +9.9% | 0.57 | −26.1% | −0.41 | ours (now a shadow book) |
| VOTE (p18) | +6.1% | 0.57 | −7.3% | −0.64 | trend vote |
| MTUM | +13.9% | 0.56 | −34.1% | −0.08 | factor ETF |
| USMV | +10.4% | 0.55 | −33.1% | −0.60 | factor ETF |
| LAZY_S | +13.6% | 0.52 | −44.5% | −0.04 | ours |
| RTIDX (p18) | +5.4% | 0.48 | −9.4% | −0.69 | trend-index proxy |
| RGTAA (p18) | +6.0% | 0.48 | −9.4% | −0.66 | Faber GTAA-5 |
| TSM (p18) | +6.1% | 0.46 | −17.6% | −0.72 | 12-1 trend |
| AIEQ | +10.7% | 0.44 | −38.8% | −0.35 | public AI ETF (real fund, after fees) |
| TOM_ROT | +9.6% | 0.43 | −35.8% | −1.01 | ours |
| IJR / IWM | +10.5% / +10.4% | 0.42 / 0.42 | −42.6% / −41.2% | −0.28 / −0.30 | small-cap indexes |
| GEM | +8.2% | 0.39 | −33.8% | −0.78 | Antonacci dual momentum (rebuilt, trial) |
| ARKK | +8.6% | 0.35 | −80.9% | +0.04 | public thematic fund |
| GC_GONE | +7.8% | 0.31 | −42.5% | −0.32 | ours |
| INS_52L | +3.2% | 0.23 | −77.6% | −0.13 | ours |
| PEAD_S | +1.0% | 0.13 | −61.3% | −0.37 | ours |
| EV_ALL | −0.3% | 0.09 | −67.5% | −0.41 | ours |
| INS_BUY | −0.6% | 0.06 | −65.0% | −0.52 | ours |

**Who wins after costs and drawdown?** On return, **SPY** (16.1%); only
TAXLOSS (in-sample here, failed out of sample) and JAN_ROT (+0.2 pt, IR
+0.08) edge past it. On risk-adjusted return with a smaller fall, the
multi-asset rules (RMOM, VM_VT, 60/40) keep a Sharpe near SPY's with
about 40% less drawdown, at 4-6 points a year less return. The public
"AI" fund AIEQ made 10.7% with a −39% fall: behind SPY, behind 60/40 on
Sharpe. No published LLM agent has a comparable record to put here (next
section).

## Stream 3: public LLM-trading agents (quoted from their papers, NOT rerun)

These are the authors' own numbers or a third party's re-test, copied from
the papers (checked 2026-12-04). None is comparable to the leaderboard:
different windows, a handful of stocks, mostly before the model's
training cutoff, no common cost model. Running them here would need paid
LLM calls, which this project does not make.

| agent | claim (source) | window | caveat (source) |
|---|---|---|---|
| TradingAgents (Xiao et al., arXiv 2412.20138v7) | AAPL: cumulative return 26.62%, Sharpe 8.21, max DD 0.91%; GOOGL 24.36% / 6.39; AMZN 23.21% / 5.60 | 2024-01-01 .. 2024-03-29, three months, single stocks | Re-run after its model's release, total return decays 50.18% (Profit Mirage, arXiv 2510.07920) |
| FinMem (Yu et al., arXiv 2311.13743) | TSLA cumulative return 61.78% vs buy-and-hold −18.63% (Sharpe 2.68) | 2022-10-06 .. 2023-04-10 | Profit Mirage: total return decays 71.85% after the cutoff, "the most severe degradation"; FINSABER: advantages "deteriorate significantly" over 2004-2024 |
| FinAgent, QuantAgent, FinCON | double-digit backtest gains (their papers) | 2021-2023 | Profit Mirage: Sharpe decays 51.48% (QuantAgent) to 62.23% (FinCON) after the cutoff |
| LLM timing strategies in general (FINSABER, arXiv 2505.07078v6) | — | 2004-2024, 100+ symbols | "overly conservative in bull markets ... overly aggressive in bear markets" |

The only long, real, after-fee record of an "AI" fund that free data
covers is **AIEQ**, which is rebuilt on the leaderboard from its real ETF
prices.

## LLM benchmarking: a post-cutoff harness (design only, no paid calls)

Nothing here runs this phase; it is the plan for scoring any LLM layer
honestly later.

1. **Record first, score later.** Every proposal is written at decision
   time to an append-only ledger (`results/meta/llm_shadow.csv`, already
   on): model id, its release date, the prompt sha256, the decision
   timestamp. Scores use only rows dated after release + 30 days
   (`eval_ok`), because an open model knows the past (Profit Mirage;
   Glasserman & Lin 2023).
2. **Anonymise.** Company names and tickers are replaced by placeholders
   in the prompt (Glasserman & Lin's de-biasing), so the model reads the
   text, not its memory of the firm.
3. **Same harness as everything else.** A proposal turns into a weight
   change of a shadow sub-book scored by `leaderboard.simulate` with the
   same costs; arms: no LLM, LLM, LLM with shuffled inputs (placebo).
4. **Pass rule (fixed now).** ≥ 20 trim / veto events over ≥ 3 months for
   a first look; ≥ 12 months for any claim; the LLM arm must beat both
   the no-LLM arm and the placebo after costs, counted as trials.
5. **Free models only** (llama.cpp + Qwen2.5-7B on the runner). A newer
   free model may be added only with its release date recorded first.

## Stream 5: the forward clock (switched on, record-only)

`configs/meta_services.yaml`:

| service | state | what it records | can it trade or cost money? |
|---|---|---|---|
| `shadow_book` | **enabled**, books **SPY10** (SPY above its 10-month average, else BIL) and **RO_DIV** (phase 18) | one row per book and session in `results/meta/shadow_books.csv` on the `meta-state` branch (rewritten whole from adjusted daily bars each collect; start days in `state.json` `shadow_books`; a changed rule restarts its clock) | No. Collect job only; no order, no Alpaca write; a failure is logged in the collect summary and never stops the collect |
| `llm_shadow` | **enabled** | one local Qwen2.5-7B proposal round a day on the names META holds, gated by `quant_research.proposer`, never applied -> `results/meta/llm_shadow.csv` with the model's release date | No. `meta_bot.local_llm` refuses any host other than 127.0.0.1 and any token, so no paid call is possible; output is only logged |
| `daytrade` | off (unchanged) | — | — |

The clocks start at the first master collect after merge. The scorecard
lists each shadow book as **UNVALIDATED forward paper** with its start
date, sessions, return vs SPY over the same sessions, worst fall and the
**earliest review date (start + 12 months)**. Size: ~250 rows per book per
year (about 25 KB), far inside the memory cap. **No phase-19 candidate
cleared the dev bar, so none gets a shadow book.** (A small-cap event book
would also need a live SEC + universe pipeline the collect job does not
have; that would be built only for a candidate that passed.)

## Stream 6: the read-only API

Two new static endpoints next to the META ones (`site/api/v1/`, schemas in
`api/v1/schemas`, both in `openapi.json`), both carrying the disclaimer,
`status: "UNVALIDATED paper results, not advice"` and
`validation: {validated: false, live_trading: false, performance_claim: "none"}`:

- `leaderboard.json`: the newest after-cost research table (phase 19's
  benchmark table once committed, else phase 18's era B): book, CAGR,
  Sharpe, max DD, IR vs SPY, vol, cost per year, window, n_trials.
- `shadow-books.json`: per shadow book its rule in words, start date,
  sessions, growth of 100 and drawdown series, SPY over the same sessions,
  the 12-month gate, and freshness (fresh / stale / empty, from the last
  processed close, 96 h threshold).

No weights, holdings, quantities, buy / sell signals, order or account ids,
LLM proposals or payments. `tests/test_product_api.py` validates both
against their schemas and plants account ids, order ids, secrets, weights
and LLM trims in the inputs to prove none leaks.

## Adopted, failed, untestable

| item | status |
|---|---|
| Small-cap toolkit (`quant_research.smallcap`: PIT issuer universe, ADV-bucket costs + impact + 1%-of-ADV cap, delisting returns, price repair, slot books, placebos) and `leaderboard.simulate`'s time-varying costs | **Adopted as tooling** (no trading effect) |
| INS_BUY, INS_52L, PEAD_S, GC_GONE, LAZY_S, EV_ALL, WF_EV (stream 1 / 4) | **Failed** dev (negative IR; most trail SPY even before costs) |
| IDX_DEL, TAXLOSS, JAN_ROT, TOM_ROT (stream 2) | **Failed**; TAXLOSS failed dev on drawdown and deflated Sharpe, then lost the holdout |
| GEM (stream 3 rebuilt rival) | Benchmarked: Sharpe 0.39, behind SPY |
| SPY10, RO_DIV shadow books | **Adopted as record-only forward paper** (UNVALIDATED; earliest review 12 months after the first collect) |
| `llm_shadow` | **Switched on, record-only, local model only**; untestable until ≥ 3 months / ≥ 20 events after its start |
| API leaderboard + shadow-books endpoints | **Adopted** (read-only) |

## What cannot be tested yet

- **The LLM layer** (Lopez-Lira & Tang's small-stock effect needs an LLM
  reading news; an open model knows the past). The record starts now.
- **Guidance-language changes in 8-K press releases**: EDGAR full-text
  search is robots-blocked (403) and the exhibits are only reachable one
  by one (100,000+ documents); not run.
- **Russell reconstitution**: no free point-in-time Russell membership.
- **Insider acceptance times**: the free bulk sets carry the filing date
  only; a same-day or next-open version (where Zhao finds the reaction)
  needs per-filing headers (~300,000 requests) and still would not get
  the overnight gap.
- **Pre-2016 small caps** with delisted names: no free source.

## Risks

- **No behaviour change to any book on merge.** `configs/meta_bot.yaml`
  and `configs/meta_events.yaml` are untouched (`mode: "off"`); the two
  switched-on services are record-only and wrapped so they cannot fail the
  collect. The collect job now starts the local LLM server (cached model,
  CPU) each day, a few minutes of Actions time.
- **Free price data is dirty.** Amendment 3's repairs are conservative
  (one-day rises above ×9.5 set to 0, broken days to 0) and can only make
  long books look worse; 3,247 repaired days at 1,958 issuers. A residual
  error would most likely flatter, not hide, an edge, and none was found.
- **Delisting returns** (−30% under $3 or after a distress 8-K, else 0) are
  a model (Shumway 1997); a takeover under $3 is charged −30%.
- **The universe is Form 4 filers with SIP bars**: an issuer with no
  insider filing in 2015-2026 is missing (rare for listed companies).
- **Costs are a model**: half-spread buckets are conservative vs
  Corwin-Schultz spreads; capital is fixed at $25,000 for sizing. At 2x
  costs every event book is far worse; at zero costs they still trail SPY.
- **Amendment 3 is a second look** prompted by a dev result; it removed a
  fake result rather than created one, and is counted (+11 trials).

## Did we find an edge?

**No.** Eleven predeclared books on 5,127 point-in-time small and micro
caps (dead companies included), with realistic costs and a liquidity cap
that keeps every position under 1% of daily dollar volume, were scored on
2017-2023, re-scored once on repaired prices, then looked at once on
2024-2026. None passed. The filing events that the literature and our
"we are small" thesis pointed to (insider buys, insider buys far below the
52-week high, going-concern language dropped, 10-K non-changers, earnings
drift) are flat to negative *before* costs over a 63-day hold, and small
caps as a class trailed SPY by about 6 points a year in this decade, so a
book of them starts behind. Being small lets us trade these names; it
does not make them go up. The one structural flow that looked alive,
December's tax-loss losers bought into January, came from two strong
small-cap Januaries (2021, 2023), carried a −44% fall, failed the deflated
Sharpe after 1,888 trials and lost the holdout. The most useful finding
was negative and practical: **the first dev run's best number was a data
artefact** of the free price feed, caught by our own audit. After 19
phases and 1,911 counted trials the honest position is unchanged: the
edge here is in costs and discipline, not in prediction.

**Can this beat the benchmark?** Not on this evidence. Over 2019-2026 on
one harness, SPY (16.1%, Sharpe 0.74) beat every book with an
out-of-sample record, ours and the public ones: QV50p 15.7%, META 14.5%,
B50p 14.5%, AIEQ 10.7%, ARKK 8.6%, GEM 8.2%. A smoother ride is available
(60/40, vol-managed, RMOM: Sharpe ~0.70 with a −20% instead of −34% fall)
for 4-6 points a year less. For real money, a low-cost index fund remains
the default; the shadow books now running will say in 12 months whether a
trend rule's smaller falls are worth its cost going forward.

## What was run (Actions only)

| run | what |
|---|---|
| [47371268856](https://github.com/Riyu-D1/quant-research/actions/runs/47371268856) | `[p19:sec]`: Form 345 sets, submissions, dei shares -> artifact `phase19-sec` |
| [47405548385](https://github.com/Riyu-D1/quant-research/actions/runs/47405548385) | `[p19:bars]`: Alpaca SIP bars per issuer spell + ETFs -> `phase19-bars` |
| [47412577114](https://github.com/Riyu-D1/quant-research/actions/runs/47412577114) | `[p19:text]`: 6 shards of 10-K documents -> `phase19-text-0..5` |
| [47430220419](https://github.com/Riyu-D1/quant-research/actions/runs/47430220419), [47430729524](https://github.com/Riyu-D1/quant-research/actions/runs/47430729524), [47434825665](https://github.com/Riyu-D1/quant-research/actions/runs/47434825665) | `[p19:check]` (no returns): first run, after amendment 2, after amendment 3 |
| [47431082581](https://github.com/Riyu-D1/quant-research/actions/runs/47431082581) | `[p19:dev]`: **the one dev run** (contaminated prices; kept, counted) |
| [47435329975](https://github.com/Riyu-D1/quant-research/actions/runs/47435329975) | `[p19:dev2]`: **the one amended dev run** (repaired prices) |
| [47436729163](https://github.com/Riyu-D1/quant-research/actions/runs/47436729163) | `[p19:holdout]`: **the one holdout** + the stream-3 benchmark table |

## Declaration (committed before any phase-19 return is scored)

- **Spec:** `configs/experiments/phase19_us.yaml`,
  sha256 `c78fb321a03681cc7eadf51bcc618eb2cb09375df70a3524c468b3e926ce3991`.
- **Unchanged:** `configs/meta_bot.yaml` `1feb7bca…`,
  `configs/meta_events.yaml` `87013512…` (`mode: "off"`). B50, QV50 and
  META economics, live books and secret names untouched.
- **Paper only.** `validated: false`, `live_trading: false`.

## Amendments

1. **2026-12-04, after the sec and bars data stages, before any score
   (spec + code).** A spot check of the bars (no returns) showed SVB
   Financial's last bar at $106 on 2023-03-09 and its 8-K item 1.03
   (bankruptcy) eight days *later*: the predeclared delisting rule looked
   only *before* the last bar, so such a name would have exited at its last
   price instead of −30%. That flatters any book that holds failing small
   caps. The window now runs from 365 days before to **90 days after** the
   last bar (`costs.delist.after_days: 90`); the dev stage also drops every
   8-K accepted from the holdout start, so dev cannot read a 2024 filing.
   Chosen from the data mechanics, not from any return; it can only make
   the books look worse. Spec sha256 after the amendment:
   `c0a5d032dfc915cb8ea1a6222b3aac755c5f6cc8c3b4fe0053195da55afafbc3`.
2. **2026-12-04, after the check stage, before any score (spec + code).**
   The check (no returns) counted 2,096 delistings among the kept issuers
   and **1,924 at −30%**: far too many. Cause: a completed merger's 8-K
   carries item 3.01 (the exchange's delisting notice) together with 2.01
   / 5.01, so the rule read every takeover as a failure, a large negative
   bias on any book that holds a small cap that gets bought. Now an 8-K
   counts as distress only if it has 1.03 or 3.01 **and not** 2.01 / 5.01
   (`costs.delist.merger_items`); the price-under-$3 line is unchanged.
   Found from the check's counts, before any return; the check is rerun.
   Spec sha256 after the amendment: `82866c04a9dba8c4669b4ae9b140ad721a4f9b0df5b930383fea40862c68d682`.
3. **2026-12-04, after the dev run, before the holdout (spec + code; a
   second look, counted).** The dev run (`dev.json`, kept and counted)
   gave TAXLOSS +25%/yr (+88% in 2019, +89% in 2021, IR +0.62). That was
   too good, so the prices were audited (bars only): Alpaca's `asof` bar
   series carry **adjustment factors that jump by 10^3-10^6** after some
   corporate actions (2,544 one-day "returns" above +100%; one of +5.6
   million percent while the raw close moved −3%), plus one-day bad ticks
   (a $0.58 stock printing $0.0001) and names that go dark for months and
   come back after an unrecorded reverse split. A "worst 12-month return"
   rule buys exactly those artefacts. Every later stage now uses
   `smallcap.clean_close`: the adjusted return unless it disagrees with the
   raw one by more than 0.25 in log terms (then the smaller of the two if
   it is under ×1.5, else 0); zero-volume bars are not trades; a one-day
   spike that reverts is replaced by the prior price; **any one-day rise
   above ×9.5 is set to 0** (an unadjusted 1:10 reverse split; conservative,
   it can only hurt long books); and a run of more than 20 sessions with no
   bar ends a segment, with the delisting rule applied at its end and no
   return across the gap. On the full panel this repairs 3,247 days at
   1,958 issuers. Stage **dev2** rescores the same 11 books, unchanged, on
   the repaired prices: **+11 trials** (n to 1,888 at dev2, 1,911 in the
   end); the holdout is judged on dev2. This change was triggered by a
   result, so it is reported as a second look, not hidden: the dev-v1
   numbers stay in the results below.
   Spec sha256 after the amendment: `e3057a8187305a5ef71be983d938dbadd482ef6778e9af55b63ecbf08d9263a2`.
