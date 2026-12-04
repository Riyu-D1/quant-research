# Phase 19: an edge where big money cannot go?

> Status: **predeclared; results pending.** Everything under "Declaration"
> and "The predeclared tests" is committed before any phase-19 score. The
> results are filled in after the once-only runs (sec, bars, text, check,
> dev, holdout).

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
benchmark window, a re-view, + GEM). n goes from 1,866 to **1,900**.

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
