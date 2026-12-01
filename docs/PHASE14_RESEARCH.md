# Phase 14: deep research for a real, tradeable edge

## Verdict (plain English)

*Written after the scoring runs. Until then this section is empty on
purpose: nothing below the "How the top models work" section was known
when that section was written.*

---

## How the top models work (written before anything was built)

This section was committed before any phase-14 code, spec or score
existed. It asks two questions: where do the best-known systematic funds
say their returns come from, and which of those sources can one person
copy with free data, a long-only, unlevered Alpaca paper account, daily
bars and GitHub Actions compute.

The constraint that matters most is the one phases 12-13 measured: with
a point-in-time market cap, our best large-cap factor book (QV50p) is
SPY (alpha +0.3%/yr, t = 0.2). So the question is not "which factor
next" but "which *source of return* is different from the one we
already tried".

### 1. Sources of return, by firm

| firm | what is publicly documented | main source of return |
|---|---|---|
| **Renaissance (Medallion)** | 1988-2018 gross return about 63%/yr, never a down year, market beta and factor loadings near zero or negative ([Cornell 2020](https://doi.org/10.3905/jpm.2020.1.128)). Robert Mercer: "we're right 50.75 percent of the time" over millions of trades (Zuckerman 2019, *The Man Who Solved the Market*, via Cornell 2020). Capacity capped at about $10 bn; outside money returned in 2005. | **Breadth × short horizon × execution.** Tiny edges (IC ≈ 0.01-0.02) on very many independent bets per day, long and short, levered, with their own cost model. By the fundamental law, IR ≈ IC × √breadth ([Grinold 1989](https://doi.org/10.3905/jpm.1989.409211)). |
| **Two Sigma** | "Over a thousand diverse sources" of data and "a long list of individually small signals" ([Two Sigma](https://www.twosigma.com/articles/anything-can-be-language-now-my-thoughts-on-the-future-of-features-research/)); randomised tests before adoption. | **Alternative data + ML ensembles + breadth.** Many weak signals combined, mostly market-neutral. |
| **AQR** | Value and momentum "everywhere", in 8 asset classes ([Asness, Moskowitz & Pedersen 2013](https://doi.org/10.1111/jofi.12021)); time-series momentum in 58 futures ([Moskowitz, Ooi & Pedersen 2012](https://doi.org/10.1016/j.jfineco.2011.11.003)); carry in every asset class ([Koijen, Moskowitz, Pedersen & Vrugt 2018](https://doi.org/10.1016/j.jfineco.2017.11.002)); betting against beta ([Frazzini & Pedersen 2014](https://doi.org/10.1016/j.jfineco.2013.10.005)); quality minus junk ([Asness, Frazzini & Pedersen 2019](https://doi.org/10.1007/s11142-018-9470-2)); measured trading costs from $1.7 tn of its own fills ([Frazzini, Israel & Moskowitz 2018](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3229719)). | **Slow, documented premia, harvested across many asset classes, long-short and levered**, with a cost model built from real fills. AQR itself says long-only portfolios capture only part of these premia ([Israel & Moskowitz 2013](https://doi.org/10.1016/j.jfineco.2012.11.005)). |
| **D. E. Shaw** | Started in 1988 as a computational statistical-arbitrage firm; now runs both systematic and discretionary books ([D. E. Shaw](https://www.deshaw.com)). | **Statistical arbitrage + execution technology**: short-horizon relative-value trades in liquid equities, market-neutral, levered. |
| **Man AHL** | Trend following profitable in every decade since 1880 ([Hurst, Ooi & Pedersen 2017](https://doi.org/10.3905/jpm.2017.44.1.015)); trend as "crisis alpha" in equity and bond sell-offs ([Hamill, Rattray & Van Hemert 2016](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2831926)); volatility scaling across 60+ assets ([Harvey et al. 2018](https://doi.org/10.3905/jpm.2018.45.1.014)). | **Cross-asset futures trend + risk management**, long and short, about 100+ futures and FX markets, levered to a volatility target. |
| **Citadel / Citadel Securities** | A multi-manager hedge fund plus the largest US retail market maker ([Citadel Securities](https://www.citadelsecurities.com)). | **Execution and liquidity provision**: earning the spread on retail and institutional order flow at microsecond horizons, plus many independent pods under tight risk limits. |

Across the six, the shared ingredients are: **breadth** (thousands of
names or 50-100+ futures markets), **short horizons** (days or less) for
the fastest shops, **an execution and cost edge**, **alternative data**,
**cross-asset trend and carry**, **ML ensembles of many weak signals**,
and **strict risk management** (market-neutral books, volatility
targets, leverage used deliberately). None of the six makes its money
from a long-only, monthly, large-cap stock tilt, which is what QV50 is.

### 2. What the academic record says about each source

- **ML on the stock cross-section.** Gu, Kelly & Xiu find trees and
  neural nets roughly double the Sharpe ratio of linear models on 94
  characteristics, 1957-2016
  ([Gu, Kelly & Xiu 2020](https://doi.org/10.1093/rfs/hhaa009)). But
  the gains come mostly from small, illiquid, hard-to-arbitrage stocks
  and high-volatility periods. Excluding microcaps, distressed stocks
  or volatile episodes "considerably attenuates profitability", and
  costs cut it further because of high turnover
  ([Avramov, Cheng & Metzker 2023](https://doi.org/10.1287/mnsc.2022.4449)).
  They also find the ML signals stay profitable in long positions and in
  recent years, which is the part relevant to us.
- **Replication and decay.** Most of 452 anomalies fail once microcaps
  are controlled for
  ([Hou, Xue & Zhang 2020](https://doi.org/10.1093/rfs/hhy131)).
  Factors do replicate as a class
  ([Jensen, Kelly & Pedersen 2023](https://doi.org/10.1111/jofi.13249);
  [Chen & Zimmermann 2022](https://doi.org/10.1561/104.00000112)), but
  lose about a third after publication
  ([McLean & Pontiff 2016](https://doi.org/10.1111/jofi.12365)). A new
  factor needs t > 3 to be believed
  ([Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)).
- **Momentum and reversal.** 3-12 month winners keep winning
  ([Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)).
  1-week losers bounce back
  ([Jegadeesh 1990](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x);
  [Lehmann 1990](https://doi.org/10.2307/2937816)); among the 1,500
  largest US stocks the gross long-short reversal spread is about 60 bps
  a week, and 30-50 bps survives costs only with careful low-turnover
  construction and no small caps
  ([de Groot, Huij & Zhou 2012](https://doi.org/10.1016/j.jbankfin.2011.07.015)).
  Reversal measured against the industry or after removing news is
  stronger
  ([Da, Liu & Schaumburg 2014](https://doi.org/10.1287/mnsc.2013.1766)).
- **Overnight vs intraday.** Momentum profits accrue overnight, and
  other anomalies intraday
  ([Lou, Polk & Skouras 2019](https://doi.org/10.1016/j.jfineco.2019.03.011)).
  High overnight returns predict short-run continuation and later
  reversal
  ([Aboody, Even-Tov, Lehavy & Trueman 2018](https://doi.org/10.1017/S0022109017000989)).
- **Volume shocks.** Stocks with unusually high trading volume
  outperform over the next month
  ([Gervais, Kaniel & Mingelgrin 2001](https://doi.org/10.1111/0022-1082.00349)).
- **Earnings drift.** The 3-day stock reaction to an earnings release
  (EAR) predicts drift more strongly than the earnings-surprise number
  and does not reverse
  ([Brandt, Kishore, Santa-Clara & Venkatachalam 2008](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=909563)).
  In large caps, classic PEAD "has been non-existent since 2006"
  ([Martineau 2022](https://doi.org/10.1561/104.00000122)). Phase 10's
  SUE book (10-Q filing dates) reached Sharpe 0.63, below SPY.
- **Lottery and anchoring.** Stocks with extreme recent daily returns
  (MAX) underperform
  ([Bali, Cakici & Whitelaw 2011](https://doi.org/10.1016/j.jfineco.2010.08.014));
  stocks near their 52-week high outperform
  ([George & Hwang 2004](https://doi.org/10.1111/j.1540-6261.2004.00695.x)).
- **Trend, carry, risk parity.** Strong as long-short futures books
  (above). Long-only and unlevered they become drawdown dials: phase 10
  measured +4% CAGR for a long-only cross-asset trend book, and
  dual momentum on 8 ETFs at Sharpe 0.73 (≈ SPY) with a −22% MDD.
- **Adaptive weighting.** Estimated "optimal" mixes rarely beat 1/N out
  of sample ([DeMiguel, Garlappi & Uppal 2009](https://doi.org/10.1093/rfs/hhm075)),
  and real-time volatility management does not beat the unmanaged
  strategy across 103 strategies
  ([Cederburg et al. 2020](https://doi.org/10.1016/j.jfineco.2020.04.015)).
- **Backtest hygiene.** Purged and embargoed cross-validation and the
  deflated Sharpe ratio
  ([López de Prado 2018](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086);
  [Bailey & López de Prado 2014](https://doi.org/10.3905/jpm.2014.40.5.094)).

### 3. LLM trading agents: what held up out of sample

| work | claim | what the test actually was | held up? |
|---|---|---|---|
| [Lopez-Lira & Tang (JFE 2026)](https://doi.org/10.1016/j.jfineco.2026.104335) ("Can ChatGPT forecast stock price movements?") | GPT-4 headline scores predict next-day returns | **Post-knowledge-cutoff** headlines, thousands of stocks, daily long-short | **Partly.** The predictable part is concentrated in **small stocks and negative news**; returns "decline as LLM adoption rises". Little of it reaches a long-only S&P 500 book. |
| [Glasserman & Lin 2023](https://doi.org/10.3905/jfds.2023.1.143) | In-sample LLM backtests are biased | GPT-3.5 sentiment, with and without company names | The bias is real. In sample, *anonymised* headlines did better than named ones (a "distraction effect" from what the model knows about big firms). Out of sample, look-ahead stops but distraction can remain, so they recommend anonymising. |
| [FinGPT (Yang, Liu & Wang 2023)](https://arxiv.org/abs/2306.06031) | Open framework for financial LLMs | Sentiment benchmarks, not a long out-of-sample trading record | Not a trading result. |
| [FinMem (Yu et al. 2023)](https://arxiv.org/abs/2311.13743) | Memory-layered agent beats buy-and-hold | A handful of single stocks over months, inside or near the model's training period | No credible evidence: tiny sample, look-ahead not controlled. |
| [TradingAgents (Xiao et al. 2024)](https://arxiv.org/abs/2412.20138) | Multi-agent "trading firm" beats baselines | 3 tickers (AAPL, GOOGL, AMZN), about 3 months of 2024 | No credible evidence: three stocks in one bull quarter. |
| [FINSABER (Li et al., KDD 2026)](https://arxiv.org/abs/2505.07078) | Re-tests published LLM timing strategies over 20 years and 100+ symbols, delisted names included | Long, broad, survivorship-controlled | **The earlier LLM advantages "deteriorate significantly"**; LLM agents were too cautious in bull markets and too aggressive in bear markets. |
| [Alpha Arena season 1 (nof1, Oct-Nov 2025)](https://www.alphaarena.ai/blog/TechPost1) | Six frontier LLMs trading live with real money | 17 days of crypto perpetuals | 4 of 6 lost money (GPT-5 about −60%); fees from over-trading were a large part of the losses. One short window, mostly noise. |

What this means for us:

- An LLM backtest is only honest on text dated **after the model's
  training data ends**. With open weights, the safest bound is the
  model's **release date**. For OLMo 2 7B Instruct (Ai2, released
  2024-11-26, Apache 2.0, open training data, stated knowledge cutoff
  December 2023) that leaves about 23 months of usable history,
  2025-01 to 2026-11. At about 0.7 Sharpe-units of standard error per
  year, 23 months cannot separate a 0.3 Sharpe improvement from luck.
- The only free, keyless, timestamped text archive at scale is **SEC
  EDGAR** (8-K, 10-Q, 10-K, with acceptance times to the second). There
  is no free *keyless* headline archive with history (the GDELT DOC
  API covers about the last 3 months). Alpaca's news API (Benzinga
  headlines) works with the existing paper keys, but it is a licensed
  third-party feed that would have to be shipped from Actions to Kaggle.
  Phase 14 therefore keeps the LLM test on SEC text only.
- An LLM agent on a 7B model needs a GPU, so under the brief it can
  only be a Kaggle notebook that Riyansh starts himself.

### 4. What a single person can copy here

Constraints: free keyless data (plus the existing Alpaca paper keys for
daily bars), long only, no leverage, no shorting, daily bars from 2016,
GitHub Actions CPUs, a ~$100k paper book.

| source of return | reachable? | why |
|---|---|---|
| Breadth: thousands of names, long and short | **Partly.** S&P 400 midcaps can be added point in time (complete Wikipedia constituent tables back to 2015, Alpaca bars for delisted names from 2016). S&P 600 history on Wikipedia starts only in 2018-08, and there is no free point-in-time Russell list. Shorting is ruled out, which removes half of most anomaly spreads. | |
| Short horizons (intraday, HFT) | **No.** Daily bars only, next-open fills, retail order routing. | |
| Short horizons (daily, 1-week) | **Testable.** Reversal, overnight, volume and earnings-reaction signals from daily bars, with next-open fills. Expected to die on costs (phase 10's 5-day reversal: Sharpe 0.34, 22% daily turnover). | |
| Execution / cost edge | **No edge, only cost control.** We pay the spread; we cannot earn it. Bands, buffers and slower refreshes reduce what we pay. | |
| Alternative data | **Almost none.** SEC filings (timestamps, 8-K item codes, XBRL facts) are the only free, point-in-time alternative source with history. | |
| Cross-asset trend and carry | **Long-only ETF version only.** No futures, so no shorts and no carry (no roll yield, no FX forwards). A drawdown dial, not a return source. | |
| ML ensembles | **Yes**, on free features (prices, volumes, SEC facts) with CPU-sized trees and a small MLP, retrained in a purged walk-forward. The literature says the gain in large caps will be small. | |
| LLM signals | **Yes, but only as a Kaggle notebook**, and only testable on about 23 months after the model's release. | |
| Risk management | **Yes**: cash/T-bill switching, sub-account mixing, fall-back rules. These change risk, not alpha. | |

### 5. Ranked research directions for phase 14

Expected edge is over the same book without the lever, per year, after
our costs, in the long-only unlevered form we can build. These are
priors from the papers above and phases 8-13, not results.

| rank | direction (brief lever) | expected edge | main risk |
|---|---|---|---|
| 1 | **Breadth into midcaps** (A): the same slow value/quality/momentum recipes on the S&P 400, point in time; S&P 500 + 400 combined. Anomalies are stronger outside the largest names, and the midcap cross-section has never been scored in this repo. | 0 to +2%/yr vs a cap-weighted midcap benchmark | Missing fundamentals for delisted midcaps (CIK mapping), higher costs, and a size tilt that looks like alpha against SPY but is just the size factor. |
| 2 | **ML ranking** (C, J): gradient-boosted trees (+ a small MLP) on ~20 point-in-time features, purged monthly retraining, a drift monitor with fall-back. | 0 to +1.5%/yr over a linear rank-average in large caps | Overfitting and turnover; the literature's gains sit in microcaps we cannot trade. |
| 3 | **Earnings-reaction drift with 8-K timing** (G): EAR around 8-K Item 2.02 acceptance times. | 0 to +1%/yr | Large-cap PEAD has largely gone (Martineau 2022). |
| 4 | **ML/LLM veto of the rule book** (I): drop QV50p picks the model dislikes. | 0 to +0.5%/yr | Removes names at random if the model has no skill. |
| 5 | **Cross-asset dual momentum / trend with wider ETF breadth** (A, B). | −3 to 0%/yr CAGR, MDD −10 pt | Whipsaw; 2022-style stock-bond crashes. |
| 6 | **Adaptive sleeve weighting** (D). | ≈ 0 | Performance chasing; 1/N is hard to beat. |
| 7 | **Daily short-horizon books** (G): industry-relative 1-week reversal, overnight momentum, volume shocks, a combo. | gross positive, net −3 to +1%/yr | Costs: at 7-10 bps a side and 10-20% daily turnover, costs are 3-10%/yr. |
| 8 | **LLM 8-K agent** (E, H). | ≈ 0 for S&P 500 long-only | Look-ahead (controlled by the release-date bound), 23 months of history, small-model noise. |
| 9 | **Execution cuts** (F): hysteresis buffers on the high-turnover books. | recovers part of the cost drag | Staler signals give back what costs saved (phases 12-13). |

The plan follows this ranking: every direction is predeclared in
`configs/experiments/phase14.yaml` before any book is scored, the main
record is a strict nested walk-forward on the S&P 500 (as in phase 13),
and the midcap cross-section is sealed and scored once at the end.

---

## Declaration (committed before any phase-14 book was scored)

- **Evaluation spec:** `configs/experiments/phase14.yaml`,
  sha256 `fdf5a61fd694475b126b3bf77f0ea8aa58ba9755245f8a8597a012e88153c8ff`.
  Anything that changes this file after this commit is an amendment and
  will be stated as one here.
- **Main record: a strict nested walk-forward on the S&P 500** (point in
  time), 2017-01-03 to 2026-11-23, calendar-year episodes, outer test
  years 2019-2026, the same selection rule as phase 13 (best training
  Sharpe among books whose training drawdown is no worse than QV50p's
  minus 1 pt). Every year here was seen by phases 8-13, so this controls
  phase-14 selection only.
- **A genuinely unseen cross-section, sealed: the S&P 400.** No phase
  8-13 run ever scored a midcap. Membership is rebuilt point in time from
  the last Wikipedia revision of each week (complete 400-row tables back
  to 2015; a flip must hold 2 weeks; a name is never a member before the
  first snapshot that lists it). Bars come from Alpaca SIP, which keeps
  delisted names from 2016 (phase 11 found 13 of 13 post-2016 S&P 500
  exits). The sealed books (S&P 400 alone with an IJH core, and S&P 500 +
  400 with a SPY core) use recipes fixed by the main record and are
  scored **once**, after it. They share the same years, so they are out
  of sample in the cross-section, not in time.
  - The S&P 600 is left out: Wikipedia's table starts only in 2018-08,
    and there is no free point-in-time Russell list.
  - Survivorship risk that remains: midcaps that left before 2026 need a
    CIK to get SEC facts (matched by the repo's CIK map, SEC's ticker
    file with a name check, then a unique exact name in SEC's
    cik-lookup-data). Coverage is reported for leavers separately; any
    leaver without facts can still be picked by price-only books.
- **Candidates (20 books × 10 years = 200 trials; n goes from 1,439 to
  1,639; the sealed books add 10 each):**

  | lever (brief) | books |
  |---|---|
  | references | A_spy; QV50p (the honest bar, also the fallback) |
  | C ML ranking | LIN50 (signed rank-average of 16 features, the baseline ML must beat), ML_GBM50 (LightGBM, 22 PIT features, 21-day label, refit monthly, purged + 5-day embargo), ML_ENS50 (GBM + a 32-16 MLP refit yearly) |
  | F execution | ML_GBM50b, G_COMBO50b (hold buffer: keep a name while it ranks in the top 40) |
  | J continuous learning | ML_GBM50f (monthly drift check: trailing-year OOS rank IC ≤ 0, or the ML paper book trails QV50p's by more than 5 pt → QV50p's ranking that month) |
  | I hybrid | HY_VETO50 (QV50p minus names in the bottom third of the GBM rank) |
  | G short horizon (daily) | ML_D50 (GBM, 5-day label), G_STR50 (sector-relative 1-week reversal), G_ON50 (5-day overnight return), G_EAR50 (earnings-reaction drift from 8-K Item 2.02 acceptance times), G_VOL50 (volume shock), G_COMBO50 |
  | A + B breadth, cross-asset | XA_DM (top-3 of 26 ETFs by 12-month return, absolute filter vs BIL), XA_GTAA (1/N of the 26 above their 10-month SMA), MIX_QVXA (QV50p + XA_DM sub-accounts) |
  | D adaptive | AD_OOS (QV50p, ML_GBM50, XA_DM, G_COMBO50 re-weighted monthly by trailing OOS Sharpe), EQB (the same four at 1/N) |

  Every stock sleeve is 50% SPY + 20 equal-weight PIT members, re-ranked
  daily, trading at the next open inside the 2% band, so a book's only
  difference from QV50p is its ranking signal.
- **Costs:** half-spread by that day's dollar volume (1 bp ≥ $1 bn up to
  20 bps < $1 m) + 5 bps slippage per side, so smaller names pay more.
  Every book is also reported at 2× costs and with its turnover.
- **Market cap:** every cap and price ratio uses the phase-13 point-in-time
  cap; `cap_guard` asserts it on every run and
  `tests/test_phase14.py::test_cap_guard_fails_when_caps_use_adjusted_closes`
  fails if adjusted closes are used.
- **Promotion:** the final pick must beat QV50p and SPY on Sharpe and CAGR
  on the walk-forward record and on the full sample, have an MDD no worse
  than QV50p's minus 1 pt and a DSR above max(0.46, QV50p's) at the final
  n; ML picks must also beat LIN50, AD_OOS must beat EQB, and a stock
  pick must also beat QV-on-midcaps and IJH on the sealed S&P 400.
  Separately, the breadth primary (the pick's recipe on the S&P 500 +
  400) can be promoted on the same bars. A winner gets
  `configs/candidates/<name>.yaml` with `validated: false`.
- **LLM (levers E, H, I):** OLMo 2 7B Instruct (Ai2, released 2024-11-26,
  open data, stated cutoff December 2023). Only 8-Ks accepted from
  2025-01-02 can be scored, which no version of the model can have seen.
  This needs a GPU, so it is a Kaggle notebook for Riyansh
  (`notebooks/phase14_llm_kaggle.ipynb`) and is scored once afterwards by
  `[p14:llm]`. It is not part of the main record.

---

## Step 4: broker and platform (recommendation only, nothing built)

**Stay on Alpaca. The current view holds, with three additions.**

Why Alpaca still fits:
- Everything phase 14 tested trades on Alpaca: US stocks (S&P 500 and
  S&P 400 midcaps) and US-listed ETFs (bonds, gold, commodities,
  international equity, sectors). No candidate needs a market Alpaca
  lacks, so the "switch only if the winner needs other assets" trigger is
  not met.
- Free paper trading with the same API as live, commission-free US
  equities, fractional shares, and the historical SIP bars the research
  already uses (with delisted names from 2016). Alpaca accepts UK
  residents for live US-equity accounts
  ([Alpaca](https://alpaca.markets/learn/live-trading-account-non-us)).
- The Notion Trade Journal and the paper workflows already work. Moving
  broker would cost engineering time and buy no edge.

What to add or check in the ship-ready phase:
1. **Fill at the open the backtest assumes.** The backtests fill at the
   next day's *opening price*, but the bots send orders 15 minutes after
   the open (`order_after_open_min: 15`). That gap is an unmodelled cost
   (or gain) on every trade. Alpaca supports market-on-open orders
   (`time_in_force: opg`, routed to the opening auction, submitted before
   9:28 ET) ([Alpaca docs](https://docs.alpaca.markets/us/docs/orders-at-alpaca)).
   One Alpaca learn page says OPG needs the "Elite Smart Router", so
   test it on paper first. The alternative is to measure the open-to-fill
   slippage from the paper fills already in the journal.
2. **Real money from the UK: costs the backtest ignores.** A live Alpaca
   account is in USD. Each GBP→USD transfer pays an FX spread, US
   dividends are withheld at 15% under the UK treaty (W-8BEN), and gains
   are taxable with self-reporting. There is no ISA wrapper. For a small
   UK account, **an ISA can be worth more than any edge found here**: no
   capital-gains or dividend tax on a broad index fund. If the verdict is
   "SPY-like", a UK stocks-and-shares ISA holding a low-cost S&P 500 or
   global index fund beats running a bot on Alpaca after tax.
3. **When another broker would make sense.** Only if a future strategy
   needs UK/EU-listed stocks or a GBP base account with an API.
   Interactive Brokers UK covers those markets with an API and
   low-cost FX, but it is more complex and has fees, and it is not
   needed for anything tested so far. Trading 212 and Freetrade offer
   ISAs; whether their APIs can run a bot was not checked here.

**Dashboard: yes, a small read-only one would help, and it should stay
tiny.** What it should show:
- the paper equity curve against SPY and against the backtest's expected
  range (so "on track" vs "drifting" is visible at a glance);
- current positions with weights and targets, the last N trades with
  fill price vs that day's open (the slippage in point 1);
- the drift-monitor state (lever J: rolling IC and the fall-back flag) if
  an ML book is ever shipped.

Minimal stack, with no server and no new secrets: the existing daily
paper workflow already reads the account, so one extra step can write a
static HTML page (pandas + a plotting library already in the lock, e.g.
matplotlib, or one self-contained Plotly HTML) and publish it to GitHub
Pages or a `dashboard` branch. It needs read-only data only, never order
permissions. The Notion journal stays the system of record. Do not use a
hosted app (Streamlit Cloud, etc.) that would need the Alpaca keys stored
somewhere else.
