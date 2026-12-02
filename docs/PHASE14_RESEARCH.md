# Phase 14: deep research for a real, tradeable edge

## Verdict (plain English)

**No. We did not find a real, tradeable edge, and nothing is promoted.**

- **What we tried.** 20 strategies on the S&P 500 (machine learning,
  daily trading, cross-asset ETF rotation, adaptive mixing, ML vetoes of
  the current book), then the same recipes on S&P 400 midcaps. No phase
  before this one had ever scored midcaps. All results are after
  realistic trading costs and use only information available on each
  day.
- **The bar.** Our current paper book with honest market caps (QV50p)
  made 14.1% a year from 2017 to 2026. Simply buying the S&P 500 (SPY)
  made 14.3%. To count, a strategy had to beat both, in a test where
  each year's choice was made using only earlier years.
- **Nothing beat both.** The test's pick, half QV50 stocks and half a
  rotating basket of ETFs (MIX_QVXA), made **13.7% a year**. That is a
  little less than SPY. Its worst fall was smaller (−27% vs −34%). That
  is a smoother ride, not extra money.
- **Daily trading found a real pattern, but costs ate it.** Stocks that
  fell more than their sector last week bounced back: **+17.2% a year
  before costs**, about 3 points better than SPY. Trading every day
  cost about **8% a year** in spreads and slippage, leaving **8.1%**.
  Every daily book lost to SPY after costs.
- **The AI models did worse than simple rules.** Boosted trees, an
  ensemble with a small neural net and a daily ML model all lost to
  SPY, to QV50p and even to a plain average of the same 16 signals.
  Their predictive skill was about zero after 2021.
- **Midcaps (the unseen test).** Value + quality picks beat the midcap
  index by 0.7 points a year (10.3% vs 9.6%). That is too small and
  noisy to trust (alpha t = −0.5), and midcaps as a whole trailed the
  S&P 500 by 4-5 points a year. Adding midcaps to the S&P 500 book did
  not help (13.7% vs 14.1%).
- **How confident are we?**
  - Confident that no large edge (more than about 2% a year) exists in
    what free data and a long-only account allow.
  - Not able to rule out a small one. One sign of this is that no
    strategy's deflated Sharpe ratio (the odds that it is skill rather
    than luck, after 1,689 tries) passed 0.27; 0.95 would be convincing.
- **What to do next.**
  1. Keep QV50 on paper as it is, and expect SPY-like results.
  2. For real money, the honest default is a low-cost S&P 500 or global
     index fund, ideally inside a UK ISA (see Step 4).
  3. If a smoother ride matters more than return, a 50/50 split between
     the stock book and ETF dual momentum is the documented choice.
     That is a risk preference, not an edge.
  4. The LLM 8-K agent is built but needs a GPU: Riyansh can start it
     on Kaggle (MODELS string below). Expect nothing; the published
     evidence says the same.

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

# Results (written after the scoring runs)

## What was run (all on GitHub Actions; nothing heavy on the Mac)

| run | stage | what |
|---|---|---|
| [46708660631](https://github.com/Riyu-D1/quant-research/actions/runs/46708660631) | data `[p14:data]` (attempt 1, failed) | Stopped at the Alpaca fetch: one Wikipedia revision had a `TEMPLATE:INVESTORS EXCHANGE LINK` cell in the ticker column. Fixed by keeping only ticker-shaped cells. No scores. |
| [46711609794](https://github.com/Riyu-D1/quant-research/actions/runs/46711609794) | data (attempt 2, superseded) | Completed, but 104 of 960 midcap symbols had no CIK, including current members such as CW and CFR (punctuation and "/TX" suffixes). The matcher was improved and the data re-pulled. No scores. |
| [46716037266](https://github.com/Riyu-D1/quant-research/actions/runs/46716037266) | data (final) | S&P 400 PIT membership (1,128 revisions read, 573 weekly snapshots, 960 symbols / 1,008 spells, 400 members at the end). Alpaca bars for the 763 midcaps not already in the S&P 500 dump (746 with bars). 11 extra ETFs. CIKs for 936 of 960 midcaps (98.1% of member-days). Companyfacts for 740 of 741 issuers. 167,499 8-K rows (54,344 Item 2.02). 12,890 LLM input filings. Artifact `phase14-inputs`. |
| [46722068147](https://github.com/Riyu-D1/quant-research/actions/runs/46722068147) | check `[p14:check]` | Every composite, every ML walk-forward and every target, plus the PIT pick assertion and the cap guard (50 split names). It computes no book returns. Output: `results/phase14/check.json`. See the disclosure below. |
| [46724308743](https://github.com/Riyu-D1/quant-research/actions/runs/46724308743) | dev `[p14:dev]` | The **one** scoring run of the main record: 20 books × 10 yearly episodes + 11 ETF proxies + the nested walk-forward (484 s). |
| [46726221432](https://github.com/Riyu-D1/quant-research/actions/runs/46726221432) | sealed `[p14:sealed]` | The **one** scoring run of the sealed midcap record (5 books after duplicate recipes were dropped) + the predeclared promotion at the final n (775 s). |
| [46708660853](https://github.com/Riyu-D1/quant-research/actions/runs/46708660853), [46711609135](https://github.com/Riyu-D1/quant-research/actions/runs/46711609135), [46716037261](https://github.com/Riyu-D1/quant-research/actions/runs/46716037261) | paper-trade CI (mock day, no keys) | Triggered by the new `src/` modules. Green each time: the paper path is unchanged (no existing `src/` file was edited). |
| [46730569580](https://github.com/Riyu-D1/quant-research/actions/runs/46730569580), [46730569588](https://github.com/Riyu-D1/quant-research/actions/runs/46730569588) | PR #20 checks | Paper-trade mock day and the full pytest suite on the PR: both green. |

- **Reproduction.** A_spy and QV50p match phase 13's committed yearly
  returns with a maximum difference of **0.0**.
- **Trials.**
  - Start: 1,439.
  - Main record: + 200 (20 books × 10 episodes), giving 1,639.
  - Sealed record: + 50 (5 books × 10), giving **1,689**.
  - DSR dispersion frozen as in phases 12-13; SR* ≈ 0.89 at n = 1,689.
- **Disclosure: the check stage leaked a little outcome information.**
  `check.json` lists the months in which ML_GBM50f's drift monitor fell
  back to QV50p (86 of 119). The monitor is part of that book's ranking,
  but it is computed from realised labels and paper returns, so its
  output says the GBM was weak. I saw this before the dev run. The spec
  had been frozen and hashed two commits earlier and was not changed. No
  book, rule or parameter was touched afterwards. AGENTS.md now says to
  keep such diagnostics out of "check" stages.
- **Amendments:** none. The spec is byte-identical to the declared hash.
- **Factors.** Ken French's library had not been updated past
  2026-09-30, so alpha regressions miss the last 7 weeks.
- **GPU: not used here.** The LLM agent is a Kaggle notebook for
  Riyansh. In `notebooks/phase14_llm_kaggle.ipynb` the MODELS string is
  **`MODELS = 'allenai/OLMo-2-1124-7B-Instruct'`**. It pushes
  `results/phase14/llm/scores.csv` to branch `results/kaggle-p14-llm`.
  Copy that file onto `phase14/research` (or master) and push a commit
  with `[p14:llm]`, or dispatch `phase14.yml` with `job: llm`. The
  books are then scored once over 2025-01-02 to 2026-11-23.

## Main record: S&P 500, 2017-01-03 to 2026-11-23 (n = 1,639; DSR at the final n = 1,689 in brackets where it matters)

Gross = net return plus the costs actually paid, an approximation that
ignores compounding. "@2x" = the same book with every cost doubled. ρ =
daily correlation. "WF yrs" = the book's own 2019-2026 returns; only the
WF_procedure row is selection-adjusted.

| book | lever | CAGR | gross | Sharpe | Sortino | MDD | turnover/day | cost/yr | CAGR @2x | FF5+MOM alpha (t) | DSR | ρ SPY | ρ QV50p | WF yrs CAGR / Sharpe / MDD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_spy | ref | +14.3% | +14.4% | 0.70 | 0.98 | −33.8% | 0.002 | 0.06% | +14.2% | +0.2% (+0.5) | 0.27 | 1.00 | 0.95 | +16.3% / 0.75 / −33.8% |
| **QV50p** | bar | +14.1% | +14.7% | 0.68 | 0.96 | −34.8% | 0.016 | 0.59% | +13.4% | +0.3% (+0.2) | 0.24 | 0.95 | 1.00 | +15.7% / 0.71 / −34.8% |
| LIN50 | C baseline | +8.6% | +11.9% | 0.43 | 0.59 | −39.2% | 0.077 | 2.95% | +5.4% | −4.7% (−3.2) | 0.08 | 0.95 | 0.95 | +9.2% / 0.43 / −39.2% |
| ML_GBM50 | C | +8.2% | +12.6% | 0.36 | 0.51 | −40.2% | 0.110 | 4.00% | +3.9% | −4.8% (−2.4) | 0.05 | 0.95 | 0.90 | +10.7% / 0.44 / −40.2% |
| ML_ENS50 | C | +6.3% | +11.1% | 0.28 | 0.39 | −44.8% | 0.121 | 4.44% | +1.6% | −6.8% (−3.5) | 0.03 | 0.95 | 0.92 | +8.1% / 0.34 / −44.8% |
| ML_GBM50b | F | +12.1% | +13.7% | 0.53 | 0.75 | −39.8% | 0.039 | 1.43% | +10.5% | −1.3% (−0.7) | 0.13 | 0.95 | 0.91 | +14.8% / 0.61 / −39.8% |
| ML_GBM50f | J | +12.5% | +14.3% | 0.59 | 0.84 | −34.8% | 0.043 | 1.60% | +10.7% | −1.4% (−0.9) | 0.17 | 0.95 | 0.98 | +15.3% / 0.68 / −34.8% |
| HY_VETO50 | I | +12.9% | +14.9% | 0.62 | 0.87 | −35.1% | 0.045 | 1.68% | +11.0% | −1.1% (−0.8) | 0.19 | 0.95 | 0.99 | +15.0% / 0.67 / −35.1% |
| ML_D50 | G (daily ML) | +6.3% | +12.6% | 0.28 | 0.39 | −37.3% | 0.157 | 5.69% | +0.4% | −6.7% (−3.4) | 0.03 | 0.94 | 0.88 | +8.9% / 0.37 / −37.3% |
| G_STR50 | G reversal | +8.1% | **+17.2%** | 0.35 | 0.49 | −49.8% | 0.217 | **8.07%** | −0.4% | −4.3% (−1.5) | 0.04 | 0.91 | 0.90 | +10.6% / 0.43 / −49.8% |
| G_ON50 | G overnight | +5.1% | +12.6% | 0.23 | 0.32 | −35.6% | 0.189 | 6.89% | −1.9% | −7.2% (−3.0) | 0.02 | 0.90 | 0.88 | +7.2% / 0.31 / −35.6% |
| G_EAR50 | G earnings | +13.3% | +13.9% | 0.62 | 0.86 | −34.4% | 0.015 | 0.56% | +12.7% | +0.1% (+0.1) | 0.19 | 0.96 | 0.92 | +15.4% / 0.67 / −34.4% |
| G_VOL50 | G volume | +3.4% | +8.6% | 0.15 | 0.20 | −39.2% | 0.132 | 4.87% | −1.5% | −9.0% (−4.5) | 0.01 | 0.93 | 0.92 | +4.8% / 0.20 / −39.2% |
| G_COMBO50 | G combo | +6.1% | +15.3% | 0.29 | 0.40 | −36.2% | 0.222 | 8.28% | −2.3% | −7.0% (−4.1) | 0.03 | 0.95 | 0.93 | +8.7% / 0.39 / −36.2% |
| G_COMBO50b | F | +7.9% | +13.9% | 0.38 | 0.52 | −35.8% | 0.144 | 5.40% | +2.2% | −5.1% (−3.0) | 0.05 | 0.95 | 0.93 | +10.1% / 0.45 / −35.8% |
| XA_DM | A+B | +12.3% | +12.9% | 0.56 | 0.75 | −25.7% | 0.015 | 0.50% | +11.7% | +1.7% (+0.4) | 0.15 | 0.62 | 0.55 | +14.6% / 0.63 / −25.7% |
| XA_GTAA | A+B | +6.2% | +6.5% | 0.49 | 0.66 | **−13.8%** | 0.008 | 0.28% | +5.9% | −0.3% (−0.2) | 0.10 | 0.78 | 0.72 | +6.7% / 0.50 / −13.8% |
| **MIX_QVXA** | B (final pick) | +13.7% | +14.3% | **0.70** | 0.96 | −27.2% | 0.016 | 0.55% | +13.1% | +1.1% (+0.5) | 0.27 [0.27] | 0.87 | 0.86 | +15.8% / 0.77 / −27.2% |
| AD_OOS | D | +11.3% | +14.2% | 0.54 | 0.74 | −35.2% | 0.097 | 2.52% | +8.6% | −1.8% (−0.8) | 0.14 | 0.89 | 0.87 | +13.5% / 0.61 / −35.2% |
| EQB | D baseline | +10.4% | +14.2% | 0.52 | 0.71 | −32.3% | 0.091 | 3.35% | +6.8% | −2.6% (−1.7) | 0.12 | 0.96 | 0.93 | +12.7% / 0.60 / −32.3% |
| **WF_procedure** | nested WF record | | | | | | | | | | | | | **+13.5% / 0.60 / −34.8%** |
| X_QQQ | proxy | +19.6% | | 0.79 | | −35.7% | | | | +3.3% (+1.9) | | 0.93 | 0.84 | +21.2% / 0.81 / −35.7% |
| X_IJH | proxy | +9.6% | | 0.43 | | −42.2% | | | | −2.0% (−1.5) | | 0.90 | 0.92 | +12.0% / 0.50 / −42.2% |
| X_6040 | proxy | +9.4% | | 0.64 | | −21.9% | | | | −0.4% (−0.6) | | 0.98 | 0.93 | +10.5% / 0.67 / −21.9% |
| X_DBMF | proxy | +7.2% | | 0.40 | | −20.0% | | | | +3.4% (+0.8) | | 0.11 | 0.07 | +7.2% / 0.40 / −20.0% |

The other factor-ETF proxies (MTUM, QUAL, USMV, VLUE, KMLM, QMOM, QVAL)
are as in phase 13. All rows are in `results/phase14/tables.md`.

### Per-year total return (selected books; all 20 are in `results/phase14/tables.md`)

| year | SPY | QV50p | LIN50 | ML_GBM50 | ML_GBM50f | HY_VETO50 | G_STR50 | G_EAR50 | G_COMBO50 | XA_DM | MIX_QVXA | AD_OOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | +20.5% | +23.8% | +17.3% | +9.1% | +10.8% | +19.5% | +8.2% | +22.6% | +5.9% | +14.3% | +19.1% | +14.9% |
| 2018 | −5.7% | −6.5% | −3.7% | −10.6% | −6.5% | −7.4% | −10.4% | −9.5% | −11.7% | −6.4% | −6.4% | −7.6% |
| 2019 | +32.0% | +34.0% | +19.1% | +19.0% | +31.8% | +31.7% | +25.3% | +29.2% | +20.1% | +11.8% | +22.9% | +20.6% |
| 2020 | +18.6% | +13.3% | +3.3% | +22.2% | +19.4% | +15.2% | +26.7% | +18.3% | −1.3% | +18.9% | +16.1% | +11.8% |
| 2021 | +30.7% | +35.2% | +24.4% | +26.7% | +30.4% | +36.4% | +18.8% | +19.8% | +26.1% | +8.0% | +21.6% | +24.4% |
| 2022 | −19.0% | −16.5% | −19.1% | −31.0% | −16.5% | −20.4% | −20.7% | −19.6% | −18.2% | +15.6% | −0.4% | −10.4% |
| 2023 | +25.9% | +24.6% | +16.3% | +17.8% | +24.6% | +21.6% | +14.1% | +24.2% | +15.0% | +5.0% | +14.8% | +12.1% |
| 2024 | +26.1% | +19.5% | +17.1% | +18.0% | +19.5% | +19.9% | +11.2% | +20.8% | +15.6% | +13.1% | +16.3% | +16.3% |
| 2025 | +17.4% | +13.6% | +9.5% | +24.9% | +16.4% | +13.4% | +3.7% | +18.7% | +5.0% | +58.3% | +36.0% | +33.0% |
| 2026* | +6.0% | +8.6% | +8.1% | +0.7% | +3.1% | +9.5% | +12.3% | +17.2% | +12.6% | −6.5% | +1.1% | +4.3% |

\*2026 runs to 2026-11-23.

### Nested walk-forward (the selection-adjusted record)

| test year | trained on | pick | pick's test return |
|---|---|---|---|
| 2019 | 2017-2018 | QV50p | +34.0% |
| 2020 | 2017-2019 | QV50p | +13.3% |
| 2021 | 2017-2020 | QV50p | +35.2% |
| 2022 | 2017-2021 | QV50p | −16.5% |
| 2023 | 2017-2022 | MIX_QVXA | +14.8% |
| 2024 | 2017-2023 | QV50p | +19.5% |
| 2025 | 2017-2024 | QV50p | +13.6% |
| 2026 | 2017-2025 | MIX_QVXA | +1.1% |

- **Final pick (all ten years): MIX_QVXA.** The rule moved to it after
  2022, when the ETF half made +15.6% while stocks fell. Both years it
  was picked out of sample, it then lagged QV50p (2023: +14.8% vs
  +24.6%; 2026: +1.1% vs +8.6%).
- **The selection-adjusted record trails both benchmarks.** 2019-2026:
  13.5% / Sharpe 0.60 / MDD −34.8%, against QV50p's 15.7% / 0.71 /
  −34.8% and SPY's 16.3% / 0.75 / −33.8%.

### Promotion (predeclared, at n = 1,689)

| leg | MIX_QVXA (final pick) | S900_QV50 (breadth primary) |
|---|---|---|
| beats QV50p and SPY on Sharpe and CAGR, WF years | ✗ (0.60 / 13.5% vs 0.71 / 15.7% and 0.75 / 16.3%) | ✗ (0.71 / 15.9% vs SPY 0.75 / 16.3%) |
| beats QV50p and SPY on Sharpe and CAGR, full sample | ✗ (0.70 / 13.7% vs SPY 0.70 / 14.3%) | ✗ (0.65 / 13.7%) |
| MDD ≥ QV50p − 1 pt | ✓ (−27.2%) | ✗ (−36.1% vs −34.8%) |
| DSR > max(0.46, QV50p's 0.24) | ✗ (0.27) | ✗ (0.22) |
| **promoted** | **no** | **no** |

No `configs/candidates/*.yaml` was written. `validated` stays false
everywhere.

### Mean daily rank IC (21-day forward return), by year

| | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LIN | +.044 | +.012 | −.023 | −.046 | +.022 | +.028 | −.009 | +.009 | −.030 | +.032 | +.004 |
| GBM | +.019 | −.008 | +.078 | +.008 | +.039 | −.009 | +.006 | −.027 | +.004 | −.011 | +.010 |
| GBM + MLP | +.018 | +.002 | +.077 | +.005 | +.028 | −.018 | +.019 | −.025 | −.003 | −.012 | +.009 |
| QV (for scale) | +.028 | −.013 | −.015 | +.005 | +.038 | −.002 | +.011 | −.017 | +.008 | +.031 | +.007 |

An IC of +0.01 across 500 names is the size of edge that needs
thousands of independent bets a year, plus shorting, to show up. It
cannot pay 3-4% a year of turnover costs in a 20-name long-only sleeve.

## What each lever did

| lever | result |
|---|---|
| **C. ML ranking** (LightGBM; GBM + MLP; purged, embargoed, refit monthly / yearly) | **Lost to the linear baseline and to SPY.** GBM 8.2% / 0.36 and ensemble 6.3% / 0.28 vs LIN50 8.6% / 0.43. Even before costs (12.6% and 11.1%) both are below SPY's 14.4%. The GBM's skill was concentrated in 2019 (IC +0.078) and about zero from 2022. This matches Avramov, Cheng & Metzker: ML gains live in small, hard-to-trade stocks, not in S&P 500 names. Rule leg 4 (ML must beat LIN) fails anyway. |
| **J. Continuous learning + drift fall-back** (ML_GBM50f) | **The monitor worked as designed and that is the main lesson.** It fell back to QV50p in 86 of 119 months, lifting the ML book from 8.2% to 12.5% (MDD −40.2% → −34.8%). Each switch cost turnover (1.6%/yr), so it still trails QV50p by 1.6 pts. An automatic fall-back limits the damage from a bad model; it cannot turn the model into an edge. |
| **I. Hybrid veto** (HY_VETO50: QV50p minus names the GBM dislikes) | **Hurt.** 12.9% / 0.62 vs QV50p's 14.1% / 0.68. The veto churned names in and out (cost 1.7%/yr vs 0.6%) without removing losers. |
| **G. Daily short-horizon trading** | **There was a gross edge, and costs took all of it.** The sector-relative 1-week reversal (G_STR50) made +17.2% before costs, about 2.5-3 pts a year above SPY and QV50p, as de Groot, Huij & Zhou (2012) and Da, Liu & Schaumburg (2014) predict. At 22% one-way turnover a day, costs were 8.1%/yr, and it netted 8.1% (−0.4% at 2× costs). To break even with SPY, costs per side would have to be about a third of our model's (≈ 2-3 bps all-in), which only an execution business gets. The overnight (5.1%), volume-shock (3.4%), daily-ML (6.3%) and combo (6.1%) books were worse. |
| **G. Earnings-reaction drift** (8-K Item 2.02 timing) | **Close to SPY, no alpha.** 13.3% / 0.62, alpha +0.1% (t 0.1). The signal changes slowly (cost 0.56%/yr), so it survives costs, but large-cap PEAD adds nothing (Martineau 2022). |
| **F. Execution cuts** (hold buffers) | **They recovered money but not the edge.** GBM 8.2% → 12.1% (cost 4.0% → 1.4%/yr); daily combo 6.1% → 7.9% (8.3% → 5.4%/yr). Both still lose to QV50p. |
| **A + B. Cross-asset ETFs** (26 ETFs) | **A drawdown dial, not alpha.** Dual momentum (XA_DM) 12.3% / 0.56 / −25.7%: it gained +15.6% in 2022 and +58.3% in 2025 (gold and silver), then lost in 2019, 2021 and 2023. GTAA had the smallest drawdown of any book (−13.8%) at 6.2%/yr. Mixed 50/50 with QV50p (MIX_QVXA): Sharpe equal to SPY's (0.70), MDD −27.2% vs −33.8%, CAGR 0.6 pt lower. |
| **D. Adaptive re-weighting** | **Beat its static twin, but only by mixing in losers less.** AD_OOS 11.3% / 0.54 vs EQB 10.4% / 0.52. Its average weights were QV50p 36%, XA_DM 29%, GBM 21%, combo 15%. Both lost to QV50p because two of the four parts had no edge. Re-weighting cannot create an edge that none of the parts has. |
| **A. Breadth into midcaps** | See the sealed record below. |
| **E/H. LLM 8-K agent** | **Built, not scored.** It needs a GPU. Scoring is predeclared for 2025-01-02 to 2026-11-23 (after OLMo 2's release). The literature (Lopez-Lira & Tang; FINSABER) says to expect little for S&P 500 long-only, and the window is too short for the promotion rule. |

## Sealed record: S&P 400 midcaps and S&P 500 + 400 (scored once, n = 1,689)

The final pick (MIX_QVXA) is not a stock ranking, so the predeclared
"pick recipe" became QV50p's. MID_PICK50 and S900_PICK50 were therefore
duplicates of MID_QV50 and S900_QV50 and were scored once.

| book | universe / core | CAGR | gross | Sharpe | Sortino | MDD | cost/yr | FF5+MOM alpha (t) | size β | DSR | ρ SPY | ρ QV50p | 2019-26 CAGR / Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MID_QV50 | S&P 400, 50% IJH | +10.3% | +11.1% | 0.46 | 0.65 | −41.9% | 0.68% | −1.0% (−0.5) | 0.60 | 0.08 | 0.86 | 0.91 | +13.7% / 0.56 |
| MID_LIN50 | S&P 400, 50% IJH | +7.5% | +11.4% | 0.35 | 0.48 | −42.6% | 3.52% | −4.4% (−2.5) | 0.51 | 0.04 | 0.87 | 0.90 | +10.4% / 0.45 |
| MID_GBM50 | S&P 400, 50% IJH | +3.0% | +8.4% | 0.14 | 0.20 | −43.3% | 5.11% | −8.6% (−4.2) | 0.57 | 0.01 | 0.89 | 0.90 | +4.6% / 0.20 |
| X_IJH | S&P 400 index ETF | +9.6% | | 0.43 | 0.60 | −42.2% | | −2.0% (−1.5) | 0.50 | | 0.90 | 0.92 | +12.0% / 0.50 |
| X_IJR | S&P 600 index ETF | +8.5% | | 0.37 | 0.53 | −43.9% | | −1.5% (−1.3) | 0.89 | | 0.83 | 0.86 | +10.6% / 0.43 |
| S900_QV50 | S&P 500 + 400, 50% SPY | +13.7% | +14.4% | 0.65 | 0.91 | −36.1% | 0.65% | +0.4% (+0.3) | 0.18 | 0.22 | 0.94 | 0.98 | +15.9% / 0.71 |
| S900_GBM50 | S&P 500 + 400, 50% SPY | +8.7% | +13.9% | 0.39 | 0.54 | −35.7% | 4.69% | −4.8% (−2.8) | 0.08 | 0.05 | 0.95 | 0.91 | +11.3% / 0.47 |

- **The recipe barely generalised to unseen midcaps.** QV beat the
  midcap index by 0.7 pt/yr and 0.03 of Sharpe. Its alpha is negative
  after the size factor (−1.0%, t −0.5). It is consistent with "value +
  quality is a weak premium", not with an edge.
- **ML was clearly negative out of sample on midcaps.** Alpha was −8.6%
  (t −4.2) and the book lost to IJH even before costs. This is the
  clearest sign in the phase that the ML pipeline learns noise. In the
  sealed cross-section that noise cost money.
- **Breadth did not help the S&P 500 book.** Letting QV pick from 900
  names instead of 500 gave 13.7% / 0.65 vs 14.1% / 0.68. 2017-2026 was
  a decade in which midcaps trailed large caps by about 5 pts a year
  (IJH 9.6% vs SPY 14.3%). No selection inside midcaps made that up.

## Caveats

- **Same years, different names.** The sealed record is unseen in the
  cross-section, not in time. A regime shared by all US stocks
  (mega-cap growth winning 2017-2026) affects both records.
- **Wikipedia lags S&P's real changes.** Exits cluster on clean-up dates
  (2016-12-23, 2020-12-11). Names that were acquired stay "members"
  for a while, but they stop trading, so they cannot be picked. That
  inflates the member count, which is why price features cover only
  83-92% of midcap member-days against about 99% for the S&P 500.
  Additions also enter a few days late. Neither is look-ahead.
- **Midcap survivorship.** 24 midcaps (1.9% of member-days) have no CIK,
  so they have no SEC facts and can only be picked by price-only books.
  18 symbols have no Alpaca bars (mostly names that left in early 2016).
- **The cost model is a model.** Half-spread buckets + 5 bps per side.
  The 2× column shows the sensitivity. Paper fills could calibrate it
  (Step 4, point 1).
- **Gross returns** are net returns plus costs paid, ignoring
  compounding. They are for comparison only.
- **No tuning.** The ML hyper-parameters were fixed in the spec and
  never searched. A tuned model might do better in sample. The point
  of the predeclaration is that a tuned version would need its own
  trials and its own unseen data.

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
