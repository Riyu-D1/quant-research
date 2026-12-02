# Phase 12: how the top quant models make money, where ours fall short, and fixes

Spec (predeclared in three commits, each before the data it governs was
scored): `configs/experiments/phase12_us.yaml` · harness:
`scripts/phase12_us.py` · new metric code: `src/quant_research/attribution.py`
· new signal code: `fundamentals.net_issuance`, `multiasset.cond_vol_exposure`,
`pit.wiki_sector_table` · workflow: `.github/workflows/phase12.yml` · tests:
`tests/test_phase12.py` · results: `results/phase12/` (tables in
`results/phase12/tables.md`).

## Verdict

- **Nothing clears DSR 0.95.** The best full-sample DSR is QV50's at 0.46
  (n = 1,309 trials). Every excess-vs-SPY DSR is about 0 under the
  predeclared trial dispersion. Under phase 11's narrower convention the best
  is MX50's at 0.50. No book is validated. No paper or live config was touched.
- **One candidate passed the predeclared paper-shadow rule: MX50.** MX50 is
  B50_honest and QV50 run as two separate sub-accounts with 50/50 capital.
  - Dev: Sharpe 0.849 vs 0.816, MDD −33.0% vs −33.7%.
  - Holdout: Sharpe 0.66 vs 0.44, MDD −11.6% vs −16.9%.
  - Full sample: excess DSR ≥ B50's.
  - It is written to `configs/candidates/mx50.yaml`
    (`validated: false`, `live_trading: false`; no job reads it).
- **MX50 does not beat QV50, which is already a paper shadow.**
  - Holdout Sharpe 0.66 vs 0.93, full-sample Sharpe 0.83 vs 0.85.
  - It sits between its two parents, as a 1/N mix should.
  - The owner already runs both accounts, so "shadowing" MX50 means watching
    the 50/50 sum of the existing B50 and QV50 paper books. No new bot is
    needed.
  - Read it as a vote to move weight from B50 toward QV50, not as a new edge.
- **The holdout is re-viewed and weak evidence.** Phases 10 and 11 scored B50,
  QV50, SPY and every ETF proxy on this window, and the brief quoted the
  results. Every phase-12 design choice was made knowing that value won
  2026.
- **What part B found, ranked by cost** (details below):
  1. Drawdown equals SPY's.
  2. A 1.9%/yr cost drag on B50.
  3. About 55% of B50's edge over SPY is factor exposure (extra market beta +
     momentum). The rest is alpha with t = 1.1.
  4. Unrewarded concentration risk.
  5. ±1.5 pt/yr of rebalance-day luck.
- **What the fixes did:**
  - The vol target cut B50's dev drawdown by 10.5 pt at the same Sharpe, but
    cost 2.6 pt/yr of CAGR and did not help in the holdout's momentum crash.
  - The hold buffer removed 1.2 pt/yr of costs and gave the same amount back
    in staler picks.
  - The AQR-style integrated composite lost to SPY in dev (Sharpe 0.69).

## What was run (all GitHub Actions; nothing heavy on the Mac)

| run | job | what |
|---|---|---|
| [46542291381](https://github.com/Riyu-D1/quant-research/actions/runs/46542291381) | gaps `[p12:gaps]` (attempt 2) | Ken French FF5 + MOM daily (to 2026-09-30), GICS sector history from 44 quarterly Wikipedia revisions, then all of part B on the dev window. Runtime 197 s. Attempt 1 was cancelled by me after 4 minutes (a polling mistake, not a failure). |
| [46544555292](https://github.com/Riyu-D1/quant-research/actions/runs/46544555292) | dev v1 `[p12:dev]` | All 8 candidates. Superseded: the MX50 implementation was band-starved (see Amendment). Kept as `results/phase12/dev_v1.json` and as log stage `dev_v1`. |
| [46545283574](https://github.com/Riyu-D1/quant-research/actions/runs/46545283574) | dev `[p12:dev]` | 8 candidates × 9 yearly episodes + 10 proxies, holdout sliced off before any signal was built. Finalists MX50, B50_vt, MF20_bvt. |
| [46545761764](https://github.com/Riyu-D1/quant-research/actions/runs/46545761764) | holdout `[p12:holdout]` | Finalists + B50_honest, QV50, SPY, ETFs, scored **once** on 2025-11-24 to 2026-11-23. The script refuses a second run. |

**Inputs.** All runs read the `phase11-inputs` artifact: the PIT feed, SEC
facts and ETF bars. No Alpaca keys or other secrets are used. Ken French and
Wikipedia are free and need no key.

**Reproduction.**
- B50_honest's nine dev years equal phase 11's baseline run bit for bit.
  Phase 11's own dev-stage rerun differed from that baseline by ≤ 0.23 pt/yr
  in 2022-25.
- SPY and QV50 match phase 11's dev run to < 1e-4 per day.
- The holdout P&L of B50, QV50 and SPY is $11,168 / $15,629 / $9,131, the
  same as phase 11 to the dollar.

**Trial accounting** (`results/holdout_log.jsonl`):
- Start: 1,033.
- Gaps: +189, giving 1,222.
  - 3 books × 9 years.
  - 2 books × 9 rebalance schedules × 9 years.
  - Zero-cost runs are not tradable and are not counted.
- Amendment: +9 for the superseded MX50 v1, giving 1,231.
- Dev: +72 (8 × 9), giving 1,303.
- Holdout: +6, giving **1,309**.
- The trial-Sharpe dispersion for the DSR is frozen to the phase-10 + phase-11
  dev candidates (σ = 0.26 total, 0.61 excess-vs-SPY). Adding many similar
  phase-12 variants therefore cannot lower the hurdle.
  SR* = 0.88 (total) and 2.0 (excess).

No GPU was needed, so there is no Kaggle MODELS string for this phase.

---

## Part A: how the top quant models work

Grades as in earlier phases. **A**: credible out-of-sample or
post-publication evidence after costs. **B**: mixed, or does not transfer
cleanly to a long-only, unlevered, daily, free-data book. **C**: in-sample
only.

### A1. Factor products (AQR-style combos, the benchmark ETFs, FF5 + momentum)

**Mechanism.**
- Rank stocks on a few characteristics and overweight the top:
  - value (cheap vs book, earnings or EBIT);
  - momentum (12-1 month return);
  - quality/profitability;
  - low risk.
- The premia are explained as compensation for risk, as behavioural
  under-reaction (momentum), or as limits to arbitrage.
- How the benchmark ETFs implement it:
  - **MTUM**: 6- and 12-month momentum, each divided by 3-year volatility,
    the top 125 names, cap × score weighted, issuers capped at 5%
    ([MSCI Momentum methodology](https://www.msci.com/indexes/documents/methodology/2_MSCI_Momentum_Indexes_Methodology_20250417.pdf);
    [MTUM 497K](https://www.sec.gov/Archives/edgar/data/1100663/000119312525302119/d28465d497k.htm)).
  - **QUAL**: ROE, debt/equity and earnings variability
    ([MSCI Quality](https://www.msci.com/index/methodology/latest/Quality)).
  - **VLUE**: sector-relative forward P/E, EV/CFO and P/B
    ([MSCI Enhanced Value](https://www.msci.com/index/methodology/latest/EV)).
  - **USMV**: a Barra minimum-variance optimisation with ±5% sector bands
    ([MSCI Min Vol](https://www.msci.com/index/methodology/latest/MinVol)).
  - **QVAL**: the cheapest decile by EBIT/TEV, then a quality and
    financial-strength screen
    ([Alpha Architect QV](https://funds.alphaarchitect.com/wp-content/uploads/compliance/etf/education/process_quantvalue.pdf)).
  - **QMOM**: 2-12 month momentum, then "frog-in-the-pan" smoothness
    ([Alpha Architect QM](https://funds.alphaarchitect.com/wp-content/uploads/compliance/etf/education/process_quantmomentum.pdf)).
- AQR's approach is to combine styles because value and momentum are
  negatively correlated
  ([Asness, Moskowitz & Pedersen 2013](https://doi.org/10.1111/jofi.12021)).
  In long-only portfolios they integrate the scores into one ranking rather
  than mixing single-style portfolios
  ([Fitzgibbons et al. 2017](https://doi.org/10.3905/joi.2017.26.4.153)).
- FF5 + MOM is the yardstick:
  - market, size, value, profitability, investment
    ([Fama & French 2015](https://doi.org/10.1016/j.jfineco.2014.10.010));
  - momentum ([Carhart 1997](https://doi.org/10.1111/j.1540-6261.1997.tb03808.x));
  - daily factor files from the
    [Ken French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library.html).

**Evidence after costs.**
- Value, momentum and profitability survive long samples and many markets
  ([AMP 2013](https://doi.org/10.1111/jofi.12021);
  [QMJ, Asness, Frazzini & Pedersen 2019](https://doi.org/10.1007/s11142-018-9470-2)).
- Low-turnover strategies (size, value, profitability) keep significant net
  spreads, and few high-turnover ones do. A buy/hold spread is the best cost
  fix ([Novy-Marx & Velikov 2016](https://doi.org/10.1093/rfs/hhv063)).
- A large manager's real costs from $1.7 tn of live trades are "an order of
  magnitude smaller than previous studies suggest"
  ([Frazzini, Israel & Moskowitz 2018](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3229719)).
  Our 5 bps + half-spread model is therefore conservative for liquid
  S&P names.
- Long positions earn about half of momentum's profit and 60% of value's.
  Value is weak among the largest stocks
  ([Israel & Moskowitz 2013](https://doi.org/10.1016/j.jfineco.2012.11.005)).
  That caps what a long-only S&P 500 book can harvest.
- Live factor products disappoint relative to their paper histories. Causes
  are overfitting, crowding, fat left tails, and diversification that
  vanishes in crises
  ([Arnott, Harvey, Kalesnik & Linnainmaa 2019](https://doi.org/10.3905/jpm.2019.45.4.018)).
  Anomalies lose about a third after publication
  ([McLean & Pontiff 2016](https://doi.org/10.1111/jofi.12365)).
- **Measured here (part B):** over 2017-2025 every benchmark factor ETF has a
  **negative** FF5 + MOM alpha: MTUM −0.4%, QUAL −0.6%, USMV −0.9%,
  VLUE −2.7%, QMOM −0.9% and QVAL −1.6% per year. They deliver factor beta
  minus fees and frictions, not alpha.

**Reproducible with free daily data, no leverage?** Yes, and it is what B50
and QV50 already are. Prices come from Alpaca and fundamentals from SEC
XBRL, used point-in-time. **Grade A** for the premia; **B** for capturing
them long-only in large caps.

### A2. Time-series momentum / trend following (managed futures)

**Mechanism.** Go long markets that rose over the past 1-12 months and short
those that fell. Positions are sized by inverse volatility across about 50+
futures markets
([Moskowitz, Ooi & Pedersen 2012](https://doi.org/10.1016/j.jfineco.2011.11.003)).

**Evidence.**
- It was profitable in every decade since 1880
  ([Hurst, Ooi & Pedersen 2017](https://doi.org/10.3905/jpm.2017.44.1.015)).
- Its returns are positively skewed, and it is best in the worst equity and
  bond markets. Restricting it from being long equities raises the crisis
  payoff but lowers the average return
  ([Hamill, Rattray & Van Hemert 2016, Man AHL](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2831926)).
- Long-only on one index: the 10-month SMA cuts drawdowns but whipsaws
  ([Faber 2007](https://doi.org/10.3905/jwm.2007.674809)).
- The ETFs:
  - **DBMF** replicates the pre-fee exposures of the SG CTA index with about
    10 futures ([iMGP](https://www.imgp.com/us/dbmf/)).
  - **KMLM** trades 22 commodity, currency and bond futures long and short
    ([KraneShares](https://kfafunds.com/resources/factsheet/kmlm_factsheet.pdf)).
- **Measured here:**
  - DBMF/KMLM have FF5 + MOM betas near 0 and R² ≈ 0.1. In 2022 they made
    +26% / +32% while B50 lost 23%.
  - Their dev Sharpe was only 0.31 / 0.18. They are diversifiers, not
    return engines.

**Reproducible?** Only partly. The real thing needs futures, shorting and
implicit leverage, all out of reach here. Phase 10 built the long-only,
unlevered ETF version (TS2/PF3): drawdowns fell, returns were T-bill-plus,
and a 50/50 blend with B50 halved the MDD but cost about 12 pt/yr. **Grade
A** for the futures version, **B** for ours.

### A3. Volatility targeting and risk parity

**Mechanism.**
- Scale exposure inversely to recent volatility. Volatility clusters, and
  for equities high volatility comes with falling prices (the leverage
  effect).
- Risk parity sizes asset classes by risk and then levers the result
  ([Asness, Frazzini & Pedersen 2012](https://doi.org/10.2469/faj.v68.n1.1)).

**Evidence.**
- Vol-managed factors earn large in-sample alphas
  ([Moreira & Muir 2017](https://doi.org/10.1111/jofi.12513)).
- Across 103 strategies, real-time versions do **not** beat the unmanaged
  ones ([Cederburg et al. 2020](https://doi.org/10.1016/j.jfineco.2020.04.015)).
- Across 60+ assets since 1926, vol targeting raises the Sharpe ratio for
  equities and credit and cuts extreme returns in every asset class
  ([Harvey et al. 2018, Man AHL](https://doi.org/10.3905/jpm.2018.45.1.014)).
- Conventional targeting can *increase* drawdowns. Adjusting only in vol
  extremes is more robust
  ([Bongaerts, Kang & van Dijk 2020](https://doi.org/10.1080/0015198X.2020.1790853)).

**Reproducible?**
- The de-risking half, yes: move part of the book to T-bills. That is
  candidate B50_vt.
- The levering half, and unlevered risk parity (bond-heavy, worst year 2022,
  phase 10), no.
- **Grade B.**

### A4. Low volatility / betting against beta (long-only)

**Mechanism.** Leverage-constrained investors bid up high-beta stocks, so
low-beta stocks earn more per unit of risk. Benchmarked managers cannot
arbitrage this away
([Frazzini & Pedersen 2014](https://doi.org/10.1016/j.jfineco.2013.10.005);
[Blitz & van Vliet 2007](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=980865)).

**Evidence.**
- BAB is long *levered* low-beta stocks.
- Long-only low-vol is mostly a profitability, size and value tilt
  ([Novy-Marx 2014](https://www.nber.org/papers/w20591)).
- **Measured here:** USMV had a dev Sharpe of 0.61 vs SPY's 0.73, with the
  same −33% drawdown in 2020. Its holdout MDD (−6.5%) was the best of the
  equity products. Phase 10's long-only residual low-vol book (LV1) failed.

**Reproducible?** The long-only tilt is reproducible. It is one leg of
candidate MF20 here. The BAB premium needs leverage and is out of reach.
**Grade B.**

### A5. Earnings and event signals

- **Post-earnings drift and revisions.**
  - Under-reaction to earnings news
    ([Chan, Jegadeesh & Lakonishok 1996](https://doi.org/10.1111/j.1540-6261.1996.tb05222.x)).
  - In large caps, PEAD "has been non-existent since 2006"
    ([Martineau 2022](https://doi.org/10.1561/104.00000122)).
  - Phase 10's SUE book reached Sharpe 0.63, below SPY.
  - Analyst revisions need I/B/E/S, which is not free. Out of reach.
- **Accruals.** Sloan's anomaly has decayed to "no longer reliably positive"
  in the US
  ([Green, Hand & Soliman 2011](https://doi.org/10.1287/mnsc.1110.1320)).
- **Issuance and buybacks.**
  - Net share issuance predicts returns more significantly than size, B/M or
    momentum
    ([Pontiff & Woodgate 2008](https://doi.org/10.1111/j.1540-6261.2008.01335.x)).
  - It is pervasive in big stocks too
    ([Fama & French 2008](https://doi.org/10.1111/j.1540-6261.2008.01371.x)).
  - Free from SEC dei share counts. Added here as a leg of MF20, with a
    split guard.
- **Grades:** B for issuance; C for PEAD in large caps today.

### A6. Regime and crash protection

- Momentum crashes are partly forecastable. They cluster in rebounds after
  high-volatility bear markets
  ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002)).
- Scaling momentum by its own volatility "virtually eliminates crashes" in
  long-short WML
  ([Barroso & Santa-Clara 2015](https://doi.org/10.1016/j.jfineco.2014.11.010)).
- What the repo already tested:
  - Phase 10's binary crash overlay (SPY < SMA200 and high volatility)
    whipsawed on the holdout.
  - Phase 11's stress reset protected the downside but added no alpha.
- **Grade B** for long-only books.

### A7. What the big shops say about their edge

- **Renaissance (Medallion).**
  - 1988-2018: $100 grew to $398.7 m, a 63.3% compound gross return.
  - It never had a down year, and its market beta and factor loadings were
    negative ([Cornell 2020](https://doi.org/10.3905/jpm.2020.1.128)).
  - Robert Mercer is quoted as saying it was right on only about **50.75%**
    of trades, over millions of short-term long and short positions
    (Zuckerman 2019, via Cornell).
  - The edge is huge breadth at short horizons. Grinold's fundamental law:
    IR ≈ IC × √breadth
    ([Grinold 1989](https://doi.org/10.3905/jpm.1989.409211)).
- **Two Sigma.**
  - It describes "the scientific method" applied to "over a thousand diverse
    sources" of data ([Two Sigma](https://www.twosigma.cn/about/approach/)).
  - It builds "a long list of individually small signals" that only paint a
    picture together
    ([Two Sigma 2026](https://www.twosigma.com/articles/anything-can-be-language-now-my-thoughts-on-the-future-of-features-research/)).
  - Changes go through controlled, randomised tests before adoption
    ([Two Sigma 2025](https://www.twosigma.com/articles/the-innovation-equation-curiosity-x-the-scientific-method-at-two-sigma/)).
- **AQR.**
  - Implementation choices can explain why one value manager beats another:
    signal construction, weighting, combining styles, cost-aware trading
    ([Israel, Jiang & Ross 2018, "Craftsmanship alpha"](https://doi.org/10.3905/jpm.2018.44.2.023)).
  - Measure costs from your own fills
    ([Frazzini, Israel & Moskowitz 2018](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3229719)).
- **Man AHL.**
  - Risk scaling ([Harvey et al. 2018](https://doi.org/10.3905/jpm.2018.45.1.014)).
  - Trend as crisis alpha
    ([Hamill et al. 2016](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2831926)).

**Honest reach for a daily, retail-sized, free-data, long-only bot:**

| big-shop ingredient | within reach? |
|---|---|
| Thousands of small, short-horizon signals × millions of trades (Medallion's breadth) | **No.** No intraday data, no shorting, and a 2% band + $1 floor on a $100k book. |
| Alternative data (1,000+ sources) | **No.** Only prices, SEC filings and Wikipedia are free. |
| Futures, shorting, leverage (trend, BAB, risk parity) | **No** (the brief rules them out). Long-only proxies only. |
| A few slow, documented premia, point-in-time | **Yes.** This is what we do. |
| Cost discipline (buy/hold spreads, fewer trades) | **Yes.** B50 has 1.9%/yr to save (part B). |
| Risk scaling, de-risking to cash | **Yes**, de-risk only. |
| Honest trial accounting and preregistration | **Yes**, and most retail backtests lack it. |

---

## Part B: gap analysis (dev 2017-01-03 to 2025-11-21, PIT universe, holdout sealed)

All numbers come from `results/phase12/gaps.json`. Sharpe is measured vs
BIL, and costs are the half-spread + 5 bps model used since phase 8.

### B1. Side-by-side (dev)

| book | CAGR | Sharpe | Sortino | MDD | Calmar | xs-SPY AR | IR vs SPY | DSR (n=1,222) | DSR xs-SPY |
|---|---|---|---|---|---|---|---|---|---|
| SPY | +14.8% | 0.73 | 1.01 | −33.8% | 0.44 | 0.0% | — | 0.33 | — |
| **B50_honest** | **+19.5%** | **0.81** | 1.16 | **−33.7%** | 0.58 | **+4.9%** | 0.51 | 0.43 | 0.00 |
| **QV50** | +18.0% | **0.85** | 1.21 | −32.3% | 0.56 | +2.9% | 0.64 | 0.47 | 0.00 |
| MTUM | +15.6% | 0.69 | 0.96 | −34.1% | 0.46 | +1.3% | 0.14 | — | — |
| QUAL | +14.1% | 0.69 | 0.98 | −34.1% | 0.42 | −0.5% | −0.11 | — | — |
| USMV | +10.8% | 0.61 | 0.85 | −33.1% | 0.33 | −4.1% | −0.49 | — | — |
| VLUE | +9.2% | 0.43 | 0.59 | −39.5% | 0.23 | −4.6% | −0.54 | — | — |
| QMOM | +11.8% | 0.47 | 0.64 | −40.5% | 0.29 | −0.5% | −0.03 | — | — |
| QVAL | +9.3% | 0.40 | 0.56 | −51.2% | 0.18 | −3.7% | −0.27 | — | — |
| DBMF (from 2019-05) | +5.9% | 0.31 | 0.41 | −20.0% | 0.29 | −9.8% | −0.43 | — | — |
| KMLM (from 2020-12) | +4.7% | 0.18 | 0.25 | −27.9% | 0.17 | −9.5% | −0.39 | — | — |
| 60/40 | +9.8% | 0.68 | 0.94 | −21.9% | 0.45 | −5.4% | −0.74 | — | — |

ETFs are benchmarks, not trials, so they have no DSR. In dev, both of our
books beat every ETF on CAGR, Sharpe and Sortino. Where we fall short is
drawdown, against 60/40 and managed futures, and statistical significance:
every excess DSR is 0. On the re-viewed holdout, B50 beat only 4 of the 10
proxies (phase 11).

### B2. Factor attribution (daily excess of RF on FF5 + MOM, Newey-West t)

| book | alpha/yr (t) | Mkt | SMB | HML | RMW | CMA | MOM | R² | resid vol | resid IR |
|---|---|---|---|---|---|---|---|---|---|---|
| SPY | +0.1% (0.3) | 0.96 | −0.07 | 0.01 | 0.05 | 0.03 | −0.01 | 0.99 | 2.2% | 0.07 |
| **B50_honest** | **+3.0% (1.1)** | **1.08** | 0.05 | 0.06 | 0.01 | 0.03 | **0.24** | 0.86 | **8.2%** | 0.37 |
| **QV50** | **+2.8% (2.1)** | 0.97 | 0.05 | −0.01 | **0.19** | 0.02 | −0.03 | 0.95 | 4.1% | **0.68** |
| MTUM | −0.4% (−0.2) | 1.03 | −0.11 | −0.02 | −0.16 | 0.01 | 0.32 | 0.91 | 6.2% | −0.07 |
| QUAL | −0.6% (−0.5) | 0.95 | −0.08 | −0.05 | 0.15 | 0.03 | −0.06 | 0.95 | 3.9% | −0.16 |
| VLUE | −2.7% (−1.6) | 0.98 | 0.11 | 0.29 | 0.06 | 0.15 | −0.08 | 0.93 | 5.2% | −0.51 |
| DBMF | +2.5% (0.6) | 0.10 | −0.02 | 0.08 | −0.13 | 0.12 | 0.16 | 0.08 | 12.5% | 0.20 |

**How much of B50's edge is real alpha?** B50 earned +17.9%/yr over RF
against SPY's +13.1%, a gap of 4.8 pt/yr. Of that gap:
- **+1.6 pt** is extra market beta (β 1.08 vs 0.96).
- **+1.1 pt** is momentum exposure (MOM β 0.24), which MTUM sells for 15 bps.
- **+2.9 pt** is alpha, but with t = 1.1. That is not distinguishable from 0:
  its 95% interval spans roughly −2% to +8%.
- About −0.8 pt comes from the other factors.

So **about 55% of B50's excess is factor exposure**. Its alpha is positive in
only 4 of 9 dev years.

QV50 has the more credible alpha: 2.8%/yr with t = 2.1, positive in 8 of 9
years, from a clean profitability tilt (RMW β 0.19) with almost no extra
beta.

### B3. Drawdown anatomy (worst 5, dev)

B50_honest. Each window runs from peak to trough. The "market part" is
B50's market beta times the market's return in the window.

| peak → trough | B50 | SPY | QV50 | MTUM | USMV | DBMF | 60/40 | market part | residual | worst names |
|---|---|---|---|---|---|---|---|---|---|---|
| 2020-02-19 → 03-23 | −33.7% | −33.8% | −32.3% | −34.1% | −33.0% | −6.9% | −21.9% | −42.1% | +3.3% | LRCX, KLAC, NVDA |
| 2025-02-19 → 04-08 | −23.5% | −18.8% | −17.0% | −20.9% | −8.6% | −7.2% | −11.2% | −23.6% | −3.7% | UAL, EXPE, SYF |
| 2022-01-04 → 07-14 | −23.1% | −20.3% | −19.2% | −25.4% | −11.8% | +26.4% | −15.7% | −24.7% | −4.6% | F, NVDA, MOS |
| 2018-09-04 → 12-24 | −22.5% | −18.3% | −21.1% | −21.3% | −11.1% | n/a | −11.0% | −23.9% | −2.0% | HFC, AMZN, M |
| 2024-06-18 → 08-07 | −15.7% | −5.1% | −6.5% | −11.5% | +2.2% | −8.4% | −2.3% | −6.2% | **−10.8%** | SMCI, LRCX, CMG |

- Four of the five are **market drawdowns amplified by β > 1**.
- The fifth (mid-2024) is **pure stock-specific risk**: three momentum names
  lost 10 pt while SPY fell 5%.
- No equity product escaped 2020.
- Only 60/40, USMV and managed futures were materially shallower. Managed
  futures made money in 2022.
- QV50's worst five are the same market episodes with β ≈ 1 and small
  residuals (see `results/phase12/tables.md`).

### B4. Turnover, costs, concentration, sectors

| | B50_honest | QV50 |
|---|---|---|
| AR gross → net | 21.4% → 19.5% | 18.5% → 18.0% |
| **cost drag** | **1.9 pt/yr** | 0.5 pt/yr |
| turnover | 10.8× book/yr | 3.1× |
| trades/yr | 257 | 224 |
| names (effective N) | 6 (6.0) | 20 (20.0) |
| distinct names 2017-25 | 114 | 111 |
| idiosyncratic share of variance | 14% | 5% |
| top-3 names' share of the sleeve's gross gain | 63%-170% every year | 25%-95% |
| sector allocation effect (Brinson vs cap-weighted members) | +0.7%/yr | −1.0%/yr |
| stock selection within sectors | +3.9%/yr | +3.9%/yr |
| largest active sector weights | HC −13%, CD +10%, Fin −9%, Comm +8% | CD +17%, Ind +10%, HC −8%, Fin −7% |

- The benchmark is PIT members weighted by market cap (SEC share counts ×
  close). It tracks SPY with correlation 0.89. Every member had a GICS
  sector.
- B50's and QV50's active returns (book − SPY) correlate only **0.21**, so
  the two styles diversify each other.

### B5. Sensitivity to the rebalance day

Each book was re-ranked only on the given day, with the pick list frozen in
between.

| B50_honest | daily | Mon | Tue | Wed | Thu | Fri | month d1 | d6 | d11 | d16 |
|---|---|---|---|---|---|---|---|---|---|---|
| CAGR | 19.5% | 19.5% | 18.3% | 19.3% | 19.4% | **21.3%** | 19.2% | 20.4% | 18.9% | 18.8% |
| Sharpe | 0.81 | 0.82 | 0.77 | 0.81 | 0.81 | 0.88 | 0.80 | 0.84 | 0.79 | 0.79 |
| turnover/day | 0.043 | 0.019 | 0.020 | 0.020 | 0.020 | 0.019 | 0.010 | 0.010 | 0.010 | 0.010 |

- **B50's CAGR spans 3.0 pt** (18.3%-21.3%) across nine equally reasonable
  schedules. That is ±1.5 pt of pure timing luck on a 4.9 pt edge
  ([Hoffstein, Faber & Braun 2020](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3673910)).
- QV50 spans 0.9 pt.
- Weekly refreshes halve B50's turnover at about the same return, but no
  single weekday was picked (that would select on luck).

### B6. Gaps ranked by what they cost us

| # | gap | measured cost | fixable here? |
|---|---|---|---|
| 1 | **Drawdown = SPY's.** B50's beta is 1.08, its down-capture 1.10, and the market leg explains ≥ 100% of 4 of its 5 worst drawdowns. | MDD −33.7% vs −21.9% (60/40) and −20.0% (DBMF): **~12 pt of MDD** | Only by de-risking (vol target to cash) or adding a diversifier (phase 10's PF3). |
| 2 | **Cost drag** from daily re-ranking of a 6-name sleeve. | **1.9 pt/yr**, 39% of B50's excess over SPY | Buffer / slower refresh (candidate B50_buf). |
| 3 | **Edge is mostly beta.** About 55% of the excess is extra market beta + momentum; alpha t = 1.1. | ~2.7 pt/yr of the 4.9 pt is cheap factor exposure | Diversify the source of alpha (MX50, MF20). |
| 4 | **Unrewarded concentration.** Residual vol 8.2% with residual IR 0.37 (QV50: 4.1%, 0.68). | The 2024 −15.7% drawdown vs SPY −5.1% was −10.8 pt residual | Breadth (20-name sleeves). |
| 5 | **Timing luck.** | ±1.5 pt/yr of B50's CAGR depends on the rebalance day | Indirectly: a buffer and breadth reduce it. |
| 6 | Sector tilts. | +0.7 (B50) / −1.0 (QV50) pt/yr: mixed sign, noise-sized | Not built (predeclared as rejected). |

---

## Part C: fixes, built and tested

The candidates were predeclared after the gaps run and before any scoring
(spec part 2). Every candidate holds 50% SPY, ranks only PIT members, pays
the same costs, uses no leverage, and parks any freed share in BIL.

| candidate | gap | what it is |
|---|---|---|
| B50_buf | 2 | B50 with a buy/hold buffer: a held name stays while it ranks in the top 12 ([Novy-Marx & Velikov 2016](https://doi.org/10.1093/rfs/hhv063)). |
| B50_vt | 1 | B50 × an unlevered conditional vol target on the whole book. Exposure = min(1, 80th pct of its trailing 3-year 21-day vol / today's 21-day vol), in 0.1 steps ([Bongaerts et al. 2020](https://doi.org/10.1080/0015198X.2020.1790853)). |
| MX50 | 3, 4 | ½ B50 + ½ QV50, as two sub-accounts ("mix"). |
| MF20 | 3, 4 | An integrated composite (mom, value, quality, low-risk and net issuance, equal weight), top 20 ("integrate", [Fitzgibbons et al. 2017](https://doi.org/10.3905/joi.2017.26.4.153)). |
| MF20_bvt | 1-4 | End model: MF20 + buffer (top 40) + vol target. |

### Dev walk-forward (2017-01-03 to 2025-11-21; DSR at n = 1,303)

| book | CAGR | Sharpe | Sortino | MDD | Calmar | xs-SPY | FF alpha (t) | mkt β | turnover/day | cost/yr | DSR | DSR xs-SPY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | +14.8% | 0.73 | 1.01 | −33.8% | 0.44 | 0.0% | +0.1% (0.3) | 0.96 | 0.002 | 0.1% | 0.32 | — |
| **B50_honest** (bar) | **+19.6%** | **0.816** | 1.16 | **−33.7%** | 0.58 | +4.9% | +3.0% (1.1) | 1.08 | 0.043 | 1.6% | 0.42 | 0.00 |
| QV50 (ref.) | +18.0% | 0.849 | 1.21 | −32.3% | 0.56 | +2.9% | +2.8% (2.1) | 0.97 | 0.012 | 0.45% | 0.46 | 0.00 |
| B50_buf | +19.5% | 0.806 | 1.13 | −36.5% | 0.53 | +4.9% | +3.0% (1.1) | 1.10 | **0.010** | **0.35%** | 0.41 | 0.00 |
| **B50_vt** | +17.0% | 0.821 | 1.15 | **−23.2%** | **0.74** | +2.0% | +3.9% (1.2) | 0.82 | 0.046 | 1.7% | 0.43 | 0.00 |
| **MX50** | +18.8% | **0.849** | 1.21 | −33.0% | 0.57 | +3.8% | +2.8% (1.7) | 1.03 | 0.028 | 1.0% | 0.46 | 0.00 |
| MF20 | +13.5% | 0.687 | 0.96 | −34.1% | 0.40 | −1.2% | −0.8% (−0.6) | 0.91 | 0.029 | 1.1% | 0.28 | 0.00 |
| MF20_bvt | +11.5% | 0.669 | 0.92 | −24.7% | 0.46 | −3.5% | −0.3% (−0.2) | 0.72 | 0.010 | 0.3% | 0.27 | 0.00 |

The ETF rows are as in B1.

Per-year total returns (%):

| year | SPY | B50 | QV50 | B50_buf | B50_vt | MX50 | MF20 | MF20_bvt |
|---|---|---|---|---|---|---|---|---|
| 2017 | +20.5 | +26.8 | +23.3 | +27.6 | +26.5 | +25.1 | +22.9 | +23.0 |
| 2018 | −5.7 | −3.7 | −2.1 | −4.0 | −5.3 | −2.9 | −3.3 | −3.8 |
| 2019 | +32.0 | +28.4 | +37.9 | +31.3 | +23.6 | +33.2 | +26.4 | +18.7 |
| 2020 | +18.6 | +33.6 | +25.9 | +24.8 | +26.4 | +29.7 | +15.0 | +6.4 |
| 2021 | +30.7 | +19.8 | +34.7 | +23.9 | +20.6 | +27.3 | +26.7 | +27.6 |
| 2022 | −19.0 | −10.2 | −15.7 | −4.3 | −12.1 | −12.9 | −12.1 | −12.1 |
| 2023 | +25.9 | +33.7 | +30.0 | +29.2 | +33.7 | +31.8 | +18.9 | +21.1 |
| 2024 | +26.1 | +34.2 | +24.8 | +41.2 | +32.3 | +29.5 | +19.7 | +21.1 |
| 2025* | +13.1 | +19.7 | +11.5 | +11.2 | +14.5 | +15.6 | +11.9 | +6.5 |

\*2025 runs to 2025-11-21. The rest of 2025 is inside the holdout.

**Finalists (predeclared rule):** the top 2 by dev Sharpe among candidates
with dev MDD ≥ B50 − 2 pt, plus the end model. That gave **B50_vt, MX50 and
MF20_bvt**. B50_buf was excluded on MDD (−36.5%).

### Holdout, scored once (2025-11-24 to 2026-11-23; full-sample DSR at n = 1,309, SR* 0.88)

| book | holdout P&L ($100k) | CAGR | Sharpe | MDD | full CAGR | full Sharpe | full MDD | full DSR | full DSR xs-SPY (predeclared / phase-11 conv.) |
|---|---|---|---|---|---|---|---|---|---|
| SPY | $9,131 | +9.2% | 0.42 | −11.5% | +14.2% | 0.70 | −33.8% | 0.29 | — |
| B50_honest | $11,168 | +11.3% | 0.44 | −16.9% | +18.7% | 0.78 | −33.7% | 0.38 | 0.00 / 0.29 |
| QV50 | $15,629 | +15.8% | **0.93** | −8.5% | +17.7% | **0.85** | −32.3% | **0.46** | 0.00 / 0.45 |
| **MX50** | $13,399 | +13.5% | 0.66 | −11.6% | +18.3% | 0.83 | −33.0% | 0.44 | 0.00 / **0.50** |
| B50_vt | $9,756 | +9.8% | 0.39 | −15.8% | +16.3% | 0.77 | **−23.2%** | 0.37 | 0.00 / 0.07 |
| MF20_bvt | $15,430 | +15.6% | **1.12** | **−6.9%** | +11.9% | 0.70 | −24.7% | 0.29 | 0.00 / 0.00 |
| MTUM | $6,439 | +6.5% | 0.24 | −30.0% | | | | | |
| QUAL | $12,223 | +12.3% | 0.65 | −9.0% | | | | | |
| USMV | $8,577 | +8.6% | 0.53 | −6.5% | | | | | |
| VLUE | $41,562 | +42.0% | 1.50 | −16.6% | | | | | |
| DBMF | $15,828 | +16.0% | 0.95 | −6.7% | | | | | |
| KMLM | $13,979 | +14.1% | 0.75 | −9.6% | | | | | |
| QMOM | $1,983 | +2.0% | 0.08 | −23.9% | | | | | |
| QVAL | $29,275 | +29.5% | 1.63 | −7.9% | | | | | |
| 60/40 | $5,437 | +5.5% | 0.23 | −6.9% | | | | | |

### Promotion checks (predeclared)

| leg | MX50 | B50_vt | MF20_bvt |
|---|---|---|---|
| 1. dev Sharpe > B50 (0.816) and dev MDD ≥ B50 (−33.7%) | ✓ 0.849 / −33.0% | ✓ 0.821 / −23.2% | ✗ 0.669 |
| 2. holdout Sharpe > B50 (0.44) and holdout MDD ≥ B50 − 2 pt | ✓ 0.66 / −11.6% | ✗ 0.39 | ✓ 1.12 / −6.9% |
| 3. full excess DSR ≥ B50's | ✓ | ✗ | ✗ |
| **paper shadow** | **yes** | no | no |
| validated (also needs full DSR ≥ 0.95) | no (0.44) | no | no |
| (info) beats QV50 on holdout Sharpe | ✗ | ✗ | ✓ |
| (info) proxies beaten on holdout Sharpe | 6/10 | 3/10 | 8/10 |

## Reading the results

1. **Drawdown (gap 1).**
   - Conditional vol targeting did what it promises in market crashes. Dev
     MDD fell from −33.7% to −23.2% at the same Sharpe (0.82), and the
     Calmar ratio rose from 0.58 to 0.74.
   - It cost 2.6 pt/yr of CAGR (average exposure 0.83-1.0 by year).
   - It did **not** help on the holdout. B50's 2026 drawdown was a momentum
     crash (MTUM −30%, QMOM −24%) without a market-wide vol spike, so the
     overlay was only partly engaged (33% of days below 1, minimum 0.7).
     Holdout Sharpe 0.39 vs 0.44.
   - This matches Cederburg et al.: it is a risk-preference dial, not alpha.
2. **Costs (gap 2).**
   - The buffer cut B50's costs from 1.6% to 0.35% per year and its
     turnover by 77%.
   - Gross return fell by the same amount, so CAGR was unchanged
     (19.5% vs 19.6%) and MDD was worse (−36.5%).
   - B50's edge lives in very fresh momentum picks (phase 9's "the edge sits
     at the top of the ranking", now confirmed on the PIT universe). The
     1.9 pt/yr cost drag is the price of that signal, not waste we can
     simply cut.
3. **Beta, concentration and one style per book (gaps 3-4).**
   - **Mixing works; integrating did not.**
   - MX50 lifted dev Sharpe from 0.816 to 0.849 and residual IR from 0.37
     to 0.56, at two-thirds of B50's turnover, because the two books' active
     returns correlate only 0.21.
   - The AQR-style integrated composite (MF20) lost to SPY in dev:
     −0.8%/yr alpha and Sharpe 0.69. That is consistent with the negative
     alphas of every factor ETF in B2 over 2017-2025, where value (VLUE
     −4.6%/yr vs SPY) and low volatility (USMV −4.1%/yr) lagged badly. The
     five legs were not scored separately (that would be five more trials),
     so which leg cost most is not measured. Fitzgibbons et al.'s "integrate" result is about harvesting known
     premia efficiently; it cannot create premia the sample did not pay.
   - MF20_bvt's holdout (Sharpe 1.12, the best of our books, beating 8 of
     10 proxies) is the textbook case of a value + low-vol tilt in a value
     year, after failing dev. The rule correctly refuses it.
4. **DSR.** With 1,309 trials and a frozen dispersion that includes
   phase 10's multi-asset books, the excess-vs-SPY hurdle is SR* ≈ 2.0.
   Nothing long-only in large caps clears that. Under phase 11's narrower
   convention (SR* 0.66) the best is MX50 at 0.50, followed by QV50 at 0.45
   and B50 at 0.29. All three are well short of 0.95.

## Recommendation

**Promote MX50 to paper shadow**, as the predeclared rule requires. In
practice, track the 50/50 combined equity of the existing B50 and QV50
paper accounts. That needs no new bot, config or secret:
`configs/candidates/mx50.yaml` documents it, and no job reads it.

The plain reading is that **QV50 alone is at least as good as MX50** on the
full-sample Sharpe, DSR and holdout. Nothing found in phase 12 beats QV50's
risk-adjusted record, and none of B50, QV50 or MX50 has a statistically
proven edge over SPY.

If a smaller drawdown matters more than return, B50_vt (or a vol-targeted
QV50, not tested) is the documented dial: about −10 pt of MDD in market
crashes for about −2.5 pt/yr of CAGR. It is a choice for Riyansh, not an
out-of-sample win.

## Amendment (stated in the spec)

The first dev run built MX50 by summing the two books' daily targets into
one account.
- The sim, like the live bot (both use the same `micro.weights_step`), only
  buys when the target exceeds the current weight by the 2% band. Every
  QV50-only name had a 1.25% target, so it could never be opened.
- About 25% of the book idled in cash: dev beta 0.82, Sharpe 0.818, and
  2019 +23.7% vs +33.2% for the average of its parents.
- MX50 was re-run as two sub-accounts. The v1 numbers stay in
  `results/phase12/dev_v1.json` and in the log (stage `dev_v1`), and the
  9 v1 windows count as trials.
- The same band limit applies to any future book. **At a 50% core, a
  sleeve cannot hold more than 25 names**, because each must have a target
  of at least 2%. When the vol target scales a 20-name sleeve below 0.8,
  newly picked names cannot be opened either (part of MF20_bvt's de-risking
  came from this).

## Caveats

- **Re-viewed holdout.** See the verdict. One year has a Sharpe standard
  error of about ±1.
- **Membership, sector and factor data** are free sources with known small
  errors (phase-11 audit).
  - Sectors for names that left before the current map come from
    Wikipedia's historical "GICS Sector" column, using the latest label seen
    for each symbol.
  - The FF factors end 2026-09-30, so holdout attributions cover about 210
    of 251 days.
- **dei share counts are not split-adjusted.** Net-issuance ratios outside
  [0.75, 1.33] over 12 months are set to missing, which also drops genuine
  large stock-financed mergers.
- **MX50's daily series** is computed from the two sub-account books (each a
  full sim). Its turnover and cost are the capital-weighted means of the
  parts'.

## What would change the verdict

- **Paper time.** The B50 and QV50 paper accounts now give MX50's forward
  record for free. A year of QV50 ≥ B50 on live paper would make switching
  weight toward QV50 an evidence-based choice.
- **A genuinely new, low-correlation return source.** By the fundamental
  law, adding QV50 to B50 helped because ρ ≈ 0.2. The next candidates with
  that property are not more large-cap equity factors. They are the long-only
  trend diversifier from phase 10 (PF3, −17% MDD) and, if the brief ever
  allows futures, a real managed-futures sleeve.
