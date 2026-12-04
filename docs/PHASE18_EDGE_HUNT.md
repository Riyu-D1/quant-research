# Phase 18: hunting for a real edge, honestly

> Status: **done. No edge found.** Everything in "Declaration" and "The
> predeclared tests" was committed before any phase-18 score; the results
> were filled in after the once-only runs (data, dev, amendment 2, holdout).

## In plain English

**The question.** After 17 phases and 1,809 counted trials, nothing in this
repo beats SPY after costs. Can *anything* we can build for free (no
leverage, no shorting, no paid data) earn a real edge: beat SPY on return
per unit of tracking risk, with smaller falls, and survive a correction for
how many ideas we have tried?

**What "an edge" means here (fixed before any test).** A candidate passes
only if, after costs, out of sample:

1. its **information ratio vs SPY is above 0.3** over 2007-2023,
2. its **worst fall is no worse than SPY's and never past 20%**,
3. its **deflated Sharpe is at least 0.95** (Bailey & López de Prado),
   counting every trial ever logged here (n ≈ 1,826 at the dev stage),
4. it holds up on a **held-out 2024-2026 window looked at once**
   (IR above 0, drawdown rule again), and
5. on the **real ETFs since 2019** its Sharpe beats SPY, 60/40, the SPY
   200-day rule, B50p, QV50p and META.

A softer bar, "**a smaller-drawdown record near market return**", is also
predeclared. It is *not* an edge. Passing it only earns a record-only shadow
book (off by default) and a 6-12 month forward-paper plan.

**What the tests found (summary; details below).**

| question | answer (after costs, out of sample) | verdict |
|---|---|---|
| Does anything beat SPY on risk-adjusted terms *and* survive the trial count? | No. Every one of 19 variants has a **negative IR vs SPY** over 2007-2023 (−0.17 to −0.44); no deflated Sharpe reaches 0.95 | **No edge** |
| Does a diversified trend core fix phase 17's ~3 pts/yr cost? | No. It cuts the worst fall from −55% to −10..−24%, but costs **2.4 to 7.4 points a year** vs SPY over 2007-2026 | A drawdown dial, a dear one |
| Does memory help (four-way ablation)? | No. As predeclared it never acted (support cap, amendment 2); fixed, it beat the static mix but lost to the one-line trend rule and to its own shuffled control, with worse calibration than the base rate | **Memory does not count** |
| Does volatility management help? | No. Real-time vol targeting kept a higher Sharpe than SPY's on 2007-2026 (0.61 vs 0.55) at −2 pts/yr, but IR −0.30; Moreira-Muir's version lost 4.6 pts/yr | Matches Cederburg et al. |
| Can the LLM layer be scored? | **Not yet**: zero post-cutoff proposals exist. Shadow logging is built and off | Untestable |
| Smaller-drawdown record near market return (the softer bar)? | Nothing qualifies: the closest, 60/40, missed SPY − 2 pts by 0.1 pt on dev and can't beat itself | No shadow book wired |

**Expectation, stated before the tests.** Nothing passes the edge bar. The
trend core probably lowers drawdowns at a cost in return (phase 17, and
phase 10's GTAA-5 at +4.4%/yr on 2017-2025). Memory probably cannot beat
its shuffled control on ~200 monthly decisions. A null result is a result;
a fake edge is the only failure.

## What was looked at first

| source | what it says | how it is used here |
|---|---|---|
| Phase 17 (`docs/PHASE17_SLOW_EDGES.md`) | Equity-only risk-off switch cut the worst fall 10-12 points but cost ~3 pts/yr on the books since 2017; filing reader killed; day trading loses | Stream 2 tests whether *diversified* risk-off (bonds, gold) fixes the cost |
| Phase 10 (`docs/PHASE10_ALPHA.md`) | Long-only ETF trend / GTAA-5 / dual momentum on Alpaca ETFs 2017-2025: GTAA-5 +4.4%/yr, Sharpe 0.31 | Era B is therefore a *re-view* of known ground, not fresh data |
| Research input (`~/quant-research-prompts/PHASE18_RESEARCH_INPUT.md`) | Bar to beat, rivals, brain-style memory design, novel paths | Its numbers are used only where checked against the paper (below) |
| McLean & Pontiff 2016, JF (abstract checked) | 97 anomalies: returns 26% lower out of sample, 58% lower after publication | Haircut on every published gain quoted here |
| Faber 2007/2013, JWM (abstract checked) | Simple 10-month SMA timing "improves risk-adjusted returns", "equity-like returns with bond-like volatility" through 2012 | RGTAA rule, 10-month SMA, unchanged |
| Hurst, Ooi & Pedersen 2017, JPM (abstract checked) | Time-series momentum positive in every decade since 1880 (levered futures, long-short) | TSM / VOTE / trend-index proxy; long-only unlevered ETFs keep less of it |
| Moreira & Muir 2017, JF (abstract checked) | Volatility-managed factors "produce large alphas" | Path A |
| Cederburg, O'Doherty, Wang & Yan 2020, JFE (abstract checked) | Over 103 strategies, real-time versions "generally earn lower ... Sharpe ratios than ... the original, unmanaged portfolios" | Path A uses only the real-time constant; expectation: no gain |
| Qwen2.5 release (qwenlm.github.io/blog/qwen2.5, 2024-09-19) | Release date | Upper bound for the local model's training cutoff (stream 4) |

The research input's other figures (AIEQ, SG Trend, robo-adviser and
LLM-agent claims, Faber's 2006-16 out-of-sample numbers) were **not**
re-verified and are not relied on.

## Data: what is free and allowed (checked 2026-12-04)

Robots rules were read with `webdata.robots_allows` semantics before any
pull. **No free, allowed, keyless source serves daily ETF, gold, REIT or
commodity total returns before 2016**: Yahoo (`query1`/`query2`), Stooq and
the Nasdaq API answer `Disallow: /`; iShares product pages and LBMA prices
answer 403 to a plain research user agent (treated as disallowed, as with
GlobeNewswire in phase 16). Alpaca SIP starts 2016-01.

So the long test (**era A, 1995-2026**) uses index proxies, all free and
allowed: Ken French daily US market, developed ex-US market (USD) and the
49-industry "Gold" portfolio (precious-metal miners, the only daily
gold-like series available), plus FRED 10- and 20-year Treasury yields
turned into par-bond total returns, and T-bills (FF RF) as cash. Each pays
its ETF's expense ratio and the same trading costs as the real fund
(SPY, EFA, IEF, TLT, GDX, BIL). REITs and broad commodities have **no**
daily free series, so era A's "five" are US, international, 10y, 20y and
gold miners. **Era B (2017-2026)** uses the real ETFs from the phase-11 dump
(SPY, EFA, EEM, IEF, TLT, AGG, GLD, DBC, VNQ, BIL), so the classic Faber
five (SPY, EFA, IEF, DBC, VNQ) and 60/40 with AGG are exact there. The data
stage also compares each proxy with its real ETF over 2016-2026 (daily and
5-day correlation, mean gap), data quality only.

## The predeclared tests

Spec: `configs/experiments/phase18_us.yaml`. Each scoring stage runs once
on Actions and refuses a second run.

**One harness for everything (stream 1)** — `quant_research.leaderboard`:
weights decided at close t trade at close t+1; legs trade only beyond the
2% band; per side = half-spread (1-2 bps by fund) + 5 bps slippage, sells
+0.3 bps fees; era-A proxies also pay the fund's expense ratio. Sharpe is
in excess of T-bills; IR is vs SPY on the same days; DSR uses the running
trial count and the spread of the phase-18 variants' Sharpes (as phases 10
and 13). Every scored variant x window is logged to
`results/holdout_log.jsonl`.

| stream | variant | rule (all long-only, unlevered, monthly unless noted) | source |
|---|---|---|---|
| benchmark | SPY | buy and hold | — |
| 1 rivals | R6040 | 60% equity / 40% bonds (era A 10y; era B AGG), monthly | Vanguard Balanced style |
| 1 | R200 | SPY above its 200-day average, else T-bills; daily | classic |
| 1 / 2 | RGTAA | Faber GTAA-5: each fifth held while above its 10-month SMA, else T-bills | Faber 2007 |
| 1 | REW | equal weight of the asset list | — |
| 1 | RMOM | naive relative momentum: top 2 (A) / 3 (B) by 12-month return | Composer-style rotation |
| 1 | RTIDX | multi-asset trend index proxy: inverse-vol, each asset long while its 12-month return beats cash | stands in for SG Trend (no free daily series) |
| 2 trend core | TSM | 12-1 time-series momentum, equal weight, vs cash | Moskowitz-Ooi-Pedersen 2012 |
| 2 | VOTE | share of 1/3/12-month returns beating cash | Hurst-Ooi-Pedersen 2017 |
| 2 | VOTE_VT | VOTE x inverse vol, whole book capped at 10% vol | Barroso & Santa-Clara 2015 (risk management) |
| 2 | RO_DIV | **new:** SPY while above its 10-month SMA; below it, the trending defensives (bonds, gold) instead of cash | the phase-17 fix being tested |
| 2 | WF | walk-forward: each December, the best after-cost Sharpe so far among RGTAA / TSM / VOTE / VOTE_VT / RO_DIV, held next year | — |
| 3 memory | MA_A / MA_B / MA_C / MA_D | algorithm alone / + memory / + shuffled memory (200 seeds) / simplest regime rule | see below |
| 5 path A | VM_MM | Moreira-Muir c / RV, the constant from past months only, capped at 1 | Moreira & Muir 2017; Cederburg et al. 2020 |
| 5 path A | VM_VT | 12% vol target on SPY, capped at 1 | — |

**Windows.** Era A books start flat on 1995-01-03 (1995-2006 is warm-up,
never scored; the signals' look-backs use data from 1992-11). **Dev =
2007-01-02 .. 2023-12-29** (after Faber's publication): the pass window.
The dev stage slices every input to days before 2024-01-02 first.
**Holdout = 2024-01-02 .. 2026-11-30** (or the last day every series
covers), run once after dev is committed. **Era B = 2019-01-02 ..
2026-11-23** (META's first day to the books' last), scored in the holdout
stage; its 2019-2023 part overlaps phase 10's dev years and is a re-view.

**Stream 3, memory that adapts (no LLM)** — `quant_research.brain`, the
research input's tiers made testable:

| tier | here |
|---|---|
| L0 working | `working_pack`: current regime + top 5 active rules, char budget (what a proposer would see) |
| L1 episodic | one episode per monthly decision: regime (trend vs 10-month SMA; 21-day vol low / mid / high at 12% / 20%; 10-year yield up / down over 126 sessions), every sleeve's return to the next decision, surprise z. **Stub** (strength 0.5) unless surprise > 2σ or the base mix lost money (1.0). Strength = e^(−age / half-life), half-life 730 days, **doubled each time a rule built on it is confirmed** (cap 8 years); loss months (≤ −5%) keep twice the half-life and get 1.5x recall weight when volatility is high. Forgotten below 0.1 |
| L2 semantic | "sleeve s beats the base mix in scope g" (fine = trend+vol+rates, coarse = trend), Beta confidence from strength-weighted outcomes. **Sleep** (consolidation) before every decision: promote only if ≥ 8 weighted episodes, training confidence ≥ 0.60 **and** the newest 25% (held out) agree. A used rule is reconsolidated by its outcome; 3 contradictions in a row supersede it (archived; only newer episodes can rebuild it); untested 3 years → expires |
| L3 procedural | tilt half the book to the most confident active rule's sleeve, cash ≤ 50%: in the config, changed only by PR |

Sleeves: era A = US, the trend core (RGTAA) and T-bills; era B = SPY,
QV50p, B50p (committed records) and the trend core. Arms: **A** = static
equal mix of the equity sleeves and the trend core; **B** = A + memory;
**C** = the same memory but each episode stored under a label drawn from
the labels seen so far (200 seeds: same machinery, no regime link);
**D** = the simplest regime rule (equity while above the 10-month SMA,
else 100% trend core). **Predeclared metric:** after-cost Sharpe. **Memory
counts only if B beats A, D and the 95th percentile of C on era-A dev, and
B beats A on the holdout.** Rule calibration (Brier vs the base rate) is
reported, not a pass condition.

**Stream 4, the LLM layer: shadow only, no trial.** `quant_research.proposer`
and `configs/meta_services.yaml llm_shadow` (`enabled: false`). The LLM
sees an L0 pack (held weights, the top long-term lessons) and may only
propose hold / trim / veto on names already held, as JSON. Code validates
(unknown symbols, buys, sizes above 50% of a position dropped) and gates
(total trim ≤ 10% of the book, kill switch); **nothing is ever applied**.
Each proposal is logged to `results/meta/llm_shadow.csv` with the model's
release date. **Evaluation plan:** only proposals dated after the model's
release + 30 days count (an open model knows what happened before it was
trained); trimmed / vetoed names vs kept ones over the next 5 sessions,
after costs, needing ≥ 20 events over ≥ 3 months. **Today there are zero
such proposals, so no LLM claim is possible.**

**Stream 5, two literature paths.** *Path A*, volatility-managed equity
(VM_MM, VM_VT above). Moreira & Muir's market result is in-sample to 2015
and levered; ×0.42 after the McLean-Pontiff haircut, and Cederburg et al.
already find the real-time version loses Sharpe. *Path B*, phase 17's one
lead (risk-factor-section similarity, IC t 3.15 in-sample): only on 10-K /
10-Q filings accepted after 2026-12-04, at least 12 months of them. **0
trials now; untestable until 2027-12.**

**Trials:** dev 17 (13 rules + 4 memory arms; the 200 shuffles count as one
control), holdout 34 (the same 17 on era A's holdout and on era B). n goes
from 1,809 to 1,809 + 17 + 34 = **1,860** (1,866 after amendment 2).

## Results

### Data (run [47358167537](https://github.com/Riyu-D1/quant-research/actions/runs/47358167537), no strategy returns)

Every era-A series ends **2026-09-30** (Ken French's daily files are updated
monthly with a lag), so the holdout is 2024-01-02 .. 2026-09-30 as the spec
allows ("the last day every series covers"). Proxy vs real ETF, 2016-2026
(`results/phase18/data.json`):

| proxy | ETF | daily corr | 5-day corr | mean gap / yr (before fees) |
|---|---|---|---|---|
| FF developed ex-US | EFA | 0.80 | 0.96 | −0.09% |
| 10y par bond (DGS10) | IEF | 0.97 | 0.99 | −0.29% |
| 20y par bond (DGS20) | TLT | 0.95 | 0.98 | +0.07% |

The daily correlation of the international proxy is lower only because
foreign markets close hours before New York; over a week they agree. FRED's
DGS20 has a 1987-1993 gap (forward-filled), which only the pre-1994 warm-up
could read; no scored signal looks back that far. There is no free daily
gold or REIT series to check GDX against.

### Dev (run [47358540650](https://github.com/Riyu-D1/quant-research/actions/runs/47358540650), once)

Era A, 2007-01-02 .. 2023-12-29, after costs; n = 1,826 trials. Numbers:
`results/phase18/dev.json`, daily returns `dev_daily.csv`. *(Tables in "Results:
leaderboards" below.)* **No variant passes the edge bar on dev:**
every IR vs SPY is negative (−0.17 to −0.44) and no DSR reaches 0.95.
**The memory never acted:** MA_B made exactly MA_A's trades (0 months
with an active rule; see amendment 2).

### Amendment 2: memory with a count support (run [47360213239](https://github.com/Riyu-D1/quant-research/actions/runs/47360213239), once)

Rebuilt SPY and RGTAA exactly as in dev, then scored MA_B2 / MA_C2 on era-A
dev (n = 1,828). The memory now acts (an active rule in 206 of 348 months,
18 rules superseded or expired) and **fails its predeclared test**: Sharpe
0.50 beats the static mix (0.49) but not the one-line trend rule MA_D
(0.53) or the 95th percentile of its 200 shuffles (0.55). Its rules are
also *worse* calibrated than the base rate (Brier 0.254 vs 0.239 on 205
used decisions).

### Holdout (run [47361059689](https://github.com/Riyu-D1/quant-research/actions/runs/47361059689), once)

Era A 2024-01-02 .. 2026-09-30 and era B 2019-01-02 .. 2026-11-23; n =
**1,866** trials. Numbers: `results/phase18/holdout.json`, daily returns
`holdout_daily.csv`, `era_b_daily.csv`, all tables `tables.md`.
**Edge passes: none. Shadow-worthy: none. Memory counts: no (either
version).**

## Results: leaderboards (after costs)

**Era A, dev 2007-01-02 .. 2023-12-29** (index proxies; Sharpe excess of
T-bills; DSR with n = 1,826, or 1,828 for the amended memory):

| book | CAGR | vol | Sharpe | max DD | IR vs SPY | cost / yr | DSR |
|---|---|---|---|---|---|---|---|
| **SPY** | **+9.6%** | 20.5% | 0.50 | −54.6% | — | 0.00% | 0.73 |
| R6040 (60/40) | +7.5% | 11.3% | **0.60** | −31.4% | −0.34 | 0.01% | 0.85 |
| R200 (SPY 200-day) | +6.8% | 12.0% | 0.52 | −24.8% | −0.24 | 0.80% | 0.76 |
| RGTAA (Faber GTAA-5 proxy) | +2.4% | 7.6% | 0.21 | −17.2% | −0.44 | 0.24% | 0.28 |
| REW (equal weight) | +5.5% | 11.8% | 0.42 | −32.0% | −0.31 | 0.02% | 0.62 |
| RMOM (top-2 momentum) | +4.4% | 16.0% | 0.28 | −34.5% | −0.26 | 0.23% | 0.40 |
| RTIDX (trend-index proxy) | +3.9% | 5.8% | 0.50 | −11.8% | −0.36 | 0.17% | 0.75 |
| TSM (12-1) | +3.7% | 7.8% | 0.37 | −15.7% | −0.39 | 0.14% | 0.54 |
| VOTE (1/3/12) | +3.5% | 6.5% | 0.40 | −13.4% | −0.39 | 0.31% | 0.59 |
| VOTE_VT (+10% vol cap) | +3.2% | 5.0% | 0.45 | **−10.2%** | −0.39 | 0.31% | 0.66 |
| RO_DIV (diversified risk-off, new) | +7.7% | 14.3% | 0.51 | −24.2% | **−0.17** | 0.24% | 0.75 |
| WF (walk-forward pick; = VOTE_VT every year) | +3.2% | 5.0% | 0.45 | −10.2% | −0.39 | 0.31% | 0.66 |
| VM_MM (Moreira-Muir, real time) | +5.6% | 9.0% | 0.53 | −12.7% | −0.35 | 0.36% | 0.78 |
| VM_VT (12% vol target) | +7.9% | 12.7% | 0.57 | −28.2% | −0.27 | 0.20% | 0.82 |
| MA_A (static 50/50 SPY + trend core) | +6.4% | 11.7% | 0.49 | −33.8% | −0.44 | 0.01% | 0.73 |
| MA_B (+ memory, as predeclared) | +6.4% | 11.7% | 0.49 | −33.8% | −0.44 | 0.01% | 0.73 |
| MA_C (shuffled memory, median of 200) | +6.3% | 11.7% | 0.49 | −33.8% | −0.44 | — | 0.72 |
| MA_D (one-line trend rule) | +7.6% | 13.5% | 0.53 | −22.9% | −0.19 | 0.19% | 0.77 |
| MA_B2 (+ memory, amendment 2) | +6.3% | 11.3% | 0.50 | −22.7% | −0.38 | 0.16% | 0.76 |
| MA_C2 (its shuffled control, median) | +5.6% | 11.1% | 0.45 | −34.2% | −0.48 | — | 0.69 |

**Era A, holdout 2024-01-02 .. 2026-09-30** (looked at once):

| book | CAGR | Sharpe | max DD | IR vs SPY |
|---|---|---|---|---|
| **SPY** | **+20.1%** | 0.95 | −19.6% | — |
| R6040 | +11.9% | 0.72 | −11.4% | −1.16 |
| R200 | +15.2% | 0.83 | −12.5% | −0.47 |
| RGTAA | +11.2% | 0.61 | −11.8% | −0.60 |
| REW | +16.7% | 0.92 | −10.5% | −0.25 |
| RMOM | +29.9% | 1.01 | −20.9% | **+0.48** |
| RTIDX | +9.0% | 0.69 | −6.5% | −0.88 |
| TSM | +18.0% | **1.13** | −9.2% | −0.18 |
| VOTE | +12.5% | 0.80 | −8.9% | −0.55 |
| VOTE_VT | +6.0% | 0.27 | −6.5% | −1.02 |
| RO_DIV | +14.5% | 0.72 | −12.3% | −0.54 |
| WF | +7.1% | 0.29 | −13.5% | −1.02 |
| VM_MM | +11.5% | 0.71 | −7.6% | −0.92 |
| VM_VT | +15.7% | 0.87 | −13.6% | −0.83 |
| MA_A / MA_B | +15.7% | 0.93 | −12.8% | −0.59 |
| MA_D | +15.3% | 0.80 | −12.6% | −0.49 |
| MA_B2 | +15.9% | 0.94 | −10.8% | −0.56 |

RMOM's +0.48 IR and TSM's 1.13 Sharpe are one asset in one year: the
gold-miner proxy (FF49 "Gold") rose 184% in 2025 (RMOM +74.5% that year). Both
failed dev (IR −0.26 and −0.39), so this is luck in a 2.75-year window,
exactly what a holdout guards against.

**Era A, all of 2007-2026** (dev + holdout; DSR with n = 1,866):

| book | CAGR | Sharpe | max DD | IR vs SPY | DSR |
|---|---|---|---|---|---|
| **SPY** | **+11.0%** | 0.55 | −54.6% | — | 0.87 |
| R6040 | +8.1% | **0.61** | −31.4% | −0.42 | 0.93 |
| R200 | +7.9% | 0.56 | −24.8% | −0.26 | 0.89 |
| RO_DIV | +8.6% | 0.54 | −24.2% | −0.19 | 0.87 |
| VM_VT | +8.9% | **0.61** | −28.2% | −0.30 | 0.92 |
| VM_MM | +6.4% | 0.56 | −12.7% | −0.39 | 0.88 |
| TSM | +5.6% | 0.51 | −15.7% | −0.36 | 0.83 |
| RTIDX | +4.6% | 0.53 | −11.8% | −0.40 | 0.86 |
| RGTAA | +3.6% | 0.28 | −17.2% | −0.45 | 0.49 |
| MA_D | +8.6% | 0.56 | −22.9% | −0.21 | 0.89 |
| MA_B2 | +7.6% | 0.56 | −22.7% | −0.39 | 0.89 |

**Era B, 2019-01-02 .. 2026-11-23** (real ETFs, Alpaca SIP, same costs; the
books are their committed after-cost records):

| book | CAGR | Sharpe | max DD | IR vs SPY |
|---|---|---|---|---|
| **SPY** (ETF, this harness) | **+16.1%** | 0.74 | −33.8% | — |
| SPY (phase-13 record) | +16.3% | **0.75** | −33.8% | +0.05 |
| QV50p | +15.7% | 0.71 | −34.8% | −0.06 |
| META | +14.5% | 0.71 | −31.3% | −0.51 |
| B50p | +14.5% | 0.61 | −37.6% | −0.10 |
| R6040 (SPY / AGG) | +10.5% | 0.68 | −21.5% | −0.78 |
| R200 | +9.9% | 0.61 | −24.2% | −0.45 |
| RGTAA (exact Faber five) | +6.0% | 0.48 | −9.4% | −0.66 |
| RMOM (top 3 of 8) | +11.8% | 0.71 | −20.2% | −0.27 |
| RTIDX | +5.4% | 0.48 | −9.4% | −0.69 |
| TSM | +6.1% | 0.46 | −17.6% | −0.72 |
| VOTE | +6.1% | 0.57 | **−7.3%** | −0.64 |
| VOTE_VT | +4.6% | 0.40 | −7.5% | −0.71 |
| RO_DIV | +9.9% | 0.57 | −26.1% | −0.41 |
| WF | +2.8% | 0.07 | −26.7% | −0.86 |
| VM_MM | +15.2% | 0.71 | −33.8% | −0.43 |
| VM_VT | +11.6% | 0.70 | −21.1% | −0.59 |
| MA_A (¼ each SPY, QV50p, B50p, trend core) | +13.4% | 0.72 | −27.6% | −0.59 |
| MA_B2 (+ memory, amended) | +13.4% | 0.71 | −28.1% | −0.61 |
| MA_D | +8.0% | 0.45 | −25.6% | −0.59 |

The harness's own SPY matches the phase-13 simulator's SPY record to 0.2
points a year, so the two engines agree.

## Results by stream

**Stream 1, fair leaderboard.** Built: one simulator, one cost model, one
scorecard and trial log for every book (`quant_research.leaderboard`). The
rebuilt rivals tell us where we stand. Since 2007, the best risk-adjusted
book is still a **plain 60/40** (Sharpe 0.61 vs SPY's 0.55), and it trails
SPY by 2.9 points a year. On real ETFs since 2019, *nothing*, ours or a
rival's, beats SPY's Sharpe; QV50p comes closest (0.71 vs 0.75).

**Stream 2, multi-asset trend core.** Kill rule hit on every variant (IR
< 0.3; none reaches SPY + 0.1 Sharpe). The diversified risk-off (RO_DIV,
our innovation) did what phase 17's switch did, a little better on the
crash (2008 −5.7% vs SPY −36.5%) and worse on the rebound (2009 +9.5% vs
+28.3%): 2.4 points a year behind SPY over 2007-2026 for a 30-point
shallower worst fall. Bonds fell with stocks in 2022 (RO_DIV −13.7%), so
diversifying the cash leg did not fix the cost. The walk-forward pick chose
VOTE_VT every year on era A (the best Sharpe so far each December, with 3.2% a year) and chased
the wrong rule on era B (Sharpe 0.07). Choosing among trend rules by past
performance is worse than holding any one of them.

**Stream 3, memory (the brain idea).** Built `quant_research.brain`
(L0-L3, sleep replay, forgetting with confirmation, surprise-weighted
writes, regime-matched recall, reconsolidation, a causal shuffled
control). **As predeclared it never acted** (amendment 2 explains why).
With the support counted in episodes it acted in 206 of 348 months and
**failed**: era-A dev Sharpe 0.50 vs static 0.49, the one-line rule 0.53
and the shuffled 95th percentile 0.55; holdout 0.94 vs 0.93. Its rules were
right 57% of the time, but a constant base rate predicted better (Brier
0.254 vs 0.239). On era B it lost to the static mix too. What a monthly
regime memory "learns" here is noise: 12 regimes x 30 years is about 30
episodes per regime, far too few to beat chance after costs. **Memory does
not count.**

**Stream 4, LLM layer.** Built, shadow only: `quant_research.proposer`,
the `llm_shadow` collect service (off), and the local-LLM switch for it in
`meta_bot.yml`. **No result is possible yet.** The only honest evaluation
uses proposals dated after the model's release (2024-09-19 + 30 days) that
were *recorded at the time*, and none exist. Earliest possible verdict:
about 3 months after `llm_shadow` is switched on, and only with ≥ 20
trim / veto events.

**Stream 5, literature paths.** *Path A* (vol management): VM_VT (12% vol
target, unlevered) gave a Sharpe of 0.61 vs 0.55 over 2007-2026 for −2.1
pts/yr and a −28% instead of −55% worst fall; IR −0.30, so it is another
drawdown dial. The Moreira-Muir version (real-time constant, capped at 1)
lost 4.6 pts/yr; their published alpha is levered and in-sample (1926-2015),
and ×0.42 after the McLean-Pontiff haircut it still would not survive
being unlevered. This matches Cederburg et al. (2020). *Path B* (risk-factor
similarity on future filings): not scorable before ~2027-12; 0 trials.

## Adopted, failed, untestable

| item | status |
|---|---|
| Leaderboard harness, trial log, DSR (`leaderboard`), rules (`trendcore`) | **Adopted as tooling** (no trading effect) |
| Trend core, RO_DIV, WF, vol management, rebuilt rivals | **Failed** the edge bar and the shadow bar; not wired |
| Memory (both versions) | **Failed**; the code stays (tested), unused by the bot |
| Shadow book service (`shadow_book`, off) | Built so any future candidate can earn a forward record; **no phase-18 candidate qualified**, so it stays off (placeholder rule RGTAA) |
| LLM proposer (`llm_shadow`, off) | Built; **untestable** until it has ≥ 3 months of post-release proposals |
| sim_rf on new filings | **Untestable** until ~2027-12 |

## What cannot be tested yet

- **The LLM layer after its cutoff.** Zero recorded post-release proposals.
  Switch `llm_shadow` on and wait ≥ 3 months for ≥ 20 trim / veto events.
- **The risk-factor-similarity lead** on filings accepted after 2026-12-04
  (12 months minimum).
- **Gold, REITs and broad commodities before 2016** at daily frequency: no
  free allowed source. Era A's gold leg is gold *miners*, which are far
  more volatile than bullion (2025's +184% is a miners story).
- **A truly fresh window for ETF trend rules.** Era B's 2019-2023 overlaps
  phase 10's dev years; only 2024-2026 was new, and only for era A.

## Risks

- **No behaviour change on merge.** `shadow_book.enabled: false`,
  `llm_shadow.enabled: false`, `daytrade.enabled: false`, `meta_events.yaml`
  mode `"off"`; `meta_bot.yaml` untouched. The `meta_bot.yml` local-LLM
  switch evaluates to 0 with these configs (it also reads
  `meta_services.yaml` now, collect runs only).
- **Index proxies are not funds.** Ken French and FRED series carry no
  tracking error, no fund-level cash drag and no closing-auction slippage;
  the harness adds each ETF's expense ratio and 6-7 bps a side, and the
  proxies track the ETFs (5-day correlation 0.96-0.99). Errors here would
  flatter era A, and nothing passed anyway.
- **DSR leniency.** σ̂ is the spread of the phase-18 variants' Sharpes, as in
  phases 10 and 13. With the stricter null-SE version, SR* would be near 0.9
  on 17 years, and every DSR would be lower still.
- **Amendment 2** is a second look at the memory stream, fixed for a
  mechanical reason and counted (2 + 4 trials). It also failed.
- **The holdout period was kind to SPY** (+20%/yr); a bear-market holdout
  could rank the drawdown dials differently. That is why the edge bar
  needs dev *and* holdout.

## Did we find an edge?

**No.** Nineteen strategies (rivals, trend cores, a walk-forward pick,
volatility management and two versions of a brain-style memory) were scored
after costs on 2007-2023, then once on 2024-2026, then on real ETFs since
2019, against SPY, 60/40, the 200-day rule, B50p, QV50p and META. Not one has
a positive information ratio versus SPY over the long window, and none
clears the deflated-Sharpe bar after 1,866 counted trials. What the
multi-asset trend core buys is **smaller falls**: a −10% to −24% worst year
instead of −55%. It costs **2.4 to 7.4 points a year**, more than phase 17's
switch on the same market. The memory, given a fair chance, could not beat a
one-line trend rule or its own shuffled placebo. The LLM cannot be judged
until it has a record made after its training. The honest position after
18 phases: **the edge here is in costs and discipline, not in prediction.**
Hold the index cheaply, and pick a drawdown dial (60/40, the 200-day rule,
RO_DIV) only if you want a smoother ride and accept giving up 2-3 points a
year for it.

**Can this beat ~8% a year?** Owning SPY did: 11.0% a year 2007-2026 on our
proxy, 16.1% since 2019, with a 55% fall on the way. Of our own books, only
RO_DIV (8.6%), VM_VT (8.9%), MA_D (8.6%) and R6040 (8.1%) cleared 8% over
2007-2026, all with roughly half SPY's worst fall and none beating SPY. For
real money, a 12-month forward paper record would be the minimum, with an
IR above 0.3 and a drawdown inside the bar. No phase-18 book has earned even
the start of that record.

## What was run (Actions only)

| run | what |
|---|---|
| [47358167537](https://github.com/Riyu-D1/quant-research/actions/runs/47358167537) | `[p18:data]`: FF + FRED proxies → artifact `phase18-inputs`; coverage, proxy-vs-ETF QA |
| [47358540650](https://github.com/Riyu-D1/quant-research/actions/runs/47358540650) | `[p18:dev]`: **the one dev run** (era A 2007-2023) |
| [47360213239](https://github.com/Riyu-D1/quant-research/actions/runs/47360213239) | `[p18:mem2]`: **the one amended-memory run** (era A dev) |
| [47361059689](https://github.com/Riyu-D1/quant-research/actions/runs/47361059689) | `[p18:holdout]`: **the one holdout** (era A 2024-2026 + era B) |


## Declaration (committed before any phase-18 return is scored)

- **Spec:** `configs/experiments/phase18_us.yaml`,
  sha256 `e08ff874475eb14557da735a310da0ce87a3b1651db500d117f5d787e5f30a48`.
- **Live services:** `configs/meta_services.yaml`,
  sha256 `234ba03e5793ce760d8f852981dadcb01abbb95c7003f2060855fcc4c84b4620`
  (`daytrade`, `shadow_book` and `llm_shadow` all `enabled: false`).
- **Unchanged:** `configs/meta_bot.yaml` `1feb7bca…`, `configs/meta_events.yaml`
  `87013512…` (`mode: "off"`). B50, QV50, META economics, live books and
  secret names untouched. `meta_bot.yml`'s local-LLM switch also starts
  the server for `llm_shadow`, only in collect runs and only when it is
  enabled (it is not).
- **Paper only.** `validated: false`, `live_trading: false`.

## Amendments

1. **2026-12-04, after the data run, before any score (code, not spec).**
   Era-B ETF closes are forward-filled over a missing session inside a
   fund's history (a 0 return, so a gap cannot stop the once-only holdout
   mid-run), and the cash pair was dropped from the data QA (BIL is renamed
   CASH before the QA, so it was never compared). The spec and its sha256
   are unchanged.
2. **2026-12-04, after the dev run, before the holdout (spec).** The
   predeclared memory could not act. A diagnostic on the dev slice (rule
   statistics only, no returns) showed the largest scope's strength-weighted
   training support peaked at **7.7, below the threshold of 8**, at any
   point in 1995-2023: with monthly episodes, stubs at 0.5, a 2-year
   half-life and a 25% hold-out, the support saturates at about 7. So MA_B
   = MA_A by construction, and its "fail" says nothing about memory. The
   research input's rule is a minimum *count* of episodes (n_support ≥ 8).
   **MA_B2 / MA_C2** are MA_B / MA_C with the support counted in training
   episodes; the confidence weights, hold-out check, decay, tilt, metric
   and pass rule (beat MA_A, MA_D and the 95th percentile of its own 200
   shuffles on dev, then MA_A on the holdout) are unchanged. Scored once on
   era-A dev (`[p18:mem2]`, which first checks it rebuilds SPY and RGTAA
   exactly as in dev), then with everything else in the holdout. This
   choice was made from the support mechanics, not from any return of the
   amended arm, but it *is* a second look at the memory stream, so it
   counts: trials +2 on dev and +4 in the holdout, n to **1,866** in the end.
   Spec sha256 after the amendment: `bffc2327d12c2376a60a12b48ea76b08013677edff23c78714cc3d425b6cd384`.
