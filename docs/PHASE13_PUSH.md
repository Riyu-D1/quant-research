# Phase 13: push the benchmark higher, honestly

## Declaration (committed before any phase-13 book was built or scored)

- **Evaluation spec:** `configs/experiments/phase13_us.yaml`,
  sha256 `23aad57666d5c589596740b450f7648d4ffcd5e83a7cd56d03da35da4d8283b6`.
  Anything that changes this file after this commit is an amendment and
  will be stated as one.
- **Sealed window: none exists.** Step 1 asked for a window that no phase
  has scored, ideally 2010-2015 sealed as a new holdout. There is no clean
  one with free, keyless data:
  - Alpaca SIP, the repo's price source, starts in 2016-01.
  - Yahoo's chart API is the only keyless source with pre-2016 daily bars.
    It has no history for most names that were later acquired, delisted or
    renamed. A probe on 2026-12-01 drew 60 random tickers from the 614
    S&P 500 members of 2010-2015 (pinned fja05680 file): 34 had a full
    history, 3 a partial one and 23 none (HNZ, BMC, CEPH, MHS, WAG, KFT,
    AGN, CA, ...). A universe with about 60% coverage that keeps only the
    survivors is not a clean test.
  - WIKI/Quandl, Tiingo and Stooq need an account or a key
    (`docs/US_DATA.md`), which the brief rules out.
  - Only 4 sessions exist after the sample end of 2026-11-23.
- **What replaces it: a strict nested walk-forward** over
  2017-01-03 to 2026-11-23. The 2025-11-24 to 2026-11-23 holdout is burned
  and is used here as dev data.
  - The outer test years are 2019 to 2026.
  - In each fold, one fixed rule picks a book using only the earlier
    years: the best training Sharpe among books whose training drawdown is
    no worse than QV50p's minus 1 pt.
  - The outer-year returns, joined together, are the selection-adjusted
    record.
  - Every one of these years was seen by phases 8 to 12. The walk-forward
    therefore controls for phase-13 selection, but not for design
    knowledge carried over from earlier phases.
- **Step 0, a look-ahead bug found before any lever was built.**
  - The backtest computes market cap as dei shares as filed (in the share
    units of that date) times the *adjusted* close.
  - Alpaca's `adjustment=all` scales every past close by all *later*
    splits and dividends, so past market caps are too small by the
    cumulative future split factor. Example: NVDA on 2017-01-03 shows an
    adjusted close of 2.51 against a raw close of 101.9, so its market cap
    is 40x too small.
  - 101 of the 741 universe names split during 2016-2026.
  - Names that will split later (that is, future winners) therefore look
    cheap. Half of B50_honest's committed pick-days were names whose market
    cap was understated by more than 1.5x (LRCX, NVDA, KLAC, CMG, NFLX,
    ...).
  - This leaks future information into the B/M, E/P and EBIT/TEV legs of
    B50_honest and QV50.
  - The paper bots price the signal day's close, so they are unaffected,
    apart from stale share counts in the weeks after a split.
  - The fixed books ("p") use split-consistent shares times the raw close,
    counting only splits that happened between the share count's date and
    the signal day.
- **Candidates (13 books x 10 yearly episodes = 130 trials, so n goes from
  1,309 to 1,439):**
  - References: SPY, B50_honest and QV50, as built.
  - The two fixes: QV50p and B50p.
  - Levers: QVX50 (1), QVM50 (2), QVXM50 (1 + 2), QVXM70 and QVXM100 (3),
    QVXM100b (4), QVXM50t (5) and ERB (6).
  - The promotion rule is in the spec. In short, the final pick must beat
    QV50p on the walk-forward record and on the full sample, beat SPY, have
    a drawdown no worse than QV50p's minus 1 pt, and have a full-sample
    DSR above max(0.46, QV50p's).

---

# Results (written after the one scoring run)

## Verdict

- **Nothing beats QV50 honestly, and QV50's own edge was look-ahead.**
  - With a point-in-time market cap, QV50 becomes QV50p:
    - full-sample (2017-01-03 to 2026-11-23) CAGR **14.1%** vs 17.7% as
      built;
    - Sharpe **0.68** vs 0.85;
    - FF5 + MOM alpha **+0.3%/yr (t = 0.2)** vs +2.9% (t = 2.2);
    - DSR 0.25 vs 0.45.
  - That is SPY: 14.3%, Sharpe 0.70, alpha +0.2%.
  - The same fix takes B50_honest, the paper book, from 18.9% / 0.79 to
    **12.1% / 0.55**. Its alpha goes from +3.3% (t = 1.2) to −1.4%
    (t = −0.5).
  - The phase-11/12 "edges" of both books came largely from future splits
    leaking into their value legs.
- **No lever helped.** Every lever book is below QV50p on full-sample
  Sharpe and CAGR. Most also have deeper drawdowns (table below).
- **The walk-forward agrees.** The predeclared rule picked QV50p in 7 of
  8 outer years, and QV50p is also the final pick. So, under the rule,
  **nothing is promoted** and no candidate config is written. The
  selection-adjusted record for 2019-2026 is 14.6% / Sharpe 0.66 /
  MDD −34.8%, against QV50p's 15.7% / 0.71 / −34.8% and SPY's
  16.3% / 0.75 / −33.8%.
- **Nothing clears DSR 0.95.** Nothing even clears the 0.46 target: the
  best honest book is QV50p at 0.25 (n = 1,439, SR* = 0.89).
- **Recommendation: keep QV50 on paper exactly as it is, and promote
  nothing.** Paper QV50 already trades the honest version: the bot prices
  the signal day's close, so it is QV50p and not the backtested QV50. But
  the honest backtest says to expect SPY-like results, not +3%/yr.

## What was run (all GitHub Actions; nothing heavy on the Mac)

| run | stage | what |
|---|---|---|
| [46673662185](https://github.com/Riyu-D1/quant-research/actions/runs/46673662185) | data `[p13:data]` | SEC companyfacts for the 745 universe CIKs, no key. Tags: CFO (740 issuers), merged revenue (686), current assets and liabilities (639; banks and insurers have none). Output is artifact `phase13-inputs` plus `results/phase13/sec_coverage.json`. |
| [46674765658](https://github.com/Riyu-D1/quant-research/actions/runs/46674765658) | check `[p13:check]` | Builds every composite and every book's daily targets and runs the PIT pick assertion. It computes **no returns**, so it is not a trial. Output: `results/phase13/check.json`. |
| [46675884941](https://github.com/Riyu-D1/quant-research/actions/runs/46675884941) | dev `[p13:dev]` | The **one** scoring run: 13 books × 10 yearly episodes plus 9 ETF proxies, the nested walk-forward and the promotion rule (220 s). The script refuses a second run. |
| [46673662079](https://github.com/Riyu-D1/quant-research/actions/runs/46673662079) | paper-trade CI (mock day, no keys) | Triggered by the `src/` change (the `_ttm` refactor). It confirmed that the paper path still runs. No orders were placed. |

- **Reproduction.** The as-built SPY, B50_honest and QV50 match phase
  12's committed 2017-2024 yearly returns with a difference of **0.0**.
- **Trials.** 1,309 + 130 = **1,439** (13 books × 10 episodes, with the
  re-scored references counted). The trial-Sharpe dispersion stays frozen
  to phases 10-11 (σ = 0.26 total / 0.61 excess).
- **GPU.** None was needed, so there is no Kaggle MODELS string.

## Step 0: the market-cap look-ahead

| | as built | point in time |
|---|---|---|
| AAPL cap, 2017-01-03 | $142 bn | $619 bn |
| NVDA cap, 2017-01-03 | $1.4 bn | $55 bn |
| AMZN cap, 2017-01-03 | $18 bn | $358 bn |
| CMG cap, 2020-01-02 | $0.3 bn | $24 bn |

- **The cause.** `F.vq_mcap` and `F.qv_features` multiply dei shares (in
  the share units of the filing date) by the adjusted close. Alpaca's
  `adjustment=all` divides every past close by every *later* split and
  dividend.
  - 90 universe names split during 2016-2026.
  - **38% of QV50's pick-days and 47% of B50_honest's** were names whose
    market cap was understated by more than 1.5x. Those names look cheap
    *because* they later rose enough to split.
- **The fix.** `F.split_index` reads splits from the dump's factor jumps:
  a ratio above 1.25 or below 0.8 that is a clean p/q with q ≤ 4.
  `F.split_adjust_shares` puts share counts in first-day units. Market
  cap is then (shares / K at the count's date) × raw close × K at the
  signal day, so only splits that have already happened enter.
  - The caps above match public figures.
  - Known residue: about 10 spin-offs and special dividends also pass the
    clean-ratio test (DOW/DD 2019 x1.49, GE 2024 x1.25, KDP 2018 x6.21,
    AIV 2020 x9.3, ...). Each mis-scales one name until its next share
    filing (at most about a quarter). That is far too small to explain a
    3.6 pt/yr gap.
- **Pick overlap with the fix.** QV50 vs QV50p 63%; B50 vs B50p 52%.
- **The paper bots.** They price the signal day's close, so live paper
  trades the honest ("p") books. One live defect remains: in the weeks
  after a split, the bot multiplies the pre-split share count by the
  post-split price until the next filing. Fixing it means touching the
  paper path, which this brief forbids. **It is flagged for Riyansh and
  not changed.**

## Results

Full sample = 2017-01-03 to 2026-11-23, calendar-year episodes, each
starting flat. "WF yrs" means each book's own returns over the walk-forward
test years 2019-2026; only the WF_procedure row is selection-adjusted.
"Burned yr" means 2025-11-24 to 2026-11-23, the phase 10-12 holdout. Here
the episodes reset on 2026-01-02, so its numbers differ slightly from
phase 12's. DSR is full-sample at n = 1,439, against SR* = 0.89.

| book | what | CAGR | Sharpe | MDD | FF alpha/yr (t) | cost/yr | DSR | WF yrs 2019-26 CAGR / Sharpe / MDD | burned yr CAGR / Sharpe / MDD |
|---|---|---|---|---|---|---|---|---|---|
| A_spy | SPY | +14.3% | 0.70 | -33.8% | +0.2% (+0.5) | 0.06% | 0.28 | +16.3% / 0.75 / -33.8% | +10.1% / 0.47 / -11.5% |
| B50_honest | paper book, as built | +18.9% | 0.79 | -33.7% | +3.3% (+1.2) | 1.58% | 0.38 | +21.1% / 0.82 / -33.7% | +13.3% / 0.52 / -16.9% |
| QV50 | paper shadow, as built | +17.7% | 0.85 | -32.3% | +2.9% (+2.2) | 0.46% | 0.45 | +19.7% / 0.89 / -32.3% | +15.1% / 0.91 / -8.5% |
| QV50p | **QV50 with the PIT cap (honest bar)** | +14.1% | 0.68 | -34.8% | +0.3% (+0.2) | 0.59% | 0.25 | +15.7% / 0.71 / -34.8% | +12.9% / 0.74 / -8.9% |
| B50p | B50 with the PIT cap | +12.1% | 0.55 | -41.6% | -1.4% (-0.5) | 1.85% | 0.14 | +14.5% / 0.61 / -37.6% | +7.0% / 0.26 / -16.9% |
| QVX50 | lever 1 | +12.0% | 0.57 | -39.0% | -0.9% (-0.6) | 0.60% | 0.16 | +13.1% / 0.59 / -39.0% | +13.7% / 0.83 / -9.9% |
| QVM50 | lever 2 | +13.5% | 0.66 | -35.8% | -0.7% (-0.5) | 1.19% | 0.24 | +15.2% / 0.70 / -35.8% | +14.4% / 0.85 / -9.0% |
| QVXM50 | levers 1+2 | +12.7% | 0.62 | -38.3% | -1.0% (-0.7) | 1.22% | 0.20 | +14.0% / 0.64 / -38.3% | +17.9% / 1.18 / -8.8% |
| QVXM70 | lever 3 (70% sleeve) | +12.1% | 0.57 | -40.6% | -1.4% (-0.7) | 1.68% | 0.17 | +13.0% / 0.58 / -40.6% | +20.9% / 1.38 / -8.1% |
| QVXM100 | lever 3 (100% sleeve) | +11.0% | 0.50 | -44.7% | -2.2% (-0.7) | 2.37% | 0.11 | +11.4% / 0.49 / -44.7% | +26.4% / 1.56 / -7.2% |
| QVXM100b | lever 4 (buffer) | +11.8% | 0.53 | -42.8% | -1.4% (-0.5) | 0.75% | 0.14 | +12.0% / 0.51 / -42.8% | +25.1% / 1.60 / -8.1% |
| QVXM50t | lever 5 (trend on core) | +9.7% | 0.55 | -28.9% | -1.1% (-0.6) | 1.34% | 0.15 | +10.3% / 0.56 / -27.9% | +12.5% / 0.77 / -8.8% |
| ERB | lever 6 (equal risk) | +11.8% | 0.55 | -41.7% | -1.8% (-0.8) | 2.13% | 0.14 | +13.2% / 0.58 / -40.4% | +17.5% / 1.03 / -10.1% |
| X_MTUM | ETF proxy | +14.6% | 0.62 | -34.1% | +0.2% (+0.1) | — | — | +14.4% / 0.58 / -34.1% | +6.2% / 0.23 / -30.0% |
| X_QUAL | ETF proxy | +14.0% | 0.68 | -34.1% | -0.2% (-0.1) | — | — | +15.9% / 0.73 / -34.1% | +12.4% / 0.66 / -9.0% |
| X_USMV | ETF proxy | +10.6% | 0.61 | -33.1% | -1.1% (-0.5) | — | — | +10.9% / 0.58 / -33.1% | +9.3% / 0.59 / -6.5% |
| X_VLUE | ETF proxy | +11.9% | 0.54 | -39.5% | +0.3% (+0.2) | — | — | +14.4% / 0.61 / -39.5% | +40.2% / 1.45 / -16.6% |
| X_DBMF | ETF proxy | +7.2% | 0.40 | -20.0% | +3.4% (+0.8) | — | — | +7.2% / 0.40 / -20.0% | +16.4% / 0.98 / -6.7% |
| X_KMLM | ETF proxy | +6.1% | 0.27 | -27.9% | +3.9% (+0.7) | — | — | +6.1% / 0.27 / -27.9% | +13.1% / 0.69 / -9.6% |
| X_QMOM | ETF proxy | +10.8% | 0.43 | -40.5% | -2.5% (-0.7) | — | — | +13.5% / 0.50 / -40.5% | +1.9% / 0.07 / -23.9% |
| X_QVAL | ETF proxy | +11.2% | 0.48 | -51.2% | -0.4% (-0.1) | — | — | +14.3% / 0.56 / -48.7% | +29.9% / 1.64 / -7.9% |
| X_6040 | ETF proxy | +9.4% | 0.64 | -21.9% | -0.4% (-0.6) | — | — | +10.5% / 0.67 / -21.9% | +5.9% / 0.27 / -7.0% |
| **WF_procedure** | nested walk-forward record | | | | | | | +14.6% / 0.66 / -34.8% | |

### Per-year total return

| year | A_spy | B50_honest | QV50 | QV50p | B50p | QVX50 | QVM50 | QVXM50 | QVXM70 | QVXM100 | QVXM100b | QVXM50t | ERB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | +20.5% | +26.8% | +23.3% | +23.8% | +15.1% | +20.0% | +19.9% | +20.4% | +20.2% | +19.6% | +22.6% | +20.4% | +17.3% |
| 2018 | -5.7% | -3.7% | -2.1% | -6.5% | -7.5% | -3.7% | -4.5% | -3.1% | -1.7% | -0.0% | +0.1% | -4.6% | -3.7% |
| 2019 | +32.0% | +28.4% | +37.9% | +34.0% | +10.1% | +26.6% | +29.7% | +25.0% | +22.2% | +17.8% | +24.2% | +13.3% | +14.0% |
| 2020 | +18.6% | +33.6% | +25.9% | +13.3% | +9.7% | +5.5% | +12.6% | +8.2% | +5.1% | -1.8% | +5.2% | +8.3% | +4.3% |
| 2021 | +30.7% | +19.8% | +34.7% | +35.2% | +17.0% | +36.3% | +34.8% | +30.7% | +30.6% | +30.3% | +26.7% | +30.7% | +23.0% |
| 2022 | -19.0% | -10.2% | -15.7% | -16.5% | -4.7% | -18.2% | -16.4% | -13.0% | -10.4% | -6.4% | -13.0% | -14.6% | -5.6% |
| 2023 | +25.9% | +33.7% | +30.0% | +24.6% | +30.6% | +21.3% | +24.4% | +22.9% | +21.8% | +19.9% | +16.6% | +15.1% | +25.0% |
| 2024 | +26.1% | +34.2% | +24.8% | +19.5% | +32.3% | +19.0% | +17.7% | +16.4% | +12.3% | +7.3% | +10.6% | +16.4% | +19.9% |
| 2025 | +17.4% | +28.0% | +16.0% | +13.6% | +25.0% | +12.5% | +14.1% | +12.0% | +9.8% | +6.6% | +11.0% | +9.4% | +15.3% |
| 2026 | +6.0% | +5.9% | +10.6% | +8.6% | -0.4% | +8.9% | +10.4% | +13.1% | +15.8% | +20.8% | +18.0% | +7.9% | +10.8% |

### Nested walk-forward

| test year | trained on | pick | pick's test return | pick's test Sharpe |
|---|---|---|---|---|
| 2019 | 2017-2018 | QVXM100b | +24.2% | 1.36 |
| 2020 | 2017-2019 | QV50p | +13.3% | 0.52 |
| 2021 | 2017-2020 | QV50p | +35.2% | 2.64 |
| 2022 | 2017-2021 | QV50p | -16.5% | -0.66 |
| 2023 | 2017-2022 | QV50p | +24.6% | 1.33 |
| 2024 | 2017-2023 | QV50p | +19.5% | 1.19 |
| 2025 | 2017-2024 | QV50p | +13.6% | 0.56 |
| 2026 | 2017-2025 | QV50p | +8.6% | 0.50 |

Final pick using all ten years: **QV50p**.

## The levers, against QV50p (full sample)

| lever | book | what it did |
|---|---|---|
| 1. stronger quality block (F-score, accruals, earnings volatility, gross-margin trend, net issuance) | QVX50 | **Worse:** 12.0% / 0.57 / −39.0% vs 14.1% / 0.68 / −34.8%. Its picks overlap QV50p's only 47%. It lagged QV50p most in 2019 (+26.6% vs +34.0%) and 2020 (+5.5% vs +13.3%). Gross-margin trend covers only 54% of member-days, because pre-ASC-606 revenue tags are thin even after merging. |
| 2. 12-1 momentum filter (drop the bottom third) | QVM50 | **Slightly worse:** 13.5% / 0.66 / −35.8%. Costs doubled (1.19% vs 0.59%/yr), most likely because names keep crossing the momentum cut-off. |
| 1 + 2 | QVXM50 | 12.7% / 0.62 / −38.3% |
| 3. sleeve size, 50 → 70 → 100% | QVXM50/70/100 | **Monotonically worse:** CAGR 12.7 → 12.1 → 11.0%, MDD −38 → −41 → −45%. A bigger sleeve buys more of a signal with no edge, plus costs of 1.2 → 1.7 → 2.4%/yr. The 100% book won the burned year (+26.4%, Sharpe 1.56) and lost 2020 (−1.8%) and 2024 (+7.3%). That is a value bet that paid once. |
| 4. hold buffer (keep the top 40) | QVXM100b | Costs fell from 2.37% to 0.75%/yr. It gave about half of that back in staler picks: CAGR 11.0 → 11.8%. This is the only lever that improved its parent, and it is still 2.3 pt below QV50p. |
| 5. 10-month SMA on the SPY core (to BIL) | QVXM50t | MDD fell from −38.3% to **−28.9%**, the only stock book shallower than SPY. CAGR fell from 12.7% to 9.7% and Sharpe from 0.62 to 0.55. It was off 17% of days with 20 switches, and whipsawed in 2018-19, 2022-23 and 2026. It is a drawdown dial, not alpha. |
| 6. equal-risk blend (QVXM100 + B50p, inverse-vol sub-accounts) | ERB | 11.8% / 0.55 / −41.7%. Blending two books with no edge gives a book with no edge. The weights stayed near 50/50 every year. |

**Promotion check:** the final pick is QV50p itself, so leg 1 of the
predeclared rule (beat QV50p) cannot be met. No `configs/candidates/*.yaml`
was written.

## Recommendation

1. **Promote nothing.** Keep QV50 as the paper shadow exactly as
   configured. No paper or live config was touched.
2. **Re-read phases 11-12 with this in mind.** Under the as-built cap,
   "QV50 has the most credible alpha (2.8%/yr, t = 2.1)" and "B50 beats
   SPY by 4.9 pt/yr" were statements about a look-ahead backtest. With a
   point-in-time cap, neither book beats SPY (alpha t = 0.2 and −0.5).
   No factor ETF in the table beats SPY's 2017-2026 Sharpe either.
3. **What the paper accounts are now.** They are honest forward tests of
   QV50p and B50p. The backtest prior is roughly SPY minus costs. A year
   of paper results is the only clean evidence left.
4. **For Riyansh, outside this brief:**
   - Fix the post-split stale-share window in the live snapshot or bot.
   - If a smaller drawdown matters, the SPY 10-month trend switch
     (lever 5) is the one dial that worked here, at about −3 pt/yr.
   - If the aim is to beat SPY, the evidence so far favours SPY itself
     over any large-cap long-only stock sleeve built from free data.

## Caveats

- **No untouched window.** See the declaration. Every year here was seen
  by earlier phases. The walk-forward controls for phase-13 selection, but
  not for what earlier phases learned.
- **Spin-off residue.** The split detector also accepts about 10
  clean-ratio spin-offs or specials (above). Each affects one name for at
  most about a quarter.
- **Fiscal-year inputs.** CFO and the accrual test use fiscal-year facts
  (10-Q cash flows are year-to-date), so they can be up to about 15
  months old.
- **Sparse fields.** Current-ratio signals are missing for banks and
  insurers. The F-score is the share of computable signals, with at least
  6 of 9 required.
- **FF factor window.** The factors end 2026-09-30, so attributions miss
  the last 7 weeks.
- **Untested reading.** The as-built B50 and QV50 numbers are kept in the
  table and the log as references. They are not achievable: they are what
  a look-ahead backtest shows. B50's momentum leg alone was not scored
  (that would have been another trial), so how much of B50p's shortfall
  comes from the value leg's lost look-ahead versus the momentum leg is
  not measured.
