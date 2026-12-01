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
