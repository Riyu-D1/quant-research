# Backtest Honesty Checker v1

**What it is.** A small web app that checks whether an uploaded trading result
shows common signs of trouble: luck after many tries, missing trading costs,
too little history, dirty data, or numbers that look too smooth to be real.
It returns a score from 0 to 100, a verdict, plain-English reasons, and a rough
realistic annual return range.

**What it is not.** It is not investment advice, not a recommendation, and not
proof that a result is real or fake. It never says what anyone should trade,
and it never promises that a strategy will make or lose money. Every report
carries that disclaimer.

## Run it locally

```bash
uv sync --frozen --no-install-package torch \
  --no-install-package xgboost --no-install-package mlflow \
  --no-install-package optuna --no-install-package cvxpy
uv run uvicorn checker.app:app --reload --port 8000
```

Open `http://127.0.0.1:8000`. The page has five sample files.

Run the tests:

```bash
uv run --no-sync python -m pytest tests/test_checker.py -q
```

The v1 server keeps no account, database, or saved upload. The request body is
read into memory, checked, and discarded. The only disk cache is the public
market benchmark file in the user's normal cache directory; uploaded results
are never written there.

## Input files

### A. Daily returns or an equity curve

One row per day:

```csv
date,return
2021-01-04,0.0042
```

or:

```csv
date,equity
2021-01-04,100000
```

Accepted value names include `return`, `daily_return`, `equity`,
`portfolio_value`, `nav`, and generic `value` when it is unambiguous. Optional
columns:

- `benchmark` or `benchmark_equity`: a benchmark price/level series;
- `benchmark_return` or `spy_return`: benchmark daily returns;
- `turnover`: the fraction of the book traded that day, used for the cost check.

### B. A trade list

```csv
date,symbol,side,qty,price,fees
2021-01-04,ABC,buy,100,10.20,0
```

`fees` is optional. `side` must be `buy` or `sell`. The app reconstructs cash,
positions, equity, and turnover. Open positions can only be valued at the
latest trade price in the file because the CSV does not contain daily market
prices for every symbol. The report labels that curve as an approximation; a
returns or equity upload is stronger evidence.

Optional evidence columns for the look-ahead hints are `high`, `low`, `close`,
`signal_date`, and `data_start`. Without them this check simply has less
evidence; it does not treat absence as proof either way.

### Optional form/API fields

- `variants_tried`: how many versions were tested before this one was chosen;
- `costs_included`: true, false, or unknown;
- `asset_type`: `stocks`, `etf`, `smallcap`, `crypto`, `forex`, `futures`,
  `options`, or `other`;
- `starting_capital`: needed for a meaningful trade-list scale;
- `input_kind`: `auto`, `returns`, `equity`, or `trades`.

Limits in v1: 2 MB, 20,000 rows, UTF-8 CSV. There is no macro, formula, or
code execution: the file is parsed only as text columns and numbers.

## The seven checks

Every check returns `pass`, `warn`, or `fail`, one main number, and a short
plain-English reason. The implementation is fixed deterministic maths. No LLM
scores, judges, or changes a result.

### 1. Compared with just holding the market

The report calculates CAGR, volatility, Sharpe ratio, maximum drawdown,
tracking error, and information ratio against a market benchmark. It reuses
`quant_research.leaderboard.score` and `quant_research.attribution.risk_metrics`.
Very extreme market-beating performance is warned about or failed because it is
rare in real, unlevered daily records.

If the upload has no benchmark column, the app tries to download the Ken French
daily US market total-return series, with robots.txt checks and a 24-hour cache.
That is the broad US market, not the SPY fund itself. The repository's phase-18
source audit found no free, keyless, robots-allowed long daily SPY source;
Yahoo, Stooq and Nasdaq disallow scraping. A user who has a legitimate SPY or
index series can include it as the benchmark column. Tests use offline fixtures.

### 2. Could luck explain it?

The check reuses the Bailey and López de Prado deflated Sharpe ratio, now
shared as `quant_research.deflated.deflated_sharpe`. The number of variants
tried matters: the best of 1,000 experiments can look good by chance. Because
only the final track is uploaded, the cross-trial Sharpe dispersion has to be a
fixed assumption (0.5 in `configs/checker.yaml`). That limitation is explicit.
The report also shows a rough minimum track length for the measured Sharpe.

### 3. Trading costs and turnover

The cost model follows the repository's phase-18/19 design: half-spread plus
slippage on each side, a small sell fee, and asset-type-specific assumptions.
The fixed parameters are in `configs/checker.yaml`. For a trade list, cost is
estimated trade by trade and compared with any recorded fees. For a returns or
equity file, daily cost is turnover times the average one-way cost. If costs
are missing and turnover is not supplied, the asset type's default turnover is
used and the report labels that as an assumption.

The check fails when realistic costs erase most of a positive return or when
turnover is extremely high. The chart compares the reported curve with the
cost-stressed curve.

### 4. Enough history and trades

Short records are easy to over-read. The check looks at return days, years,
trade count for trade lists, and whether the window covers stressed market
weather such as the 2020 or 2022 drawdown windows. A short or single-regime
record is not called fake, but it is weaker evidence.

### 5. Too good to be true?

This check looks for:

- annualised Sharpe ratios far above ordinary daily strategy territory;
- almost no drawdown over a long record;
- positive autocorrelation (a curve that copies itself too smoothly);
- many small wins with rare much larger losses, using negative skew, excess
  kurtosis, hit rate, and a tail ratio of the loss tail to the typical win;
- long runs with no normal losses.

These signs can occur in real option-selling or illiquid pricing, so the reason
says the shape needs scrutiny; it does not accuse anyone.

### 6. Clean dates and values

The hygiene check flags duplicate dates, future dates, long gaps, weekend rows
for weekday markets, stale repeated equity values, impossible one-day moves,
and split-adjustment-like jumps. The jump rule is informed by the phase-19
Alpaca adjustment artefact (`quant_research.smallcap.clean_close`): a huge
one-day rise followed by a reversal is treated as broken data unless proven
otherwise.

### 7. Look-ahead hints in fills

This is explicitly a best-effort hint check. If optional columns are present,
it flags trade prices outside that day's high/low range, trades before the
data start, and exact same-day close fills after a signal. Close-to-close
rules can be honest, so the report calls these hints, not proof.

## Score and verdict

All weights and thresholds are in one file: `configs/checker.yaml`.

| check | weight |
|---|---:|
| market comparison | 15 |
| luck correction | 20 |
| costs and turnover | 15 |
| sample size | 15 |
| too-good-to-be-true shape | 15 |
| data hygiene | 15 |
| look-ahead hints | 5 |
| **total** | **100** |

A pass gives the full weight, a warning gives half, and a fail gives zero.
Some critical failures cap the score: bad data hygiene caps it at 44; extreme
market performance or too-good shape caps it at 59; luck caps at 64; costs and
sample size cap at 69. The verdicts are:

- **75-100: looks real** — no obvious red flag was found, not proof;
- **45-74: suspicious** — important evidence is weak or inconsistent;
- **0-44: likely fake** — the data cannot support the claim without much
  stronger evidence.

The sample files are expected to produce:

| sample | expected verdict | main lesson |
|---|---|---|
| `honest_realistic.csv` | looks real | messy but plausible record |
| `overfit_lucky.csv` | suspicious | many variants make luck likely |
| `ignored_costs.csv` | suspicious | high turnover eats the result |
| `too_smooth_martingale.csv` | suspicious | small wins hide tail risk |
| `dirty_data.csv` | likely fake | the data itself is untrustworthy |

## Realistic return range

The range starts from the after-cost CAGR. Positive performance ahead of the
market is shrunk more when more variants were tried. A rough uncertainty band
is then applied using volatility and record length. The upper end is not
allowed to exceed the reported after-cost CAGR.

This is deliberately crude. It is a plausibility range for evaluating a claim,
**not** a forecast and not a promise.

## HTTP API v1

One POST endpoint checks a CSV:

```
POST /api/v1/check?filename=results.csv&variants_tried=3&costs_included=true&asset_type=stocks
Content-Type: text/csv

<raw CSV bytes>
```

Example:

```bash
curl -s -X POST \
  -H 'Content-Type: text/csv' \
  --data-binary @checker/static/samples/honest_realistic.csv \
  'http://127.0.0.1:8000/api/v1/check?filename=honest.csv&variants_tried=3&costs_included=true&asset_type=stocks'
```

Query parameters are the optional fields listed above. The response schema is
stable and versioned at `api/v1/schemas/checker-report.schema.json`; the top-level
`schema_version` is `checker-report-v1`. Validation errors return HTTP 422 with
plain messages in `detail.errors`.

There is also `GET /api/v1/health` for local liveness. The interactive FastAPI
schema is available at `/docs` when running locally.

## Limitations

- The checker cannot prove intent or authenticity.
- A benchmark is only as good as the supplied or fetched series; the default is
  broad US market total return, not exactly SPY.
- The number of variants is self-reported. Unknown means 10 are assumed, which
  is conservative but arbitrary.
- The deflated-Sharpe cross-trial dispersion is a fixed assumption because only
  the winning track is uploaded.
- Trade lists lack daily prices of open positions, so the reconstructed equity
  curve is approximate.
- Cost schedules are broad asset-type averages. They cannot capture every
  broker, instrument, liquidity event, borrow cost, tax rule, or option
  assignment.
- Regime coverage is simple. It cannot prove how a strategy would behave in a
  future crash.
- Look-ahead detection is incomplete. Many forms of leakage are impossible to
  infer from a summary CSV.
- Leverage, shorting, derivatives margin, taxes, corporate actions, and exact
  execution timing are outside v1.
- A high-quality strategy can be marked suspicious, and a carefully fabricated
  one can pass. The score is a screen, not a verdict of fact.

## What v2 could add (not built here)

- Accounts and saved reports, only with the owner's approval;
- shareable report links and revocation;
- a paid tier, which would need the owner's explicit yes and a parent/guardian
  for any payment account;
- a plain-English chat layer that only explains the fixed report and cannot
  change scores or give trade recommendations;
- PDF export;
- direct broker/backtest-platform imports with user-controlled credentials;
- richer per-symbol price evidence for trade lists;
- more asset-specific cost models and tax sensitivity;
- independent forward tracking so claims can earn a time-stamped record.
