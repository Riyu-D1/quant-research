# Backtest Honesty Checker

**What it is.** A small local web app that checks whether an uploaded trading
backtest shows common evidence problems: luck after many tries, missing trading
costs, too little history, dirty data, unnatural smoothness, or possible
look-ahead. It returns a 0–100 score, a calm evidence verdict, plain-English
reasons, a before/after-cost chart, and — when the data is clean enough — a
rough realistic annual return range.

A **backtest** is a rehearsal of trading rules on old data. It is evidence, not
proof of future performance.

**What it is not.** It is not investment advice, not a recommendation, and not
proof of authenticity or intent. It never says what anyone should trade, and it
never promises that a strategy will make or lose money. Every report carries
that disclaimer.

## Run it locally

```bash
uv sync --frozen --no-install-package torch \
  --no-install-package xgboost --no-install-package mlflow \
  --no-install-package optuna --no-install-package cvxpy
uv run uvicorn checker.app:app --reload --port 8000
```

Open `http://127.0.0.1:8000`. The landing page explains the purpose, shows a
small synthetic example report, offers the upload form, links CSV templates,
and links the methodology and privacy pages.

Run the focused tests:

```bash
uv run --no-sync python -m pytest tests/test_checker.py -q
```

## Pages and endpoints

- `GET /` — landing, upload form, synthetic examples, report view.
- `GET /methodology` — static plain-English methodology.
- `GET /privacy` — exact privacy behaviour.
- `GET /api/v1/health` — liveness, schema version, app version.
- `GET /api/v1/meta` — app version, schema version, benchmark label, and the
  short advice disclaimer used by the footer.
- `POST /api/v1/check` — raw CSV body in, JSON report out.

The interactive FastAPI schema is at `/docs` when running locally.

`checker/static/methodology.html` and `checker/static/privacy.html` are static
files. The methodology is generated from `configs/checker.yaml` by
`checker/pagegen.py`, and `tests/test_checker.py` compares the committed file
with a fresh render so threshold wording cannot silently drift. After changing
checker thresholds, run:

```bash
uv run --no-sync python -m checker.pagegen
```

## Input files

Maximum size is 2 MB and 20,000 rows. The byte cap is enforced while the
request body is streamed: a too-large `Content-Length` is rejected before the
body is read, and chunked bodies stop at the cap. Files must be UTF-8 CSV.
There is no macro, formula, or code execution: the file is parsed as text
columns and numbers.

The accepted shapes are shown on the page with three-row examples and
downloadable templates:

- `checker/static/templates/template_returns.csv`
- `checker/static/templates/template_equity.csv`
- `checker/static/templates/template_trades.csv`

### A. Daily returns or an equity curve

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
- `turnover`: the fraction of the book traded that day, used in the cost model.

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

Optional evidence columns for look-ahead hints are `high`, `low`, `close`,
`signal_date`, and `data_start`.

### Optional form/API fields

- `variants_tried`: how many versions were tested before this one was chosen;
- `costs_included`: true, false, or unknown;
- `asset_type`: `stocks`, `etf`, `smallcap`, `crypto`, `forex`, `futures`,
  `options`, or `other`;
- `starting_capital`: meaningful scale for a trade list;
- `input_kind`: `auto`, `returns`, `equity`, or `trades`.

Validation messages name the row and column when known, quote the small broken
value back to the person fixing the file, and say how to correct it. Example:
“Row 14, column 'date': the date value '2020-13-01' is not a real date. Use
YYYY-MM-DD.”

## The seven checks

The full plain-English explanation, exact thresholds, worked examples, and
verified references are on `/methodology`. The implementation is fixed
deterministic maths. No LLM scores, judges, or changes a result.

1. **Compared with just holding the market** — after-cost CAGR and information
   ratio against an uploaded benchmark or the Ken French broad US market
   total-return series. The default is broad US market, **not SPY**.
2. **Could luck explain it?** — deflated Sharpe ratio and minimum track-length
   evidence after allowing for variants tried.
3. **Trading costs and turnover** — half-spread, slippage, sell fee, and
   turnover using fixed asset-type assumptions.
4. **Enough history and trades** — days, years, trade count, and simple
   stressed-market coverage.
5. **Too good to be true?** — Sharpe, drawdown, autocorrelation, hit rate,
   skew, kurtosis, and loss-tail shape.
6. **Clean dates and values** — duplicates, future dates, gaps, weekend rows,
   stale values, extreme moves, and split-adjustment-like jumps.
7. **Look-ahead hints in fills** — optional high/low, data-start, close-fill,
   and signal-date evidence. These are hints, not proof.

## Statuses, score, and verdicts

Each check has one of four statuses:

| status | meaning | credit |
|---|---|---:|
| pass | did not cross a warning/failure threshold; not proof | full weight |
| warn | weak or concerning evidence | half weight |
| not_verified | independent evidence is missing; a claim alone is not proof | half weight |
| fail | crosses a serious evidence threshold | zero |

A self-reported tick saying “costs are included” is **not verified**, never a
pass, because a returns/equity CSV cannot independently prove what cost model
was used. A trade list can provide stronger evidence because fees and turnover
are visible. Missing detailed fills likewise make the look-ahead check
`not_verified` rather than pass.

Weights and caps live only in `configs/checker.yaml`:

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

Some critical failures cap the score: data hygiene at 44; market or too-good
shape at 59; luck at 64; costs and sample size at 69.

The user-facing verdicts are deliberately evidence wording:

- **75–100: No red flags found** — no clear problem was found by these checks,
  not proof;
- **45–74: Suspicious** — important evidence is weak, missing, or inconsistent;
- **0–44: Serious red flags** — the evidence cannot support the claim without
  much stronger proof. This is a warning, not an accusation.

The five synthetic examples currently produce:

| example | score | verdict | main non-pass checks |
|---|---:|---|---|
| `example_1.csv` | 80 | No red flags found | luck; costs and look-ahead not verified |
| `example_2.csv` | 62 | Suspicious | luck fails; sample size warns; costs/look-ahead not verified |
| `example_3.csv` | 69 | Suspicious | costs fail; look-ahead not verified |
| `example_4.csv` | 59 | Suspicious | too-good shape fails; costs/look-ahead not verified |
| `example_5.csv` | 44 | Serious red flags | luck and data hygiene fail; costs/look-ahead not verified |

The file names are intentionally neutral. Their on-page descriptions say what
kind of evidence each synthetic file contains.

## Realistic return range

The range starts from after-cost CAGR. Positive performance ahead of the market
is shrunk more when more variants were tried. A rough uncertainty band uses
volatility and record length. The upper end is not allowed to exceed the
reported after-cost CAGR, and the lower end is floored at -99% because the
accepted input format represents an account that cannot compound below zero.

If the data-hygiene check fails, the report does **not** print an alarming
number. It returns null bounds and says: “Not enough reliable data to estimate
a realistic annual return range.” This range is a crude plausibility aid, never
a forecast or promise.

## HTTP API v1

```bash
curl -s -X POST \
  -H 'Content-Type: text/csv' \
  --data-binary @checker/static/samples/example_1.csv \
  'http://127.0.0.1:8000/api/v1/check?variants_tried=3&costs_included=true&asset_type=stocks'
```

There is deliberately **no filename parameter**: a filename is not needed for
the maths and would otherwise appear in request URLs and ordinary access logs.
The response does not contain a filename.

The response schema is stable and versioned at
`api/v1/schemas/checker-report.schema.json`; the top-level `schema_version` is
`checker-report-v1`. Validation errors return HTTP 422 with plain messages in
`detail.errors`. Unexpected errors return a generic HTTP 500 message with no
stack trace or file contents.

## Report, print, and JSON

A completed check moves into its own report view and focus moves there. The
report contains:

- an accessible SVG score gauge;
- verdict badge and top-reason sentence;
- realistic-range explanation;
- jargon-explained metric cards;
- a log-scale before/after-cost/market chart with spike markers, visible axes,
  a text summary, and a keyboard-openable data table;
- seven cards with status, reason, “What this means”, “How to fix it”, and an
  expandable numbers section;
- assumptions, verdict meaning, disclaimer, generation date, app version, and a
  note that the uploaded file itself was not stored.

“Download JSON” creates the raw report in the browser. “Print / save PDF” uses
the browser print dialog; the print stylesheet hides navigation and the form
and keeps the score, checks, chart, disclaimer, version, date, and storage
note. There is no server-side PDF library, storage, or share link.

## Privacy proof points

The privacy page is written to match these implementation facts:

1. **Upload in memory only.** `checker/app.py` streams bytes into memory;
   `checker/ingest.py` parses those bytes. No upload path writes a copy of the
   CSV or report.
   Test: `test_upload_is_not_written_to_disk` monkeypatches `Path.write_bytes`
   and `Path.write_text` to fail during a real API check.
2. **No filename in requests or reports.** The endpoint has no filename
   parameter, the frontend does not send one, and the schema/report omit it.
   Test: `test_filename_is_not_sent_or_returned`.
3. **Network access is narrow.** Outside `checker/benchmark.py`, checker
   modules do not import network clients. The benchmark path asks only for the
   configured public Ken French file; the shared polite fetcher also performs
   the required robots.txt policy check on the same public host. Neither
   request contains upload data.
   Tests: `test_checker_modules_do_not_make_network_calls_outside_benchmark`
   and `test_benchmark_fetcher_asks_only_for_the_public_benchmark_file`.
4. **Unexpected output does not echo upload content.** Parser errors are
   replaced with generic advice, while deliberate validation errors may quote
   only the broken value back to the uploader. Unexpected API errors are a
   generic message.
   Test: `test_unexpected_error_does_not_echo_upload_content`.
5. **No accounts, cookies, analytics, database, or saved reports.** The only
   browser storage is the manual light/dark preference in localStorage key
   `bhc-theme`; it contains no file or report data.
6. **Benchmark cache is public data only.** If the default benchmark is needed,
   the public benchmark file may be cached in the normal cache directory.
   Uploaded data is never written there.

A standard local uvicorn access log can record time, network address, route,
and non-file query options. It does not receive the CSV body or filename from
this app. Whoever runs the local server controls those logs.

## Accessibility and design

The static frontend uses plain HTML/CSS/JS with no framework or build step. It
has light and dark themes, a persistent manual theme toggle, semantic status
text/icons in addition to colour, keyboard-operable controls, a skip link,
labelled inputs with helper text, focus rings, aria-live error/result regions,
reduced-motion handling, responsive layouts down to 360 px, 44 px minimum tap
targets, and a print stylesheet.

## Limitations

- The checker cannot prove authenticity or intent.
- The default benchmark is broad US market total return, not SPY.
- The number of variants is self-reported. Unknown means 10 are assumed, which
  is conservative but arbitrary.
- The deflated-Sharpe cross-trial dispersion is a fixed assumption because only
  the winning track is uploaded.
- Trade lists lack daily prices of open positions, so the reconstructed equity
  curve is approximate.
- Cost schedules are broad asset-type averages. They cannot capture every
  broker, instrument, liquidity event, borrow cost, tax rule, or option
  assignment.
- Regime coverage is simple. It cannot prove behaviour in a future crash.
- Look-ahead detection is incomplete. Many forms of leakage are impossible to
  infer from a summary CSV.
- Leverage, shorting, derivatives margin, taxes, corporate actions, and exact
  execution timing are outside this version.
- A high-quality strategy can be marked suspicious, and a carefully fabricated
  one can pass. The score is a screen, not a verdict of fact.

## Not included yet

- **Probability of backtest overfitting (PBO).** It normally needs performance
  for many tested variants, while the upload usually contains only the final
  chosen track. The site does not claim a PBO result. Reference: Bailey,
  Borwein, López de Prado & Zhu (2017), *Journal of Computational Finance*
  20(4), DOI `10.21314/jcf.2016.322`.
- Accounts, saved reports, share links, deployment, a public domain, payments,
  broker/platform imports, or server-side PDF generation.
