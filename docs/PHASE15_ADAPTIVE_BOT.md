# Phase 15: the adaptive learning paper bot (META)

## In plain English

**What the bot does each trading day**

1. It runs eight strategies ("experts") side by side, each in its own
   pretend $100k account:
   - **SPY**: buy and hold the S&P 500.
   - **QV50p** and **B50p**: exactly what the QV50 and B50 paper bots do,
     using the same code.
   - **XA_DM**: dual momentum across 26 ETFs.
   - **MIX_QVXA**: half QV50p, half XA_DM.
   - **STR_LT**: buys stocks that fell more than their sector last week,
     but only when the expected bounce is bigger than the trading cost.
   - **ML**: the phase-14 machine-learning ranker.
   - **CASH**: T-bills (BIL).
   - **LLM** (optional): the 8-K reader. It joins only if Riyansh has run
     the Kaggle notebook and its scores are recent.
2. After the close, each strategy decides what it wants to hold
   tomorrow. It may only use data that existed at that close.
3. At the next morning's official opening price, each pretend account
   buys and sells, and pays a realistic cost (spread plus slippage).
4. The **META book** is one pot of money split across those accounts.
   It holds what they hold, in proportion. Every trade, holding and
   price goes into `results/meta/` and into the Notion Trade Journal,
   tagged **META**.
5. If Riyansh adds the two META secrets, the same net book is also
   traded on a **separate** Alpaca paper account. The orders are queued
   for the next open, so they fill when the pretend trades do. B50 and
   QV50 are never touched.
6. Every 30 minutes during market hours, a watchdog checks the META
   book for:
   - gap-downs;
   - halts;
   - new 8-K filings;
   - bad news;
   - big losses;
   - names that have left the S&P 500.

   A big fall together with bad news trims the position by half. A name
   that has left the index is sold. Every action, and the reason for it,
   is logged. At most 3 actions are allowed a day, and they pay costs
   like any other trade.

**How it learns**

- Once a week, the bot looks at how each strategy really did after
  costs, compared with SPY, from the day it went live.
- Strategies that keep beating SPY get a bigger share. Strategies that
  lag get a smaller one. Recent weeks count more (half-life one year).
- It moves slowly on purpose:
  - half of the book always sits in SPY;
  - no strategy can have more than 35%;
  - a strategy needs about a year of clearly better results before its
    share grows by half.
- **Market mood.** It also checks whether a strategy does better in
  certain moods:
  - an inverted yield curve;
  - wide credit spreads;
  - high VIX;
  - gloomy news tone;
  - heavy insider buying.

  A mood signal that would not have helped loses its say on its own.
- **News and filings inside the ML strategy.** Signals from insider
  buys, 8-K events, press-release tone and 13F holders also gain or
  lose weight on their own, based on whether they predicted next week's
  returns.
- **Brake.** If the META book falls more than 5 points behind SPY over
  roughly six months, it parks everything in SPY. If SPY itself is
  falling, it parks half in SPY and half in T-bills. It stays parked
  until the gap is back under 2.5 points.

**What to expect.** _Filled in from the one replay run (see "Expected
results")._ Real money is **not** part of this phase.

**The 3 things Riyansh must do himself**

1. **Create the free META paper account.** At <https://app.alpaca.markets>:
   - Click the account switcher (top left).
   - Choose **Open New Paper Account**. Name it "META" and leave
     $100,000.
   - With that account selected, open **Home → API Keys →
     Generate New Keys**.
   - Leave the page open, and do not paste the keys anywhere except
     step 2.
2. **Add the two secrets.** On GitHub: `Riyu-D1/quant-research` →
   **Settings → Secrets and variables → Actions → New repository
   secret**.
   - Create `ALPACA_META_KEY` (the key ID) and `ALPACA_META_SECRET`
     (the secret), pasting each value into the box.
   - Alternatively, run `gh secret set ALPACA_META_KEY` and then
     `gh secret set ALPACA_META_SECRET`. Each command asks for the
     value without echoing it.
   - Never put either value in a file, an issue, a PR or a chat. Until
     both exist, the bot runs in shadow mode only.
3. **Turn on GitHub Pages.** **Settings → Pages → Build and deployment
   → Source: GitHub Actions**.
   - The scorecard appears at
     <https://riyu-d1.github.io/quant-research/> after the next
     `meta-bot` run on master.
   - Until Pages is on, the publish step fails quietly and the bot keeps
     running. The page is also in every run's artifact.

The bot starts after this PR is merged. On the first scheduled run it
opens the books at that day's close and makes its first decision. No
other setup is needed, because the `paper-tick` pings in
`docs/SCHEDULER.md` already trigger it. Kill switch: a repository
variable `META_HALT=1` (or the shared `BOT_HALT=1`) keeps everything
running except real orders.

---

## Declaration (committed before the first live day and before the replay)

- **Config:** `configs/meta_bot.yaml`,
  sha256 `1feb7bca82ea3887b8e3ff98c6b76833bc7619a7a1675c3f1b923d57437be43e`.
  The bot writes this hash into `results/meta/state.json` on its first
  day and flags any change. Later changes are amendments, listed at the
  end of this file with a date and a reason.
- **Experts, learning rate, caps, brake (all in the config):**

  | setting | value |
  |---|---|
  | Hedge η | 4 |
  | discount half-life | 52 weeks |
  | prior | uniform |
  | shrinkage toward SPY | 0.5 |
  | max weight per expert | 0.35 |
  | weeks before an expert's score counts | 4 |
  | update | first decision close of each ISO week |
  | re-split cost | 10 bps per unit of turnover |
  | brake | META trails SPY by > **5 pts** over 126 sessions; release inside 2.5 pts |
  | brake target | SPY, or SPY/BIL 50/50 while SPY's own 126-session return is < 0 |
  | regime-family η | 50 |
  | ML overlay η | 20 (base prior 0.8) |
  | monitor | gap ≤ −8% flag; move ≤ −10% + bad news or 8-K → trim 50%; −30% from cost → sell; not an S&P 500 member → sell; 30-min stale trade → halt flag; ≤ 3 actions/day; 10-session cool-off |

- **One replay, logged, not tuned.** `scripts/meta_bot.py replay` runs
  once on Actions (it refuses a second run) and logs META_replay (8
  test years) and STR_LT (10 yearly episodes) to
  `results/holdout_log.jsonl`. That is 18 trials, taking n from 1,689
  to 1,707. Nothing in the config was changed after it.
- **Paper only.** `validated: false` and `live_trading: false`.
  - The META trading client is built only from `ALPACA_META_KEY` /
    `ALPACA_META_SECRET`, with the paper URL and `allow_live=False`.
  - On branches the workflow blanks those secrets and Notion, so branch
    runs can never trade or journal.
  - `configs/paper_signal.yaml`, `configs/live_signal.yaml` and
    `configs/qv50_paper.yaml` are read, never written.

## Design

### Experts (reuse, not rewrites)

| expert | code path | live notes |
|---|---|---|
| SPY, CASH | fixed weights | — |
| QV50p, B50p | `paper_trade.signal_book` → `LV.final_scores` → `paper_trade.sleeve_targets`, the bots' own functions. This PR extracted them from `run_day` unchanged, and `tests/test_meta_bot.py::test_paper_book_expert_equals_the_paper_bots_targets` checks the targets are identical. | Uses the same snapshots in `state/live/`. If a snapshot goes stale, the expert stops trading, exactly as the bot does. B50 needs the monthly `vq` refresh to be on. |
| XA_DM | `multiasset.monthly_book(w_dualmom(k=3))` on the 26 phase-14 ETFs | — |
| MIX_QVXA | `meta.mix`: QV50p and XA_DM sub-accounts, re-split every January (the phase-12 convention) | Not a separate account. Its share is spread over the two parts' books. |
| STR_LT | `experts.str_lt_book` / `str_lt` on phase-14 `srev5` | new (below) |
| ML | `mlrank.walk_forward` + `mlrank.gbm` with the phase-14 settings, monthly refit, purge + embargo, drift fall-back to QV50p | Uses the 13 price/volume features. SEC fundamentals live in QV50p: a filing snapshot has no point-in-time history to train on. The drift check uses the IC leg only. |
| LLM (optional) | the phase-14 `LLM_AGENT50` rule on `results/phase14/llm/scores.csv` | Enters only if the scores are under 30 days old. GPU work stays a Kaggle notebook; the MODELS string is unchanged from phase 14: **`MODELS = 'allenai/OLMo-2-1124-7B-Instruct'`**. |

**STR_LT, the low-turnover reversal.**
- **Expected bounce.** It is β × x, where x is the phase-14 `srev5` and
  β is the pooled slope of the realised next-5-session sector-relative
  return on x.
- **β uses only labels that have already ended.** Over the last 252
  sessions, the label must end at least one session before the
  decision. β is clipped to [0, 1].
- **Trading rule.** A name is bought only if its bounce beats its own
  cost plus the cost of selling SPY to pay for it. A held name is
  swapped only if the candidate's bounce beats it by both names'
  costs. At most 4 swaps are allowed a day.
- **Book.** 50% SPY plus up to 20 names.

### Meta-learner (`src/quant_research/meta.py`)

- **One function, `meta.run`, does everything:**
  - the replay;
  - the live META book, recomputed every day from the full ledger of
    realised expert returns, so there is no hidden state;
  - EQB, the equal-weight baseline, which is the same function with
    η = 0, no shrinkage and no brake.
- **Timing.** The split used for day *t* is decided at the close of
  *t−1*, from rows up to *t−1*.
  `test_meta_learner_uses_no_future_data` rewrites everything after
  day *k* and checks that every decision before *k* is identical.
- **Regime layer.**
  - Every family f gets its own allocation w^f, built from scores
    counted only in past weeks whose state matched today's.
  - A second Hedge over {base, families} mixes those allocations,
    scored on each w^f's realised weekly gain over the base.
  - A family with no skill drifts back toward its prior and loses its
    weight.
- **Drawdown brake.** Checked at every decision close; when it flips,
  the book is re-split at once (`test_drawdown_brake_moves_to_spy_and_releases`).

### Execution, shadow and real

- **Each expert sub-book (`scripts/meta_bot.py`):**
  - fills its pending decision at the official open of the next session
    (Alpaca SIP daily bar), using `micro.weights_step` with the 2% band;
  - pays the liquidity-bucket half-spread on the prior day's dollar
    volume plus 5 bps (the phase-14 cost model);
  - is marked at the close.
  - `test_shadow_fills_match_next_open_prices` checks every fill against
    the bar's open.
- **Net trades.** Each sub-book's fill is scaled by the META dollars in
  that sub-book. The net trades go to `results/meta/net_trades.csv` and
  Notion.
- **Decisions are keyed on the decision close.** A decision is made only
  while the next session has not opened (an after-close or pre-open
  run). A run that lands mid-session fills the open, but does not
  decide or catch up.
  - So a missed evening run skips one decision; it never trades twice
    (`test_no_double_trade_after_a_missed_session`).
  - Real orders reuse the paper bot's `order_session`,
    `orders_for_session` (one batch per target session, fail-closed),
    `pdt_guard`, `queued_tif` and `client_order_id`.
- **Real account.** It trades toward the net shadow weights with a 0.5%
  band. Orders are queued out of session, so they fill at the same
  open.
  - Without both META secrets there is no broker object at all
    (`test_no_orders_without_the_meta_secrets`).

### Market info feed (`src/quant_research/webdata.py`, all free and keyless)

**Rules for every fetch:**
- robots.txt is honoured (RFC 9309 matching). The standard-library
  parser misreads sec.gov's file: it drops rules after a blank line and
  would have allowed `/cgi-bin`.
- per-host rate limits;
- a declared User-Agent;
- an on-disk cache.

**Rules for every stored table:**
- every row keeps `first_seen`;
- a changed value is a new row, never an edit;
- readers ask "as of time t".

| source | what | how | status |
|---|---|---|---|
| Alpaca market data (existing keys) | daily OHLCV, latest IEX trade | SIP bars ≥ 20 min old, IEX snapshots | live |
| SEC EDGAR | 8-K item codes + acceptance time, 10-Q/10-K filings, Form 4 insider transactions, 13F-HR holdings of 10 tracked managers, an earnings calendar estimated from each company's past 8-K Item 2.02 dates | daily form index (`/Archives/edgar/daily-index`), filing headers (`.hdr.sgml`), Form 4 XML, `data.sec.gov/submissions` | live. The "latest filings" Atom feed is under `/cgi-bin`, which robots.txt disallows, so it is not used. |
| FRED (H.15 Treasury yields + market series) | T10Y3M, T10Y2Y, BAA10Y, VIXCLS, DGS10, DTB3 | `fredgraph.csv` | live. ICE high-yield OAS on FRED now has only 3 years of history, so credit uses Moody's BAA−10y. |
| GDELT DOC 2.0 | daily average tone of "stock market" news | `timelinetone` | live. GDELT answers bursts with a plain-text rate-limit note; that is a logged skip. |
| Press releases | PR Newswire RSS. Tickers come from "(NYSE: XXX)" tags; tone from a finance word list. | RSS | live |
| GlobeNewswire RSS | — | robots.txt returns 403 | skipped by rule (unreadable robots = do not fetch) |
| Wikipedia | today's S&P 500 constituents (for "left the universe") | `/wiki/List_of_S%26P_500_companies` | live. `/w/api.php` is robots-disallowed for generic agents. |
| Reddit | public sentiment | `/r/stocks/new.json` | **skipped:** robots.txt is `Disallow: /`, and the official API needs OAuth credentials, which the keyless rule excludes |
| X (Twitter) | — | — | **not built:** no free keyless read API |

NLP is rule-based on CPU:
- a finance word list for sentiment;
- a predeclared sign per 8-K item, e.g. 4.02 non-reliance = −1 and
  1.03 bankruptcy = −1.

No GPU is needed, and so there is no new Kaggle notebook.

**What these free feeds cover of a Bloomberg terminal:**

| Bloomberg-like signal | covered by | gap |
|---|---|---|
| Prices, volume, opening prints | Alpaca SIP daily, IEX real time | no consolidated real-time tape; IEX is about 2-3% of volume |
| Company filings, events (`CF`, `EVTS`) | EDGAR 8-K items + acceptance time | text is not read (the LLM is optional) |
| Insider trades (`INSD`) | Form 4 XML | same day as filing, no history before go-live except the bulk quarterly sets |
| Institutional holdings (`HDS`) | 13F-HR, 10 tracked managers | 45-day lag, quarterly, issuer matched by name |
| Earnings calendar (`ERN`/`EA`) | estimated from past 8-K 2.02 dates | no consensus estimates, no surprise |
| Rates, curve, credit (`GC`, `CDX`) | FRED H.15, BAA−10y | no CDX, no intraday rates |
| Volatility (`VIX`) | FRED VIXCLS (daily close) | no intraday, no option surface |
| News + sentiment (`NSE`, `BN`) | GDELT tone, PR Newswire, word-list tone | no Bloomberg/Dow Jones wires, no paywalled news |
| Analyst estimates, revisions, ratings | — | not available free |
| Fund flows, short interest, options flow | — | not available free and keyless |

### How the web data feeds the learning

- **ML overlay.** The ML expert's score is a weighted sum of the GBM
  rank and four web families:
  - `insider`: open-market buys in the last 30 days;
  - `events`: signed 8-K items in the last 10 days;
  - `news`: press-release tone in the last 5 days;
  - `holders`: tracked 13F managers that raised the position.

  Each week, each family's signal is rebuilt as of that week's first
  decision close. The rebuild uses `first_seen`, so nothing later
  leaks in. The signal is scored by rank IC against the next 5
  sessions' open-to-open returns. The weights then follow a Hedge on
  the discounted ICs, starting at base 0.8 and 0.05 per family. A
  family with no or negative IC falls below its prior on its own.
- **Regime families** (curve, credit, vix, news tone, insider breadth)
  feed the meta-learner's regime layer (above).
  - Each value is read as the first vintage seen for its date, one
    session late, so FRED revisions cannot leak.
  - FRED families have free history. The two web families start live
    at their prior.
- **Where the contributions are shown.** The per-family weights and
  their realised gains are logged (`results/meta/meta_log.json` and
  `runs.csv`) and shown on the scorecard.

### Intraday monitoring (`src/quant_research/monitor.py`)

- **Rules, in priority order:**
  1. **Universe.** A stock no longer in the S&P 500 is sold.
  2. **Stop.** A net position −30% from its shadow cost is sold.
  3. **Adverse move.** A move of −10% or worse that comes with bad news
     or an 8-K that day is trimmed by 50%. Without news it is only a
     flag.
  4. **Flags only:** a gap-down of −8% or worse, a stale last trade
     (halt), or an 8-K today.
- **Limits.** ETFs and SPY/BIL are never trimmed or stopped. Each
  (symbol, rule) acts at most once a day, with at most 3 actions a day.
- **After a trim or sale,** the name cannot be bought back above its
  current weight for 10 sessions. The excess goes to SPY.
- **Real account.** A trim is mirrored on the real META account only
  in session and only with the META secrets.
- Tests: `test_monitor_rules_fire_on_mocked_shocks` and
  `test_monitor_trims_on_adverse_move_with_negative_news`.

### Schedule (`.github/workflows/meta_bot.yml`)

- **Triggers:**
  - the nine paper-trade cron slots;
  - the existing `paper-tick` repository_dispatch (plus an optional
    `meta-tick`);
  - a `*/30 14-20 * * 1-5` monitor cron;
  - a daily 10:40 UTC full web collection.
- **What each run does.** It works out the mode from the clock: in
  session it runs the monitor, otherwise the daily step.
- **Concurrency.** It has its own concurrency group, `meta-bot-<ref>`,
  so runs never cancel each other.
- **State.** It lives on the `meta-state` branch (`results/meta/`,
  `data/web/`). Each run restores it, runs, and pushes it back, so a
  queued rerun sees the previous run's decisions.
- **Pages.** The scorecard is built every run and published by the
  `pages` job.

### Scorecard (`scripts/meta_dashboard.py` → GitHub Pages)

A static HTML page with inline SVG and no JavaScript. It shows:
- META vs SPY vs the QV50 and B50 recipes (and the real META account
  once it trades), with start = 100;
- the current split and how it changed week to week;
- regime and feature-family weights;
- net positions;
- the last 30 trades, with fill price vs open;
- the rolling 3-month lead over SPY and the 6-month alpha;
- cumulative costs, including re-split costs;
- the monitor log;
- the replay;
- feed health.

## Expected results (the one replay, 2019-01-02 to 2026-11-23)

_Filled in from `results/phase15/replay.json` after the replay run
(below). Not tuned._

## Promotion rule (for later, not this phase)

Real money needs all of the following:
- at least **6 months of live paper** results for META;
- **beating SPY after costs** over those months;
- a **max drawdown no worse than SPY's** over the same days.

Even then `validated` stays false until the owner decides. Nothing in
this phase sets `live_trading`.

## What was run

| run | what |
|---|---|
| _filled in below_ | |

## Amendments

None.
