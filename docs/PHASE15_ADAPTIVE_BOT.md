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

**What to expect: about SPY, usually a little behind it, with
slightly smaller falls.**
- **The replay.** We ran the learner once over 2019-2026, on the
  strategies' backtested returns after costs. It made **14.5% a year
  vs SPY's 16.3%**. Its worst fall was **−31%** (SPY's was −34%).
- **6-month windows.** It beat SPY in only **8%** of rolling 6-month
  windows. The typical 6-month gap was **−1.6 points**.
- **Why.** The learner barely moved: it kept about 57% in SPY and
  5-8% in each other strategy. None of them beat SPY steadily enough
  to earn more.
- **What the brake did.** It parked the book in SPY once in 2020 and
  for about 4 months in 2026.
- **Bottom line.** The phase 12-14 research found no strategy here that
  beats SPY. A learner that picks among them cannot create an edge none
  of them has. What it can do is keep money out of strategies that stop
  working, and produce live, out-of-sample evidence either way. Real
  money is **not** part of this phase.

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
  - The sleeve is split equally across however many names clear the
    cost hurdle, capped at 20% each (`coresat.build_targets`, the same
    in the replay and live).
  - So on quiet days the expert can hold only a few names: the live
    dry day held EBAY and NVDA at 20% each, plus 60% SPY.
  - Inside META that is 1-2% of the book per name.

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

- **The run.**
  [46763145031](https://github.com/Riyu-D1/quant-research/actions/runs/46763145031),
  the first and only run (about a minute). It used the declared config, sha256
  `1feb7bca…`. Outputs: `results/phase15/replay.json`,
  `replay_daily.csv` and `replay_weights.csv`.
- **Trials.** n goes from 1,689 to **1,707**: META_replay counts as 8
  test years, and STR_LT as 10 yearly episodes.
- **The experts are the committed phase-13/14 after-cost daily
  records:**
  - A_spy, QV50p, B50p, XA_DM and MIX_QVXA;
  - ML_GBM50f, standing in for the live ML expert;
  - BIL, as CASH;
  - STR_LT, built and scored here for the first time.
- **Learner settings.** It started cold on 2019-01-02, exactly as it
  will live. Regime families: curve, credit and VIX from FRED. The two
  web families have no free history, so they start live.

| 2019-2026 | CAGR | Sharpe | max drawdown | vs SPY: excess / tracking error / IR |
|---|---|---|---|---|
| **META (the learner)** | **+14.5%** | **0.71** | **−31.3%** | −1.7% / 3.3% / −0.51 |
| SPY | +16.3% | 0.75 | −33.8% | — |
| QV50p | +15.7% | 0.71 | −34.8% | −0.4% / 6.2% / −0.06 |
| MIX_QVXA | +15.8% | 0.77 | −27.2% | −0.7% / 9.7% / −0.07 |
| EQB (the same experts, fixed equal weights) | +13.8% | 0.72 | −29.0% | −2.5% / 5.8% / −0.44 |

| year | META | SPY | EQB | QV50p | B50p | XA_DM | STR_LT | ML | CASH |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | +27.0% | +32.0% | +21.8% | +34.0% | +10.1% | +11.8% | +32.5% | +31.8% | +2.0% |
| 2020 | +17.3% | +18.6% | +17.2% | +13.3% | +9.7% | +18.9% | +36.1% | +19.4% | +0.4% |
| 2021 | +25.9% | +30.7% | +19.8% | +35.2% | +17.0% | +8.0% | +16.8% | +30.4% | −0.1% |
| 2022 | −14.2% | −19.0% | −6.8% | −16.5% | −4.7% | +15.6% | −14.0% | −16.5% | +1.4% |
| 2023 | +21.5% | +25.9% | +17.3% | +24.6% | +30.6% | +5.0% | +9.5% | +24.6% | +4.9% |
| 2024 | +22.7% | +26.1% | +18.6% | +19.5% | +32.3% | +13.1% | +16.7% | +19.5% | +5.2% |
| 2025 | +20.3% | +17.4% | +22.9% | +13.6% | +25.0% | +58.3% | +16.2% | +16.4% | +4.1% |
| 2026* | +0.6% | +6.0% | +1.5% | +8.6% | −0.4% | −6.5% | −7.0% | +3.1% | +3.3% |

\*2026 runs to 2026-11-23.

**What the learner did**

- **It barely moved.** The average split each year was 56-58% SPY, with
  3-9% in each other strategy, against a prior of 6.25% each. A few
  strategies peaked well above their prior:
  - XA_DM at 16% (January 2026, after its +58% in 2025);
  - CASH at 12% (March 2020);
  - STR_LT at 11% (June 2020).

  Each peak came after a big lead and faded within months.
- **This is the shrinkage working as declared.** No expert beat SPY
  steadily enough for a year-long, half-weight-in-SPY Hedge to move
  much. So META behaved like a fixed blend of roughly 57% SPY and 43%
  of the others.
- **It beat its static twin.** META made 14.5% vs EQB's 13.8%, because
  it keeps more in SPY. But it lost to SPY itself by 1.7 points a year.
- **Brake.** It fired once in September 2020: SPY's rebound outran the
  blend by more than 5 points over six months. It fired again from
  July to October 2026 (16 weekly splits fully in SPY). The worst
  6-month lag vs SPY was −8.1 points; the brake caps how long a lag
  can last, not how deep it gets.
- **Regime families.** The final weights were base 0.53, curve 0.16,
  credit 0.17 and VIX 0.15, against priors of 0.50 / 0.17 / 0.17 / 0.17.
  None of the three earned weight, and the base allocation gained a
  little.
- **Statistics.** FF5+MOM alpha +0.0% (t 0.0); DSR 0.30 at n = 1,707.

**STR_LT (the new low-turnover reversal, 2017-2026, scored here once)**

| | STR_LT | G_STR50 (phase 14) |
|---|---|---|
| CAGR | +10.7% | +8.1% |
| Sharpe | 0.49 | 0.35 |
| max drawdown | −39.4% | −49.8% |
| one-way turnover per day | 4.3% | 21.7% |
| costs paid per year | 1.6% | 8.1% |
| FF5+MOM alpha (t) | −0.6% (−0.3) | −4.3% (−1.5) |
| DSR | 0.10 | 0.04 |

- **What changed.** Trading only when the expected bounce beats the
  cost cut costs by 80% and added 2.6 points a year.
- **But it is still not an edge.** It trails SPY and QV50p, and it was
  carried by 2019-2020 (+32% and +36%); it lost in 2022 and 2026.

**What to expect live**

- **Base case.** About SPY's return, minus about 1-2 points a year, with
  drawdowns a few points smaller. This is a diversified, SPY-heavy
  blend, not an edge.
- **Six months will not settle it.** At a 3.3% tracking error, 6 months
  of live paper has a standard error of about 2.3 points vs SPY. In
  the replay META beat SPY in only 8% of 6-month windows, so the
  6-month promotion test below will most likely **fail**, and it
  should. A pass would need a regime like 2022 or 2025, when the
  non-SPY experts won big.
- **What would change the picture.** One expert keeps beating SPY live
  for a year or more and the learner moves toward it. That is the
  bot's purpose: if any edge appears out of sample, it will be in the
  ledger and on the scorecard.

## Promotion rule (for later, not this phase)

Real money needs all of the following:
- at least **6 months of live paper** results for META;
- **beating SPY after costs** over those months;
- a **max drawdown no worse than SPY's** over the same days.

Even then `validated` stays false until the owner decides. Nothing in
this phase sets `live_trading`.

## What was run (all on GitHub Actions; nothing heavy on the Mac)

| run | what |
|---|---|
| [46762825922](https://github.com/Riyu-D1/quant-research/actions/runs/46762825922) | `meta-bot` **mock_day** on the first push. It ran `tests/test_meta_bot.py`, the paper-bot tests and the workflow lint, then four dry-run ticks and the scorecard (artifact `meta-mock-day`). Green. |
| [46762825778](https://github.com/Riyu-D1/quant-research/actions/runs/46762825778) | `paper-trade` **mock day**, triggered by the `src/` and `paper_trade.py` changes. Green: the B50/QV50 paper path is unchanged. |
| [46763145031](https://github.com/Riyu-D1/quant-research/actions/runs/46763145031) | **`[p15:replay]`: the one replay** (results above; committed as `phase15 replay — run 46763145031`). |
| [46763536708](https://github.com/Riyu-D1/quant-research/actions/runs/46763536708) | **`[p15:collect]`: a live web-data pass** (keyless, robots-checked, 633 requests). Results below. |
| [46767315760](https://github.com/Riyu-D1/quant-research/actions/runs/46767315760), [46767315667](https://github.com/Riyu-D1/quant-research/actions/runs/46767315667), [46767315519](https://github.com/Riyu-D1/quant-research/actions/runs/46767315519) | PR #21 checks: the full pytest suite, the META mock day and the paper-trade mock day. All green. |
| [46763564045](https://github.com/Riyu-D1/quant-research/actions/runs/46763564045) | **`[p15:dryday]`: one shadow day on live data** (market-data keys only, no META keys, no Notion, no state written). Results below. |

**The live collect pass found:**
- **SEC EDGAR:** 4 daily indexes; 66 universe 8-Ks with items and
  acceptance times; 1,024 Form 4 transaction rows; next-earnings
  estimates for 136 names (one fifth of the universe each weekday). No
  tracked 13F filer filed that week.
- **Wikipedia:** 503 S&P 500 constituents.
- **FRED:** 17,913 rows (6 series since 2015).
- **GDELT:** 7 days of market tone.
- **PR Newswire:** 1 universe headline.
- **Skipped by rule:** GlobeNewswire (robots.txt 403) and Reddit
  (robots.txt `Disallow: /`).

**The live dry day.** The books opened at the 2026-12-01 close and made
the first decision:
- **META split:** SPY 56%, QV50p 9.4%, XA_DM 9.4%, and 6.25% each for
  B50p, STR_LT, ML and CASH. MIX_QVXA is spread over its two parts.
- **XA_DM:** DBC, XLB and XLE.
- **STR_LT:** β = 0.014; only EBAY and NVDA cleared their costs.
- **ML:** in drift fall-back (trailing out-of-sample IC −0.017), so it
  holds QV50p's book.
- **Net META book:** 71% SPY, 6% BIL, 3% each in DBC/XLB/XLE, and 1%
  or less per stock.
- Real orders were skipped because there are no META secrets.

## Amendments

None.
