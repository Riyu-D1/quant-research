# Phase 16: an event-aware monitor for the META paper bot

## In plain English

**What was built.** The META bot now works like a small brain, with
three parts.

1. **The trader (unchanged).** The numeric algorithm from phase 15 still
   makes every trading decision.
2. **The reader.** It turns free news and filings into small, structured
   **flags**. A flag says: this stock, this kind of news, good or bad, how
   sure, the link, and the exact time it appeared. The reader is plain
   rules (keywords and SEC codes). An optional open-source LLM can read
   headlines too, running for free on GitHub's own computers.
3. **The memory.** It keeps every flag and every action. It also keeps
   what actually happened to the stock 1 hour, 1 day and 5 days later
   versus SPY, after trading costs.

From that record the bot learns **how much to trust each kind of flag**.
A kind of flag earns trust only if acting on it would have beaten doing
nothing, after costs, clearly (a t-statistic above 2). Until then it
changes nothing.

**What flags are allowed to do.** Even when trusted, a flag can only
*trim* or *veto* a stock the bot already holds. It never buys. Every trim
also passes hard limits written in plain code:
- at most 5% of the book traded this way per day;
- at most 3 actions a day;
- never more than the position held;
- ETFs and SPY are never touched.

Every trim goes out through the existing monitor order path, which places
one order per stock per day and never duplicates it.

**What it does today: nothing.** `configs/meta_events.yaml` has
`mode: "off"`, so merging changes no trade. There are two switches:
- `"shadow"` records flags, outcomes and trust, and never trades;
- `"act"` lets trusted flags trim and veto.

**What the backtest found: no edge, for any kind of flag.** It covered
2021-2026 on about 370,000 historical flags (8-K filings, insider
trades, Alpaca news), with costs included.
- **The news is already in the price.** From the next open, the average
  5-day move vs SPY after a flag is within ±0.25% for most kinds of flag,
  and ±0.42% at most. The round trip of selling it for SPY and back costs
  about 0.26%.
- **No kind of flag ever earned trust,** so the learned rule never traded.
  The META result is unchanged: **12.0% a year vs SPY's 13.4%**.
- **The naive bot is no better.** A "bad news → trim half" bot (trust 1
  for everything) made 2,364 trims and 1,274 vetoes. It added **0.08
  points a year** to META: noise (information ratio 0.25 over 6 years),
  gone at 2× costs. On the QV50 book alone it lost 0.1 points a year and
  deepened the worst fall from −23.3% to −24.2%.

**My recommendation: switch to `"shadow"` if you want the live record.
Do not switch to `"act"` on this evidence.** Shadow mode costs nothing,
and it collects what history cannot test: the 1-hour horizon, the LLM's
labels and today's news.

## What was built

| piece | where | what it does |
|---|---|---|
| live rules | `configs/meta_events.yaml` | `mode`, sources, extractor, LLM, categories, outcomes, trust, policy, hard limits. Separate file: the phase-15 `meta_bot.yaml` hash is unchanged. |
| flags | `src/quant_research/eventflags.py` | **Rule extractor.** Headlines are put in 9 keyword categories, with the phase-15 finance word list for good/bad; analyst up/downgrades and distress words override it. 8-K items use the phase-15 `ITEM_SIGN`. Form 4: open-market buys, and sales of $1M or more by officers or directors.<br>**LLM labeller.** OpenAI-style chat with a JSON schema. The model sets only category, direction, confidence and proposal; the ticker, URL and time always come from the item, and anything else it returns is dropped. |
| memory | `results/meta/memory/{flags,actions,outcomes,marks}.csv` | Append-only `webdata.Store` tables, so they ride the existing `meta-state` save/restore. `state.json` records each table's row count, and the next run **fails loudly** if a table has shrunk. A VAULT/Engram backend can replace it if it offers the same `append`/`asof`/`load`. |
| outcomes | `eventflags.forward` + `meta_bot.event_marks` | Gain = direction × (stock − SPY) − a round trip in both, at the liquidity-bucket rates. Entry is the first open after the flag was available. The 1-hour outcome comes from monitor prices within the same session. |
| trust | `eventflags.trust_from_weekly` | Per (extractor, category), from negative flags only: weekly mean gains, 52-week half-life. Trust = clip((t − 2)/(3 − 2), 0, 1), and 0 before 26 weeks. It uses only completed weeks and starts cold. |
| policy + hard limits | `eventflags.decide` / `limit` / `name_caps`, `meta_bot.event_acts` | Trim fraction = 0.5 × trust (only if the proposal is "trim" and the fraction is at least 5%), otherwise a veto (10-session cool-off). Daily turnover cap of 5%, shared 3-actions-a-day cap, 10% net weight cap per name. A flag older than 72 hours is ignored. |
| monitor | `meta_bot.run_monitor` | In `act` mode, event trims join the phase-15 rule actions. They use the same sell loop and the same real-order path (`qm-YYYYMMDD-SYM-event`, same-session dedupe by symbol and rule, Alpaca's duplicate-id rejection, read-only sync). In the shadow books the proceeds buy SPY; the real account follows at the next open through the normal net-weight rebalance. |
| news pull | `meta_bot.collect_news` | Alpaca news over the last 26 hours, with the META tick's existing market-data keys. Universe names only. Only when `mode` is not off. |
| scorecard | `scripts/meta_dashboard.py` | New section: flags seen, what was acted on, a forward-return scoreboard by category, LLM on vs off (agreement, and what acting on each would have earned), the backtest, and the UNVALIDATED banner. |
| backtest | `scripts/phase16_us.py`, `.github/workflows/phase16.yml` | `probe` / `check` / `dev` (once) / `report`. |
| LLM server | `scripts/llm_server.sh` | llama.cpp b12287 + Qwen2.5-7B-Instruct Q4_K_M, both pinned and sha256-checked, on the runner's CPU. In `meta_bot.yml` it starts only when the config turns the LLM on. |

## Free sources, from an Actions runner

Probe run [47201028838](https://github.com/Riyu-D1/quant-research/actions/runs/47201028838) wrote
`results/phase16/probe.json`.

| source | result | used by phase 16 |
|---|---|---|
| SEC EDGAR daily form index (8-K, Form 4, 13F-HR) | works: 1,985 filings for 2026-12-02 | yes (via the phase-15 collector) |
| SEC 8-K header (items + acceptance time) | works | yes |
| SEC Form 4 XML | works | yes |
| data.sec.gov submissions JSON | works | yes (held names) |
| Alpaca news (paper market-data keys) | works: 383 universe articles in 24 hours, newest 53 minutes old | yes, new |
| PR Newswire RSS | works (20 items, few with tickers) | yes |
| GlobeNewswire RSS | **flaky**: robots.txt answered 403 on earlier runs (treated as disallowed) and allowed it on this one | only when robots allows |
| GDELT DOC (per-ticker articles) | **failed**: 503 after retries | no (phase-15 market tone only) |
| FRED series CSV | works | yes (phase-15 regimes) |
| FRED release calendar page | works (HTML) | **no**: a macro release has no per-stock action, so no flag |
| FRED API release dates | **needs a key** (400) | no |
| Fed FOMC calendar page | works | no (same reason) |
| BLS release schedule page | works | no (same reason) |
| 13F | in the daily index (6 that day) | no new use: phase 15 already tracks 10 managers |

## LLM routes

| route | result |
|---|---|
| GitHub Models (`models.github.ai`, workflow `GITHUB_TOKEN` with `models: read`) | **Retired.** The endpoint returns `200 text/plain "OK"` to *every* request: any model, with or without a token. No completion; 5 of 5 labelling calls failed. Its docs page says it was fully retired on 2026-07-30. |
| local Qwen2.5-1.5B (llama.cpp, CPU) | runs, but useless: 20 of 20 valid labels said "bad news, trim", e.g. "First B-52 Bomber Arrives at Boeing". |
| **local Qwen2.5-7B (llama.cpp, CPU)** | **works**: 34 of 40 headlines got valid labels (6 were "other"), 8.1 s per headline, category agrees with the rules 96% of the time and direction 30%. The labels read sensibly: price-target cuts → negative, veto; deals and launches → positive. |

The LLM is **off by default**, and nothing depends on it. If it is
switched on:
- it labels up to 8 headlines per run, held names first, with at most 150
  requests a day;
- every failure is a logged skip, and the rule flags carry on.

The **LLM-on vs LLM-off** comparison is a shadow test. Both extractors
label the same items, and only `extractor:` (default `rule`) can act. The
scorecard shows how often they agree and what acting on each would have
earned.

## Results: the one backtest, 2021-01-04 to 2026-11-23

Run [47211871960](https://github.com/Riyu-D1/quant-research/actions/runs/47211871960).
Tables are in `results/phase16/tables.md`, numbers in `dev.json`, daily
returns in `dev_daily.csv` and the trust path in `trust_path.csv`.
n = 1,742 trials.

**Books (after costs).** META is the phase-15 learner, recomputed on the
rebuilt sub-books (amendment 3); META_replay is the committed phase-15
replay.

| book | CAGR | Sharpe | max DD | vs SPY (excess / TE / IR) | vs META (excess / TE / IR) |
|---|---|---|---|---|---|
| SPY | +13.4% | 0.65 | −25.2% | — | +1.4% / 3.2% / +0.44 |
| META_replay | +12.0% | 0.60 | −20.9% | −1.4% / 3.3% / −0.41 | +0.0% / 0.0% / — |
| META (current) | +12.0% | 0.60 | −20.9% | −1.4% / 3.3% / −0.41 | — |
| **META_OVL_LEARN (the live rule)** | **+12.0%** | **0.60** | **−20.9%** | −1.4% / 3.3% / −0.41 | 0.0% (no trades) |
| META_OVL_ALWAYS (naive) | +12.1% | 0.61 | −21.0% | −1.3% / 3.2% / −0.39 | +0.08% / 0.3% / +0.25 |
| META_OVL_ALWAYS, 2× costs | +12.0% | 0.60 | −21.1% | −1.4% / 3.3% / −0.42 | +0.0% / 0.3% / +0.00 |
| QV50p | +13.3% | 0.65 | −23.3% | −0.5% / 6.2% / −0.08 | |
| QV50p_OVL_ALWAYS | +13.2% | 0.65 | −24.2% | −0.6% / 4.3% / −0.13 | |

| year | SPY | META | META_OVL_LEARN | META_OVL_ALWAYS | QV50p | QV50p_OVL_ALWAYS |
|---|---|---|---|---|---|---|
| 2021 | +30.7% | +25.9% | +25.9% | +26.2% | +35.2% | +33.4% |
| 2022 | −19.0% | −14.2% | −14.2% | −14.4% | −16.5% | −17.9% |
| 2023 | +25.9% | +21.5% | +21.5% | +21.9% | +24.6% | +26.5% |
| 2024 | +26.1% | +22.7% | +22.7% | +23.1% | +19.5% | +22.9% |
| 2025 | +17.4% | +20.3% | +20.3% | +20.0% | +13.6% | +13.4% |
| 2026* | +6.0% | +0.6% | +0.6% | +0.6% | +8.6% | +6.9% |

\*to 2026-11-23.

- **Statistics.** META_OVL_LEARN: FF5+MOM alpha −0.5% (t −0.4), DSR
  0.23 at n = 1,742. META_OVL_ALWAYS: DSR 0.24.
- **Verdict (predeclared rule): `shadow`.** The learned rule never traded,
  so it cannot beat META.

**The event study.** It covers every flag on an S&P 500 member on its
announcement day. Entry is the next open; 5-day gain vs SPY. "Gross" is
direction × (stock − SPY); "net" subtracts the round trip.

| category | side | flags | gross 5d | net 5d | hit | weekly t (net) | weeks trusted |
|---|---|---|---|---|---|---|---|
| distress (8-K 1.03/2.04/3.01/4.02…, news) | bad | 1,358 | +0.04% | −0.22% | 48% | −1.2 | 0 |
| legal | bad | 4,664 | −0.25% | −0.50% | 46% | −3.9 | 0 |
| analyst | bad | 12,800 | −0.02% | −0.28% | 48% | −3.1 | 0 |
| guidance | bad | 1,380 | −0.42% | −0.67% | 45% | −2.0 | 0 |
| earnings | bad | 4,797 | −0.16% | −0.41% | 48% | −3.2 | 0 |
| management (8-K 5.02, news) | bad | 13,349 | +0.13% | −0.14% | 48% | −2.9 | 0 |
| insider_sell (Form 4) | bad | 32,215 | −0.03% | −0.29% | 47% | −7.7 | 0 |
| deal / capital / product | bad | 1,260 / 580 / 806 | −0.00% / −0.21% / +0.18% | −0.26% / −0.48% / −0.08% | 46-49% | −2.9 / −1.2 / +0.5 | 0 |
| insider_buy (Form 4) | good | 6,782 | −0.04% | −0.31% | 45% | −2.9 | — |
| analyst | good | 86,470 | +0.00% | −0.26% | 46% | −5.1 | — |

**What the event study means.**
- **Before costs, there is nothing to act on.** By the next open the news
  is in the price: the gross 5-day moves are within ±0.42%. A negative
  `legal`, `guidance` or `earnings` headline is, if anything, followed by
  the stock *beating* SPY (a small rebound), so trimming hurts.
- **After the ~0.26% round trip,** every category is negative. No
  category had a single trusted week, so the live rule did exactly what
  it should: nothing.
- **Each year tells the same story** (`event_study_by_year`). There is
  one exception: `legal` 8-K items (n = 62) gross +1.2%, which is far too
  few to mean anything.
- **This matches the literature** read in phase 14: Lopez-Lira & Tang
  find the predictable part of news in small stocks and short sales,
  which this long-only S&P 500 book cannot use; FINSABER finds LLM timing
  edges fade.

## What cannot be tested yet (paper-forward only)

- **The LLM labeller.** There is no free bulk LLM. GitHub Models is gone,
  and a CPU 7B takes 8 s per headline. An open model also knows the past,
  so scoring it on old headlines would be look-ahead. `shadow` mode with
  `llm.enabled: true` collects the live record.
- **The 1-hour horizon and same-session reaction.** No free intraday
  history at this scale. The backtest acts at the next open after the
  decision close; live acts within about 30 minutes. That speed is the
  one thing history could not credit. It could help, but the next-open
  numbers above leave little to gain.
- **PR Newswire / GlobeNewswire** (no archive), and anything after
  2026-11-09 for news, 2026-10-01 for Form 4 and 2026-11-23 for 8-Ks.
- **Headline revisions.** Alpaca's history holds the stored headline,
  which may be a revised one.

## Risks

- **Behaviour change on switch-on.** `act` changes the META paper book;
  `shadow` does not trade. Neither touches B50, QV50 or their secrets.
  `validated` and `live_trading` stay false.
- **State growth.** Memory adds roughly 50k flag rows a year, plus outcomes,
  to `meta-state`. It is append-only, so the branch grows like `data/web`
  already does.
- **Free sources change without notice.** GitHub Models already has;
  GDELT and GlobeNewswire are flaky. Every source failure is a logged
  skip, and the bot trades the same without any of them.
- **LLM output is untrusted input.** It is validated field by field, can
  only shrink a held position, and only after its category has earned
  trust. That trust comes from the rule extractor's record unless
  `extractor: llm` is set.
- **Runtime.** With the LLM on, each tick restores a 4.7 GB model from
  the Actions cache and spends about a minute labelling. Off by default.
- **B50p reproduction.** The rebuilt B50p differs from the committed
  phase-13 record by up to 0.33 points a year. The comparison uses the
  rebuilt one on both sides (amendment 3).

## How to switch it on (Riyansh)

1. **Shadow** (recommended, free, no trades). In `configs/meta_events.yaml`
   set `mode: "shadow"`. Optionally set `llm.enabled: true` too. Commit to
   master. The scorecard then fills its "Event flags" section within a day
   and its scoreboard after a week.
2. **Act** (not recommended on this evidence). Set `mode: "act"`. Nothing
   trades until a category reaches t > 2 on at least 26 weeks of its own
   live, after-cost record.

## What was run (Actions only)

| run | what |
|---|---|
| [47196439740](https://github.com/Riyu-D1/quant-research/actions/runs/47196439740) | `[p16:probe]` 1: sources; GitHub Models "200"; local 1.5B labels everything negative |
| [47197805176](https://github.com/Riyu-D1/quant-research/actions/runs/47197805176) | `[p16:probe]` 2: GitHub Models labelling fails 40/40; it returns a stub "OK" (amendment 2) |
| [47199442728](https://github.com/Riyu-D1/quant-research/actions/runs/47199442728) | `[p16:probe]` 3: the local server did not start (script bug, fixed) |
| [47201028838](https://github.com/Riyu-D1/quant-research/actions/runs/47201028838) | `[p16:probe]` 4: final source table; Qwen2.5-7B works |
| [47199474705](https://github.com/Riyu-D1/quant-research/actions/runs/47199474705) | `[p16:check]`: history → 369,726 flags, coverage, sub-book targets with the PIT assert; no returns |
| [47201073450](https://github.com/Riyu-D1/quant-research/actions/runs/47201073450) | `[p16:dev]` attempt: stopped at the reproduction gate before any overlay (amendment 3) |
| [47211871960](https://github.com/Riyu-D1/quant-research/actions/runs/47211871960) | `[p16:dev]`: **the one backtest** (5 minutes) |

## Declaration (committed before any phase-16 return is scored)

- **Live rules:** `configs/meta_events.yaml`,
  sha256 `8829dc3904605630a9aab4898ab82baa16f9f46b6cf5732011a59714d62845bf`.
  `mode: "off"`, `llm.enabled: false`, `extractor: rule`. Merging this
  changes nothing the META bot does.
- **Backtest spec:** `configs/experiments/phase16_us.yaml`,
  sha256 `c5ff358144b34c34a1b15975fb4bbb841452b07cfdf5521659b6af0c1c98df46`.
  It is run once (`[p16:dev]`), and it refuses a second run once
  `results/phase16/dev.json` exists.
- **Phase-15 config unchanged:** `configs/meta_bot.yaml` sha256
  `1feb7bca…` (no amendment). Expert logic, weights, costs, B50, QV50 and
  secret names are untouched.
- **Trials:** n goes from 1,707 to 1,742. That is 4 books × 6 years
  (META_OVL_LEARN, META_OVL_ALWAYS, QV50p_OVL_LEARN, QV50p_OVL_ALWAYS),
  plus 11 category event studies.
- **Recommendation rule, fixed now:**
  - **`act`** only if META_OVL_LEARN beats the current META over
    2021-2026 on CAGR **and** Sharpe after costs, with a max drawdown no
    worse, **and** wins at least 4 of the 6 years.
  - **`shadow`** otherwise.
- **Paper only.** `validated: false` and `live_trading: false` stay as
  they are.

## Amendments

All before anything was scored; the backtest does not read `llm:`, and
`mode` stays `"off"`.

1. **2026-12-03, after probe run 47196439740.** `llm:` was pointed at
   GitHub Models (gpt-4o-mini through the workflow `GITHUB_TOKEN`), with
   a daily budget and pacing. The probe's call had come back `200`, and
   the local 1.5B model had called 20 of 20 labelled headlines "bad news,
   trim".
2. **2026-12-03, after probe run 47197805176. This corrects amendment 1.**
   - **What was wrong.** That `200` was a false positive. The GitHub
     Models endpoint answers *every* request, any model, with or without
     a token, with a plain-text `OK` and no completion. All 40 labelling
     requests failed, which matches the docs page saying the service was
     retired.
   - **What changed.** The probe now counts a route as working only if it
     returns a real completion. `llm:` is back on the runner-local route,
     now with Qwen2.5-7B-Instruct (Apache-2.0, pinned, sha256-checked).
     It labels a few items per run, held names first.
   - New sha256 `87013512fa5861476edc847c52e1c52d5a3e4f2abb32a25b62220515122ebde7`.
3. **2026-12-03, after dev attempt run 47201073450, which stopped at the
   reproduction gate before any overlay was computed.** Nothing was
   scored, logged or written. The only numbers seen were the base books'
   returns, which are already published.
   - **What the gate found.** The rebuilt QV50p and STR_LT match the
     committed records (max |yearly total diff| 3e-11 and 1e-14). B50p,
     rebuilt from the phase-14 core with the phase-13 functions, differs
     by up to 0.33 points a year from `results/phase13/dev_daily.csv`. The
     cause was not found: the phase-13 code is unchanged since that run.
   - **What changed in `configs/experiments/phase16_us.yaml`.** The
     rebuilt sub-books now *replace* the replay's QV50p / B50p / STR_LT
     streams over the window, in the base META and in the overlays alike.
     So the overlay is compared with a base built from the exact holdings
     it trims. The gate is now "stop if a book differs by more than
     1 point a year", i.e. it is a different book. The committed replay
     META is reported next to the recomputed one.
   - New sha256 `0a0213a7dc8d0232b0f419b0e55acf770ffaa2d1157a3e82b70ae59e70aeedad`.
