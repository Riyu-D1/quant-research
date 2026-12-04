# Agent notes

- Env: `uv` + Python 3.11; local venv at `.venv`. Tests: `.venv/bin/python -m pytest tests/ -q`
  (all synthetic, safe on the Mac; ~2 min on a fast machine, ~20 min on Riyansh's Intel Mac —
  `tests/test_phase14_e2e.py` alone is ~2 min).
- Heavy work (backtests, data pulls, FinBERT, retrains) runs on GitHub Actions only — never on the Mac.
  Phase workflows dispatch via `workflow_dispatch` once on master; `phase9.yml` also runs from a
  push to `phase9/improve` whose commit message carries `[p9:news]`, `[p9:wf]` or `[p9:retrain]`;
  `phase10.yml` likewise from `phase10/alpha` with `[p10:data]`, `[p10:dev]` or `[p10:holdout]`
  (the holdout job refuses a second run once `results/phase10_holdout.json` exists);
  `phase11.yml` from `phase11/hybrid` with `[p11:data]`, `[p11:baseline]`, `[p11:text]`,
  `[p11:llm]`, `[p11:dev]` or `[p11:holdout]` (holdout refuses once `results/phase11/holdout.json` exists);
  `phase12.yml` from `phase12/research` with `[p12:gaps]`, `[p12:dev]` or `[p12:holdout]` (reads the
  `phase11-inputs` artifact, no secrets; holdout refuses once `results/phase12/holdout.json` exists).
  `phase13.yml` from `phase13/push` with `[p13:data]` (SEC lever-1 tags -> artifact `phase13-inputs`),
  `[p13:check]` (targets + PIT checks, no returns, not a trial) or `[p13:dev]` (scores once; refuses
  once `results/phase13/dev.json` exists).
  `phase14.yml` from `phase14/research` with `[p14:data]` (needs the `ALPACA_API_KEY` environment
  for midcap/ETF bars; -> artifact `phase14-inputs`), `[p14:check]` (no book returns), `[p14:dev]`,
  `[p14:sealed]` (after dev) and `[p14:llm]` (after the Kaggle notebook) — each scoring stage refuses
  a second run once its json exists.
  `meta_bot.yml` (phase 15, the META paper bot) runs `tick` from the paper-trade crons, the `paper-tick`
  dispatch, a 30-min in-session cron and a daily 10:40 UTC web `collect`; from `phase15/adaptive` the tags
  `[p15:replay]` (the one replay; refuses once `results/phase15/replay.json` exists), `[p15:collect]` and
  `[p15:dryday]` run it on a branch, where trading keys and Notion are blanked and nothing is written to
  the `meta-state` branch (the live state store: `results/meta/`, `data/web/`).
- Once-only scoring stages: run the whole pipeline on a synthetic dump first
  (`tests/test_phase14_e2e.py` is the template) — a crash after scores are logged costs a second look.
  "Check" outputs must not include anything derived from realised returns or labels (phase 14's
  check printed the ML drift monitor's fall-back months, which are; keep such diagnostics for dev).
- Polling Actions from an agent shell: `gh run watch` returns immediately without a TTY — loop on
  `gh run view <id> --json status,conclusion` with `sleep` instead.
- Sim/bot band rule (`micro.weights_step`): a buy needs target − actual ≥ 2%, so a position with a
  target under 2% can never be opened. At a 50% SPY core a sleeve holds at most 25 names, and books
  must not be "mixed" by summing targets (phase 12 MX50 v1); run sub-accounts instead.
- CI: `.github/workflows/pytest.yml` runs the suite on every PR and on push to master;
  `tests/test_workflows.py` lints workflows for per-page `--paginate` reductions.
- Backtest universe (phase 11): rank only names that were S&P 500 members on the signal day
  (`src/quant_research/pit.py`, `results/phase11/sp500_membership.csv`); the bar is `B50_honest`.
  The pre-phase-11 B50 numbers used every ever-member and overstate the edge.
- Market cap in backtests: `F.vq_mcap`/`F.qv_features` fed the ADJUSTED close are look-ahead (past
  closes are divided by later splits; NVDA 2017 cap 40x too small). Use the phase-13 point-in-time cap
  (`scripts/phase13_us.py pit_caps`: `F.split_index` + `F.split_adjust_shares` + raw close x K). With
  it, QV50 = SPY (alpha t 0.2) and B50 trails SPY; the as-built phase 11/12 numbers overstate both.
- S&P 400 PIT membership (phase 14): last Wikipedia revision per week from 2015-12, 2-week debounce,
  tickers regex-filtered (one revision had a `TEMPLATE:...` cell that broke the Alpaca fetch). Wikipedia
  exits lag: clusters on 2016-12-23 and 2020-12-11 are clean-ups of names that left earlier (they stop
  being priced, so they are not pickable). The S&P 600 page starts 2018-08; no free PIT Russell list.
  Midcap CIKs: repo cik_map -> SEC ticker file (current members, or same first name word) -> SEC
  cik-lookup-data name, confirmed by 10-K/10-Q filings inside the spell (98% of member-days).
- 8-K Item 2.02 acceptance times (EDGAR submissions `items` + `acceptanceDateTime`, UTC) give the
  earnings-release day; at/after 16:00 ET the news belongs to the next session (`xsfeat.announcement_day`).
- No free keyless pre-2016 price source has delisted names (Yahoo ~60% coverage of 2010-15 members;
  WIKI/Tiingo/Stooq need keys); with no untouched window, use a nested walk-forward (phase 13).
- Artifact lookups in workflows: `--paginate -q '.artifacts[] | select(...) | .id' | sort -n | tail -1`
  (a `[...] | max` filter prints one value per page and breaks).
- Paper only: never set `live_trading: true` or `validated: true` without strong out-of-sample evidence;
  new candidates go in a predeclared `configs/experiments/phaseN_us.yaml` committed before any run, and
  every scored window counts toward `n_trials` in `results/holdout_log.jsonl`.
- META bot (phase 15): `tests/test_meta_bot.py` (~25 s) is the mocked full day; `scripts/meta_bot.py tick
  --dry-run --now <ISO>` replays days offline. One rule (`quant_research.meta.run`) drives live and replay;
  the live book is recomputed from `results/meta/expert_returns.csv` every run. Decisions are keyed on the
  decision close and only made before the next open, so a missed run skips, never double-trades. Experts
  are mixed as sub-accounts (never summed targets), so the 2% band rule still opens small positions.
- META state branch: the only state paths are `results/meta` + `data/web`, staged with `git add -f` in the
  save step because master's `.gitignore` ignores both (a plain `add -A` silently drops them — that lost the
  first live day's state on 2026-12-02 after the orphan-branch `git rm` cleanup failed hidden by `|| true`).
  Restore hard-fails when the branch lacks `results/meta/state.json`; `run_daily` refuses to start a fresh
  book when the META paper account already holds positions or live orders (repair the branch from a
  `meta-tick-*` artifact instead — every run uploads one). Never let a commit land on `meta-state` without
  the ledger; the save step verifies `state.json` is in the commit before pushing.
- Phase 16 (event flags, `configs/meta_events.yaml`, `quant_research.eventflags`): `mode: "off" | shadow | act`
  (quote "off" — bare YAML `off` is boolean False); off = nothing new runs. `phase16.yml` from
  `phase16/event-monitor` with `[p16:probe]` (free sources + LLM routes; paper data keys only), `[p16:check]`
  (flags/coverage/targets, no returns) or `[p16:dev]` (once; refuses once `results/phase16/dev.json` exists).
  Memory lives in `results/meta/memory/` (so the meta-state save/restore carries it); `state.json` records each
  table's row count and the next run fails loudly if a table shrank. Flags only trim/veto held stocks through
  the phase-15 monitor sell path (coid `qm-YYYYMMDD-SYM-event`); trims buy the SPY core in the shadow books.
- GitHub Models is retired but its endpoint still answers `200 text/plain "OK"` to ANY request (any model, no
  token) — a route counts as working only if it returns a chat completion. The free LLM route is
  `scripts/llm_server.sh` (llama.cpp b12287 + Qwen2.5-7B-Instruct Q4_K_M, pinned + sha256-checked, CPU).
- Sub-book trims smaller than the 2% band never execute in `micro.weights_step`, so the phase-16 backtest
  applies event trims in return space from the simulator's own share ledger (`phase16_us.overlay_book`).
- Synthetic `pd.bdate_range` calendars include market holidays (2017-01-02): a book's first return day there
  is the 3rd, not the 4th.
- QV50p/B50p experts call `paper_trade.signal_book` / `price_marks` / `sleeve_targets` (extracted from
  `run_day` unchanged); keep those functions the single path for both the bots and the experts.
- Web scraping: check robots.txt with `webdata.robots_allows` — the stdlib `urllib.robotparser` drops rules
  after a blank line and has no wildcards, so it wrongly allows sec.gov `/cgi-bin` (the EDGAR "latest
  filings" Atom feed is disallowed; use the daily form index + `.hdr.sgml` headers). Wikipedia `/w/api.php`
  is disallowed for generic agents (use `/wiki/...` pages); Reddit is `Disallow: /`; GlobeNewswire and
  Business Wire answer robots.txt with 403 (treated as disallowed).
- EDGAR times: a filing header's `ACCEPTANCE-DATETIME` is US/Eastern; `data.sec.gov/submissions`
  `acceptanceDateTime` is true UTC (HON 8-K: 07:09:40 in the header = 12:09:40Z in the JSON).
- FRED's ICE high-yield OAS (BAMLH0A0HYM2) now serves only ~3 years; use BAA10Y for a credit spread with
  history. GDELT DOC answers bursts (and some shared IPs) with a plain-text "limit requests" note.
- Product API (read-only): `scripts/meta_dashboard.py` also writes `site/api/v1` through `scripts/meta_api.py`; static OpenAPI/schemas live in `api/v1`, usage/compliance/monetisation docs are `docs/PRODUCT_*.md`, and `tests/test_product_api.py` checks schema, freshness, disclaimer and no broker-id/secret leakage.

- Phase 17 (`docs/PHASE17_SLOW_EDGES.md`, spec `configs/experiments/phase17_us.yaml`): `phase17.yml` from
  `phase17/slow-edges` with `[p17:trend]` (once), `[p17:filings]` (3 SEC shards, ~9 req/s total -> artifact
  `phase17-filings`), `[p17:minute]` (Alpaca 1-min bars, paper data keys -> artifact `phase17-minute`),
  `[p17:check]` (no returns), `[p17:fdev]` (once) and `[p17:daytrade]` (once). Data stages run in parallel;
  scoring stages share one concurrency group (they all write `holdout_log.jsonl`).
- `configs/meta_services.yaml` (phase 17): `memory` (two tiers, `quant_research.memory`) and `daytrade`
  (record-only recorder, `enabled: false`). Both run only in the daily `collect` job (`meta_bot.run_services`),
  never in a tick. Trust reads both memory tiers (`Memory.weekly_sums`), so pruning never changes a trust value;
  `state.json` keeps memory row counts under `memory.rows` (was `events.rows` in phase 16, never written live).
- The `meta-state` branch tree still carries ~370 MB of master files copied in before the PR #22 fix (the save
  step only rewrites `results/meta` + `data/web`). The memory cap measures `results/meta/memory` only.
- Push-tag runs can be created ~10 minutes after the push (seen 2026-12-04, GitHub status green). Check
  `gh api "repos/Riyu-D1/quant-research/actions/runs?head_sha=<sha>"` before re-pushing a tag: a late duplicate in
  a shared concurrency group replaces any *pending* run, which could cancel a queued once-only stage.
- Rebuilding a committed book can differ run to run by a marginal trade (phase 17: QV50p 1.25e-4 in one attempt,
  4.7e-11 on the identical rerun; phase 16's B50p gap may be the same). Keep reproduction gates; when one fires,
  rerun once before concluding the book changed.
- Phase 18 (`docs/PHASE18_EDGE_HUNT.md`, spec `configs/experiments/phase18_us.yaml`): `phase18.yml` from
  `phase18/edge-hunt` with `[p18:data]` (Ken French + FRED index proxies -> artifact `phase18-inputs`; no secrets,
  no strategy returns), `[p18:dev]` (era A 2007-2023, once; refuses once `results/phase18/dev.json` exists),
  `[p18:mem2]` (amendment 2 memory, once) and `[p18:holdout]` (era A 2024-2026 + era B real ETFs/books, once, needs
  dev.json + mem2.json). All four have run (2026-12-04): no edge, n_trials 1,866. Ken French daily files lag ~2 months
  (era A ended 2026-09-30). Memory supports counted by strength saturate near 7 on monthly episodes (stubs 0.5,
  2-year half-life) — count episodes instead (`memory2.rules.support: count`). One harness for every book:
  `quant_research.leaderboard.simulate` (close t decision -> close t+1 trade, 2% band, half-spread + 5 bps + 0.3 bp
  sell fee, optional expense ratio); rules in `quant_research.trendcore`; memory tiers in `quant_research.brain`.
- Free daily history before 2016: Yahoo (query1/query2), Stooq and the Nasdaq API robots.txt say `Disallow: /`;
  iShares product pages and LBMA prices 403 a research UA. Long multi-asset tests use FF (US, developed ex-US, FF49
  "Gold" miners) + FRED yields (par-bond total return, `trendcore.bond_tr`); no free daily REIT/commodity series.
- `configs/meta_services.yaml` phase-18 keys `shadow_book` (record-only forward book of a phase-18 rule ->
  `results/meta/shadow_book.csv`) and `llm_shadow` (LLM proposals gated by `quant_research.proposer`, never applied ->
  `results/meta/llm_shadow.csv`; only rows dated after `model_release` + `margin_days` can be scored): both
  `enabled: false`, collect job only. `tests/test_phase18.py` (~1.5 min) covers both plus the once-only stages.
- Phase 19 (`docs/PHASE19_NICHE_EDGES.md`, spec `configs/experiments/phase19_us.yaml`): `phase19.yml` from
  `phase19/niche-edges` with `[p19:sec]` (DERA Form 3/4/5 sets + data.sec.gov submissions/companyconcept, no
  secrets -> artifact `phase19-sec`), `[p19:bars]` (Alpaca SIP per issuer spell + ETFs, `ALPACA_API_KEY` environment
  -> `phase19-bars`), `[p19:text]` (6 shards of 10-K documents at 1.5 req/s -> `phase19-text-<k>`), `[p19:check]` (no
  returns), `[p19:dev]` and `[p19:holdout]` (once each; holdout also writes the stream-3 benchmark table and
  `results/phase19/leaderboard.json`, which the API serves). Small caps are SEC issuers (`C<cik>`), joined over
  their Form 4 symbol spells (`smallcap.fetch_plan`: `asof` bucketed by month, a recycled ticker bounds the earlier
  issuer). Toolkit: `quant_research.smallcap` (PIT cap, eligibility, ADV-bucket half-spread + slippage +
  sqrt impact, 1%-of-ADV cap, delisting returns, event frames, slot books, placebos, judge).
  `leaderboard.simulate` now takes a (days x assets) cost DataFrame and `on_missing="cash"`.
- EDGAR full-text search (`efts.sec.gov`) answers robots.txt with 403 -> treated as disallowed; the DERA Form 345
  sets have FILING_DATE but no acceptance time (decide insider events the session after the filing date).
- `configs/meta_services.yaml` (phase 19): `shadow_book.enabled: true` with `books` SPY10 (inline faber rule) and
  RO_DIV -> `results/meta/shadow_books.csv` (one row per book x session, rewritten whole; starts in state.json
  `shadow_books`, a changed rule restarts its clock); `llm_shadow.enabled: true` but `meta_bot.local_llm` refuses
  any non-127.0.0.1 route or a token. Both are wrapped so a failure is logged in the collect summary, never fatal.
  API: `site/api/v1/leaderboard.json` + `shadow-books.json` (no weights/positions; tests in `test_product_api.py`).
- Phase 19 ran end to end (2026-12-04): no edge, n_trials 1,911. **Alpaca `asof` daily bars carry broken adjustment
  factors** (one-day adjusted "returns" of +10^3..10^6 % while the raw close is flat), bad ticks and multi-year gaps
  across unrecorded reverse splits; dev v1's best book (TAXLOSS) bought these artefacts. Any small-cap backtest must
  go through `smallcap.clean_close` (adj vs raw log-return check, zero-volume bars dropped, spike + gap rules, one-day
  rises above x9.5 zeroed). A merger 8-K carries item 3.01 with 2.01/5.01 — not a distress delisting
  (`smallcap.distress_rows`). Stage `[p19:dev2]` is the counted re-run on repaired prices; the holdout is judged on it.
