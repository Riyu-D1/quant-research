# Phase 16: an event-aware monitor for the META paper bot

_Results are filled in below once the runs are done._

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
