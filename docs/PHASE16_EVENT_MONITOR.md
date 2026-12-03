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

- **2026-12-03, after the first probe, before anything was scored.**
  `configs/meta_events.yaml` `llm:` now points at GitHub Models
  (gpt-4o-mini through the workflow `GITHUB_TOKEN`), with a daily request
  budget and pacing. It was the local Qwen2.5-1.5B. New sha256
  `f44d8a6e1e790fdcb7209b869bb41eb6f6051216540d51c0bf0b354ff2fb36a8`.
  - **Why.** The probe (run 47196439740) found GitHub Models still
    answering from the runner, even though its docs page says it was
    retired. The 1.5B local model called 20 of 20 labelled headlines
    "bad news, trim" (one example: a B-52 arriving at Boeing for an
    upgrade).
  - **No effect on the test.** The backtest does not read `llm:` (the LLM
    is not backtested), and `mode` stays `"off"`.
