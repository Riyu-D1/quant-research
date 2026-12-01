# Agent notes

- Env: `uv` + Python 3.11; local venv at `.venv`. Tests: `.venv/bin/python -m pytest tests/ -q`
  (all synthetic, ~2 min, safe on the Mac).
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
- No free keyless pre-2016 price source has delisted names (Yahoo ~60% coverage of 2010-15 members;
  WIKI/Tiingo/Stooq need keys); with no untouched window, use a nested walk-forward (phase 13).
- Artifact lookups in workflows: `--paginate -q '.artifacts[] | select(...) | .id' | sort -n | tail -1`
  (a `[...] | max` filter prints one value per page and breaks).
- Paper only: never set `live_trading: true` or `validated: true` without strong out-of-sample evidence;
  new candidates go in a predeclared `configs/experiments/phaseN_us.yaml` committed before any run, and
  every scored window counts toward `n_trials` in `results/holdout_log.jsonl`.
