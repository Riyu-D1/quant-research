## Results

Data end: **2026-05-31**. Coverage: {"start": "2020-01-01", "end": "2026-05-31", "latest_funding_month": "2026-11", "symbols_mapped": 482, "symbols_downloaded": 475, "daily_rows": 464564, "funding_rows": 1835347, "pairs_with_errors": 0, "rebuilt_from_pair_cache": true, "funding_max": "2026-05-31 23:00:00"}. Base-cost dev lookbacks by year: 2021=L7, 2022=L7, 2023=L7, 2024=L7; holdout L=7.

### Main table

| window | net Sharpe | funding captured | costs paid | funding/costs | beta BTC | beta alt | worst month | turnover/yr | top1 | top3 | top5 | time in market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev 2021 | 1.56 | 1.4% | 0.4% | 3.77 | 0.00 | -0.00 | 2021-01 (0.0%) | 240.5% | 28.2% | 77.8% | 100.0% | 1.6% |
| dev 2022 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2022-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2023 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2023-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2024 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2024-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| holdout | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2025-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |

Combined dev+holdout diagnostics used by the kill rules: base funding/costs 3.77, 2x funding/costs NA, beta BTC 0.00, beta alt -0.00.

### Cost stress (2x costs)

| window | net Sharpe | funding captured | costs paid | funding/costs | beta BTC | beta alt | worst month | turnover/yr | top1 | top3 | top5 | time in market |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev 2021 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2021-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2022 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2022-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2023 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2023-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| dev 2024 | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2024-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |
| holdout | 0.00 | 0.0% | 0.0% | NA | 0.00 | 0.00 | 2025-01 (0.0%) | 0.0% | NA | NA | NA | 0.0% |

### +50% intraday stress

No non-flat holdout position was available for the intraday stress.

### Verdict

**KILL**: dev net Sharpe excluding 2021 < 0.5; funding captured < 1.5x costs paid at 2x costs; hold-out net Sharpe <= 0
