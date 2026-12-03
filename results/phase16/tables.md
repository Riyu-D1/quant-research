### Books, 2021-01-04 to 2026-11-23 (after costs)

| book | CAGR | Sharpe | max DD | vs SPY excess / TE / IR | vs META excess / TE / IR |
|---|---|---|---|---|---|
| SPY | +13.4% | 0.65 | -25.2% | -0.3% / +0.5% / -0.55 | +1.4% / +3.2% / +0.44 |
| META_replay | +12.0% | 0.60 | -20.9% | -1.4% / +3.3% / -0.41 | +0.0% / +0.0% / +0.14 |
| META | +12.0% | 0.60 | -20.9% | -1.4% / +3.3% / -0.41 | +0.0% / +0.0% / +0.00 |
| META_OVL_LEARN | +12.0% | 0.60 | -20.9% | -1.4% / +3.3% / -0.41 | -0.0% / +0.0% / -0.33 |
| META_OVL_ALWAYS | +12.1% | 0.61 | -21.0% | -1.3% / +3.2% / -0.39 | +0.1% / +0.3% / +0.25 |
| META_OVL_LEARN_2x | +12.0% | 0.60 | -20.9% | -1.4% / +3.3% / -0.41 | -0.0% / +0.0% / -0.33 |
| META_OVL_ALWAYS_2x | +12.0% | 0.60 | -21.1% | -1.4% / +3.3% / -0.42 | +0.0% / +0.3% / +0.00 |
| QV50p | +13.3% | 0.65 | -23.3% | -0.5% / +6.2% / -0.08 | +1.2% / +6.1% / +0.20 |
| QV50p_OVL_LEARN | +13.3% | 0.65 | -23.3% | -0.5% / +6.2% / -0.08 | +1.2% / +6.1% / +0.20 |
| QV50p_OVL_ALWAYS | +13.2% | 0.65 | -24.2% | -0.6% / +4.3% / -0.13 | +1.1% / +4.6% / +0.25 |

| year | SPY | META_replay | META | META_OVL_LEARN | META_OVL_ALWAYS | META_OVL_LEARN_2x | META_OVL_ALWAYS_2x | QV50p | QV50p_OVL_LEARN | QV50p_OVL_ALWAYS |
|---|---|---|---|---|---|---|---|---|---|---|
| 2021 | +30.7% | +25.9% | +25.9% | +25.9% | +26.2% | +25.9% | +26.1% | +35.2% | +35.2% | +33.4% |
| 2022 | -19.0% | -14.2% | -14.2% | -14.2% | -14.4% | -14.2% | -14.4% | -16.5% | -16.5% | -17.9% |
| 2023 | +25.9% | +21.5% | +21.5% | +21.5% | +21.9% | +21.5% | +21.8% | +24.6% | +24.6% | +26.5% |
| 2024 | +26.1% | +22.7% | +22.7% | +22.7% | +23.1% | +22.7% | +22.9% | +19.5% | +19.5% | +22.9% |
| 2025 | +17.4% | +20.3% | +20.3% | +20.3% | +20.0% | +20.3% | +19.9% | +13.6% | +13.6% | +13.4% |
| 2026 | +6.0% | +0.6% | +0.6% | +0.6% | +0.6% | +0.6% | +0.5% | +8.6% | +8.6% | +6.9% |

### Event study: every S&P 500 member flag, gain after costs (direction x (stock - SPY) - round trip)

| category | side | n (5d) | mean 1d | mean 5d | hit 5d | weekly t (5d) | trust weeks in window | trust at end |
|---|---|---|---|---|---|---|---|---|
| distress | negative | 1,358 | -0.16% | -0.22% | 48% | -1.19 | 0 | 0.00 |
| legal | negative | 4,664 | -0.30% | -0.50% | 46% | -3.91 | 0 | 0.00 |
| legal | positive | 670 | -0.39% | -0.03% | 48% | -0.60 |  |  |
| analyst | negative | 12,800 | -0.29% | -0.28% | 48% | -3.10 | 0 | 0.00 |
| analyst | positive | 86,470 | -0.27% | -0.25% | 46% | -5.12 |  |  |
| guidance | negative | 1,380 | -0.42% | -0.67% | 45% | -2.00 | 0 | 0.00 |
| guidance | positive | 5,787 | -0.25% | -0.25% | 47% | -2.81 |  |  |
| earnings | negative | 4,797 | -0.31% | -0.41% | 48% | -3.16 | 0 | 0.00 |
| earnings | positive | 17,229 | -0.26% | -0.27% | 46% | -3.03 |  |  |
| deal | negative | 1,260 | -0.27% | -0.26% | 46% | -2.88 | 0 | 0.00 |
| deal | positive | 7,112 | -0.35% | -0.45% | 44% | -6.71 |  |  |
| management | negative | 13,349 | -0.18% | -0.14% | 48% | -2.94 | 0 | 0.00 |
| management | positive | 1,810 | -0.33% | -0.47% | 45% | -3.46 |  |  |
| capital | negative | 580 | -0.37% | -0.48% | 48% | -1.20 | 0 | 0.00 |
| capital | positive | 6,528 | -0.18% | -0.13% | 47% | -2.15 |  |  |
| product | negative | 806 | -0.08% | -0.08% | 49% | +0.53 | 0 | 0.00 |
| product | positive | 8,126 | -0.27% | -0.26% | 46% | -3.97 |  |  |
| insider_buy | positive | 6,782 | -0.18% | -0.31% | 45% | -2.94 |  |  |
| insider_sell | negative | 32,215 | -0.23% | -0.29% | 47% | -7.69 | 0 | 0.00 |

Actions: {"LEARN": {"trims": 0, "vetoes": 0, "by_category": {}}, "ALWAYS": {"trims": 2364, "vetoes": 1274, "by_category": {"analyst": 954, "insider_sell": 378, "legal": 369, "earnings": 294, "guidance": 92, "distress": 82, "management": 80, "product": 60, "deal": 43, "capital": 12}}}

Verdict: shadow: the learned rule did not beat the current META by the predeclared test (CAGR +12.01% vs +12.01%, Sharpe 0.60 vs 0.60, MDD -20.9% vs -20.9%, better in 1/6 years)
