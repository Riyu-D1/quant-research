# Read-only scorecard API

The scorecard job publishes versioned static JSON under the existing GitHub Pages site:

```text
https://riyu-d1.github.io/quant-research/api/v1/
```

(If Pages is not enabled yet, the same files are still generated in the `site/` artifact.)

| file | contents |
|---|---|
| `index.json` | endpoint discovery, generation time and data quality |
| `bots.json` | list of published paper bots |
| `bots/meta-paper.json` | validation status, config hash, trades count, costs, total returns and drawdown summary |
| `bots/meta-paper/equity.json` | daily META vs SPY growth-of-100 curves and drawdowns |
| `leaderboard.json` | phase 19: the newest after-cost research leaderboard (ours, rebuilt rivals, ETF baselines; book-level metrics, `validated: false`) |
| `shadow-books.json` | phase 19: record-only forward-paper shadow books (growth of 100, drawdown, SPY over the same sessions, start date, 12-month review gate, freshness); no weights or positions |
| `openapi.json` | OpenAPI 3.1 description |
| `schemas/*.schema.json` | JSON Schemas for the endpoint responses |

Every data response carries:

```json
{
  "status": "UNVALIDATED paper results, not advice",
  "disclaimer": "Paper-trading research output only. The bot is unvalidated, results are hypothetical or paper fills, costs may be incomplete, and past or paper performance does not predict future results. This is general information, not investment advice or a recommendation; do not trade real money based on it."
}
```

## Tiny usage example

```bash
curl -s https://riyu-d1.github.io/quant-research/api/v1/bots/meta-paper.json \
  | python -m json.tool | head -30
```

```python
import requests

base = "https://riyu-d1.github.io/quant-research/api/v1"
summary = requests.get(f"{base}/bots/meta-paper.json", timeout=20).json()
equity = requests.get(f"{base}/bots/meta-paper/equity.json", timeout=20).json()

print(summary["status"])
print(summary["data_quality"]["freshness"], summary["data_quality"]["last_close_processed"])
print(summary["metrics"]["trades_count"], summary["metrics"]["fees"]["total_usd"])
print(equity["series"][-1])
```

Example shape (numbers will change every scorecard run):

```json
{
  "id": "meta-paper",
  "status": "UNVALIDATED paper results, not advice",
  "paper_only": true,
  "benchmark": "SPY",
  "config_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "data_quality": {
    "freshness": "fresh",
    "last_close_processed": "2026-12-01",
    "age_hours_since_close": 15.0
  },
  "metrics": {
    "sessions": 3,
    "trades_count": 3,
    "meta_total_return": -0.005251,
    "spy_total_return": -0.00008416,
    "meta_max_drawdown": -0.02
  }
}
```

The real response contains more fields, including the full disclaimer, freshness rule, fee breakdown and units. It deliberately does **not** contain broker account ids, order ids, credentials, position quantities or account balances.

There is no dynamic endpoint in v1: the data is small, public and updated with the scorecard, so static files are enough.
