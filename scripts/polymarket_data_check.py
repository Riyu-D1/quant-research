#!/usr/bin/env python3
"""Check whether free Polymarket APIs expose point-in-time prices for research.

This is a data-availability check, not a trading backtest.  Gamma market
metadata contains terminal prices for closed markets; an execution test needs
historical prices before resolution.  The script refuses to treat terminal
prices as observations and records the first public history endpoint result.
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

GAMMA = "https://gamma-api.polymarket.com/markets"
CLOB_HISTORY = "https://clob.polymarket.com/prices-history"


def get_json(url: str) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "quant-research/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def check(start: str, end: str, limit: int = 100) -> dict[str, object]:
    query = urllib.parse.urlencode(
        {
            "closed": "true",
            "limit": str(limit),
            "end_date_min": f"{start}T00:00:00Z",
            "end_date_max": f"{end}T23:59:59Z",
        }
    )
    markets = get_json(f"{GAMMA}?{query}")
    if not isinstance(markets, list):
        raise RuntimeError("Gamma API returned a non-list market response")

    history_probe: dict[str, object] | None = None
    for market in markets:
        tokens = json.loads(market.get("clobTokenIds", "[]"))
        if not tokens:
            continue
        token = str(tokens[0])
        url = f"{CLOB_HISTORY}?{urllib.parse.urlencode({'market': token, 'interval': 'max'})}"
        try:
            payload = get_json(url)
            history_probe = {"status": "available", "points": len(payload.get("history", []))}
        except urllib.error.HTTPError as error:
            history_probe = {"status": "unavailable", "http_status": error.code}
        except (urllib.error.URLError, TimeoutError) as error:
            history_probe = {"status": "unavailable", "error": str(error)}
        break

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "window": {"start": start, "end": end},
        "markets": len(markets),
        "terminal_price_metadata_only": True,
        "historical_price_probe": history_probe,
        "usable_for_execution_backtest": bool(
            history_probe and history_probe.get("status") == "available"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-14")
    args = parser.parse_args()
    print(json.dumps(check(args.start, args.end), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
