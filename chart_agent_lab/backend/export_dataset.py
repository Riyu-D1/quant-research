"""Export replay decision logs to SFT or DPO JSONL."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


def export_jsonl(events: list[dict[str, Any]], output: str | Path, fmt: str = "sft", profitable_only: bool = False) -> int:
    rows = []
    for event in events:
        if profitable_only and float(event.get("outcome", 0)) <= 0:
            continue
        if fmt == "sft":
            rows.append({"messages": [{"role": "user", "content": json.dumps(event.get("observation", {}), sort_keys=True)}, {"role": "assistant", "content": json.dumps(event.get("action", {}), sort_keys=True)}], "outcome": event.get("outcome")})
        elif fmt == "dpo" and event.get("chosen") and event.get("rejected"):
            rows.append({"prompt": json.dumps(event.get("observation", {}), sort_keys=True), "chosen": event["chosen"], "rejected": event["rejected"], "outcome": event.get("outcome")})
    Path(output).write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + ("\n" if rows else ""))
    return len(rows)


def export_sqlite(db_path: str, output: str, fmt: str) -> int:
    conn = sqlite3.connect(db_path)
    rows = [{"observation": json.loads(payload), "action": {"event": event}, "outcome": None} for event, payload in conn.execute("SELECT event, payload FROM events")]
    return export_jsonl(rows, output, fmt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("db"); parser.add_argument("output"); parser.add_argument("--format", choices=["sft", "dpo"], default="sft")
    args = parser.parse_args(); print(export_sqlite(args.db, args.output, args.format))
