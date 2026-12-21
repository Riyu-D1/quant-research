"""PyInstaller desktop entrypoint for the Chart Agent Lab FastAPI sidecar."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure package imports resolve whether launched from repo root or PyInstaller bundle
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import uvicorn

from chart_agent_lab.backend.app import app


def main() -> None:
    parser = argparse.ArgumentParser(description="Chart Agent Lab Desktop Backend")
    parser.add_argument("--host", default=os.getenv("CHART_LAB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CHART_LAB_PORT", "8765")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
