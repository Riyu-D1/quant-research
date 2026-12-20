#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
cd "$ROOT/.."
exec .venv/bin/python -m uvicorn chart_agent_lab.backend.app:app --host "${HOST:-0.0.0.0}" --port "$PORT"
