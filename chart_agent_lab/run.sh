#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8000}"
if [ ! -f "$ROOT/frontend/dist/index.html" ] && command -v npm >/dev/null 2>&1; then
  (cd "$ROOT/frontend" && npm install --no-audit --no-fund && npm run build)
fi
cd "$ROOT/.."
exec .venv/bin/python -m uvicorn chart_agent_lab.backend.app:app --host "${HOST:-0.0.0.0}" --port "$PORT"
