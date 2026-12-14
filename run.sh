#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif [ -x "/Users/parvatapuramrevanth/.gemini/antigravity/scratch/ooty-hacks-prep/.venv/bin/python" ]; then
  PY="/Users/parvatapuramrevanth/.gemini/antigravity/scratch/ooty-hacks-prep/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

PORT="${PORT:-8020}"
cd "$ROOT"
echo "Starting CorridorPulse Command Center at http://127.0.0.1:${PORT}"
exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port "$PORT"
