#!/usr/bin/env sh
# Start RAG Code Reviewer (macOS / Linux / Git Bash)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv || python -m venv .venv
  if [ -f .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python; fi
  "$PY" -m pip install -r requirements.txt
fi
if [ -f .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python; fi
[ -f .env ] || cp .env.example .env
exec "$PY" -m backend.main
