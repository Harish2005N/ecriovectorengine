#!/usr/bin/env bash
# Start the Vector Search Engine: FastAPI backend + React frontend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export PATH="$HOME/.local/bin:/tmp/kilo/node-v22.14.0-linux-x64/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/src"

MODE="${1:-all}"  # all | backend | frontend

echo "==> Vector Search Engine starting (MODE=$MODE)"

if [ "$MODE" = "all" ] || [ "$MODE" = "backend" ]; then
  echo "==> Starting FastAPI backend on http://127.0.0.1:8123"
  nohup python3 -m uvicorn src.api.main:app --host 127.0.0.1 --port 8123 \
    > "$PROJECT_ROOT/backend.log" 2>&1 &
  echo $! > "$PROJECT_ROOT/backend.pid"
  echo "   backend PID $(cat "$PROJECT_ROOT/backend.pid") (log: backend.log)"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "frontend" ]; then
  echo "==> Building and starting React frontend on http://127.0.0.1:5173"
  cd "$PROJECT_ROOT/frontend"
  if [ ! -d node_modules ]; then
    echo "   Installing frontend dependencies..."
    npm install --silent
  fi
  nohup npm run dev -- --host 127.0.0.1 --port 5173 \
    > "$PROJECT_ROOT/frontend.log" 2>&1 &
  echo $! > "$PROJECT_ROOT/frontend.pid"
  echo "   frontend PID $(cat "$PROJECT_ROOT/frontend.pid") (log: frontend.log)"
fi

echo "==> Backend API: http://127.0.0.1:8123/docs"
echo "==> Frontend UI:  http://127.0.0.1:5173"
echo "==> To stop: kill $(cat "$PROJECT_ROOT/backend.pid" 2>/dev/null) $(cat "$PROJECT_ROOT/frontend.pid" 2>/dev/null)"
