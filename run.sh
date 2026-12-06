#!/bin/bash
# Start ContextIQ — backend + frontend
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_PYTHON="$PROJECT_DIR/venv/bin/python3"

# Verify venv exists
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Python venv not found at $PROJECT_DIR/venv"
  echo "       Create it with:  python3 -m venv venv && venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "Starting ContextIQ backend…"
ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false \
  PYTHONWARNINGS="ignore:resource_tracker" \
  "$VENV_PYTHON" -m uvicorn backend.api.main:app --port 8000 &
BACKEND_PID=$!

echo "Starting ContextIQ frontend…"
cd "$PROJECT_DIR/frontend" && npm run dev &
FRONTEND_PID=$!

echo ""
echo "ContextIQ is running:"
echo "  Backend  → http://localhost:8000"
echo "  Frontend → http://localhost:5173"
echo "  API docs → http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop both processes."

cleanup() {
  echo ""
  echo "Stopping processes…"
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true

  echo "Clearing vector DB…"
  rm -rf "$PROJECT_DIR/data/chromadb"
  rm -f  "$PROJECT_DIR/data/bm25.pkl"
  echo "DB cleared."
}
trap cleanup EXIT INT TERM
wait
