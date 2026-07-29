#!/usr/bin/env bash
# Starts the EchoMind agent service and desktop app together for local development.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENT_DIR="$REPO_ROOT/services/agent"
DESKTOP_DIR="$REPO_ROOT/desktop-app"

if [ ! -d "$AGENT_DIR/.venv" ]; then
  echo "Creating Python virtual environment for the agent service..."
  python3 -m venv "$AGENT_DIR/.venv"
  "$AGENT_DIR/.venv/bin/pip" install -r "$AGENT_DIR/requirements.txt"
fi

"$AGENT_DIR/.venv/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --app-dir "$AGENT_DIR" &
AGENT_PID=$!

cleanup() {
  kill "$AGENT_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Agent service running (pid $AGENT_PID). Starting desktop app..."
cd "$DESKTOP_DIR"
npm start
