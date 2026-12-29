#!/usr/bin/env bash
# Setup script for the Vector Search Engine project.
# Installs Python dependencies and prepares the GloVe 6B dataset (300d default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export PATH="$HOME/.local/bin:/tmp/kilo/node-v22.14.0-linux-x64/bin:$PATH"

echo "==> Installing Python dependencies"
pip install --user --break-system-packages -r "$PROJECT_ROOT/requirements.txt"

echo "==> Installing frontend dependencies"
cd "$PROJECT_ROOT/frontend"
if [ -x /tmp/kilo/node-v22.14.0-linux-x64/bin/npm ]; then
  /tmp/kilo/node-v22.14.0-linux-x64/bin/npm install
else
  echo "WARNING: npm not found; frontend deps not installed"
fi

echo "==> Preparing GloVe 6B dataset (300d)"
cd "$PROJECT_ROOT"
python3 -m src.data.download --dim 300
python3 -m src.data.preprocessing --dim 300

echo "==> Setup complete"
