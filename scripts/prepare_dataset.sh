#!/usr/bin/env bash
# Prepare the GloVe 6B dataset (downloads real GloVe if network available,
# otherwise uses the synthetic offline fallback).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/src"

DIM="${1:-300}"

echo "==> Preparing GloVe 6B dataset (dim=$DIM)"
python3 -m data.prepare --dim "$DIM"
echo "==> Dataset ready"
