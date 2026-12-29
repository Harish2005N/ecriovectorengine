#!/usr/bin/env bash
# Run the full benchmark suite and generate charts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/src"

DIM="${1:-50}"
K="${2:-10}"
NLIST="${3:-200}"
NPROBE="${4:-20}"

echo "==> Running benchmarks (dim=$DIM, k=$K, nlist=$NLIST, nprobe=$NPROBE)"
python3 -m src.benchmarking.benchmark \
  --dim "$DIM" --k "$K" --nlist "$NLIST" --nprobe "$NPROBE"

echo "==> Running IVF config sweep (Chart 2)"
python3 -m src.benchmarking.benchmark \
  --dim "$DIM" --k "$K" --ivf-sweep --nlist "$NLIST" --nprobe "$NPROBE" --seed 42

echo "==> Generating charts"
python3 "$PROJECT_ROOT/scripts/generate_charts.py"

echo "==> Results: $PROJECT_ROOT/results/benchmarks/"
echo "==> Charts:  $PROJECT_ROOT/results/charts/"
