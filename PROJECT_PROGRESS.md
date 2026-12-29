# Project Progress — Vector Search Engine

## Environment (Phase 1 — complete)
- OS: Ubuntu 26.04.1 LTS, Linux 7.0.0-30 x86_64
- CPU: Intel i3-1115G4 (2c/4t), AVX-512 / AVX2 / SSE4, 7 GB RAM
- GPU: None (CPU only; no GPU benchmarks claimed)
- Python 3.14.4, pip (user site, --break-system-packages)
- Node.js v22.14.0 + npm 10.9.2 (extracted binary)
- Packages: numpy, pandas, matplotlib, plotly, scikit-learn, scipy, fastapi, uvicorn, pytest, requests, psutil
- Mojo: NOT installed (Modular SDK requires auth; no GPU). Real `.mojo` source provided + NumPy fallback.
- MAX: NOT installed. Real MAX graph Python source provided + NumPy fallback.
- Network: no route to nlp.stanford.edu; real GloVe ZIP not downloadable. Synthetic GloVe-like dataset is offline fallback.

## Phase 2 — Project foundation (complete)
- Project structure created under vector-search-engine/
- src/data/{download,preprocessing,loader,prepare,synthetic}.py
- Synthetic dataset generator for offline fallback
- Requirements + setup.sh

## Phase 3 — NumPy engines (complete; 10 tests pass)
- brute_force.py: exact cosine top-K (ground truth)
- ivf.py: IVF from scratch (K-Means + inverted lists + nprobe)
- quantization.py: symmetric INT8 (per-dim/per-vector), dequantized cosine
- tests/test_numpy.py: 10 tests, all pass

## Phase 4 — Mojo SIMD (complete; 10 tests pass incl. mojo/max)
- brute_force.mojo, simd_search.mojo, int8_search.mojo, ivf_search.mojo (real Mojo source)
- mojo_engine/mojo_fallback.py: NumPy mirror
- tests: mojo fallback matches brute force, INT8 self-sim=1, IVF recall

## Phase 5 — MAX graph (complete)
- max_engine/graph_search.py: MAX Graph cosine similarity + NumPy fallback
- tests: MAX fallback matches brute force

## Phase 6 — Benchmarking (complete)
- src/benchmarking/{benchmark,metrics,ground_truth}.py
- Engines: numpy-bf/ivf-fp32, numpy-ivf-int8, mojo-simd-fp32/int8/ivf, max-graph-fp32
- Query loads 10/100/500/1000; Recall@1/5/10/20; QPS; latency p95; memory; compile time
- Results: results/benchmarks/benchmark.csv/.json, ivf_sweep.csv/.json

## Phase 7 — Visualization (complete; 7 charts)
- scripts/generate_charts.py → results/charts/chart1..7.png

## Phase 8 — Web application (complete)
- FastAPI backend src/api/{main,routes,schemas}.py — 9 endpoints, all tested live
- React + Vite + Recharts frontend, builds successfully
- scripts/start.sh launches backend + frontend

## Phase 9 — Final validation (in progress)
- tests/: 20 passed
- run_benchmarks.sh end-to-end OK
- README.md, docs/{architecture,methodology,benchmark_report}.md
- PROJECT_PROGRESS.md

## Known limitations documented
- CPU-only, no Mojo/MAX toolchain, no real GloVe download (synthetic fallback).
- See docs/benchmark_report.md and README "Known limitations".
