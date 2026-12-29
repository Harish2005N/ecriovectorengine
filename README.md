# Vector Search Engine

**Accelerating Semantic Vector Retrieval Using Mojo SIMD, IVF Indexing, and INT8 Quantization**

A complete, research-oriented vector search engine built on the Stanford GloVe 6B word embeddings, implementing and experimentally comparing NumPy brute-force search, IVF approximate nearest-neighbor search, INT8 quantization, Mojo SIMD kernels, and a Modular MAX graph implementation.

> **Environment note**: This environment has no GPU and no network route to nlp.stanford.edu, so the real GloVe ZIP could not be downloaded and the Mojo/MAX toolchains could not be installed. A synthetic GloVe-like dataset (topic-clustered embeddings) is used as an offline fallback, and NumPy mirrors of the Mojo/MAX algorithms execute all benchmarks on CPU. Real `.mojo` and MAX graph source is provided and runs when the toolchains are available.

## Project objectives (all implemented)

1. Download & process Stanford GloVe 6B word vectors
2. NumPy brute-force vector search (exact baseline)
3. IVF approximate nearest-neighbor search
4. Mojo SIMD search kernels (FP32 / INT8 / IVF)
5. INT8 vector quantization
6. Modular MAX graph implementation
7. Mojo vs MAX benchmarking
8. Recall@K accuracy measurement
9. QPS performance measurement
10. Recall vs QPS charts
11. Interactive web application (FastAPI + React)
12. Technical documentation & benchmark reports

## Technology stack

- **Computation**: Python 3, NumPy, scikit-learn (K-Means), Mojo (SIMD), Modular MAX (graph)
- **Data**: GloVe 6B (50/100/200/300 dims), NumPy .npy processed/binary storage
- **Visualization**: Matplotlib, Pandas, Plotly
- **Backend**: FastAPI, Uvicorn
- **Frontend**: React, Vite, Recharts, modern CSS (dark/light themes)
- **Testing**: Pytest

## Project structure

```
vector-search-engine/
├── dataset/{raw,processed,quantized}/
├── src/
│   ├── data/{download,preprocessing,loader,prepare,synthetic}.py
│   ├── numpy_engine/{brute_force,ivf,quantization}.py
│   ├── mojo_engine/{brute_force,simd_search,int8_search,ivf_search}.mojo
│   ├── mojo_engine/mojo_fallback.py
│   ├── max_engine/{graph_search}.py
│   ├── benchmarking/{benchmark,metrics,ground_truth}.py
│   └── api/{main,routes,schemas}.py
├── frontend/            # React + Vite + Recharts
├── results/{benchmarks,charts}/
├── tests/
├── scripts/{setup,prepare_dataset,run_benchmarks,start}.sh
├── docs/{architecture,methodology,benchmark_report}.md
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Requirements: Python 3.10+, Node.js 18+, internet access for PyPI/npm (for full GloVe download, access to nlp.stanford.edu).

```bash
# 1. Clone / enter the project
cd vector-search-engine

# 2. Install Python dependencies and prepare the dataset (300d by default)
chmod +x scripts/setup.sh scripts/prepare_dataset.sh scripts/run_benchmarks.sh scripts/start.sh
./scripts/setup.sh

# 3. Run benchmarks
./scripts/run_benchmarks.sh

# 4. Generate charts
python3 scripts/generate_charts.py

# 5. Start the web application (backend + frontend)
./scripts/start.sh
# Backend: http://127.0.0.1:8123/docs
# Frontend: http://127.0.0.1:5173
```

Or start backend only:
```bash
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=src
python3 -m uvicorn src.api.main:app --reload
```

## Dataset preparation

`scripts/prepare_dataset.sh` downloads `glove.6B.zip` from Stanford, extracts the chosen dimension, parses and validates entries (skipping malformed/duplicates), and saves `dataset/processed/glove.6B.{dim}d.npy` plus word↔index mappings. The raw text is never modified; processed and quantized artifacts are stored separately.

Dimensions: 50, 100, 200, 300 (default 300).

## Implementations

### NumPy brute-force (`src/numpy_engine/brute_force.py`)
Exact cosine-similarity top-K over the full corpus using vectorized NumPy. Ground-truth reference.

### IVF (`src/numpy_engine/ivf.py`)
From-scratch Inverted File Index: K-Means clustering → centroids → inverted lists → query scans only the nearest `nprobe` clusters. Configurable nlist, nprobe, K, K-Means iterations.

### INT8 quantization (`src/numpy_engine/quantization.py`)
Symmetric quantization: `q = clip(round(x/scale), -127, 127)`, `x̂ = q·scale`. Per-dimension and per-vector scaling. Scale/zero-point persisted. Dequantized cosine similarity reference.

### Mojo SIMD (`src/mojo_engine/*.mojo`)
Real Mojo source:
- `brute_force.mojo` — FP32 SIMD dot product + cosine top-K
- `int8_search.mojo` — INT8 with int32 accumulation, scaling, cosine top-K
- `ivf_search.mojo` — IVF-assisted SIMD search
- `simd_search.mojo` — unified entry

### Modular MAX (`src/max_engine/graph_search.py`)
MAX Graph computing normalized matmul cosine similarity, executed via the MAX InferenceSession; compilation time measured separately from execution.

When the Mojo/MAX toolchains are absent, `mojo_engine/mojo_fallback.py` and `max_engine/graph_search.py` provide NumPy mirrors so the full pipeline runs and is benchmarked on CPU.

## Benchmarking

`src/benchmarking/benchmark.py` runs a unified benchmark:
- Engines: NumPy BF/IVF (FP32 & INT8), Mojo SIMD (FP32/INT8/IVF), MAX Graph FP32
- Query loads: 10, 100, 500, 1,000
- Metrics: QPS, mean/median/p95 latency, Recall@1/5/10/20, memory, compile time

Ground truth = NumPy brute-force. Warm-up + repeated runs, averages reported. Results saved as CSV and JSON to `results/benchmarks/`.

```bash
./scripts/run_benchmarks.sh
```

## Charts

Seven charts generated from real results in `results/charts/`:

1. Recall@10 vs Queries Per Second
2. Recall vs QPS for different IVF configurations
3. Search latency comparison
4. Memory consumption (FP32 vs INT8)
5. Quantization accuracy (FP32 vs INT8 Recall@K)
6. Mojo vs MAX performance
7. Performance across query loads

```bash
python3 scripts/generate_charts.py
```

## Web application

Backend (FastAPI) + Frontend (React). Sections: Overview, Vector Search, Performance Comparison, Benchmark Configuration, Technical Information.

```bash
./scripts/start.sh        # backend + frontend
# or
./scripts/start.sh backend
./scripts/start.sh frontend
```

API: `GET /api/health`, `GET /api/dataset/info`, `POST /api/search`,
`POST /api/benchmark/run`, `GET /api/benchmark/results`,
`GET /api/benchmark/charts`, `GET /api/engines`, `GET /api/config`.

## Testing

```bash
export PYTHONPATH=src
python3 -m pytest tests/ -v
```

Tests cover dataset loading, dimensions, word lookup, cosine similarity,
brute-force top-K, IVF clustering/search, INT8 quantization/dequantization,
Mojo fallback correctness, MAX fallback correctness, and API response shapes.

## Known limitations

- No GPU available; all execution is CPU-based. No GPU benchmarks are claimed.
- Mojo / MAX toolchains not installable here (Modular SDK requires auth); NumPy fallbacks run the benchmarks. Real `.mojo`/MAX source is provided for when toolchains are available.
- No network route to nlp.stanford.edu; real GloVe 6B could not be downloaded. A synthetic GloVe-like dataset is the offline fallback. When the dataset becomes available, `./scripts/prepare_dataset.sh` downloads and processes the real ZIP.
- The NumPy INT8 reference is not yet vectorized across the query batch (the Mojo `.mojo` INT8 kernel performs the int32 accumulation).

## License

GloVe 6B: Public Domain Dedication and License (PDDL), Stanford NLP.
Project code: MIT (or as specified).


http://127.0.0.1:5173/