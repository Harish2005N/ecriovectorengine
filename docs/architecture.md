# Architecture

## Data flow
```
GloVe 6B ZIP (raw, unchanged)
    --> extract .txt (dataset/raw/)
    --> parse/validate (dataset/processed/*.npy + mappings)
    --> quantize INT8 (dataset/quantized/)
    --> load once into memory (cached loader)
```

## Search engines
- `numpy_engine/brute_force.py` — exact cosine top-K (ground truth)
- `numpy_engine/ivf.py` — IVF approximate (K-Means + inverted lists)
- `numpy_engine/quantization.py` — symmetric INT8 quantization (per-dim / per-vector)
- `mojo_engine/*.mojo` — real Mojo SIMD kernels (FP32 / INT8 / IVF)
- `mojo_engine/mojo_fallback.py` — NumPy mirror (used when mojo toolchain absent)
- `max_engine/graph_search.py` — MAX graph cosine similarity + NumPy fallback

## API
FastAPI (`src/api/main.py`): `/api/health`, `/api/dataset/info`, `/api/engines`,
`/api/config`, `/api/search`, `/api/benchmark/run`, `/api/benchmark/results`,
`/api/benchmark/charts`, `/api/benchmark/charts/{name}`.

## Frontend
React + Vite + Recharts (`frontend/`), proxies `/api` to the backend.
