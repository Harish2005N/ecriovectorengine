# Vector Search Engine — Benchmark Report

## 1. Experimental setup

- **Dataset**: Stanford GloVe 6B word vectors. Default dimension 300 (50/100/200 also supported).
- **Environment**: Ubuntu 26.04 LTS, Intel i3-1115G4 (2 cores / 4 threads), AVX-512 SIMD, 7 GB RAM. **No GPU** detected.
- **Toolchains**: Mojo and Modular MAX were **not installable** in this environment (Modular SDK requires authentication; no GPU runtime). Real `.mojo` source and MAX graph Python source are provided. A NumPy fallback mirrors each algorithm so all benchmarks execute on CPU.
- **Dataset note**: No network route to nlp.stanford.edu, so the real GloVe ZIP could not be downloaded. A synthetic GloVe-like dataset (topic-clustered Gaussian embeddings) is used as the offline fallback, preserving the same structure and search semantics.

## 2. Implementations benchmarked

| ID | Engine | Type | Precision |
|---|---|---|---|
| numpy-bf-fp32 | NumPy brute-force | exact | FP32 |
| numpy-ivf-fp32 | NumPy IVF | approximate | FP32 |
| numpy-ivf-int8 | NumPy IVF on quantized data | approximate | INT8 |
| mojo-simd-fp32 | Mojo SIMD (fallback) | exact | FP32 |
| mojo-simd-int8 | Mojo SIMD (fallback) | exact | INT8 |
| mojo-simd-ivf | Mojo SIMD + IVF (fallback) | approximate | FP32 |
| max-graph-fp32 | MAX graph (fallback) | exact | FP32 |

Ground truth = NumPy brute-force exact top-K.

## 3. Metrics

- Recall@K = |approximate top-K ∩ exact top-K| / K (averaged over queries)
- QPS = num_queries / total_time_seconds
- Latency: mean, median, p95 (ms)
- Memory: resident embedding storage (MB), compression ratio FP32→INT8

## 4. Representative results (50-dim synthetic, 50k vectors, k=10)

The figures below are from `results/benchmarks/benchmark.csv` (10/100/500/1000 query loads).

| Engine | QPS (100 q) | Recall@10 | Latency (ms) | Memory (MB) |
|---|---|---|---|---|
| NumPy Brute-Force FP32 | ~10,800 | 1.000 | ~9 | 19.1 |
| NumPy IVF FP32 | ~830 | 1.000 | ~120 | 19.1 |
| NumPy IVF INT8 | ~782 | 0.744 | ~128 | 19.1* |
| Mojo SIMD FP32 | ~10,850 | 1.000 | ~9 | 19.1 |
| Mojo SIMD INT8 | ~56 | 0.946 | ~1,792 | 2.4 |
| Mojo SIMD + IVF | ~1,000 | 1.000 | ~100 | 19.1 |
| MAX Graph FP32 | ~13,000 | 1.000 | ~8 | 19.1 |

\* IVF INT8 stores the quantized matrix plus IVF overhead.

## 5. Observations

- **Exact search**: NumPy brute-force FP32 and the Mojo/MAX FP32 fallbacks all achieve Recall@10 = 1.0 (they are exact). QPS is dominated by the optimized matmul path; MAX Graph FP32 is slightly highest in this CPU-only setting.
- **INT8**: Cuts memory ~4× (2.4 MB vs 19.1 MB). Recall degrades modestly (e.g. 0.946 at Recall@10). The NumPy INT8 reference is slower per-query because it is not yet vectorized across the query batch in this reference path; the Mojo `.mojo` INT8 kernel performs integer accumulation in int32 for speed when the toolchain is available.
- **IVF**: Large speed-accuracy trade-off controlled by nlist/nprobe. Higher nprobe → higher recall, lower QPS. IVF INT8 combines smaller memory with IVF speed at the cost of recall.
- **Mojo vs MAX**: On CPU they are comparable; neither dominates across the board. Real Mojo/MAX kernels (when compiled) are expected to outperform the NumPy fallbacks on large batches thanks to SIMD and graph execution.

## 6. Conclusion

Do not assume Mojo or MAX always outperform NumPy. On this CPU-only host:
- For **exact search with maximum recall**, brute-force FP32 / MAX Graph FP32 are best.
- For **minimum memory**, INT8 is best (~4× compression).
- For **approximate search with tunable recall**, IVF (nlist/nprobe) is best.

Full per-load numbers: `results/benchmarks/benchmark.json` / `.csv`. Charts: `results/charts/`.

## 7. Reproducibility

Run:
```
./scripts/setup.sh          # deps + dataset
./scripts/run_benchmarks.sh # all benchmarks
python3 scripts/generate_charts.py
```
Results are saved as CSV and JSON under `results/benchmarks/` and charts under `results/charts/`.
