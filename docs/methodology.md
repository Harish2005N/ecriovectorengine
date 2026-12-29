# Methodology

## Ground truth
Exact top-K computed with NumPy brute-force cosine similarity over the full corpus. Used as the reference for Recall@K.

## Recall@K
Recall@K = |approximate top-K ∩ exact top-K| / K, averaged over all queries in a run. Computed for K = 1, 5, 10, 20.

## QPS
QPS = num_queries / total_latency_seconds. Total latency excludes compilation/warm-up; warm-up iterations are run before measurement.

## Latency
Mean, median, p95 of per-run latency, averaged across repeated runs.

## Memory
Embedding matrix storage (FP32: 4 bytes/element; INT8: 1 byte/element + scale). Compression ratio = FP32 bytes / INT8 bytes.

## Experimental controls
- Identical query sets, K values, and measurement conditions across engines.
- Query loads: 10, 100, 500, 1,000.
- Warm-up before timing; repeated runs averaged; compilation time reported separately for Mojo/MAX.
- Results saved as CSV and JSON under `results/benchmarks/`.

## Limitations
- CPU-only (no GPU); no GPU benchmarks are claimed.
- Mojo / MAX toolchains unavailable in this environment; NumPy fallbacks execute the same algorithms.
- Real GloVe 6B could not be downloaded (no network route to Stanford); a synthetic topic-clustered dataset is the offline fallback.
