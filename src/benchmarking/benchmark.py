"""Unified benchmarking framework.

Benchmarks all available search engines with identical query sets, K values,
and measurement conditions. Computes Recall@K (against NumPy brute-force ground
truth), QPS, latency percentiles, and memory consumption. Results are saved as
CSV and JSON under results/benchmarks/.

Engines:
  1. numpy-bf-fp32      NumPy brute-force FP32 (ground truth)
  2. numpy-ivf-fp32     NumPy IVF FP32
  3. numpy-ivf-int8     NumPy IVF on INT8-quantized vectors
  4. mojo-simd-fp32     Mojo SIMD FP32 (fallback when mojo toolchain absent)
  5. mojo-simd-int8     Mojo SIMD INT8 (fallback)
  6. mojo-simd-ivf      Mojo SIMD + IVF (fallback)
  7. max-graph-fp32     MAX graph FP32 (fallback when max absent)
  8. max-graph-int8     MAX graph INT8 (skipped unless supported)
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from benchmarking.ground_truth import compute_ground_truth, generate_queries, recall_at_k
from benchmarking.metrics import latency_stats, qps, memory_mb
from numpy_engine.brute_force import BruteForceSearch
from numpy_engine.ivf import IVFSearch
from numpy_engine.quantization import quantize
from mojo_engine.mojo_fallback import (MojoFallbackFP32, MojoFallbackINT8,
                                       MojoFallbackIVF)
from max_engine.graph_search import MAXGraphSearch, MAXFallbackSearch, max_available
from data.loader import load as load_dataset


QUERY_LOADS = (10, 100, 500, 1000)
RECALL_KS = (1, 5, 10, 20)
WARMUP = 2
REPEATS = 3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = str(PROJECT_ROOT / "results" / "benchmarks")


class EngineAdapter:
    """Wraps a search engine behind a common benchmarking interface."""

    def __init__(self, name: str, search_many: Callable,
                 memory_bytes: Callable[[], int], compile_time_ms: float = 0.0,
                 nlist: int = 0, nprobe: int = 0):
        self.name = name
        self._search_many = search_many
        self._memory_bytes = memory_bytes
        self.compile_time_ms = compile_time_ms
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)

    def search_many(self, vectors: np.ndarray, k: int = 10):
        return self._search_many(vectors, k=k)

    def memory_bytes(self) -> int:
        return self._memory_bytes()

    def warmup(self, vectors: np.ndarray, k: int = 10, times: int = WARMUP):
        for _ in range(times):
            self._search_many(vectors, k=k)


@dataclass
class BenchmarkResult:
    engine: str
    query_load: int
    k: int
    num_vectors: int
    dim: int
    repeats: int
    total_latency_ms: float
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    qps: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    memory_mb: float
    compile_time_ms: float
    nlist: int
    nprobe: int
    source: str = "synthetic"


class BenchmarkSuite:
    def __init__(self, dim: int = 300, num_vectors: Optional[int] = None,
                 seed: int = 42, results_dir: str = RESULTS_DIR):
        self.dim = int(dim)
        self.seed = int(seed)
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        info = self._load_or_prepare(dim)
        self.vectors, self.words, self.word_to_index, self.index_to_word, self.meta = info
        self.num_vectors = self.vectors.shape[0] if num_vectors is None else min(
            num_vectors, self.vectors.shape[0])
        if self.num_vectors < self.vectors.shape[0]:
            self.vectors = self.vectors[: self.num_vectors]
        self.meta["num_vectors_used"] = self.num_vectors

    def _load_or_prepare(self, dim: int):
        from data.prepare import prepare_dataset
        info = prepare_dataset(dim=dim, force=False)
        vectors, words, w2i, i2w, meta = load_dataset(dim)
        return vectors, words, w2i, i2w, meta

    # ------------------------------------------------------------------ engines
    def _build_engines(self, k: int, nlist: int, nprobe: int) -> List[EngineAdapter]:
        engines: List[EngineAdapter] = []

        bf = BruteForceSearch(self.vectors, self.words, self.word_to_index,
                              self.index_to_word)
        engines.append(EngineAdapter(
            "numpy-bf-fp32",
            lambda vecs, k=k: bf.search_many(vecs, k=k),
            lambda: bf.memory_bytes(), nlist=0, nprobe=0))

        ivf = IVFSearch(self.vectors, self.words, self.word_to_index,
                        self.index_to_word, nlist=nlist, nprobe=nprobe)
        engines.append(EngineAdapter(
            "numpy-ivf-fp32",
            lambda vecs, k=k: ivf.search_many(vecs, k=k),
            lambda: ivf.memory_bytes(), nlist=nlist, nprobe=nprobe))

        # IVF on INT8 vectors (quantize once, build IVF over quantized norms)
        int8_mat, qparams = quantize(self.vectors, mode="per-dimension")
        ivf_int8 = IVFSearch(int8_mat, self.words, self.word_to_index,
                             self.index_to_word, nlist=nlist, nprobe=nprobe)
        engines.append(EngineAdapter(
            "numpy-ivf-int8",
            lambda vecs, k=k: ivf_int8.search_many(vecs, k=k),
            lambda: ivf_int8.memory_bytes() + int8_mat.nbytes + qparams.scale.nbytes,
            nlist=nlist, nprobe=nprobe))

        mojo_fp32 = MojoFallbackFP32(self.vectors, self.words, self.word_to_index,
                                     self.index_to_word)
        engines.append(EngineAdapter(
            "mojo-simd-fp32",
            lambda vecs, k=k: mojo_fp32.search_many(vecs, k=k),
            lambda: mojo_fp32.memory_bytes(), nlist=0, nprobe=0))

        mojo_int8 = MojoFallbackINT8(self.vectors, self.words, self.word_to_index,
                                     self.index_to_word, mode="per-dimension")
        engines.append(EngineAdapter(
            "mojo-simd-int8",
            lambda vecs, k=k: mojo_int8.search_many(vecs, k=k),
            lambda: mojo_int8.memory_bytes(), nlist=0, nprobe=0))

        mojo_ivf = MojoFallbackIVF(self.vectors, self.words, self.word_to_index,
                                   self.index_to_word, nlist=nlist, nprobe=nprobe)
        engines.append(EngineAdapter(
            "mojo-simd-ivf",
            lambda vecs, k=k: mojo_ivf_search_many(mojo_ivf, vecs, k),
            lambda: mojo_ivf.memory_bytes(), nlist=nlist, nprobe=nprobe))

        mx = MAXFallbackSearch(self.vectors, self.words, self.word_to_index,
                               self.index_to_word)
        engines.append(EngineAdapter(
            "max-graph-fp32",
            lambda vecs, k=k: mx.search_many(vecs, k=k),
            lambda: mx.memory_bytes(), compile_time_ms=mx.compile(), nlist=0, nprobe=0))

        return engines

    # ------------------------------------------------------------------ run
    def run(self, k: int = 10, nlist: int = 200, nprobe: int = 20) -> List[BenchmarkResult]:
        engines = self._build_engines(k, nlist, nprobe)
        results: List[BenchmarkResult] = []
        gt_engine = BruteForceSearch(self.vectors, self.words, self.word_to_index,
                                     self.index_to_word)

        for load in QUERY_LOADS:
            load = min(load, self.num_vectors)
            query_vecs, _ = generate_queries(self.vectors, load, seed=self.seed)
            gt = compute_ground_truth(gt_engine, query_vecs, k)

            for engine in engines:
                engine.warmup(query_vecs, k=k)
                latencies: List[float] = []
                per_repeat_approx: List[List[List[int]]] = []
                for _ in range(REPEATS):
                    indices, _scores, total_ms = engine.search_many(query_vecs, k=k)
                    latencies.append(total_ms)
                    per_repeat_approx.append(indices)

                recalls = {rk: [] for rk in RECALL_KS}
                for rep in per_repeat_approx:
                    for rk in RECALL_KS:
                        recalls[rk].append(recall_at_k(rep, gt, rk))

                total_ms = float(np.mean(latencies))
                stats = latency_stats(latencies)
                results.append(BenchmarkResult(
                    engine=engine.name,
                    query_load=load,
                    k=k,
                    num_vectors=self.num_vectors,
                    dim=self.dim,
                    repeats=REPEATS,
                    total_latency_ms=total_ms,
                    mean_latency_ms=stats["mean_ms"],
                    median_latency_ms=stats["median_ms"],
                    p95_latency_ms=stats["p95_ms"],
                    qps=qps(total_ms, load),
                    recall_at_1=float(np.mean(recalls[1])),
                    recall_at_5=float(np.mean(recalls[5])),
                    recall_at_10=float(np.mean(recalls[10])),
                    recall_at_20=float(np.mean(recalls[20])),
                    memory_mb=memory_mb(engine.memory_bytes()),
                    compile_time_ms=engine.compile_time_ms,
                    nlist=engine.nlist,
                    nprobe=engine.nprobe,
                    source=self.meta.get("source", "unknown")))

        self._save(results)
        return results

    def _save(self, results: List[BenchmarkResult]) -> None:
        os.makedirs(self.results_dir, exist_ok=True)
        csv_path = os.path.join(self.results_dir, "benchmark.csv")
        json_path = os.path.join(self.results_dir, "benchmark.json")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[f.name for f in fields(BenchmarkResult)])
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))
        with open(json_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"Saved benchmark results: {csv_path}, {json_path} ({len(results)} rows)")


def mojo_ivf_search_many(engine: MojoFallbackIVF, vecs: np.ndarray,
                         k: int) -> Tuple[List[List[int]], List[List[float]], float]:
    from mojo_engine.mojo_fallback import MojoFallbackResult
    import time
    all_indices: List[List[int]] = []
    all_scores: List[List[float]] = []
    t0 = time.perf_counter()
    for qi in range(vecs.shape[0]):
        res: MojoFallbackResult = engine.query_by_vector(vecs[qi], k=k)
        all_indices.append(res.indices)
        all_scores.append(res.scores)
    t1 = time.perf_counter()
    return all_indices, all_scores, (t1 - t0) * 1000.0


def run_ivf_sweep(dim: int = 50, k: int = 10, seed: int = 42,
                  configs: Optional[List[Tuple[int, int]]] = None,
                  results_dir: str = RESULTS_DIR,
                  num_vectors: int = 6000) -> List[BenchmarkResult]:
    """Run numpy-ivf-fp32 and mojo-simd-ivf across several (nlist, nprobe) configs.

    Produces results/benchmarks/ivf_sweep.csv used by Chart 2 (IVF speed-accuracy
    trade-off).
    """
    if configs is None:
        configs = [(50, 5), (100, 10), (200, 20), (400, 40)]
    from data.prepare import prepare_dataset
    prepare_dataset(dim=dim, force=False)
    vectors, words, w2i, i2w, meta = load_dataset(dim)
    num_vectors = min(num_vectors, vectors.shape[0])
    vectors = vectors[:num_vectors]
    words = words[:num_vectors]
    # rebuild mappings for subset
    w2i = {w: i for i, w in enumerate(words)}
    i2w = {i: w for i, w in enumerate(words)}
    total = vectors.shape[0]
    gt_engine = BruteForceSearch(vectors, words, w2i, i2w)
    os.makedirs(results_dir, exist_ok=True)

    results: List[BenchmarkResult] = []
    for nlist, nprobe in configs:
        nlist = min(max(nlist, 1), total)
        nprobe = min(max(nprobe, 1), nlist)
        load = min(80, total)
        query_vecs, _ = generate_queries(vectors, load, seed=seed)
        gt = compute_ground_truth(gt_engine, query_vecs, k)
        for eng_name, engine in [("numpy-ivf-fp32", IVFSearch(vectors, words, w2i,
                                                              i2w, nlist=nlist,
                                                              nprobe=nprobe)),
                                 ("mojo-simd-ivf", MojoFallbackIVF(vectors, words,
                                                                   w2i, i2w,
                                                                   nlist=nlist,
                                                                   nprobe=nprobe))]:
            if isinstance(engine, MojoFallbackIVF):
                search_fn = lambda vecs, k=k, e=engine: mojo_ivf_search_many(e, vecs, k)
            else:
                search_fn = lambda vecs, k=k, e=engine: e.search_many(vecs, k=k)
            latencies: List[float] = []
            per_repeat: List[List[List[int]]] = []
            for _ in range(2):
                indices, _scores, total_ms = search_fn(query_vecs)
                latencies.append(total_ms)
                per_repeat.append(indices)
            recalls = {rk: [] for rk in RECALL_KS}
            for rep in per_repeat:
                for rk in RECALL_KS:
                    recalls[rk].append(recall_at_k(rep, gt, rk))
            total_ms = float(np.mean(latencies))
            stats = latency_stats(latencies)
            results.append(BenchmarkResult(
                engine=eng_name, query_load=load, k=k, num_vectors=total,
                dim=dim, repeats=2, total_latency_ms=total_ms,
                mean_latency_ms=stats["mean_ms"], median_latency_ms=stats["median_ms"],
                p95_latency_ms=stats["p95_ms"], qps=qps(total_ms, load),
                recall_at_1=float(np.mean(recalls[1])),
                recall_at_5=float(np.mean(recalls[5])),
                recall_at_10=float(np.mean(recalls[10])),
                recall_at_20=float(np.mean(recalls[20])),
                memory_mb=memory_mb(engine.memory_bytes()),
                compile_time_ms=0.0, nlist=nlist, nprobe=nprobe,
                source=meta.get("source", "unknown")))

    csv_path = os.path.join(results_dir, "ivf_sweep.csv")
    json_path = os.path.join(results_dir, "ivf_sweep.json")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[f.name for f in fields(BenchmarkResult)])
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
    with open(json_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Saved IVF sweep: {csv_path} ({len(results)} rows)")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run vector search benchmarks")
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--nlist", type=int, default=200)
    parser.add_argument("--nprobe", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ivf-sweep", action="store_true",
                        help="Run IVF config sweep for Chart 2")
    args = parser.parse_args()
    suite = BenchmarkSuite(dim=args.dim, seed=args.seed)
    suite.run(k=args.k, nlist=args.nlist, nprobe=args.nprobe)
    if args.ivf_sweep:
        run_ivf_sweep(dim=args.dim, k=args.k, seed=args.seed)
