"""FastAPI route handlers for the Vector Search Engine.

Computational logic lives in src/numpy_engine, src/mojo_engine, src/max_engine
and src/benchmarking. This layer only marshals requests/responses and owns the
lazy, cached engine registry so the dataset is loaded once.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import HTTPException
from fastapi.responses import FileResponse

from api.schemas import (BenchmarkResultRow, BenchmarkRunRequest,
                         BenchmarkRunResponse, ConfigResponse, DatasetInfo,
                         EnginesResponse, EngineInfo, HealthResponse,
                         SearchRequest, SearchResponse)
from benchmarking.benchmark import (BenchmarkSuite, QUERY_LOADS, run_ivf_sweep)
from benchmarking.ground_truth import recall_at_k
from data.loader import load as load_dataset
from data.prepare import prepare_dataset
from mojo_engine.mojo_fallback import (MojoFallbackFP32, MojoFallbackINT8,
                                       MojoFallbackIVF)
from max_engine.graph_search import MAXFallbackSearch
from numpy_engine.brute_force import BruteForceSearch
from numpy_engine.ivf import IVFSearch
from numpy_engine.quantization import quantize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
BENCH_DIR = RESULTS_DIR / "benchmarks"
CHART_DIR = RESULTS_DIR / "charts"


class _State:
    vectors: Optional[np.ndarray] = None
    words: Optional[List[str]] = None
    word_to_index: Optional[dict] = None
    index_to_word: Optional[dict] = None
    meta: Optional[dict] = None
    dim: int = 300
    engines: Dict[str, object] = {}
    initialized: bool = False


STATE = _State()

ENGINE_SPECS = [
    ("numpy-bf-fp32", "NumPy Brute-Force FP32", "brute-force", "FP32", False),
    ("numpy-ivf-fp32", "NumPy IVF FP32", "ivf", "FP32", True),
    ("numpy-ivf-int8", "NumPy IVF INT8", "ivf", "INT8", True),
    ("mojo-simd-fp32", "Mojo SIMD FP32", "simd", "FP32", False),
    ("mojo-simd-int8", "Mojo SIMD INT8", "simd", "INT8", False),
    ("mojo-simd-ivf", "Mojo SIMD + IVF", "simd+ivf", "FP32", True),
    ("max-graph-fp32", "MAX Graph FP32", "graph", "FP32", False),
]


def _build_engines(vectors, words, word_to_index, index_to_word,
                   dim: int, nlist: int = 200, nprobe: int = 20) -> Dict[str, object]:
    engines: Dict[str, object] = {}
    bf = BruteForceSearch(vectors, words, word_to_index, index_to_word)
    engines["numpy-bf-fp32"] = bf

    ivf = IVFSearch(vectors, words, word_to_index, index_to_word,
                    nlist=nlist, nprobe=nprobe)
    engines["numpy-ivf-fp32"] = ivf

    int8_mat, qparams = quantize(vectors, mode="per-dimension")
    ivf_int8 = IVFSearch(int8_mat, words, word_to_index, index_to_word,
                         nlist=nlist, nprobe=nprobe)
    engines["numpy-ivf-int8"] = ivf_int8
    STATE._int8_mat = int8_mat
    STATE._qparams = qparams

    engines["mojo-simd-fp32"] = MojoFallbackFP32(vectors, words, word_to_index,
                                                 index_to_word)
    engines["mojo-simd-int8"] = MojoFallbackINT8(vectors, words, word_to_index,
                                                 index_to_word, mode="per-dimension")
    engines["mojo-simd-ivf"] = MojoFallbackIVF(vectors, words, word_to_index,
                                               index_to_word, nlist=nlist,
                                               nprobe=nprobe)
    engines["max-graph-fp32"] = MAXFallbackSearch(vectors, words, word_to_index,
                                                  index_to_word)
    return engines


def initialize(dim: int = 300, nlist: int = 200, nprobe: int = 20,
               force: bool = False) -> None:
    """Load dataset and initialize all engines (called once at startup)."""
    from data.prepare import prepare_dataset
    prepare_dataset(dim=dim, force=force)
    vectors, words, w2i, i2w, meta = load_dataset(dim)
    STATE.vectors = vectors
    STATE.words = words
    STATE.word_to_index = w2i
    STATE.index_to_word = i2w
    STATE.meta = meta
    STATE.dim = dim
    STATE.engines = _build_engines(vectors, words, w2i, i2w, dim,
                                   nlist=nlist, nprobe=nprobe)
    STATE.initialized = True


# --------------------------------------------------------------------------- endpoints

def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if STATE.initialized else "initializing",
        dataset_loaded=STATE.vectors is not None,
        engines_initialized=STATE.initialized,
    )


def dataset_info() -> DatasetInfo:
    if STATE.vectors is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")
    meta = STATE.meta or {}
    return DatasetInfo(
        source=meta.get("source", "unknown"),
        dim=STATE.dim,
        num_vectors=int(STATE.vectors.shape[0]),
        num_clusters=meta.get("num_clusters"),
        memory_mb=float(STATE.vectors.nbytes) / (1024.0 * 1024.0),
    )


def engines_list() -> EnginesResponse:
    return EnginesResponse(engines=[
        EngineInfo(id=eid, name=name, type=etype, precision=prec, ivf=is_ivf)
        for eid, name, etype, prec, is_ivf in ENGINE_SPECS
    ])


def config() -> ConfigResponse:
    from mojo_engine.mojo_fallback import mojo_available
    from max_engine.graph_search import max_available
    return ConfigResponse(
        dim=STATE.dim,
        available_dims=[50, 100, 200, 300],
        engines=[e[0] for e in ENGINE_SPECS],
        default_engine="numpy-bf-fp32",
        default_k=10,
        mojo_available=mojo_available(),
        max_available=max_available(),
    )


def _get_engine(engine: str):
    if engine not in STATE.engines:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported engine: {engine}")
    return STATE.engines[engine]


def search(req: SearchRequest) -> SearchResponse:
    if STATE.vectors is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")
    if req.word not in STATE.word_to_index:
        raise HTTPException(status_code=404, detail=f"Word '{req.word}' not in vocabulary")
    engine = _get_engine(req.engine)
    idx = STATE.word_to_index[req.word]
    vector = STATE.vectors[idx]
    t0 = time.perf_counter()
    if hasattr(engine, "query_by_vector"):
        res = engine.query_by_vector(vector, k=req.k)
        words = res.words
        scores = res.scores
        indices = res.indices
        latency_ms = res.latency_ms
    else:
        # Fallback generic path
        indices, scores, latency_ms = engine.search_many(vector.reshape(1, -1), k=req.k)
        words = [STATE.words[i] for i in indices[0]]
        scores = scores[0]
        indices = indices[0]
        latency_ms = float(latency_ms)
    precision = "int8" if "int8" in req.engine else "fp32"
    return SearchResponse(
        word=req.word, engine=req.engine, k=req.k, words=words, scores=scores,
        indices=indices, latency_ms=latency_ms, precision=precision)


def benchmark_run(req: BenchmarkRunRequest) -> BenchmarkRunResponse:
    if STATE.vectors is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")
    from benchmarking.metrics import latency_stats, qps, memory_mb
    from benchmarking.ground_truth import compute_ground_truth, generate_queries

    num_queries = min(req.num_queries, STATE.vectors.shape[0])
    query_vecs, _ = generate_queries(STATE.vectors, num_queries, seed=42)
    gt_engine = BruteForceSearch(STATE.vectors, STATE.words, STATE.word_to_index,
                                 STATE.index_to_word)
    gt = compute_ground_truth(gt_engine, query_vecs, req.k)

    engines_to_run = []
    if req.search_implementation == "all":
        engines_to_run = list(STATE.engines.items())
    else:
        if req.search_implementation not in STATE.engines:
            raise HTTPException(status_code=400,
                                detail=f"Unknown engine: {req.search_implementation}")
        engines_to_run = [(req.search_implementation,
                           STATE.engines[req.search_implementation])]

    rows: List[BenchmarkResultRow] = []
    for eng_name, engine in engines_to_run:
        # warmup
        engine.search_many(query_vecs[: min(10, num_queries)], k=req.k)
        t0 = time.perf_counter()
        indices, _scores, total_ms = engine.search_many(query_vecs, k=req.k)
        t1 = time.perf_counter()
        total_ms = float(np.mean([total_ms, (t1 - t0) * 1000.0]))
        rec = recall_at_k(indices, gt, req.k)
        rows.append(BenchmarkResultRow(
            engine=eng_name, query_load=num_queries, k=req.k,
            qps=qps(total_ms, num_queries),
            mean_latency_ms=total_ms / num_queries,
            recall_at_10=float(rec),
            memory_mb=memory_mb(engine.memory_bytes())))

    # Persist a lightweight run summary
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"request": req.model_dump(), "rows": [r.model_dump() for r in rows]}
    with open(BENCH_DIR / "api_run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return BenchmarkRunResponse(message="Benchmark completed", rows=rows)


def benchmark_results() -> Dict:
    path = BENCH_DIR / "benchmark.csv"
    if not path.exists():
        return {"rows": []}
    import pandas as pd
    df = pd.read_csv(path)
    return {"rows": df.to_dict(orient="records")}


def benchmark_charts() -> Dict:
    charts = []
    if CHART_DIR.exists():
        for f in sorted(CHART_DIR.glob("*.png")):
            charts.append({"name": f.name, "path": str(f),
                           "url": f"/api/benchmark/charts/{f.name}"})
    return {"charts": charts}


def chart_image(name: str):
    path = CHART_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart not found")
    return FileResponse(path, media_type="image/png")
