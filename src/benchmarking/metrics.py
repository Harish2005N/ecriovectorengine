"""Benchmark metrics: latency percentiles, QPS, recall, memory, compression."""

from __future__ import annotations

from typing import List

import numpy as np


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    return float(np.percentile(sorted_vals, p))


def latency_stats(latencies_ms: List[float]) -> dict:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0,
                "min_ms": 0.0, "max_ms": 0.0}
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def qps(total_latency_ms: float, num_queries: int) -> float:
    """Queries per second = num_queries / total_latency_seconds."""
    if total_latency_ms <= 0:
        return 0.0
    return num_queries / (total_latency_ms / 1000.0)


def compression_ratio(fp32_bytes: int, int8_bytes: int) -> float:
    if int8_bytes <= 0:
        return 0.0
    return fp32_bytes / int8_bytes


def memory_mb(bytes_val: int) -> float:
    return bytes_val / (1024.0 * 1024.0)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k scores per row, sorted descending.

    Uses argpartition (O(n)) instead of a full argsort (O(n log n)) for the
    selection, then sorts only the k winners.
    """
    scores = np.asarray(scores, dtype=np.float64)
    k = min(int(k), scores.shape[-1])
    if scores.ndim == 1:
        part = np.argpartition(-scores, kth=k - 1)[:k]
        order = np.argsort(-scores[part], kind="stable")
        return part[order]
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    sel = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-sel, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)

