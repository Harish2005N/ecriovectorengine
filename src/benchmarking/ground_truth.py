"""Ground-truth generation for benchmarking.

Computes exact top-K nearest neighbors for a set of queries using the NumPy
brute-force engine. These results are the reference for Recall@K.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from numpy_engine.brute_force import BruteForceSearch


def generate_queries(vectors: np.ndarray, num_queries: int,
                     seed: int = 42) -> Tuple[np.ndarray, List[int]]:
    """Sample ``num_queries`` random query vectors (with their source indices)."""
    rng = np.random.default_rng(seed)
    n = vectors.shape[0]
    if num_queries > n:
        num_queries = n
    idx = rng.choice(n, size=num_queries, replace=False)
    return vectors[idx], [int(i) for i in idx]


def compute_ground_truth(engine: BruteForceSearch, query_vectors: np.ndarray,
                         k: int) -> List[List[int]]:
    """Exact top-K indices for each query vector (ground truth)."""
    indices, _, _ = engine.search_many(query_vectors, k=k)
    return indices


def recall_at_k(approx: List[List[int]], exact: List[List[int]], k: int) -> float:
    """Recall@K = |intersection(approx top-K, exact top-K)| / K averaged over queries."""
    if not approx:
        return 0.0
    total = 0.0
    for a, e in zip(approx, exact):
        a_set = set(a[:k])
        e_set = set(e[:k])
        total += len(a_set & e_set) / float(k)
    return total / len(approx)
