"""NumPy brute-force (exact) nearest-neighbor search using cosine similarity.

Serves as the ground-truth reference for evaluating approximate implementations.
All operations are vectorized; no external vector database is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from benchmarking.metrics import topk_indices


@dataclass
class SearchResult:
    words: List[str]
    scores: List[float]
    indices: List[int]
    latency_ms: float


class BruteForceSearch:
    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        # Precompute L2-normalized vectors for cosine similarity.
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-12, norms)
        self.normalized = self.vectors / norms

    def query_by_word(self, word: str, k: int = 10) -> SearchResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        idx = self.word_to_index[word]
        return self.query_by_vector(self.vectors[idx], k=k)

    def query_by_vector(self, vector: np.ndarray, k: int = 10) -> SearchResult:
        import time
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        v_norm = np.linalg.norm(v)
        if v_norm == 0:
            v_norm = 1e-12
        v = v / v_norm

        t0 = time.perf_counter()
        # Cosine similarity = dot of normalized vectors.
        sims = self.normalized @ v.T  # (n, 1)
        sims = sims.reshape(-1)
        t1 = time.perf_counter()

        k = min(k, self.vectors.shape[0])
        top_idx = topk_indices(sims, k)
        selected = [int(i) for i in top_idx]

        words = [self.words[i] for i in selected]
        scores = [float(sims[i]) for i in selected]
        latency_ms = (t1 - t0) * 1000.0
        return SearchResult(words=words, scores=scores, indices=selected,
                            latency_ms=latency_ms)

    def search_many(self, vectors: np.ndarray, k: int = 10) -> Tuple[List[List[int]], List[List[float]], float]:
        """Batch search; returns (indices, scores, total_latency_ms)."""
        import time
        V = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-12, norms)
        Vn = V / norms
        t0 = time.perf_counter()
        sims = Vn @ self.normalized.T  # (q, n)
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = top.tolist()
        scores = []
        for qi in range(sims.shape[0]):
            scores.append([float(sims[qi, int(i)]) for i in top[qi]])
        return indices, scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return self.vectors.nbytes + self.normalized.nbytes
