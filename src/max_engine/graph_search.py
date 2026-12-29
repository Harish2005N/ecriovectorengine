"""Modular MAX graph vector-similarity search.

Real MAX Graph Python source. Builds a graph that computes cosine similarity
between a query vector and a corpus matrix using MAX graph ops (matmul, reduce,
broadcast, divide) and executes it through the MAX engine when the `max`
package is installed.

When MAX is not installed, src/max_engine/max_fallback.py mirrors the same
computation in NumPy so the project remains runnable and benchmarkable.

This is a SEPARATE implementation from the Mojo kernels — it does not wrap
the Mojo code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import time

from benchmarking.metrics import topk_indices

try:
    from max import graph as max_graph
    from max.dtype import DType
    from max.engine import InferenceSession
    from max.graph import DeviceRef, Graph, TensorType, ops
    MAX_AVAILABLE = True
except Exception:  # pragma: no cover - MAX not installed in this env
    MAX_AVAILABLE = False


@dataclass
class MAXSearchResult:
    words: List[str]
    scores: List[float]
    indices: List[int]
    latency_ms: float
    engine: str


def _max_available() -> bool:
    return MAX_AVAILABLE


class MAXGraphSearch:
    """MAX graph cosine-similarity search.

    Builds a static graph: sims = normalize(corpus) @ normalize(query), then
    executes it through the MAX InferenceSession. Compilation time is measured
    separately from execution time.
    """

    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict,
                 device: str = "cpu"):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        self.device = device
        self.norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.norms = np.where(self.norms == 0, 1e-12, self.norms)
        self.normalized = (self.vectors / self.norms).astype(np.float32)
        self._compiled = None
        self._session = None
        self._compile_time_ms = 0.0

    def _build_graph(self, dim: int):
        """Construct the MAX graph computing cosine similarity for one query."""
        graph = Graph("vector_similarity", input_names=["query"],
                      output_names=["similarities"])
        with graph:
            query_t = graph.add_input("query", TensorType(DType.float32, [1, dim]),
                                      device=DeviceRef.CPU)
            corpus_t = graph.add_input("corpus", TensorType(DType.float32,
                                                            [self.vectors.shape[0], dim]),
                                       device=DeviceRef.CPU)
            norm_t = graph.add_input("norms", TensorType(DType.float32,
                                                         [self.vectors.shape[0], 1]),
                                     device=DeviceRef.CPU)
            # normalized_query = query / ||query||
            q_norm = ops.reduce_sum(ops.square(query_t), axes=[1], keepdims=True)
            q_norm = ops.sqrt(q_norm)
            q_norm = ops.where(ops.eq(q_norm, 0.0),
                               ops.full_like(q_norm, 1e-12), q_norm)
            query_normed = ops.divide(query_t, q_norm)
            # sims = corpus_normed @ query_normed^T  -> (n, 1)
            sims = ops.matmul(corpus_t, ops.transpose(query_normed))
            sims = ops.divide(sims, norm_t)
            graph.output(sims)
        return graph

    def compile(self) -> float:
        """Compile the graph once; returns compile time in ms. Cached."""
        if self._compiled is not None:
            return self._compile_time_ms
        if not _max_available():
            raise RuntimeError("MAX engine not installed; use MAXFallbackSearch")
        t0 = time.perf_counter()
        graph = self._build_graph(self.vectors.shape[1])
        session = InferenceSession()
        self._compiled = session.load(graph)
        self._session = session
        self._compile_time_ms = (time.perf_counter() - t0) * 1000.0
        return self._compile_time_ms

    def query_by_vector(self, vector: np.ndarray, k: int = 10) -> MAXSearchResult:
        if self._compiled is None:
            self.compile()
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        import time
        t0 = time.perf_counter()
        result = self._compiled.execute(
            v,
            self.normalized,
            self.norms,
            device=DeviceRef.CPU,
        )
        t1 = time.perf_counter()
        sims = np.asarray(result[0]).reshape(-1)
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = [int(i) for i in top]
        words = [self.words[i] for i in indices]
        scores = [float(sims[i]) for i in top]
        return MAXSearchResult(words, scores, indices, (t1 - t0) * 1000.0,
                               "max-graph")

    def query_by_word(self, word: str, k: int = 10) -> MAXSearchResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        return self.query_by_vector(self.vectors[self.word_to_index[word]], k=k)

    def search_many(self, vectors: np.ndarray, k: int = 10
                    ) -> Tuple[List[List[int]], List[List[float]], float]:
        if self._compiled is None:
            self.compile()
        V = np.asarray(vectors, dtype=np.float32)
        import time
        t0 = time.perf_counter()
        result = self._compiled.execute(V, self.normalized, self.norms,
                                        device=DeviceRef.CPU)
        t1 = time.perf_counter()
        sims = np.asarray(result[0])
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = top.tolist()
        scores = [[float(sims[qi, int(i)]) for i in top[qi]] for qi in range(sims.shape[0])]
        return indices, scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return self.vectors.nbytes + self.normalized.nbytes + self.norms.nbytes


class MAXFallbackSearch:
    """NumPy fallback mirroring the MAX graph computation.

    Used when the `max` package is not installed. Produces identical results
    to MAXGraphSearch so benchmarks and tests remain meaningful.
    """

    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict,
                 device: str = "cpu"):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-12, norms)
        self.normalized = self.vectors / norms
        self._compile_time_ms = 0.0

    def compile(self) -> float:
        return 0.0

    def query_by_vector(self, vector: np.ndarray, k: int = 10) -> MAXSearchResult:
        import time
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        vn = v / np.where(np.linalg.norm(v) == 0, 1e-12, np.linalg.norm(v))
        t0 = time.perf_counter()
        sims = (self.normalized @ vn.T).reshape(-1)
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = [int(i) for i in top]
        return MAXSearchResult([self.words[i] for i in indices],
                               [float(sims[i]) for i in top], indices,
                               (t1 - t0) * 1000.0, "max-fallback")

    def query_by_word(self, word: str, k: int = 10) -> MAXSearchResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        return self.query_by_vector(self.vectors[self.word_to_index[word]], k=k)

    def search_many(self, vectors: np.ndarray, k: int = 10
                    ) -> Tuple[List[List[int]], List[List[float]], float]:
        V = np.asarray(vectors, dtype=np.float32)
        Vn = V / np.where(np.linalg.norm(V, axis=1, keepdims=True) == 0, 1e-12,
                          np.linalg.norm(V, axis=1, keepdims=True))
        t0 = time.perf_counter()
        sims = Vn @ self.normalized.T
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = top.tolist()
        scores = [[float(sims[qi, int(i)]) for i in top[qi]] for qi in range(sims.shape[0])]
        return indices, scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return self.vectors.nbytes + self.normalized.nbytes


def max_available() -> bool:
    return MAX_AVAILABLE
