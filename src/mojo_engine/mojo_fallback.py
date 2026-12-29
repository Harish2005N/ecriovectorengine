"""Mojo SIMD fallback (NumPy mirror).

This module mirrors the Mojo SIMD search kernels in NumPy so the project is
fully testable and benchmarkable on machines without the Mojo toolchain.

It is a FALLBACK, not a replacement: real `.mojo` source lives in
brute_force.mojo, int8_search.mojo, ivf_search.mojo, and simd_search.mojo.
When the `mojo` compiler is available those kernels should be preferred.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import time

from benchmarking.metrics import topk_indices

try:
    from numpy_engine.brute_force import BruteForceSearch
    from numpy_engine.quantization import quantize, quantized_cosine_similarity, INT8_MAX
except Exception:  # pragma: no cover - allows standalone import
    BruteForceSearch = None  # type: ignore
    quantize = None  # type: ignore
    quantized_cosine_similarity = None  # type: ignore
    INT8_MAX = 127  # type: ignore


@dataclass
class MojoFallbackResult:
    words: List[str]
    scores: List[float]
    indices: List[int]
    latency_ms: float
    kernel: str


class MojoFallbackFP32:
    """NumPy mirror of the Mojo FP32 SIMD brute-force kernel.

    Vectorized dot product over the dimension with L2-normalized cosine
    similarity and top-K selection — identical algorithm to brute_force.mojo.
    """

    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-12, norms)
        self.normalized = self.vectors / norms

    def query_by_word(self, word: str, k: int = 10) -> MojoFallbackResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        return self.query_by_vector(self.vectors[self.word_to_index[word]], k=k)

    def query_by_vector(self, vector: np.ndarray, k: int = 10) -> MojoFallbackResult:
        import time
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        vn = v / np.where(np.linalg.norm(v) == 0, 1e-12, np.linalg.norm(v))
        t0 = time.perf_counter()
        sims = (self.normalized @ vn.T).reshape(-1)
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        indices = [int(i) for i in top]
        words = [self.words[i] for i in indices]
        scores = [float(sims[i]) for i in top]
        return MojoFallbackResult(words, scores, indices, (t1 - t0) * 1000.0, "mojo-fp32-fallback")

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


class MojoFallbackINT8:
    """NumPy mirror of the Mojo INT8 SIMD kernel (symmetric quantization)."""

    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict,
                 mode: str = "per-dimension"):
        from numpy_engine.quantization import quantize, quantized_cosine_similarity
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        self.int8_matrix, self.params = quantize(self.vectors, mode=mode)

    def query_by_word(self, word: str, k: int = 10) -> MojoFallbackResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        return self.query_by_vector(self.vectors[self.word_to_index[word]], k=k)

    def query_by_vector(self, vector: np.ndarray, k: int = 10) -> MojoFallbackResult:
        import time
        v = np.asarray(vector, dtype=np.float32)
        t0 = time.perf_counter()
        sims = quantized_cosine_similarity(v, self.int8_matrix, self.params)
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = np.argsort(-sims, kind="stable")[:k]
        indices = [int(i) for i in top]
        words = [self.words[i] for i in indices]
        scores = [float(sims[i]) for i in top]
        return MojoFallbackResult(words, scores, indices, (t1 - t0) * 1000.0, "mojo-int8-fallback")

    def search_many(self, vectors: np.ndarray, k: int = 10
                    ) -> Tuple[List[List[int]], List[List[float]], float]:
        V = np.asarray(vectors, dtype=np.float32)
        # Batched quantized-cosine: quantize every query, dequantize, one matmul.
        q_deqs: List[np.ndarray] = []
        q_norms: List[float] = []
        if self.params.mode == "per-dimension":
            scale = self.params.scale
            for qi in range(V.shape[0]):
                v = V[qi]
                qv = np.round(v / scale).astype(np.int32)
                qv = np.clip(qv, -INT8_MAX, INT8_MAX)
                q_deqs.append(qv.astype(np.float32) * scale)
                q_norms.append(float(np.linalg.norm(q_deqs[-1])))
        else:
            for qi in range(V.shape[0]):
                v = V[qi]
                abs_q = float(np.max(np.abs(v))) or 1e-12
                q_scale = np.array([abs_q / float(INT8_MAX)], dtype=np.float32)
                qv = np.round(v / q_scale[0]).astype(np.int32)
                qv = np.clip(qv, -INT8_MAX, INT8_MAX)
                q_deqs.append((qv.astype(np.float32) * q_scale[0]))
                q_norms.append(float(np.linalg.norm(q_deqs[-1])))
        Q = np.stack(q_deqs)  # (Q, dim)
        c_deq = self.int8_matrix.astype(np.float32)
        if self.params.mode == "per-dimension":
            c_deq = c_deq * self.params.scale[None, :]
        else:
            c_deq = c_deq * self.params.scale[:, None]
        c_norm = np.linalg.norm(c_deq, axis=1)
        c_norm = np.where(c_norm == 0, 1e-12, c_norm)
        q_norms = np.array(q_norms, dtype=np.float32)
        q_norms = np.where(q_norms == 0, 1e-12, q_norms)
        t0 = time.perf_counter()
        sims = (Q @ c_deq.T) / (q_norms[:, None] * c_norm[None, :])
        t1 = time.perf_counter()
        k = min(k, self.vectors.shape[0])
        top = topk_indices(sims, k)
        all_indices: List[List[int]] = []
        all_scores: List[List[float]] = []
        for qi in range(sims.shape[0]):
            all_indices.append([int(i) for i in top[qi]])
            all_scores.append([float(sims[qi, i]) for i in top[qi]])
        return all_indices, all_scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return self.int8_matrix.nbytes + self.params.scale.nbytes


class MojoFallbackIVF:
    """NumPy mirror of the Mojo IVF-assisted SIMD kernel."""

    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict,
                 nlist: int = 200, nprobe: int = 10, kmeans_iter: int = 50,
                 seed: int = 42):
        from sklearn.cluster import KMeans
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.seed = int(seed)
        self._trained = False

    def _train(self):
        from sklearn.cluster import KMeans
        n = self.vectors.shape[0]
        nlist = min(self.nlist, n)
        km = KMeans(n_clusters=nlist, n_init=1, max_iter=50, random_state=self.seed)
        self.assignments = km.fit_predict(self.vectors)
        self.centroids = km.cluster_centers_.astype(np.float32)
        self.inverted = {c: [] for c in range(nlist)}
        for idx, cid in enumerate(self.assignments):
            self.inverted[int(cid)].append(int(idx))
        cnorm = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        cnorm = np.where(cnorm == 0, 1e-12, cnorm)
        self.centroids_norm = self.centroids / cnorm
        vnorm = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        vnorm = np.where(vnorm == 0, 1e-12, vnorm)
        self.vectors_norm = self.vectors / vnorm
        self.nlist = nlist
        self.nprobe = min(self.nprobe, nlist)
        self._trained = True

    def query_by_vector(self, vector: np.ndarray, k: int = 10,
                        nprobe: int | None = None) -> MojoFallbackResult:
        import time
        if not self._trained:
            self._train()
        probe = self.nprobe if nprobe is None else int(nprobe)
        probe = min(max(probe, 1), self.nlist)
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        vn = v / np.where(np.linalg.norm(v) == 0, 1e-12, np.linalg.norm(v))
        t0 = time.perf_counter()
        cent_sims = (self.centroids_norm @ vn.T).reshape(-1)
        nearest = topk_indices(cent_sims, probe)
        cands: List[int] = []
        for cid in nearest:
            cands.extend(self.inverted[int(cid)])
        if not cands:
            cands = list(range(self.vectors.shape[0]))
        cand = np.array(cands, dtype=np.int64)
        sims = (self.vectors_norm[cand] @ vn.T).reshape(-1)
        k = min(k, len(cand))
        top_local = topk_indices(sims, k)
        selected = [int(cand[i]) for i in top_local]
        t1 = time.perf_counter()
        words = [self.words[i] for i in selected]
        scores = [float(sims[int(i)]) for i in top_local]
        return MojoFallbackResult(words, scores, selected, (t1 - t0) * 1000.0,
                                  "mojo-ivf-fallback")

    def query_by_word(self, word: str, k: int = 10) -> MojoFallbackResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        return self.query_by_vector(self.vectors[self.word_to_index[word]], k=k)

    def search_many(self, vectors: np.ndarray, k: int = 10
                    ) -> Tuple[List[List[int]], List[List[float]], float]:
        import time
        all_indices: List[List[int]] = []
        all_scores: List[List[float]] = []
        t0 = time.perf_counter()
        for qi in range(vectors.shape[0]):
            res = self.query_by_vector(vectors[qi], k=k)
            all_indices.append(res.indices)
            all_scores.append(res.scores)
        t1 = time.perf_counter()
        return all_indices, all_scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return (self.vectors.nbytes + self.vectors_norm.nbytes +
                self.centroids.nbytes + self.centroids_norm.nbytes)


def mojo_available() -> bool:
    import shutil
    return shutil.which("mojo") is not None
