"""Inverted File Index (IVF) approximate nearest-neighbor search.

Trains K-Means on the vectors, builds inverted lists, and at query time only
scans vectors in the ``nprobe`` nearest clusters. Implemented from scratch with
NumPy (no external vector database).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans

from numpy_engine.brute_force import BruteForceSearch
from benchmarking.metrics import topk_indices


@dataclass
class IVFSearchResult:
    words: List[str]
    scores: List[float]
    indices: List[int]
    latency_ms: float
    nprobe: int
    nlist: int


class IVFSearch:
    def __init__(self, vectors: np.ndarray, words: List[str],
                 word_to_index: dict, index_to_word: dict,
                 nlist: int = 200, nprobe: int = 10, kmeans_iter: int = 50,
                 seed: int = 42):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = list(words)
        self.word_to_index = dict(word_to_index)
        self.index_to_word = dict(index_to_word)
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.kmeans_iter = int(kmeans_iter)
        self.seed = int(seed)
        self._trained = False

    def train(self) -> None:
        n = self.vectors.shape[0]
        nlist = min(self.nlist, n)
        if nlist < 1:
            nlist = 1
        self.nlist = nlist
        self.nprobe = min(self.nprobe, nlist)
        kmeans = KMeans(n_clusters=self.nlist, n_init=1, max_iter=self.kmeans_iter,
                        random_state=self.seed, verbose=0)
        self.assignments = kmeans.fit_predict(self.vectors)
        self.centroids = kmeans.cluster_centers_.astype(np.float32)
        # Inverted lists: cluster id -> list of vector indices
        self.inverted: Dict[int, List[int]] = {c: [] for c in range(self.nlist)}
        for idx, cid in enumerate(self.assignments):
            self.inverted[int(cid)].append(int(idx))
        # Precompute normalized centroids & vectors for cosine
        cnorms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        cnorms = np.where(cnorms == 0, 1e-12, cnorms)
        self.centroids_norm = self.centroids / cnorms
        vnorms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        vnorms = np.where(vnorms == 0, 1e-12, vnorms)
        self.vectors_norm = self.vectors / vnorms
        self._trained = True

    def _ensure_trained(self):
        if not self._trained:
            self.train()

    def query_by_word(self, word: str, k: int = 10, nprobe: int | None = None) -> IVFSearchResult:
        if word not in self.word_to_index:
            raise KeyError(f"Word '{word}' not in vocabulary")
        idx = self.word_to_index[word]
        return self.query_by_vector(self.vectors[idx], k=k, nprobe=nprobe)

    def query_by_vector(self, vector: np.ndarray, k: int = 10,
                        nprobe: int | None = None) -> IVFSearchResult:
        self._ensure_trained()
        probe = self.nprobe if nprobe is None else int(nprobe)
        probe = min(max(probe, 1), self.nlist)

        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        vn = v / np.where(np.linalg.norm(v) == 0, 1e-12, np.linalg.norm(v))

        t0 = time.perf_counter()
        # Distances to centroids (cosine similarity)
        cent_sims = (self.centroids_norm @ vn.T).reshape(-1)  # (nlist,)
        nearest_clusters = topk_indices(cent_sims, probe).tolist()

        candidate_ids: List[int] = []
        for cid in nearest_clusters:
            candidate_ids.extend(self.inverted[int(cid)])

        if not candidate_ids:
            # Fallback: brute force over all
            candidate_ids = list(range(self.vectors.shape[0]))

        cand = np.array(candidate_ids, dtype=np.int64)
        sims = (self.vectors_norm[cand] @ vn.T).reshape(-1)
        kk = min(k, len(cand))
        top_local = np.argsort(-sims, kind="stable")[:kk]
        selected = [int(cand[i]) for i in top_local]
        t1 = time.perf_counter()

        words = [self.words[i] for i in selected]
        scores = [float(sims[int(i)]) for i in top_local]
        return IVFSearchResult(words=words, scores=scores, indices=selected,
                               latency_ms=(t1 - t0) * 1000.0, nprobe=probe,
                               nlist=self.nlist)

    def search_many(self, vectors: np.ndarray, k: int = 10,
                    nprobe: int | None = None) -> Tuple[List[List[int]], List[List[float]], float]:
        self._ensure_trained()
        probe = self.nprobe if nprobe is None else int(nprobe)
        probe = min(max(probe, 1), self.nlist)
        V = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-12, norms)
        Vn = V / norms
        t0 = time.perf_counter()
        cent_sims = Vn @ self.centroids_norm.T  # (q, nlist)
        nearest = topk_indices(cent_sims, probe)  # (q, probe)

        all_indices: List[List[int]] = []
        all_scores: List[List[float]] = []
        for qi in range(Vn.shape[0]):
            cands: List[int] = []
            for cid in nearest[qi]:
                cands.extend(self.inverted[int(cid)])
            if not cands:
                cands = list(range(self.vectors.shape[0]))
            cand = np.array(cands, dtype=np.int64)
            sims = (self.vectors_norm[cand] @ Vn[qi].reshape(-1, 1)).reshape(-1)
            kk = min(k, len(cand))
            top_local = topk_indices(sims, kk)
            sel = [int(cand[int(i)]) for i in top_local]
            all_indices.append(sel)
            all_scores.append([float(sims[int(i)]) for i in top_local])
        t1 = time.perf_counter()
        return all_indices, all_scores, (t1 - t0) * 1000.0

    def memory_bytes(self) -> int:
        return (self.vectors.nbytes + self.vectors_norm.nbytes +
                self.centroids.nbytes + self.centroids_norm.nbytes)
