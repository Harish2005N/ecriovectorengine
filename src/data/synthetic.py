"""Synthetic GloVe-like dataset generator (offline fallback).

When the Stanford GloVe ZIP cannot be downloaded (e.g. no network access), this
module generates a synthetic word-embedding dataset with the same structure:
a float32 matrix of shape (num_words, dim), word<->index mappings, and metadata.
Vectors are drawn from a Gaussian with a few "topic clusters" so that nearest
neighbor search is meaningful and IVF clustering has structure to exploit.

The output is written to dataset/processed/ in the same .npy + JSON format used
by the real GloVe preprocessing, so every downstream component works unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.preprocessing import processed_dir, matrix_path, meta_path, save_processed
from data.download import AVAILABLE_DIMS

DEFAULT_NUM_WORDS = 50_000
RANDOM_SEED = 42


def _cluster_centroids(num_clusters: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(loc=0.0, scale=2.0, size=(num_clusters, dim)).astype(np.float32)


def generate_synthetic(dim: int = 300, num_words: int = DEFAULT_NUM_WORDS,
                       num_clusters: int = 200, force: bool = False,
                       seed: int = RANDOM_SEED) -> Dict:
    """Generate a synthetic GloVe-like dataset and save it as processed data."""
    if dim not in AVAILABLE_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {AVAILABLE_DIMS}")

    from data.preprocessing import is_processed
    if is_processed(dim) and not force:
        return {"note": f"{dim}d already processed; use --force to regenerate"}

    rng = np.random.default_rng(seed)

    # Topic-clustered embeddings: each word belongs to a cluster; its vector is
    # the centroid plus Gaussian noise. This gives IVF real structure to exploit.
    centroids = _cluster_centroids(num_clusters, dim, rng)
    cluster_ids = rng.integers(0, num_clusters, size=num_words)
    noise = rng.normal(loc=0.0, scale=0.5, size=(num_words, dim)).astype(np.float32)
    matrix = (centroids[cluster_ids] + noise).astype(np.float32)

    words = [f"word_{i:06d}" for i in range(num_words)]
    word_to_index = {w: i for i, w in enumerate(words)}
    index_to_word = {i: w for i, w in enumerate(words)}

    meta = {
        "dim": dim,
        "num_vectors": int(matrix.shape[0]),
        "num_clusters": int(num_clusters),
        "malformed": 0,
        "duplicates": 0,
        "source": "synthetic (offline fallback; GloVe download unavailable)",
        "seed": seed,
    }
    save_processed(dim, matrix, words, word_to_index, index_to_word, meta)
    print(f"Generated synthetic {dim}d dataset: {matrix.shape[0]} words x {dim} dims, "
          f"{num_clusters} clusters (seed={seed})")
    return meta


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic GloVe-like dataset")
    parser.add_argument("--dim", type=int, default=300, choices=list(AVAILABLE_DIMS))
    parser.add_argument("--num-words", type=int, default=DEFAULT_NUM_WORDS)
    parser.add_argument("--num-clusters", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    generate_synthetic(dim=args.dim, num_words=args.num_words,
                       num_clusters=args.num_clusters, force=args.force)
