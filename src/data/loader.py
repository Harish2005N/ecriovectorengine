"""Load processed GloVe embeddings and mappings.

Provides a cached in-memory embedding matrix so the dataset is not reloaded on
every request (used by the API backend).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def processed_dir() -> Path:
    return PROJECT_ROOT / "dataset" / "processed"


def matrix_path(dim: int) -> Path:
    return processed_dir() / f"glove.6B.{dim}d.npy"


def meta_path(dim: int) -> Path:
    return processed_dir() / f"glove.6B.{dim}d.meta.json"


def mappings_path(dim: int) -> Path:
    return processed_dir() / f"glove.6B.{dim}d.mappings.json"


@lru_cache(maxsize=8)
def load(dim: int = 300) -> Tuple[np.ndarray, List[str], Dict[str, int], Dict[int, str], Dict]:
    """Load cached embedding matrix and mappings for ``dim``."""
    matrix = np.load(matrix_path(dim))
    with open(mappings_path(dim), "r", encoding="utf-8") as f:
        mappings = json.load(f)
    with open(meta_path(dim), "r", encoding="utf-8") as f:
        meta = json.load(f)
    word_to_index = mappings["word_to_index"]
    index_to_word = {int(k): v for k, v in mappings["index_to_word"].items()}
    return matrix, mappings["words"], word_to_index, index_to_word, meta
