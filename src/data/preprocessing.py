"""Preprocess GloVe text embeddings into efficient binary matrices.

Reads the raw GloVe .txt file, validates entries, builds word<->index mappings,
and saves the embedding matrix as a NumPy .npy file plus JSON mappings under
dataset/processed/. The raw text file is never modified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.download import AVAILABLE_DIMS, dim_filename, raw_dir

META_FILENAME = "meta.json"


def processed_dir() -> Path:
    from pathlib import Path as _P
    return _P(__file__).resolve().parents[2] / "dataset" / "processed"


def matrix_path(dim: int) -> Path:
    return processed_dir() / f"glove.6B.{dim}d.npy"


def meta_path(dim: int) -> Path:
    return processed_dir() / f"glove.6B.{dim}d.meta.json"


def _iter_lines(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line


def parse_glove(text_path: Path, dim: int) -> Tuple[np.ndarray, List[str], Dict[str, int], Dict[str, int]]:
    """Parse a GloVe text file into a float32 matrix and mappings.

    Returns (vectors, words, word_to_index, index_to_word).
    Malformed / duplicate entries are skipped and counted.
    """
    vectors: List[np.ndarray] = []
    words: List[str] = []
    word_to_index: Dict[str, int] = {}
    seen: set[str] = set()

    malformed = 0
    duplicates = 0

    for line in _iter_lines(text_path):
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ")
        if len(parts) != dim + 1:
            malformed += 1
            continue
        word = parts[0]
        try:
            vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        except ValueError:
            malformed += 1
            continue
        if not np.all(np.isfinite(vec)):
            malformed += 1
            continue
        if word in seen:
            duplicates += 1
            continue
        seen.add(word)
        idx = len(words)
        words.append(word)
        word_to_index[word] = idx
        vectors.append(vec)

    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, dim), dtype=np.float32)
    index_to_word = {i: w for i, w in enumerate(words)}

    meta = {
        "dim": dim,
        "num_vectors": int(matrix.shape[0]),
        "malformed": malformed,
        "duplicates": duplicates,
        "source": str(text_path),
    }
    return matrix, words, word_to_index, index_to_word, meta


def save_processed(dim: int, matrix: np.ndarray, words: List[str],
                   word_to_index: Dict[str, int], index_to_word: Dict[str, int],
                   meta: Dict) -> None:
    processed_dir().mkdir(parents=True, exist_ok=True)
    np.save(matrix_path(dim), matrix)
    with open(meta_path(dim), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # mappings are also persisted for reuse
    mappings = {
        "words": words,
        "word_to_index": word_to_index,
        "index_to_word": {str(k): v for k, v in index_to_word.items()},
    }
    with open(processed_dir() / f"glove.6B.{dim}d.mappings.json", "w", encoding="utf-8") as f:
        json.dump(mappings, f)


def load_processed(dim: int) -> Tuple[np.ndarray, List[str], Dict[str, int], Dict[str, int], Dict]:
    matrix = np.load(matrix_path(dim))
    with open(processed_dir() / f"glove.6B.{dim}d.mappings.json", "r", encoding="utf-8") as f:
        mappings = json.load(f)
    with open(meta_path(dim), "r", encoding="utf-8") as f:
        meta = json.load(f)
    word_to_index = mappings["word_to_index"]
    index_to_word = {int(k): v for k, v in mappings["index_to_word"].items()}
    return matrix, mappings["words"], word_to_index, index_to_word, meta


def is_processed(dim: int) -> bool:
    return matrix_path(dim).exists() and meta_path(dim).exists()


def preprocess(dim: int = 300, force: bool = False) -> Dict:
    """Download (if needed), parse, and save processed GloVe vectors for ``dim``."""
    from data.download import prepare
    if dim not in AVAILABLE_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {AVAILABLE_DIMS}")
    if is_processed(dim) and not force:
        return load_processed(dim)[4]

    text_path = prepare(dim=dim)
    matrix, words, word_to_index, index_to_word, meta = parse_glove(text_path, dim)
    save_processed(dim, matrix, words, word_to_index, index_to_word, meta)
    print(f"Processed {dim}d: {matrix.shape[0]} vectors, "
          f"{meta['malformed']} malformed, {meta['duplicates']} duplicates skipped")
    return meta


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess GloVe embeddings")
    parser.add_argument("--dim", type=int, default=300, choices=list(AVAILABLE_DIMS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    preprocess(dim=args.dim, force=args.force)
