"""Dataset preparation orchestration.

Tries to download and preprocess the real Stanford GloVe 6B dataset. If the
download is unavailable (no network), falls back to a synthetic GloVe-like
dataset so the whole pipeline remains executable and testable offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from data.download import is_downloaded, prepare as download_prepare, AVAILABLE_DIMS
from data.preprocessing import is_processed, preprocess as preprocess_real, matrix_path
from data.synthetic import generate_synthetic


def prepare_dataset(dim: int = 300, force: bool = False,
                    allow_synthetic: bool = True) -> Dict:
    """Prepare embeddings for ``dim``.

    Returns a dict with keys:
      - source: "glove" or "synthetic"
      - dim, num_vectors, meta ...
    """
    if dim not in AVAILABLE_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {AVAILABLE_DIMS}")

    if is_processed(dim) and not force:
        import json
        from data.preprocessing import meta_path
        with open(meta_path(dim)) as f:
            meta = json.load(f)
        return {"source": meta.get("source", "glove"), "dim": dim, **meta}

    # Attempt real GloVe
    if is_downloaded() or True:  # attempt download regardless
        try:
            text_path = download_prepare(dim=dim)
            meta = preprocess_real(dim=dim, force=force)
            meta["source"] = "glove"
            meta["text_path"] = str(text_path)
            return {"source": "glove", "dim": dim, **meta}
        except Exception as exc:  # network / IO failure -> synthetic fallback
            if not allow_synthetic:
                raise
            print(f"[WARNING] Real GloVe unavailable ({exc}); using synthetic fallback")

    return {"source": "synthetic", **generate_synthetic(dim=dim, force=force)}


def matrix_exists(dim: int = 300) -> bool:
    return matrix_path(dim).exists()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare the embedding dataset")
    parser.add_argument("--dim", type=int, default=300, choices=list(AVAILABLE_DIMS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    info = prepare_dataset(dim=args.dim, force=args.force)
    print(info)
