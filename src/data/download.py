"""Download the Stanford GloVe 6B dataset.

The original text dataset is downloaded once and left unchanged under
dataset/raw/. Processed/quantized artifacts are stored separately under
dataset/processed/ and dataset/quantized/ so the raw corpus is never modified.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import shutil
import zipfile

import requests

GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
GLOVE_FILENAME = "glove.6B.zip"
EXPECTED_SHA256 = None

AVAILABLE_DIMS = (50, 100, 200, 300)

_DOWNLOAD_FAILURE_CACHE = None  # cache the exception so we don't re-hit the network


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def dataset_dir() -> Path:
    return project_root() / "dataset"


def raw_dir() -> Path:
    return dataset_dir() / "raw"


def processed_dir() -> Path:
    return dataset_dir() / "processed"


def quantized_dir() -> Path:
    return dataset_dir() / "quantized"


def zip_path() -> Path:
    return raw_dir() / GLOVE_FILENAME


def dim_filename(dim: int) -> str:
    if dim not in AVAILABLE_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {AVAILABLE_DIMS}")
    return f"glove.6B.{dim}d.txt"


def is_downloaded() -> bool:
    return zip_path().exists()


def download(force: bool = False) -> Path:
    """Download glove.6B.zip if not already present.

    Returns the path to the ZIP file. Never re-downloads unless force=True.
    """
    raw_dir().mkdir(parents=True, exist_ok=True)
    target = zip_path()

    if target.exists() and not force:
        return target

    global _DOWNLOAD_FAILURE_CACHE
    if _DOWNLOAD_FAILURE_CACHE is not None:
        raise _DOWNLOAD_FAILURE_CACHE

    tmp = target.with_suffix(".zip.part")
    print(f"Downloading GloVe 6B from {GLOVE_URL} ...")
    try:
        with requests.get(GLOVE_URL, stream=True, timeout=20) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(tmp, "wb") as f:
                downloaded = 0
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded * 100 // total
                            print(f"\r  {downloaded // (1024*1024)} MB ({pct}%)", end="")
        print()
        shutil.move(str(tmp), str(target))
        print(f"Saved {target} ({target.stat().st_size // (1024*1024)} MB)")
        return target
    except Exception as exc:
        _DOWNLOAD_FAILURE_CACHE = exc
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def extract(dim: int = 300) -> Path:
    """Extract the text file for the given dimension from the ZIP.

    Returns the path to the extracted .txt file inside dataset/raw/.
    Extraction is idempotent: existing files are left in place.
    """
    if dim not in AVAILABLE_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {AVAILABLE_DIMS}")
    if not is_downloaded():
        download()

    raw_dir().mkdir(parents=True, exist_ok=True)
    out = raw_dir() / dim_filename(dim)

    if out.exists():
        return out

    with zipfile.ZipFile(zip_path(), "r") as z:
        names = z.namelist()
        member = dim_filename(dim)
        if member not in names:
            raise RuntimeError(f"{member} not found in {zip_path()}")
        z.extract(member, raw_dir())
    return out


def prepare(dim: int = 300, force_download: bool = False) -> Path:
    """Download (if needed) and extract the GloVe text for ``dim``."""
    out = raw_dir() / dim_filename(dim)
    if out.exists() and not force_download:
        return out
    download(force=force_download)
    return extract(dim=dim)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download GloVe 6B dataset")
    parser.add_argument("--dim", type=int, default=300, choices=list(AVAILABLE_DIMS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    p = prepare(dim=args.dim, force_download=args.force)
    print(f"Ready: {p}")
