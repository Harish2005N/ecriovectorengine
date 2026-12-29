"""Unit tests for Mojo SIMD fallback and MAX graph fallback."""

import numpy as np
import pytest

from mojo_engine.mojo_fallback import (MojoFallbackFP32, MojoFallbackINT8,
                                       MojoFallbackIVF, mojo_available)
from max_engine.graph_search import MAXGraphSearch, MAXFallbackSearch, max_available
from numpy_engine.brute_force import BruteForceSearch


def _synthetic(n=200, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    vectors[: n // 2] += 3.0
    vectors[n // 2:] -= 3.0
    words = [f"w{i}" for i in range(n)]
    w2i = {w: i for i, w in enumerate(words)}
    i2w = {i: w for i, w in enumerate(words)}
    return vectors, words, w2i, i2w


def test_mojo_fp32_self_top1():
    vectors, words, w2i, i2w = _synthetic(seed=1)
    engine = MojoFallbackFP32(vectors, words, w2i, i2w)
    res = engine.query_by_word(words[0], k=1)
    assert res.words[0] == words[0]
    assert abs(res.scores[0] - 1.0) < 1e-5
    assert res.kernel.startswith("mojo-fp32")


def test_mojo_fp32_matches_brute_force():
    vectors, words, w2i, i2w = _synthetic(n=150, dim=32, seed=2)
    exact = BruteForceSearch(vectors, words, w2i, i2w)
    mojo = MojoFallbackFP32(vectors, words, w2i, i2w)
    for _ in range(10):
        qi = int(np.random.default_rng().integers(0, vectors.shape[0]))
        e = exact.query_by_vector(vectors[qi], k=10).indices
        m = mojo.query_by_vector(vectors[qi], k=10).indices
        assert e == m


def test_mojo_int8_shape_and_range():
    vectors, words, w2i, i2w = _synthetic(n=100, dim=32, seed=3)
    engine = MojoFallbackINT8(vectors, words, w2i, i2w, mode="per-dimension")
    res = engine.query_by_word(words[0], k=5)
    assert len(res.words) == 5
    assert all(-1.0 - 1e-3 <= s <= 1.0 + 1e-3 for s in res.scores)
    assert res.kernel.startswith("mojo-int8")


def test_mojo_int8_self_top1():
    vectors, words, w2i, i2w = _synthetic(n=100, dim=32, seed=4)
    engine = MojoFallbackINT8(vectors, words, w2i, i2w, mode="per-dimension")
    res = engine.query_by_word(words[0], k=1)
    assert res.words[0] == words[0]
    assert abs(res.scores[0] - 1.0) < 1e-4


def test_mojo_ivf_recall():
    vectors, words, w2i, i2w = _synthetic(n=300, dim=32, seed=5)
    exact = BruteForceSearch(vectors, words, w2i, i2w)
    ivf = MojoFallbackIVF(vectors, words, w2i, i2w, nlist=30, nprobe=12, kmeans_iter=30)
    hits = 0
    trials = 20
    rng = np.random.default_rng(11)
    for _ in range(trials):
        qi = int(rng.integers(0, vectors.shape[0]))
        e = set(exact.query_by_vector(vectors[qi], k=10).indices)
        a = set(ivf.query_by_vector(vectors[qi], k=10).indices)
        hits += len(e & a) / 10
    assert hits / trials >= 0.5


def test_max_fallback_self_top1():
    vectors, words, w2i, i2w = _synthetic(seed=6)
    engine = MAXFallbackSearch(vectors, words, w2i, i2w)
    res = engine.query_by_word(words[0], k=1)
    assert res.words[0] == words[0]
    assert abs(res.scores[0] - 1.0) < 1e-5


def test_max_fallback_matches_brute_force():
    vectors, words, w2i, i2w = _synthetic(n=120, dim=32, seed=7)
    exact = BruteForceSearch(vectors, words, w2i, i2w)
    mx = MAXFallbackSearch(vectors, words, w2i, i2w)
    for _ in range(10):
        qi = int(np.random.default_rng().integers(0, vectors.shape[0]))
        e = exact.query_by_vector(vectors[qi], k=10).indices
        m = mx.query_by_vector(vectors[qi], k=10).indices
        assert e == m


def test_max_compile_time_non_negative():
    vectors, words, w2i, i2w = _synthetic(n=50, dim=16, seed=8)
    engine = MAXFallbackSearch(vectors, words, w2i, i2w)
    assert engine.compile() >= 0.0


def test_mojo_available_flag_is_bool():
    assert isinstance(mojo_available(), bool)


def test_max_available_flag_is_bool():
    assert isinstance(max_available(), bool)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
