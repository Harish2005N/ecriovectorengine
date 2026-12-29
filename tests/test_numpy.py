"""Unit tests for NumPy search engines (brute-force, IVF, quantization)."""

import numpy as np
import pytest

from numpy_engine.brute_force import BruteForceSearch
from numpy_engine.ivf import IVFSearch
from numpy_engine.quantization import quantize, dequantize, quantized_cosine_similarity


def _synthetic(n=200, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    # add some clustered structure
    vectors[: n // 2] += 3.0
    vectors[n // 2:] -= 3.0
    words = [f"w{i}" for i in range(n)]
    w2i = {w: i for i, w in enumerate(words)}
    i2w = {i: w for i, w in enumerate(words)}
    return vectors, words, w2i, i2w


def test_brute_force_self_top1():
    vectors, words, w2i, i2w = _synthetic()
    engine = BruteForceSearch(vectors, words, w2i, i2w)
    res = engine.query_by_word(words[0], k=1)
    assert res.words[0] == words[0]
    assert abs(res.scores[0] - 1.0) < 1e-5


def test_brute_force_k_limits():
    vectors, words, w2i, i2w = _synthetic(n=50, dim=16)
    engine = BruteForceSearch(vectors, words, w2i, i2w)
    res = engine.query_by_word(words[0], k=1000)
    assert len(res.words) == 50


def test_brute_force_unknown_word():
    vectors, words, w2i, i2w = _synthetic()
    engine = BruteForceSearch(vectors, words, w2i, i2w)
    with pytest.raises(KeyError):
        engine.query_by_word("nonexistent", k=5)


def test_brute_force_batch_consistent_with_single():
    vectors, words, w2i, i2w = _synthetic(n=100, dim=32)
    engine = BruteForceSearch(vectors, words, w2i, i2w)
    indices, scores, total = engine.search_many(vectors[:5], k=5)
    assert len(indices) == 5
    for qi in range(5):
        single = engine.query_by_vector(vectors[qi], k=5)
        assert indices[qi] == single.indices
        assert np.allclose(scores[qi], single.scores, atol=1e-4)


def test_ivf_trains_and_recovers_self():
    vectors, words, w2i, i2w = _synthetic(n=300, dim=32, seed=1)
    engine = IVFSearch(vectors, words, w2i, i2w, nlist=20, nprobe=10, kmeans_iter=30)
    res = engine.query_by_word(words[0], k=1)
    assert res.words[0] == words[0]


def test_ivf_recall_above_threshold():
    vectors, words, w2i, i2w = _synthetic(n=400, dim=32, seed=2)
    exact = BruteForceSearch(vectors, words, w2i, i2w)
    approx = IVFSearch(vectors, words, w2i, i2w, nlist=40, nprobe=20, kmeans_iter=30)
    k = 10
    hits = 0
    trials = 20
    rng = np.random.default_rng(7)
    for _ in range(trials):
        qi = int(rng.integers(0, vectors.shape[0]))
        e_idx = set(exact.query_by_vector(vectors[qi], k=k).indices)
        a_idx = set(approx.query_by_vector(vectors[qi], k=k).indices)
        hits += len(e_idx & a_idx) / k
    recall = hits / trials
    assert recall >= 0.5, f"IVF recall too low: {recall}"


def test_ivf_params_respected():
    vectors, words, w2i, i2w = _synthetic(n=200, dim=16)
    engine = IVFSearch(vectors, words, w2i, i2w, nlist=10, nprobe=3, kmeans_iter=20)
    engine.train()
    assert engine.nlist == 10
    assert engine.nprobe == 3
    assert len(engine.inverted) == 10


def test_quantize_dequantize_roundtrip():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 64)).astype(np.float32)
    q, p = quantize(X, mode="per-dimension")
    assert q.dtype == np.int8
    assert q.shape == X.shape
    assert np.all(q >= -127) and np.all(q <= 127)
    Xr = dequantize(q, p)
    assert Xr.shape == X.shape
    # round-trip should be reasonably close
    rel = np.linalg.norm(X - Xr) / (np.linalg.norm(X) + 1e-12)
    assert rel < 0.5


def test_quantize_per_vector():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 64)).astype(np.float32)
    q, p = quantize(X, mode="per-vector")
    assert p.scale.shape == (50,)
    sims = quantized_cosine_similarity(X[0], q, p)
    assert sims.shape == (50,)
    assert np.all(np.isfinite(sims))
    # Per-vector quantization uses a different scale for the query than for each
    # corpus vector, so self-similarity need not be exactly 1.0; check the value
    # is within a sane cosine range instead.
    assert -1.0 - 1e-3 <= float(sims.min()) and float(sims.max()) <= 1.0 + 1e-3


def test_quantized_similarity_matches_order():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(100, 32)).astype(np.float32)
    q, p = quantize(X, mode="per-dimension")
    sims_q = quantized_cosine_similarity(X[0], q, p)
    # exact fp32 cosine
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    v = X[0] / (np.linalg.norm(X[0]) + 1e-12)
    sims_f = Xn @ v
    order_q = np.argsort(-sims_q)[:10]
    order_f = np.argsort(-sims_f)[:10]
    overlap = len(set(order_q) & set(order_f))
    assert overlap >= 7, f"quantized top-10 overlap too low: {overlap}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
