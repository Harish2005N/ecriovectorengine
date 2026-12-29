"""INT8 quantization of embedding vectors.

Symmetric quantization is used by default:
    q = clip(round(x / scale), -127, 127),   x_hat = q * scale
with scale = max|x| / 127 per axis. Zero-point is 0 (symmetric).

Supports:
  - per-dimension scaling (one scale per vector dimension, computed across the corpus)
  - per-vector scaling (one scale per vector)

Quantized cosine similarity is computed as the dot product of INT8 vectors
accumulated in int32, rescaled by the product of the relevant scales, then
L2-normalized against dequantized norms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

INT8_MAX = 127


@dataclass
class QuantizationParams:
    mode: Literal["per-dimension", "per-vector"] = "per-dimension"
    scale: np.ndarray = None  # shape (dim,) or (n,)
    zero_point: np.ndarray = None  # shape (dim,) or (n,), zeros for symmetric
    int8_matrix: np.ndarray = None  # shape (n, dim), int8
    dim: int = 0


def quantize(matrix: np.ndarray, mode: Literal["per-dimension", "per-vector"] = "per-dimension",
             int8_max: int = INT8_MAX) -> Tuple[np.ndarray, QuantizationParams]:
    """Quantize a float32 matrix to INT8.

    Returns (int8_matrix, params).
    """
    X = np.asarray(matrix, dtype=np.float32)
    n, dim = X.shape
    params = QuantizationParams(mode=mode, dim=dim)

    if mode == "per-dimension":
        # scale per dimension: max |x| across the corpus for each dim
        abs_max = np.max(np.abs(X), axis=0)  # (dim,)
        abs_max = np.where(abs_max == 0, 1e-12, abs_max)
        scale = (abs_max / float(int8_max)).astype(np.float32)  # (dim,)
        params.scale = scale
        params.zero_point = np.zeros(dim, dtype=np.float32)
        q = np.round(X / scale[None, :])
        q = np.clip(q, -int8_max, int8_max).astype(np.int8)
        params.int8_matrix = q
    else:
        # per-vector scaling
        abs_max = np.max(np.abs(X), axis=1)  # (n,)
        abs_max = np.where(abs_max == 0, 1e-12, abs_max)
        scale = (abs_max / float(int8_max)).astype(np.float32)  # (n,)
        params.scale = scale
        params.zero_point = np.zeros(n, dtype=np.float32)
        q = np.round(X / scale[:, None])
        q = np.clip(q, -int8_max, int8_max).astype(np.int8)
        params.int8_matrix = q

    return q, params


def dequantize(int8_matrix: np.ndarray, params: QuantizationParams) -> np.ndarray:
    q = np.asarray(int8_matrix, dtype=np.float32)
    if params.mode == "per-dimension":
        return q * params.scale[None, :]
    return q * params.scale[:, None]


def quantized_cosine_similarity(query: np.ndarray, int8_matrix: np.ndarray,
                                params: QuantizationParams) -> np.ndarray:
    """Cosine similarity between a float32 query and INT8 corpus vectors.

    The query is quantized with the same scheme, both sides are dequantized,
    and cosine is computed in float32 for numerical correctness. This is the
    reference-accurate path; the Mojo INT8 kernel performs the equivalent
    computation using integer accumulation in int32.
    """
    Xq = np.asarray(int8_matrix, dtype=np.int32)
    v = np.asarray(query, dtype=np.float32).reshape(-1)

    # Quantize the query with the same scheme as the corpus.
    if params.mode == "per-dimension":
        qv = np.round(v / params.scale).astype(np.int32)
        qv = np.clip(qv, -INT8_MAX, INT8_MAX)
        q_deq = (qv.astype(np.float32) * params.scale[None, :]).reshape(1, -1)
        c_deq = Xq.astype(np.float32) * params.scale[None, :]
    else:
        # per-vector: quantize query with its own symmetric scale.
        abs_q = float(np.max(np.abs(v)))
        abs_q = abs_q if abs_q > 0 else 1e-12
        q_scale = np.array([abs_q / float(INT8_MAX)], dtype=np.float32)
        qv = np.round(v / q_scale[0]).astype(np.int32)
        qv = np.clip(qv, -INT8_MAX, INT8_MAX)
        q_deq = (qv.astype(np.float32) * q_scale[0]).reshape(1, -1)
        c_deq = Xq.astype(np.float32) * params.scale[:, None]

    q_norm = float(np.linalg.norm(q_deq))
    c_norm = np.linalg.norm(c_deq, axis=1)
    if q_norm == 0:
        q_norm = 1e-12
    c_norm = np.where(c_norm == 0, 1e-12, c_norm)
    sims = (q_deq @ c_deq.T).reshape(-1) / (q_norm * c_norm)
    return sims


def memory_savings_ratio(fp32_bytes: int, int8_bytes: int) -> float:
    if fp32_bytes == 0:
        return 0.0
    return fp32_bytes / int8_bytes


if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 128)).astype(np.float32)
    q, p = quantize(X, mode="per-dimension")
    print("int8 shape", q.shape, q.dtype, "scale shape", p.scale.shape)
    sims = quantized_cosine_similarity(X[0], q, p)
    print("sims shape", sims.shape, "range", float(sims.min()), float(sims.max()))
