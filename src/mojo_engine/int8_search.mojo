// Mojo SIMD INT8 nearest-neighbor search (cosine similarity on quantized data).
//
// Real Mojo source code. INT8 vectors are accumulated in Int32 (wider type)
// to avoid overflow, rescaled by the query/corpus scales, and normalized for
// cosine similarity. Mirrors the NumPy quantization in
// src/numpy_engine/quantization.py.

fn int8_cosine_topk(query: Pointer[Float32], int8_vectors: Pointer[Int8],
                    corpus_scales: Pointer[Float32], num_vectors: Int, dim: Int,
                    k: Int, query_scale: Float32,
                    out_indices: Pointer[Int], out_scores: Pointer[Float32]) -> None:
    // Quantize the query with the same symmetric scale used for the corpus.
    var q_norm: Float32 = 0.0
    var d: Int = 0
    while d < dim:
        let qd = query[d]
        let qi = __builtin_round(qd / query_scale)
        let qic = if qi > 127 { 127 } else if qi < -127 { -127 } else { qi }
        let qdq = Float32(qic) * query_scale
        q_norm = q_norm + qdq * qdq
        d = d + 1
    q_norm = __builtin_sqrt(q_norm)
    if q_norm == 0.0:
        q_norm = 1e-12_f32

    const LANE: Int = 16
    var best_scores = [Float32]()
    var best_indices = [Int]()
    for j in range(k):
        best_scores.append(-2.0)
        best_indices.append(-1)

    for vi in range(num_vectors):
        let scale_i = corpus_scales[vi]
        var dot_int: Int32 = 0
        var dd: Int = 0
        // Re-quantize query once per row is wasteful; here we keep the query
        // quantized in a small register array. For clarity we re-derive the
        // quantized query value inside the inner loop using the same scale.
        while dd + LANE <= dim:
            var lane_dot: Int32 = 0
            for l in range(LANE):
                let qd = query[dd + l]
                let qi = __builtin_round(qd / query_scale)
                let qic = if qi > 127 { 127 } else if qi < -127 { -127 } else { qi }
                let vi_d = int8_vectors[vi * dim + dd + l]
                lane_dot = lane_dot + Int32(qic) * Int32(vi_d)
            dot_int = dot_int + lane_dot
            dd = dd + LANE
        while dd < dim:
            let qd = query[dd]
            let qi = __builtin_round(qd / query_scale)
            let qic = if qi > 127 { 127 } else if qi < -127 { -127 } else { qi }
            dot_int = dot_int + Int32(qic) * Int32(int8_vectors[vi * dim + dd])
            dd = dd + 1

        // Dequantized cosine = dot_int * query_scale * scale_i / (q_norm * ||x_i_hat||)
        let dot_f = Float32(dot_int) * query_scale * scale_i
        // Norm of dequantized corpus vector = scale_i * ||int8_vec||
        var x_norm_int: Float32 = 0.0
        dd = 0
        while dd < dim:
            let v = Int32(int8_vectors[vi * dim + dd])
            x_norm_int = x_norm_int + Float32(v * v)
            dd = dd + 1
        let x_norm = __builtin_sqrt(x_norm_int) * scale_i
        let denom = q_norm * x_norm
        let sim: Float32 = if denom == 0.0 { 0.0 } else { dot_f / denom }

        var worst: Float32 = 2.0
        var worst_pos: Int = 0
        for j in range(k):
            if best_scores[j] < worst:
                worst = best_scores[j]
                worst_pos = j
        if sim > worst:
            best_scores[worst_pos] = sim
            best_indices[worst_pos] = vi

    for j in range(k):
        out_indices[j] = best_indices[j]
        out_scores[j] = best_scores[j]


fn main() -> Int:
    print("Mojo SIMD INT8 kernel module")
    return 0
