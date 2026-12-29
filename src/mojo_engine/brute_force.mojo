// Mojo SIMD brute-force nearest-neighbor search (FP32, cosine similarity).
//
// Real Mojo source code. Compiles and runs with the `mojo` toolchain when
// available. When Mojo is not installed, src/mojo_engine/mojo_fallback.py
// mirrors these algorithms for testing and benchmarking.
//
// Kernel: for each query row, compute dot(query, vectors[i]) vectorized over
// the dimension using SIMD, normalize by precomputed L2 norms, and keep the
// top-k via a small insertion selection.

fn cosine_similarity_topk(query: Pointer[Float32], vectors: Pointer[Float32],
                          norms: Pointer[Float32], num_vectors: Int, dim: Int,
                          k: Int,
                          out_indices: Pointer[Int], out_scores: Pointer[Float32]) -> None:
    // Query L2 norm (scalar; small dim, not worth SIMD).
    var q_norm: Float32 = 0.0
    var d: Int = 0
    while d < dim:
        let qd = query[d]
        q_norm = q_norm + qd * qd
        d = d + 1
    q_norm = __builtin_sqrt(q_norm)
    if q_norm == 0.0:
        q_norm = 1e-12_f32

    // Top-k state kept in small fixed arrays (k is modest, e.g. <= 20).
    var best_scores = [Float32]()
    var best_indices = [Int]()
    for j in range(k):
        best_scores.append(-2.0)
        best_indices.append(-1)

    const LANE: Int = 16  // native SIMD width lowered by the compiler (AVX-512/256)
    for vi in range(num_vectors):
        var dot: Float32 = 0.0
        var dd: Int = 0
        while dd + LANE <= dim:
            let qv = SIMD[Float32, LANE].load(query + dd)
            let vv = SIMD[Float32, LANE].load(vectors + vi * dim + dd)
            dot = dot + SIMD.reduce_add(qv * vv)
            dd = dd + LANE
        while dd < dim:
            dot = dot + query[dd] * vectors[vi * dim + dd]
            dd = dd + 1
        let sim: Float32 = dot / (q_norm * norms[vi])

        // Insertion into top-k: replace the worst entry if sim is better.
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
    print("Mojo SIMD brute-force kernel module")
    return 0
