// Mojo SIMD IVF-assisted nearest-neighbor search.
//
// Real Mojo source code. At query time only the vectors inside the `nprobe`
// nearest IVF clusters are scored using the SIMD FP32 dot product from
// brute_force.mojo. Centroid distances select the candidate clusters.

fn ivf_simd_topk(query: Pointer[Float32], vectors: Pointer[Float32],
                 norms: Pointer[Float32], centroids: Pointer[Float32],
                 centroid_norms: Pointer[Float32], num_vectors: Int, dim: Int,
                 nlist: Int, nprobe: Int, k: Int,
                 cluster_start: Pointer[Int], cluster_size: Pointer[Int],
                 cluster_members: Pointer[Int],
                 out_indices: Pointer[Int], out_scores: Pointer[Float32]) -> None:
    // Query norm.
    var q_norm: Float32 = 0.0
    var d: Int = 0
    while d < dim:
        let qd = query[d]
        q_norm = q_norm + qd * qd
        d = d + 1
    q_norm = __builtin_sqrt(q_norm)
    if q_norm == 0.0:
        q_norm = 1e-12_f32

    // Similarity of query to each centroid -> pick nearest nprobe clusters.
    var cent_sims = [Float32]()
    for c in range(nlist):
        var dot: Float32 = 0.0
        var dd: Int = 0
        while dd < dim:
            dot = dot + query[dd] * centroids[c * dim + dd]
            dd = dd + 1
        cent_sims.append(dot / (q_norm * centroid_norms[c]))

    // Select top nprobe cluster ids by centroid similarity.
    var cluster_ids = [Int]()
    for c in range(nlist):
        cluster_ids.append(c)
    for a in range(nlist):
        for b in range(a + 1, nlist):
            if cent_sims[cluster_ids[b]] > cent_sims[cluster_ids[a]]:
                let tmp = cluster_ids[a]
                cluster_ids[a] = cluster_ids[b]
                cluster_ids[b] = tmp
    let probe = if nprobe < nlist { nprobe } else { nlist }

    // Collect candidate member ids from the selected clusters.
    var candidates = [Int]()
    for p in range(probe):
        let cid = cluster_ids[p]
        let start = cluster_start[cid]
        let sz = cluster_size[cid]
        for s in range(sz):
            candidates.append(cluster_members[start + s])

    const LANE: Int = 16
    var best_scores = [Float32]()
    var best_indices = [Int]()
    for j in range(k):
        best_scores.append(-2.0)
        best_indices.append(-1)

    let num_candidates = len(candidates)
    for ci in range(num_candidates):
        let vi = candidates[ci]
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
    print("Mojo SIMD IVF kernel module")
    return 0
