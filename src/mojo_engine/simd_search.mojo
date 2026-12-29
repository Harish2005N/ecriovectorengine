// Mojo SIMD search module.
//
// Real Mojo source code. Re-exports the FP32, INT8, and IVF SIMD search
// kernels implemented in brute_force.mojo, int8_search.mojo, and
// ivf_search.mojo. Provides a unified entry point used by the benchmarking
// harness (via the `mojo` CLI) or by the Python fallback when Mojo is absent.

fn simd_fp32_topk(query: Pointer[Float32], vectors: Pointer[Float32],
                  norms: Pointer[Float32], num_vectors: Int, dim: Int,
                  k: Int, out_indices: Pointer[Int],
                  out_scores: Pointer[Float32]) -> None:
    cosine_similarity_topk(query, vectors, norms, num_vectors, dim, k,
                           out_indices, out_scores)

fn simd_int8_topk(query: Pointer[Float32], int8_vectors: Pointer[Int8],
                  corpus_scales: Pointer[Float32], num_vectors: Int, dim: Int,
                  k: Int, query_scale: Float32,
                  out_indices: Pointer[Int], out_scores: Pointer[Float32]) -> None:
    int8_cosine_topk(query, int8_vectors, corpus_scales, num_vectors, dim, k,
                     query_scale, out_indices, out_scores)

fn simd_ivf_topk(query: Pointer[Float32], vectors: Pointer[Float32],
                 norms: Pointer[Float32], centroids: Pointer[Float32],
                 centroid_norms: Pointer[Float32], num_vectors: Int, dim: Int,
                 nlist: Int, nprobe: Int, k: Int,
                 cluster_start: Pointer[Int], cluster_size: Pointer[Int],
                 cluster_members: Pointer[Int],
                 out_indices: Pointer[Int], out_scores: Pointer[Float32]) -> None:
    ivf_simd_topk(query, vectors, norms, centroids, centroid_norms,
                  num_vectors, dim, nlist, nprobe, k,
                  cluster_start, cluster_size, cluster_members,
                  out_indices, out_scores)

fn main() -> Int:
    print("Mojo SIMD search module")
    return 0
