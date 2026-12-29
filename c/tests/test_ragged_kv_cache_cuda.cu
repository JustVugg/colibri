/* The ragged KV cache must not live inline in ColiCudaTensor (#3380).
 *
 * It is a pointer allocated only when a ragged decode actually runs, and freed
 * with the tensor. The old layout embedded `RaggedKVEntry ragged[512]` (512 * 56
 * = 28672 B) in every uploaded tensor, so 20k resident experts burned ~570 MB of
 * host RAM for slots only kv_b ever touched.
 *
 * This file includes backend_cuda.cu (as test_gemv_sk_part_cuda.cu does), so it
 * can read sizeof(ColiCudaTensor) and the ragged field directly instead of
 * sampling the allocator:
 *   1. the struct stays small: reintroducing the inline array fails at compile
 *      time via static_assert;
 *   2. a tensor that never decodes a ragged batch carries no cache;
 *   3. the first ragged decode allocates the cache, and later decodes reuse the
 *      same allocation (not one per call).
 *
 * Teardown is exercised by coli_cuda_tensor_free at the end; run under
 * valgrind/heaptrack to also see the single ~28 KiB block returned.
 *
 * build: nvcc $(GPUFLAGS) tests/test_ragged_kv_cache_cuda.cu -o ragged_kv_cache_test */

#include <cstdio>
#include <vector>

#include "../backend_cuda.cu"

static int g_fail = 0;
static void t_check(bool ok, const char *what) {
    std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) g_fail++;
}

int main(void) {
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) { std::printf("no CUDA device\n"); return 77; }

    /* (1) compile-time guard against the 512 * 56 = 28672 B inline array */
    static_assert(sizeof(ColiCudaTensor) < 4096,
                  "the ragged KV cache must stay a lazily allocated pointer");

    const int N = 256;
    float one[1] = {1.0f};
    std::vector<ColiCudaTensor *> plain;
    plain.reserve((size_t)N);
    for (int i = 0; i < N; i++) {
        ColiCudaTensor *t = nullptr;
        if (!coli_cuda_tensor_upload(&t, one, nullptr, 0, 1, 1, dev)) {
            std::printf("upload %d failed\n", i);
            return 1;
        }
        plain.push_back(t);
    }

    /* (2) no cache on tensors that never decode a ragged batch */
    int cached = 0;
    for (ColiCudaTensor *t : plain)
        if (t->ragged || t->ragged_count) cached++;
    t_check(cached == 0, "tensors that never decode ragged carry no cache");

    /* kv_b and o_proj for a small ragged decode (shapes from test_ragged_attention) */
    constexpr int S = 1, H = 2, Q = 2, R = 1, V = 2, K = 128;
    constexpr int T = COLI_KV_PAGE_TOKENS + 6;
    const int D = H * V, O = 3;
    std::vector<float> w((size_t)(H * (Q + V)) * K), p((size_t)O * D), q((size_t)S * H * (Q + R));
    for (size_t i = 0; i < w.size(); i++) w[i] = ((int)(i % 11) - 5) * .07f;
    for (size_t i = 0; i < p.size(); i++) p[i] = ((int)(i % 7) - 3) * .09f;
    for (size_t i = 0; i < q.size(); i++) q[i] = ((int)(i % 13) - 6) * .05f;
    std::vector<float> l((size_t)T * K), r((size_t)T * R);
    for (size_t i = 0; i < l.size(); i++) l[i] = ((int)(i % 9) - 4) * .08f;
    for (size_t i = 0; i < r.size(); i++) r[i] = ((int)(i % 5) - 2) * .06f;

    ColiCudaTensor *tw = nullptr, *tp = nullptr;
    if (!coli_cuda_tensor_upload(&tw, w.data(), nullptr, 0, K, H * (Q + V), dev) ||
        !coli_cuda_tensor_upload(&tp, p.data(), nullptr, 0, D, O, dev)) {
        std::printf("ragged upload failed\n");
        return 1;
    }
    t_check(tw->ragged == nullptr && tw->ragged_count == 0,
            "kv_b has no cache before its first ragged decode");

    const float *lp[S] = {l.data()}, *rp[S] = {r.data()};
    const void *keys[S] = {l.data()};
    int lengths[S] = {1};
    float out[S * O];

    if (!coli_cuda_attention_project_ragged(tw, tp, out, q.data(), keys, lp, rp, lengths,
                                            S, H, Q, R, V, K, T, .2f)) {
        std::printf("first ragged decode failed\n");
        return 2;
    }
    RaggedKVEntry *cache = tw->ragged;
    t_check(cache != nullptr, "the first ragged decode allocates the cache");
    t_check(tw->ragged_count == S, "the cache tracks the decoded sequences");

    if (!coli_cuda_attention_project_ragged(tw, tp, out, q.data(), keys, lp, rp, lengths,
                                            S, H, Q, R, V, K, T, .2f)) {
        std::printf("second ragged decode failed\n");
        return 2;
    }
    t_check(tw->ragged == cache, "later ragged decodes reuse the same allocation");

    /* unrelated tensors stayed cache-free throughout */
    cached = 0;
    for (ColiCudaTensor *t : plain)
        if (t->ragged || t->ragged_count) cached++;
    t_check(cached == 0, "unrelated tensors still carry no cache");

    for (ColiCudaTensor *t : plain) coli_cuda_tensor_free(t);
    coli_cuda_tensor_free(tw);
    coli_cuda_tensor_free(tp);
    coli_cuda_shutdown();

    std::printf("\ntest_ragged_kv_cache_cuda: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
