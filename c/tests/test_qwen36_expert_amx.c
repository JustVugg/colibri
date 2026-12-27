/* Qwen3.6 planar expert dispatch. Compare a masked routed layer, including
 * both activation scales of each int4 block, with and without AMX. Pass
 * --require-amx on a Sapphire Rapids build and host to reject fallback. */
#include <stdio.h>
#include <stdlib.h>
#include "../compat.h"
#include "../idot.h"
#define XF_Q36_AMX 1
#include "../expert_ffn.h"

enum { H = 128, F = 192, K = 3, MAX_S = 81, E = 3, N = H * F };
static unsigned seed = 0x1234;
static unsigned rnd(void) { seed = seed * 1664525u + 1013904223u; return seed >> 8; }

static int run_cases(void) {
    static uint8_t weights[E][3 * N / 2];
    static float scales[E][3 * N / 64];
    static XfExpert ex[E];
    static const XfExpert *exp[MAX_S * K];
    static float x[MAX_S * H], val[MAX_S * K];
    static float baseline[MAX_S * H + 2], candidate[MAX_S * H + 2];
    static int idx[MAX_S * K];
    for (int e = 0; e < E; e++) {
        for (int i = 0; i < 3 * N / 2; i++) weights[e][i] = (uint8_t)rnd();
        for (int i = 0; i < 3 * N / 64; i++) scales[e][i] = (float)(rnd() % 101) / 8192.f;
        ex[e] = (XfExpert){weights[e], weights[e] + N / 2, weights[e] + N,
                           scales[e], scales[e] + N / 64, scales[e] + N / 32};
    }
    for (int s = 0; s < MAX_S; s++) {
        for (int d = 0; d < H; d++)
            x[s * H + d] = s ? ((int)(rnd() % 511) - 255) * ((d & 32) ? .015625f : .000244140625f) : 0.f;
        for (int k = 0; k < K; k++) {
            const int i = s * K + k, e = (s + k) % E;
            const int live = e == 0 || (e == 1 ? s % 2 == 0 : s % 17 == 0);
            idx[i] = live ? e : -1;
            exp[i] = live ? &ex[e] : NULL;
            val[i] = (float)(rnd() % 101) / 128.f;
        }
    }
    void *scratch = malloc(xf_moe_scratch_bytes(MAX_S, K, H, F));
    if (!scratch) return 1;
    const int sizes[] = {1, 2, 7, 8, 15, 16, 17, 33, 64, 65, MAX_S};
#ifdef XF16_ON
    const int mode = XF_MODE_A32;
#else
    const int mode = 1;
#endif
    int fail = 0;
    for (size_t t = 0; t < sizeof sizes / sizeof *sizes; t++) {
        const int S = sizes[t];
        for (int i = 0; i < S * H + 2; i++) baseline[i] = candidate[i] = .125f;
        const unsigned long long before = xf_amx_batches();
        if (setenv("Q36_EXPERT_AMX", "0", 1)) { fail = 1; break; }
        xf_moe_add(baseline + 1, x, S, K, H, F, idx, val, exp, mode, scratch);
        if (xf_amx_batches() != before) { fail = 1; break; }
        if (setenv("Q36_EXPERT_AMX", "1", 1)) { fail = 1; break; }
        memset(scratch, 0xFF, xf_moe_scratch_bytes(MAX_S, K, H, F));
        xf_moe_add(candidate + 1, x, S, K, H, F, idx, val, exp, mode, scratch);
        int expected = 0;
#ifdef XF_AMX_A32
        const int threshold = xf_amx_min_rows();
        const int counts[E] = {S, (S + 1) / 2, (S + 16) / 17};
        for (int e = 0; threshold && e < E; e++)
            for (int m = counts[e]; m > 0; m -= 64)
                expected += (m > 64 ? 64 : m) >= threshold;
#endif
        if (xf_amx_batches() - before != (unsigned)expected || candidate[0] != .125f || candidate[S * H + 1] != .125f) {
            fprintf(stderr, "S=%d batches %llu expected %d or guard mismatch\n", S, xf_amx_batches() - before, expected);
            fail = 1; break;
        }
        for (int i = 1; i <= S * H; i++) {
            if (!isfinite(candidate[i]) || memcmp(&candidate[i], &baseline[i], sizeof(float))) {
                fprintf(stderr, "S=%d output %d mismatch %a vs %a\n", S, i-1, candidate[i], baseline[i]);
                fail = 1; break;
            }
        }
        if (fail) break;
    }
    free(scratch);
    return fail;
}

int main(int argc, char **argv) {
#ifdef _OPENMP
    if (omp_get_max_threads() > 4) omp_set_num_threads(4);
#endif
    const int require = argc == 2 && !strcmp(argv[1], "--require-amx");
    if (argc != 1 && !require) return 2;
    if (run_cases()) return 1;
    if (require && !xf_amx_batches()) {
        fprintf(stderr, "AMX was requested but no eligible batch used tiles\n");
        return 1;
    }
    printf("Qwen3.6 expert FFN: bit-exact, AMX batches %llu\n", xf_amx_batches());
    return 0;
}
