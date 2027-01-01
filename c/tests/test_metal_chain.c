/* tests/test_metal_chain.c -- the Vulkan chain's ops on Metal (vk_metal.c, metal/chain.metal) against the CPU
 * references of tests/test_vk_chain.c: its cases for the ops vk_metal.c runs (element-wise, norms, RoPE, attention
 * with its windows, rings, sinks and float16 caches, Gated DeltaNet, QSA, PLE, region copies, Inkling's and
 * Inkling-2's), through the calls an engine makes, plus the transfers, the products on a GGUF's blocks and the
 * routed-expert tier's expert batch (vk_metal_tier.c).
 * make -C c metal-chain-check METAL=1. */
#define main vk_chain_main
#include "test_vk_chain.c"
#undef main
#include "../vk_metal_int.h"
/* The cache fields common to the three engines. */
typedef struct { int eid; } Slot;
typedef struct { Slot *slots; int n, cap, borrowed; } LCache;
#include "../metal_experts.h"
#include "../qwen36_gpu.h"   /* q36_gpu_completes: a device that never finishes its work */

/* transfers in the frame's order: a write after a copy that read the place leaves the copy what it read */
static void mc_transfers(void) {
    const size_t n = 1000;
    float *a = fvec(n, 1.f), *b = fvec(n, 1.f), out[1000];
    VkcBuf *A = vkc_buf(n * 4, VKC_DEV), *B = vkc_buf(n * 4, VKC_DEV);
    vkc_begin();
    int ok = vkc_write(A, 10, a, 500 * 4) && vkc_copy(B, 100, A, 10, 500) && vkc_zero(B, 120, 7) &&
             vkc_write(A, 10, b, 4) && vkc_submit(0) && vkc_read(B, 0, out, n * 4);
    int same = ok;
    for (int i = 0; same && i < 500; i++) if (out[100 + i] != (i >= 20 && i < 27 ? 0.f : a[i])) same = 0;
    float first = 0;
    ok = ok && vkc_read(A, 10, &first, 4);
    CHECK(ok && same && first == b[0], "vkc_write, vkc_copy, vkc_zero, vkc_read in the frame's order: %s",
          !ok ? "refused" : !same ? "wrong bytes" : "the last write lost");
    vkc_free(A); vkc_free(B); free(a); free(b);
}

/* y = x W^T on float weights and on Q8_0 blocks (an f16 scale and 32 int8), at offsets */
static void mc_matmul(int fmt, int S, int I, int O, int xo, int yo) {
    float *x = fvec((size_t)S * I + xo, 1.f), *wf = fvec((size_t)I * O, 1.f);
    double *wd = malloc((size_t)I * O * sizeof(double));
    uint8_t *q = NULL;
    const void *w = wf;
    if (fmt == 108) {
        q = malloc((size_t)O * (I / 32) * 34);
        for (int o = 0; o < O; o++) for (int b = 0; b < I / 32; b++) {
            uint8_t *blk = q + ((size_t)o * (I / 32) + b) * 34;
            _Float16 d = (_Float16)(0.01f + 0.01f * (frnd() + 1.0f));
            memcpy(blk, &d, 2);
            for (int k = 0; k < 32; k++) {
                int8_t v = (int8_t)(frnd() * 127.0f);
                blk[2 + k] = (uint8_t)v;
                wd[(size_t)o * I + b * 32 + k] = (double)(float)d * v;
            }
        }
        w = q;
    } else for (size_t i = 0; i < (size_t)I * O; i++) wd[i] = wf[i];
    ColiVkTensor *t = NULL;
    int ok = coli_vk_tensor_ensure(&t, w, NULL, fmt, I, O, 0);
    VkcBuf *X = up(x, (size_t)S * I + xo), *Y = vkc_buf(((size_t)S * O + yo) * 4, VKC_DEV);
    vkc_begin();
    ok = ok && vkc_matmul(t, X, (size_t)xo, Y, (size_t)yo, S) && vkc_submit(1);
    float *ref = malloc((size_t)S * O * sizeof(float)), *got = ok ? down(Y, (size_t)yo, (size_t)S * O) : NULL;
    for (int s = 0; s < S; s++) for (int o = 0; o < O; o++) {
        double a = 0;
        for (int i = 0; i < I; i++) a += wd[(size_t)o * I + i] * x[xo + (size_t)s * I + i];
        ref[(size_t)s * O + o] = (float)a;
    }
    double e = got ? relerr(got, ref, (size_t)S * O, 1e-3) : 1;
    CHECK(ok && e < 2e-5, "vkc_matmul fmt %d S %d I %d O %d at %d/%d: %s, err %.2e", fmt, S, I, O, xo, yo,
          ok ? "ran" : "refused", e);
    coli_vk_tensor_free(t); vkc_free(X); vkc_free(Y);
    free(x); free(wf); free(wd); free(q); free(ref); free(got);
}

/* the tier's expert batch (vk_metal_tier.c): ne experts in the tier's pool, filled in place as vk_tier.c fills them,
 * the rows of all of them in one batch (1, 2 or 3 rows each), gate and up, the activation, down, and the rows back in
 * the order given, against a double-precision reference. A GGUF's blocks with SwiGLU and no clamp take the fused
 * kernels (groups of 8 experts), the others an expert at a time. */
static double xb_act(int act, float limit, double g, double u) {
    if (act == COLI_VK_ACT_SITU) {
        const double a = 2.5, b = 3.0;
        return a * tanh(g / a) * (1.0 / (1.0 + exp(-g))) * (b * tanh(u / b));
    }
    if (limit > 0) { if (g > limit) g = limit; if (u > limit) u = limit; if (u < -limit) u = -limit; }
    return g / (1.0 + exp(-g)) * u;
}
/* an O x I matrix in the tier's pool in fmt (10 f32, 108 Q8_0), its dequantized values into wd */
static ColiVkTensor *xb_tensor(int fmt, int I, int O, double *wd) {
    ColiVkTensor *t = NULL; uint8_t *rows; size_t stride; float *sc;
    if (!coli_vk_tier_tensor_pad(0, &t, fmt, I, O, 0, 0, 0, &rows, &stride, &sc)) return NULL;
    for (int o = 0; o < O; o++) {
        uint8_t *r = rows + (size_t)o * stride;
        if (fmt == 10) for (int i = 0; i < I; i++) { float v = 0.2f * frnd(); memcpy(r + 4 * i, &v, 4); wd[(size_t)o * I + i] = v; }
        else for (int b = 0; b < I / 32; b++) {
            uint8_t *blk = r + (size_t)b * 34;
            _Float16 d = (_Float16)(0.002f + 0.002f * (frnd() + 1.0f));
            memcpy(blk, &d, 2);
            for (int k = 0; k < 32; k++) {
                int8_t v = (int8_t)(frnd() * 127.0f);
                blk[2 + k] = (uint8_t)v;
                wd[(size_t)o * I + b * 32 + k] = (double)(float)d * v;
            }
        }
    }
    return coli_vk_tensor_commit(&t, 1) ? t : NULL;
}
/* Two different routes through the same three Q8_0 slots. Compare the chain's result against
 * the tier's expert batch joined on the CPU, including a nonzero layer and router-id offset. */
static void mc_resident_moe(ColiVkExpert **ex, const float *x, int D, int I, int act, float limit) {
    enum { E = 3, K = 2, S = 2, OFFSET = 16 };
    int rows[E] = {S, S, S};
    /* Inkling folds its gate/up scale into x on the host path. Compare two
     * scaled slots and an unscaled one against the indirect table. */
    float gu[E] = {1.f, 1.f, 1.f}, sd[E] = {1.f, 1.f, 1.f};
    if (act == COLI_VK_ACT_SITU) {
        gu[0] = .5f; gu[1] = 2.f;
        sd[0] = 2.f; sd[1] = .25f;
    }
    float *scaled = malloc((size_t)E * S * D * sizeof(float));
    const float *xr[E * S], *yr[E * S];
    for (int i = 0; i < E * S; i++) {
        xr[i] = scaled + i * D;
        for (int j = 0; j < D; j++) scaled[i * D + j] = x[(i % S) * D + j] * gu[i / S];
    }
    int ok = coli_vk_xb_issue(ex, rows, E, xr) && coli_vk_xb_join(yr, NULL);
    free(scaled);
    const float logits[S * E] = {1, 0, 2, 0, 2, 1};
    const int picks[S * K] = {2, 0, 1, 2};
    float *ref = calloc((size_t)S * D, sizeof(float));
    float first = 1.f / (1.f + expf(-1.f));
    for (int s = 0; ok && s < S; s++) {
        const float *a = yr[picks[s * K] * S + s], *b = yr[picks[s * K + 1] * S + s];
        for (int i = 0; i < D; i++)
            ref[s * D + i] = first * a[i] * sd[picks[s * K]] + (1.f - first) * b[i] * sd[picks[s * K + 1]];
    }
    uint32_t entries[2 * E * COLI_VK_XB_ENTRY] = {0};
    for (int i = 0; i < E && ok; i++) {
        uint32_t *entry = entries + (E + i) * COLI_VK_XB_ENTRY;
        ok = coli_vk_xb_expert_entry(ex[i], entry);
        if (gu[i] != 1.f) memcpy(entry + 19, &gu[i], sizeof(float));
        if (sd[i] != 1.f) memcpy(entry + 20, &sd[i], sizeof(float));
    }
    VkcBuf *table = vkc_buf(sizeof entries, VKC_DEV), *lg = up(logits, S * E), *input = up(x, S * D);
    VkcBuf *ids = vkc_buf((OFFSET + S * K) * sizeof(int), VKC_DOWN), *weights = vkc_buf(S * K * 4, VKC_DEV);
    VkcBuf *hid = vkc_buf(S * K * (I + D) * 4, VKC_DEV), *y = vkc_buf(S * D * 4, VKC_DOWN);
    VkcRoute route = {.S = S, .E = E, .K = K, .l_row = E, .i_off = OFFSET, .i_row = K, .w_row = K,
                      .norm = 1, .temp = 1.f, .scale = 1.f};
    VkcMoe moe = {.act = act, .limit = limit, .a = 2.5f, .b = 3.f, .S = S, .E = E, .K = K, .D = D, .I = I, .t_off = E, .x_row = D, .i_off = OFFSET,
                  .i_row = K, .w_row = K, .y_row = D, .blocks = 1, .gfmt = 108, .dfmt = 108};
    VkcStats before, after;
    vkc_stats(&before);
    ok = ok && vkc_begin() && vkc_write(table, 0, entries, sizeof entries) &&
         vkc_route(lg, NULL, ids, weights, &route) && vkc_moe(input, ids, weights, table, hid, y, &moe);
    ok = vkc_submit(1) && ok;
    vkc_stats(&after);
    float *got = vkc_ptr(y);
    double err = ok ? relerr(got, ref, S * D, 1e-3) : 1;
    CHECK(ok && !bad(got, S * D) && err < 1e-4 && !memcmp((int *)vkc_ptr(ids) + OFFSET, picks, sizeof picks) &&
          after.waits == before.waits + 1, "resident GGUF MoE: err %.2e, %llu waits", err, after.waits - before.waits);
    vkc_free(table); vkc_free(lg); vkc_free(input); vkc_free(ids); vkc_free(weights); vkc_free(hid); vkc_free(y);
    free(ref);
}

static void mc_xb(int fmt, int act, float limit, int NE) {
    enum { D = 256, I = 128, NEMAX = 12 };
    int rows[NEMAX], R = 0;
    for (int e = 0; e < NE; e++) { rows[e] = 1 + e % 3; R += rows[e]; }
    int ok = NE <= NEMAX && coli_vk_xb_init(D, I, act, limit, 2.5f, 3.f);
    double *wg = malloc((size_t)NE * I * D * sizeof(double)), *wu = malloc((size_t)NE * I * D * sizeof(double)),
           *wdn = malloc((size_t)NE * D * I * sizeof(double));
    ColiVkExpert *ex[NEMAX] = {0};
    for (int e = 0; ok && e < NE; e++) {
        ColiVkTensor *g = xb_tensor(fmt, D, I, wg + (size_t)e * I * D), *u = xb_tensor(fmt, D, I, wu + (size_t)e * I * D),
                     *d = xb_tensor(fmt, I, D, wdn + (size_t)e * D * I);
        ex[e] = g && u && d ? coli_vk_xb_expert(g, u, d) : NULL;
        ok = ex[e] != NULL;
    }
    float *x = fvec((size_t)R * D, 1.f);
    const float *xr[3 * NEMAX], *yr[3 * NEMAX];
    for (int j = 0; j < R; j++) xr[j] = x + (size_t)j * D;
    ok = ok && coli_vk_xb_issue_w(ex, rows, NE, xr, NULL);
    double ms = 0;
    ok = ok && coli_vk_xb_join(yr, &ms);
    float *got = malloc((size_t)R * D * sizeof(float)), *ref = malloc((size_t)R * D * sizeof(float));
    for (int e = 0, j = 0; e < NE; e++) for (int r = 0; r < rows[e]; r++, j++) {
        double h[I];
        for (int f = 0; f < I; f++) {
            double gs = 0, us = 0;
            for (int i = 0; i < D; i++) { gs += wg[((size_t)e * I + f) * D + i] * xr[j][i]; us += wu[((size_t)e * I + f) * D + i] * xr[j][i]; }
            h[f] = xb_act(act, limit, gs, us);
        }
        for (int o = 0; o < D; o++) {
            double s = 0;
            for (int f = 0; f < I; f++) s += wdn[((size_t)e * D + o) * I + f] * h[f];
            ref[(size_t)j * D + o] = (float)s;
            got[(size_t)j * D + o] = ok ? yr[j][o] : 0.f;
        }
    }
    double err = ok ? relerr(got, ref, (size_t)R * D, 1e-3) : 1;
    CHECK(ok && err < 1e-4, "the tier's expert batch, fmt %d, act %d, limit %.1f, %d experts: %s, err %.2e", fmt, act,
          limit, NE, ok ? "ran" : "refused", err);
    if (ok && fmt == 108 && NE == 3 && limit == 0) {
        /* The device retains its packed output until the next dense fence.
         * Interleave two host ranks and permute the device ranks. */
        int map[] = {2, -1, 0, -1, 1};
        float weights[] = {0.36f, 0.08f, 0.04f, 0.2f, 0.32f}, expected[D], mixed[D];
        VkcBuf *dest = vkc_buf(sizeof mixed, VKC_DOWN);
        for (int i = 0; i < D; i++) {
            expected[i] = 0;
            for (int k = 0; k < 5; k++) {
                float value = map[k] < 0 ? xr[k][i] : yr[map[k]][i];
                expected[i] = fmaf(weights[k], value, expected[i]);
            }
        }
        int issued = dest && coli_vk_xb_issue(ex, rows, NE, xr);
        int ran = issued && vkm_xb_mix(dest, map, weights, x, 5) && vkc_begin() &&
                  vkc_submit(1) && vkc_read(dest, 0, mixed, sizeof mixed);
        if (ran) vkm_xb_retire();
        else if (issued) coli_vk_xb_join(NULL, NULL);
        CHECK(ran && !memcmp(mixed, expected, sizeof mixed) && !coli_vk_xb_busy_dev(0),
              "deferred host and device expert reduction in routing order");
        vkc_free(dest);
    }
    if (ok && fmt == 108 && NE == 3) {
        if (vkc_moe_ready()) mc_resident_moe(ex, x, D, I, act, limit);
        else puts("SKIPPED: resident GGUF MoE unavailable or disabled");
    }
    for (int e = 0; e < NE; e++) coli_vk_xb_expert_free(ex[e]);
    free(wg); free(wu); free(wdn); free(x); free(got); free(ref);
}

/* A rank is ready after every tensor has landed. Each miss writes to
 * private storage, the computation must run once per rank on the caller. */
typedef struct {
    int parts[METAL_EXPERT_MAX][3], seen[METAL_EXPERT_MAX], count, errors, split;
    pthread_t caller;
} McReads;

static void mc_read(void *ctx, int rank, int part) {
    McReads *r = ctx;
    r->parts[rank][part] = rank + part + 1;
}
static void mc_compute(void *ctx, int rank) {
    McReads *r = ctx;
    if (!pthread_equal(r->caller, pthread_self()) || r->seen[rank]++) r->errors++;
    if ((rank % 4 == 0) != (r->count++ < METAL_EXPERT_MAX / 4)) r->errors++;
    for (int j = 0; j < r->split; j++)
        if (r->parts[rank][j] != rank + j + 1) r->errors++;
}
static void mc_schedule(void) {
    for (int split = 1; split <= 3; split += 2) {
        McReads r = {.caller = pthread_self(), .split = split};
        MetalExperts work = {.read_ctx = &r, .ctx = &r, .read = mc_read, .compute = mc_compute};
        for (int rank = 0; rank < METAL_EXPERT_MAX; rank++) {
            int cached = rank % 4 == 0;
            metal_expert_rank(&work, rank, cached);
            if (cached) for (int j = 0; j < split; j++) mc_read(&r, rank, j);
        }
        metal_experts_run(&work, split);
        CHECK(!r.errors && r.count == METAL_EXPERT_MAX, "progressive execution with %d reads per expert", split);
    }
    CHECK(metal_stats.parallel_steps == 2 && metal_stats.parallel_loads == 2 * (METAL_EXPERT_MAX * 3 / 4),
          "split reads count one load per missed expert");
}

/* One borrowed slot fills, another stays empty, a third is rejected. */
static void mc_cache(void) {
    LCache c = {.slots = calloc(1, sizeof(Slot)), .n = 1, .cap = 1};
    int index[] = {0, 1, -1, -1};
    CHECK(metal_cache_reserve(&c, 7, 3, 0, 4) == 3 && c.cap == 1, "reserve without publishing");
    metal_cache_append(&c)->eid = 1;
    c.n++;
    metal_cache_append(&c);
    CHECK(c.cap == 3 && c.borrowed == 2 && !metal_cache_reserve(&c, 7, 3, 0, 4), "no double loan");
    metal_cache_hit(&c, 0);
    metal_cache_hit(&c, 1);
    metal_cache_return(&c, index);
    metal_cache_return(&c, index);
    CHECK(c.n == 1 && c.cap == 1 && !c.borrowed && index[0] == 0 && index[1] == -1, "return only loans");
    CHECK(metal_stats.loans == 2 && metal_stats.returns == 2 && metal_stats.loan_hits == 1, "loan counts");
    CHECK(metal_cache_reserve(&c, 7, 3, 1, 9) == 2 && metal_cache_reserve(&c, 7, 3, 2, 2) == 1 &&
          !metal_cache_reserve(&c, 2, 3, 2, 9), "distribute by layer and cap by expert count");
    free(c.slots);
}

int main(void) {
    mc_schedule();
    mc_cache();
    /* GitHub's Apple Silicon runners: an Apple Paravirtual device whose command buffers never complete (as
     * test_qwen36_kernels.c and test_backend_metal.mm find), so only the build is checked there */
    const char *device = q36_gpu_default_device_name();
    if (!*device) { puts("SKIPPED: no Metal device"); return 0; }
    if (!q36_gpu_completes(5.0)) { printf("SKIPPED: %s: the chain builds, but the device does not finish work, so none runs here\n", device); return 0; }
    if (!coli_vk_init(NULL) || !vkc_init()) { printf("FAIL: no Metal device for the chain\n"); return 1; }
    mc_transfers();
    test_copy_regions(3, 4, 32, 64, 0, 1, 0); test_copy_regions(100, 4, 32, 256, 7, 1, 0);
    test_copy_regions_h();
    test_ew(); test_ew_gate();
    test_norm(VKC_NORM_ADD1, 0); test_norm(0, 0); test_norm(VKC_NORM_ADD1, 1);
    test_rope();
    printf("element-wise, norms, rope done (%d failed)\n", fails);
    test_attn(1, 0, 16, 0); test_attn(1, 140, 32, 0); test_attn(5, 200, 64, 0); test_attn(6, 9, 256, 1); test_attn(130, 3, 24, 0);
    test_attn_hk(16, 0, 16, 2, 256, 0); test_attn_hk(37, 200, 16, 2, 256, 0); test_attn_hk(21, 70, 16, 1, 128, 0);
    test_attn_win(40, 0, 32, 4, 128, 128, 16, 0, 1, 0); test_attn_win(90, 900, 32, 4, 128, 128, 129, 230, 1, 0);
    test_attn_win(5, 0, 4, 2, 48, 32, 8, 0, 1, 1); test_attn_win(1, 30, 4, 4, 48, 32, 8, 8, 1, 1);
    test_attn_win(3, 40, 4, 2, 48, 32, 8, 10, 0, 1); test_attn_win(130, 3, 4, 2, 24, 40, 16, 0, 0, 0);
    test_attn_kvh(2, 50, 16, 2, 256, 256, 0, 0, 0); test_attn_kvh(70, 33, 16, 2, 256, 256, 0, 0, 0);
    test_attn_kvh(40, 300, 32, 4, 128, 128, 129, 0, 1);
    printf("attention done (%d failed)\n", fails);
    for (int o = 0; o < 2; o++) { test_dnconv(o, 5, 2); test_dnconv(o, 12, 1); test_dnconv(o, 37, 30); }
    test_lfm3conv(5, 2); test_lfm3conv(37, 30);
    test_dnrec(8, 8, 8, 4, 0); test_dnrec(4, 4, 4, 2, 1); test_dnrec(128, 128, 4, 2, 0); test_dnrec(32, 100, 6, 3, 1);
    test_dnrec_rows(128, 128, 4, 2, 0, 37, 2, 20); test_dnrec_rows(32, 100, 6, 3, 1, 9, 1, 8);
    printf("deltanet done (%d failed)\n", fails);
    test_qsa();
    test_ple();
    printf("qsa, ple done (%d failed)\n", fails);
    /* Inkling's: the short convolution, the attention with its bias bank (mode 0, the tiles, the split decode, the
     * rings in float16), Inkling-2's sinks, mix, clip and dynamic convolution */
    test_sconv(37, 4); test_sconv(6144, 4); test_sconv(9, 1); test_sconv(5, 9);
    test_relattn(1, 0, 0, 64, 16, 4, 32); test_relattn(5, 200, 0, 300, 32, 16, 64); test_relattn(1, 40, 16, 16, 32, 4, 16);
    test_relattn(20, 30, 16, 16, 16, 4, 16); test_relattn(130, 3, 0, 200, 24, 4, 200);
    test_relattn(3, 513, 512, 512, 128, 16, 512); test_relattn(2, 9, 0, 64, 256, 64, 8);
    test_relattn_s(1, 0, 0, 64, 16, 4, 32, 1); test_relattn_s(1, 40, 16, 16, 32, 4, 16, 1);
    test_relattn_s(130, 3, 0, 200, 24, 4, 200, 1); test_relattn_s(3, 513, 512, 512, 128, 16, 512, 1);
    test_relattn_tiles();
    test_ink2_mix(1, 64, 0); test_ink2_mix(3, 4608, 8); test_ink2_mix(2, 300, 15);
    test_ink2_clip(3, 4, 128, 1, 2.f); test_ink2_clip(2, 2, 16, 0, 0.5f); test_ink2_clip(1, 48, 300, 1, 22.6f);
    test_ink2_dconv(2, 16, 4, 3, 1); test_ink2_dconv(8, 128, 4, 1, 1); test_ink2_dconv(1, 8, 9, 5, 4);
    test_ink2_dconv(3, 4, 1, 2, 2);
    printf("inkling done (%d failed)\n", fails);
    /* multi-head latent attention (GLM-5.3, GLM-5.2, Kimi K3, DeepSeek): the per-head matmuls in every format the Metal
     * tensors hold (not int3-g64 or MXFP4 rows), the row ops, then test_vk_chain.c's layer cases that use them */
    if (!vkc_mla_ready()) { fails++; printf("FAIL: the MLA kernels did not load\n"); }
    else {
        int hf[7] = {1, 2, 4, 10, 11, 12, 13};
        for (int k = 0; k < 7; k++) { test_hgemv(hf[k], 0); test_hgemv(hf[k], 1); }
        test_mla_rows();
        /* H Q R V K q_lora D S pos kv_start style split list gate fq fkv fo */
        MlaCase cases[] = {
            {4, 24, 8, 32, 32, 64, 128, 1, 12, 0, 1, 0, 0, 0, 10, 10, 10},     /* colibri's tiny, decode */
            {4, 24, 8, 32, 32, 64, 128, 5, 7, 0, 1, 0, 0, 0, 10, 10, 10},      /* prefill rows after earlier ones */
            {4, 24, 8, 32, 32, 64, 128, 1, 70, 0, 1, 0, 1, 0, 10, 10, 10},     /* a selection list */
            {3, 16, 16, 20, 48, 0, 96, 3, 9, 0, 0, 1, 0, 1, 1, 1, 1},          /* no q latent, rotate-half, split, gate, int8 */
            {2, 64, 0, 64, 128, 64, 128, 4, 66, 0, 0, 1, 1, 0, 4, 4, 4},       /* NoPE, int4-g64, lists */
            {2, 32, 64, 16, 64, 128, 128, 1, 300, 5, 1, 0, 0, 0, 2, 2, 11},    /* a long context from kv_start, int4 rows, bf16 */
            {2, 192, 64, 256, 512, 128, 256, 2, 70, 0, 1, 0, 0, 0, 4, 4, 4},   /* GLM-5.2's heads */
            {4, 24, 8, 32, 32, 64, 128, 1, 400, 0, 1, 0, 1, 0, 10, 10, 10},    /* a selection list over 400 */
            {2, 192, 64, 256, 512, 128, 256, 3, 600, 7, 1, 0, 0, 0, 4, 4, 4},  /* GLM-5.2's heads, three rows after 600 */
            {4, 24, 8, 32, 32, 64, 128, 40, 30, 0, 1, 0, 0, 0, 10, 10, 10},    /* 40 rows after 30 */
        };
        for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) test_mla(cases[k]);
        printf("mla done (%d failed)\n", fails);
        /* the DSA indexers' selection (GLM-5.2, Kimi K3) and GLM-5.3's k-pooling, test_vk_chain.c's cases */
        test_dsa(1, 30, 2, 16, 8, 0, 0); test_dsa(4, 40, 4, 32, 16, 0, 0); test_dsa(3, 5, 2, 16, 64, 0, 0);
        test_dsa(2, 1500, 4, 32, 256, 0, 0); test_dsa(1, 3000, 8, 64, 512, 0, 1); test_dsa(3, 1100, 2, 16, 64, 0, 0);
        test_dsa(3, 5, 2, 16, 64, 1, 0); test_dsa(2, 700, 3, 64, 100, 0, 0); test_dsa(1, 9, 64, 64, 4, 0, 0);
        test_dsa(2, 900, 2, 16, 50, 0, 1);
        test_kpool(3, 20, 4, 16, 2, 8, 1); test_kpool(2, 9, 1, 16, 4, 8, 1); test_kpool(4, 300, 4, 64, 4, 64, 1);
        test_kpool(1, 2, 4, 16, 2, 4, 0); test_kpool(2, 30, 16, 16, 2, 6, 1); test_kpool(2, 1000, 4, 32, 4, 128, 1);
        printf("dsa done (%d failed)\n", fails);
    }
    /* Kimi Delta Attention (GLM-5.3, Kimi K3) and the manifold-constrained hyper-connections (GLM-5.3, DeepSeek V4) */
    if (!vkc_kda_ready() || !vkc_mhc_ready()) { fails++; printf("FAIL: the KDA or mHC kernels did not load\n"); }
    else {
        test_kda(3, 16, 4, 1.f); test_kda(2, 32, 4, 1.f); test_kda(4, 128, 3, 1.f); test_kda(1, 64, 2, 1.f);
        test_kda(2, 16, 4, 0.002f);
        test_mhc(2, 64, 3); test_mhc(4, 96, 20); test_mhc(3, 40, 1);
        test_kda_k3(2, 16, 4, 1.f); test_kda_k3(3, 32, 4, 1.f); test_kda_k3(2, 128, 4, 1.f); test_kda_k3(1, 64, 2, 1.f);
        test_kda_k3(2, 16, 4, 0.002f);
        test_kda_rows(2, 128, 37, 0); test_kda_rows(3, 64, 9, 0); test_kda_rows(2, 128, 40, VKC_KDA_EXP_A | VKC_KDA_K3);
        test_kda_rows(1, 32, 17, VKC_KDA_K3);
        printf("kda, mhc done (%d failed)\n", fails);
    }
    if (!vkc_ares_ready()) { fails++; printf("FAIL: the AttnRes kernel did not load\n"); }
    else {
        test_ares(1, 128, 0); test_ares(3, 128, 1); test_ares(5, 300, 4); test_ares(2, 7168, 8); test_ares(4, 96, 15);
        test_situ(1.f, 1.f); test_situ(4.f, 25.f);
        printf("ares done (%d failed)\n", fails);
    }
    /* DeepSeek V4.1 Flash's and V4's attention ops (chain_dsv4.comp), test_vk_chain.c's cases (not the tiled indexer's,
     * which Metal has not: mode 10 takes those scores) */
    if (!vkc_dsv4_ready()) { fails++; printf("FAIL: the DeepSeek V4 kernel did not load\n"); }
    else {
        test_ds_attn(1, 4, 64, 8, 5, 13, 0); test_ds_attn(3, 2, 512, 128, 40, 300, 0); test_ds_attn(2, 3, 100, 6, 9, 20, 0);
        test_ds_attn(2, 2, 64, 8, 12, 2900, 0); test_ds_attn(3, 4, 64, 8, 5, 13, 1);
        test_ds_attn(40, 64, 512, 128, 700, 640, 0); test_ds_attn(9, 70, 128, 8, 90, 200, 0);
        test_ds_attn(12, 8, 64, 8, 40, 2900, 0); test_ds_attn(40, 64, 512, 128, 700, 640, 1);
        test_ds_rope(0); test_ds_rope(1);
        test_ds_compress(2, 0, 0); test_ds_compress(1, 0, 0); test_ds_compress(4, 0, 0); test_ds_compress(4, 1, 1);
        test_ds_compress(3, 0, 1);
        test_ds_index(1, 30, 1, 4, 32, 4, 2, 2, 0); test_ds_index(5, 40, 2, 4, 32, 4, 2, 2, 0); test_ds_index(3, 0, 1, 2, 16, 8, 2, 3, 0);
        test_ds_index(2, 900, 1, 3, 64, 100, 4, 8, 0); test_ds_index(4, 300, 4, 16, 64, 16, 1, 3, 1); test_ds_index(3, 1, 2, 2, 16, 4, 2, 1, 0);
        test_ds_engram(1, 4, 128); test_ds_engram(3, 2, 300);
        test_ds_index(3, 37, 4, 64, 128, 16, 2, 2, 1); test_ds_index(2, 60, 4, 96, 64, 8, 2, 2, 0);
        test_ds_index(2, 600, 4, 64, 128, 16, 2, 2, 1); test_ds_index(1, 2000, 4, 96, 64, 64, 4, 4, 0);
        test_ds_index(3, 500, 2, 16, 64, 32, 2, 3, 0);
        for (int in = 0; in < 2; in++) {
            test_ds_round(VKC_DS_BF16, 6, 2, 50, 0, 0, in); test_ds_round(VKC_DS_BF16, 300, 1, 1000, 0, 0, in);
            test_ds_round(VKC_DS_E4M3, 6, 2, 300, 128, 0, in); test_ds_round(VKC_DS_E4M3, 9, 3, 448, 64, 1, in);
            test_ds_round(VKC_DS_E4M3, 40, 1, 4096, 128, 0, in); test_ds_round(VKC_DS_E4M3, 5, 1, 70, 256, 1, in);
            test_ds_round(VKC_DS_E2M1, 6, 2, 128, 32, 1, in); test_ds_round(VKC_DS_E2M1, 10, 5, 100, 32, 0, in);
            test_ds_round(VKC_DS_HADAMARD, 6, 2, 128, 0, 0, in); test_ds_round(VKC_DS_HADAMARD, 3, 1, 4096, 0, 0, in);
            test_ds_round(VKC_DS_HADAMARD, 4, 4, 32, 0, 0, in); test_ds_round(VKC_DS_HADAMARD, 2, 1, 1, 0, 0, in);
        }
        test_ds_swiglu(5000, 10.0f); test_ds_swiglu(3000, 0.0f);
        printf("dsv4 done (%d failed)\n", fails);
    }
    /* full attention (Qwen-Image's blocks) */
    {
        test_attn_full(5, 9, 2, 32); test_attn_full(64, 64, 1, 128); test_attn_full(130, 200, 3, 128);
        test_attn_full(70, 129, 2, 64); test_attn_full(1, 300, 4, 128);
        printf("attn_full done (%d failed)\n", fails);
    }
    /* the router's pick (Hy4-Flash's routes, every MoE engine's kind) */
    if (!vkc_route_ready()) { fails++; printf("FAIL: the route kernel did not load\n"); }
    else {
        test_route("olmoe softmax", 5, 64, 8, 0, 0, 1, 1, 0, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 softmax, norm", 7, 256, 8, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 group-limited", 3, 128, 8, 0, 0, 8, 4, 1, 1.f, 1.f, 0.f, 0);
        test_route("qwen36 gate bias in the logits", 3, 128, 8, 0, 2, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("glm53 sigmoid, bias, scale", 4, 256, 8, 1, 1, 1, 1, 1, 1.f, 2.5f, 0.f, 0);
        test_route("kimi sigmoid top-16 of 896", 3, 896, 16, 1, 1, 1, 1, 1, 1.f, 2.827f, 0.f, 0);
        test_route("deepseek sqrt(softplus)", 5, 256, 6, 2, 1, 1, 1, 2, 1.3f, 1.5f, 1e-20f, 0);
        test_route("deepseek K = 1 (no norm)", 2, 256, 1, 2, 1, 1, 1, 2, 1.f, 1.5f, 1e-20f, 0);
        test_route("1024 experts, top-32", 2, 1024, 32, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 0);
        test_route("896 experts, top-32, bias", 3, 896, 32, 1, 1, 1, 1, 1, 1.f, 2.5f, 0.f, 0);
        test_route("fewer kept experts than K", 2, 64, 32, 0, 0, 8, 2, 1, 1.f, 1.f, 0.f, 0);
        test_route("ties: the lower expert", 2, 64, 4, 0, 0, 1, 1, 1, 1.f, 1.f, 0.f, 1);
        printf("route done (%d failed)\n", fails);
    }
    mc_xb(10, COLI_VK_ACT_SWIGLU, 0.f, 3); mc_xb(108, COLI_VK_ACT_SWIGLU, 0.f, 3); mc_xb(108, COLI_VK_ACT_SWIGLU, 0.f, 11);
    mc_xb(108, COLI_VK_ACT_SWIGLU, 0.5f, 3); mc_xb(10, COLI_VK_ACT_SITU, 0.f, 3); mc_xb(108, COLI_VK_ACT_SITU, 0.f, 3);
    printf("expert batch done (%d failed)\n", fails);
    mc_matmul(10, 1, 192, 70, 0, 0); mc_matmul(10, 3, 128, 96, 64, 128); mc_matmul(10, 40, 256, 160, 0, 0);
    mc_matmul(10, 2, 64, 33, 3, 5);
    mc_matmul(108, 1, 256, 70, 0, 0); mc_matmul(108, 7, 512, 96, 64, 32); mc_matmul(108, 40, 1024, 128, 0, 0);
    { int fmts[5] = {1, 4, 7, 10, 11};   /* test_vk_chain.c's own cases of the per-row formats, MXFP4 (V4's experts) too */
      for (int k = 0; k < 5; k++) { test_matmul(fmts[k], 1, 192, 70, 0, 0); test_matmul(fmts[k], 3, 128, 96, 64, 128);
                                    test_matmul(fmts[k], 40, 256, 160, 0, 0); test_matmul(fmts[k], 2, 64, 33, 3, 5);
                                    test_matmul(fmts[k], 1, 100, 33, 0, 0); test_matmul(fmts[k], 2, 3072, 40, 0, 0); } }
    printf("%s: %d failed\n", fails ? "FAILED" : "PASSED", fails);
    vkc_shutdown();
    return fails != 0;
}
