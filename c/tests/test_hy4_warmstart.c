/* test_hy4_warmstart.c -- Unit tests for c/hy4_warmstart.h:
 *   1. .coli_usage save/load round-trip, header validation, legacy load, cold fallback
 *   2. Top-N hot-expert ranking accuracy + partial-history & cold round-robin fallback
 *   3. Parallel OpenMP warmstart wave partitioning (VRAM + RAM budgets, zero duplicates)
 *   4. CSR expert grouping (hy4_prefill_group_experts) exactness vs naive per-token
 *      routing on random B=64, E=512, K=16 batches (and edge cases)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../hy4_warmstart.h"

static int g_checks = 0;

#define CHECK(cond, msg) do {                                               \
    g_checks++;                                                             \
    if (!(cond)) {                                                          \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
        exit(1);                                                            \
    }                                                                       \
} while (0)

/* Deterministic xorshift64* PRNG for reproducible tests */
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *s) {
    return (float)((rng_next(s) >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

/* ---------------------------------------------------------------- Test 1 ---- */
static void test_usage_roundtrip_and_ranking(void) {
    const char *tmp_path = "test_hy4_usage_tmp.coli_usage";
    const char *leg_path = "test_hy4_usage_legacy.coli_usage";
    const char *bad_path = "test_hy4_usage_bad.coli_usage";

    remove(tmp_path);
    remove(leg_path);
    remove(bad_path);

    Hy4UsageTable u;
    CHECK(hy4_usage_init(&u, 6, 8) == 0, "usage_init");
    hy4_usage_set_layer_active(&u, 0, 0); /* layer 0 = dense */

    /* Missing file returns -1 and leaves cold table */
    CHECK(hy4_usage_load(&u, tmp_path) == -1, "load missing returns -1");
    CHECK(u.total_hits == 0 && u.loaded_from_file == 0, "still cold after missing load");

    /* Pure cold-start round-robin fallback (skipping dense layer 0) */
    Hy4ExpertPair cold[12];
    int n_cold = hy4_usage_top_hot(&u, cold, 12);
    CHECK(n_cold == 12, "cold top_hot returns 12");
    /* Expected: (1,0),(2,0),(3,0),(4,0),(5,0),(1,1),(2,1),(3,1),(4,1),(5,1),(1,2),(2,2) */
    for (int i = 0; i < 12; i++) {
        int exp_l = 1 + (i % 5);
        int exp_e = i / 5;
        CHECK(cold[i].layer == exp_l && cold[i].expert == exp_e && cold[i].hits == 0,
              "cold round-robin order");
    }

    /* Saving all-zero table produces 0-byte file */
    CHECK(hy4_usage_save(&u, tmp_path) == 0, "save empty table");
    {
        FILE *f = fopen(tmp_path, "rb");
        CHECK(f != NULL, "empty file exists");
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fclose(f);
        CHECK(sz == 0, "all-zero table writes 0-byte file");
    }

    /* Record hits (including dense layer 0 which must be ignored) */
    hy4_usage_note(&u, 0, 3); /* ignored: dense layer */
    CHECK(hy4_usage_get(&u, 0, 3) == 0, "dense layer ignored");

    for (int i = 0; i < 50; i++) hy4_usage_note(&u, 3, 7);
    for (int i = 0; i < 30; i++) hy4_usage_note(&u, 1, 2);
    for (int i = 0; i < 30; i++) hy4_usage_note(&u, 2, 1); /* tie with (1,2) */
    int batch_ids[4] = { 4, 4, 4, 5 };
    hy4_usage_note_batch(&u, 5, batch_ids, 4);

    /* Add a >UINT32_MAX count directly to verify 64-bit round-trip */
    uint64_t big = 5000000000ULL;
    u.counts[(size_t)4 * 8 + 6] += big;
    u.total_hits += big;

    /* Save (overwriting existing file -> tests atomic replace on Windows) */
    CHECK(hy4_usage_save(&u, tmp_path) == 0, "save populated table");

    /* Reload into fresh table */
    Hy4UsageTable u2;
    CHECK(hy4_usage_init(&u2, 6, 8) == 0, "usage_init u2");
    hy4_usage_set_layer_active(&u2, 0, 0);
    int64_t loaded = hy4_usage_load(&u2, tmp_path);
    CHECK(loaded == (int64_t)u.total_hits, "loaded total matches saved total");
    CHECK(u2.loaded_from_file == 1, "loaded_from_file set");
    CHECK(hy4_usage_get(&u2, 4, 6) == big, "64-bit count preserved");
    CHECK(hy4_usage_get(&u2, 3, 7) == 50, "(3,7) == 50");
    CHECK(hy4_usage_get(&u2, 1, 2) == 30, "(1,2) == 30");
    CHECK(hy4_usage_get(&u2, 2, 1) == 30, "(2,1) == 30");
    CHECK(hy4_usage_get(&u2, 5, 4) == 3,  "(5,4) == 3");
    CHECK(hy4_usage_get(&u2, 5, 5) == 1,  "(5,5) == 1");

    /* Ranking accuracy + partial-history round-robin fill (ask for 10, only 6 non-zero) */
    Hy4ExpertPair top[10];
    int n_top = hy4_usage_top_hot(&u2, top, 10);
    CHECK(n_top == 10, "top_hot returns 10");
    CHECK(top[0].layer == 4 && top[0].expert == 6 && top[0].hits == big, "rank 0");
    CHECK(top[1].layer == 3 && top[1].expert == 7 && top[1].hits == 50,  "rank 1");
    CHECK(top[2].layer == 1 && top[2].expert == 2 && top[2].hits == 30,  "rank 2 (tie layer 1)");
    CHECK(top[3].layer == 2 && top[3].expert == 1 && top[3].hits == 30,  "rank 3 (tie layer 2)");
    CHECK(top[4].layer == 5 && top[4].expert == 4 && top[4].hits == 3,   "rank 4");
    CHECK(top[5].layer == 5 && top[5].expert == 5 && top[5].hits == 1,   "rank 5");
    for (int i = 6; i < 10; i++) {
        CHECK(top[i].hits == 0 && top[i].layer >= 1, "fill slots have 0 hits & active layer");
        for (int j = 0; j < i; j++) {
            CHECK(!(top[i].layer == top[j].layer && top[i].expert == top[j].expert),
                  "no duplicates in partial-history fill");
        }
    }

    /* Dimension mismatch rejected */
    Hy4UsageTable u_wrong;
    CHECK(hy4_usage_init(&u_wrong, 4, 8) == 0, "init wrong dims");
    CHECK(hy4_usage_load(&u_wrong, tmp_path) == -1, "reject mismatched n_layers");
    hy4_usage_free(&u_wrong);

    /* Wrong engine_id rejected by default, accepted with ignore_engine_id=1 */
    {
        FILE *f = fopen(bad_path, "wb");
        CHECK(f != NULL, "create bad engine file");
        fprintf(f, "-1 6 8\n-2 1 12345\n2 3 99\n");
        fclose(f);
    }
    Hy4UsageTable u_eng;
    CHECK(hy4_usage_init(&u_eng, 6, 8) == 0, "init u_eng");
    CHECK(hy4_usage_load(&u_eng, bad_path) == -1, "reject wrong engine_id");
    CHECK(hy4_usage_load_ex(&u_eng, bad_path, 1) == 99, "override wrong engine_id");
    CHECK(hy4_usage_get(&u_eng, 2, 3) == 99, "override loaded count");
    hy4_usage_free(&u_eng);

    /* Legacy headerless file loads cleanly */
    {
        FILE *f = fopen(leg_path, "wb");
        CHECK(f != NULL, "create legacy file");
        fprintf(f, "1 0 17\n4 7 42\n");
        fclose(f);
    }
    Hy4UsageTable u_leg;
    CHECK(hy4_usage_init(&u_leg, 6, 8) == 0, "init u_leg");
    CHECK(hy4_usage_load(&u_leg, leg_path) == 59, "legacy file loaded");
    CHECK(hy4_usage_get(&u_leg, 1, 0) == 17 && hy4_usage_get(&u_leg, 4, 7) == 42,
          "legacy counts exact");
    hy4_usage_free(&u_leg);

    hy4_usage_free(&u);
    hy4_usage_free(&u2);
    remove(tmp_path);
    remove(leg_path);
    remove(bad_path);
    printf("  [PASS] test_usage_roundtrip_and_ranking\n");
}

/* ---------------------------------------------------------------- Test 2 ---- */
typedef struct {
    int n_layers;
    int n_experts;
    int *vram_seen;
    int *ram_seen;
    int fail_layer;
    int fail_expert;
} PreloadCtx;

static int test_preload_cb(void *vctx, int layer, int expert, int to_vram) {
    PreloadCtx *ctx = (PreloadCtx *)vctx;
    if (layer == ctx->fail_layer && expert == ctx->fail_expert) {
        return -1;
    }
    int idx = layer * ctx->n_experts + expert;
    if (to_vram) {
#ifdef _OPENMP
        #pragma omp atomic
#endif
        ctx->vram_seen[idx]++;
    } else {
#ifdef _OPENMP
        #pragma omp atomic
#endif
        ctx->ram_seen[idx]++;
    }
    return 0;
}

static void test_warmstart_parallel_waves(void) {
    const int L = 16, E = 64;
    const int vram_budget = 80;
    const int ram_budget = 160;
    uint64_t rng = 0x123456789ABCDEF0ULL;

    Hy4UsageTable u;
    CHECK(hy4_usage_init(&u, L, E) == 0, "warmstart usage_init");
    hy4_usage_set_layer_active(&u, 0, 0); /* dense layer 0 */

    /* Populate skewed heat distribution across layers 1..15 */
    for (int l = 1; l < L; l++) {
        for (int e = 0; e < E; e++) {
            uint64_t h = (rng_next(&rng) % 500) + 1;
            u.counts[(size_t)l * (size_t)E + (size_t)e] = h;
            u.total_hits += h;
        }
    }

    int *vram_seen = (int *)calloc((size_t)(L * E), sizeof(int));
    int *ram_seen  = (int *)calloc((size_t)(L * E), sizeof(int));
    CHECK(vram_seen && ram_seen, "alloc seen arrays");

    PreloadCtx ctx = { L, E, vram_seen, ram_seen, -1, -1 };
    Hy4WarmstartStats st;
    int loaded = hy4_warmstart_plan(&u, vram_budget, ram_budget, 24,
                                    test_preload_cb, &ctx, &st);
    CHECK(loaded == vram_budget + ram_budget, "warmstart total loaded");
    CHECK(st.vram_planned == vram_budget && st.vram_loaded == vram_budget, "vram count");
    CHECK(st.ram_planned  == ram_budget  && st.ram_loaded  == ram_budget,  "ram count");
    CHECK(st.failed == 0 && st.used_fallback == 0, "no failures, no fallback");

    /* Verify zero duplicates, dense layer untouched, and min(VRAM heat) >= max(RAM heat) */
    uint64_t min_vram_hits = UINT64_MAX;
    uint64_t max_ram_hits = 0;
    int v_cnt = 0, r_cnt = 0;
    for (int l = 0; l < L; l++) {
        for (int e = 0; e < E; e++) {
            int idx = l * E + e;
            int v = vram_seen[idx];
            int r = ram_seen[idx];
            if (l == 0) {
                CHECK(v == 0 && r == 0, "dense layer 0 never preloaded");
            }
            CHECK(v <= 1 && r <= 1 && (v + r) <= 1, "zero duplicates across VRAM & RAM");
            uint64_t h = hy4_usage_get(&u, l, e);
            if (v) {
                v_cnt++;
                if (h < min_vram_hits) min_vram_hits = h;
            }
            if (r) {
                r_cnt++;
                if (h > max_ram_hits) max_ram_hits = h;
            }
        }
    }
    CHECK(v_cnt == vram_budget && r_cnt == ram_budget, "exact tier counts in seen arrays");
    CHECK(min_vram_hits >= max_ram_hits, "VRAM strictly hotter than RAM");

    /* Test cold-start warmstart + callback failure accounting */
    hy4_usage_reset(&u);
    memset(vram_seen, 0, (size_t)(L * E) * sizeof(int));
    memset(ram_seen,  0, (size_t)(L * E) * sizeof(int));
    ctx.fail_layer = 1;
    ctx.fail_expert = 0; /* first cold round-robin entry */
    int cold_loaded = hy4_warmstart_plan(&u, 30, 45, 16, test_preload_cb, &ctx, &st);
    CHECK(st.used_fallback == 1, "cold warmstart reports fallback");
    CHECK(st.failed == 1, "callback failure counted");
    CHECK(cold_loaded == 74 && st.vram_loaded == 29 && st.ram_loaded == 45,
          "cold loaded counts reflect 1 VRAM failure");

    for (int i = 0; i < L * E; i++) {
        CHECK(vram_seen[i] + ram_seen[i] <= 1, "zero duplicates in cold warmstart");
    }

    free(vram_seen);
    free(ram_seen);
    hy4_usage_free(&u);
    printf("  [PASS] test_warmstart_parallel_waves\n");
}

/* ---------------------------------------------------------------- Test 3 ---- */
/* Synthetic per-expert transform f_e(x)[d] = sum_j W_e[d,j] * x[j]
 * where W_e[d,j] is a deterministic function of (e, d, j). */
static void eval_expert_batch(int e, const float *x_in, int B_e, int D, float *y_out) {
    float scale = 0.05f + 0.001f * (float)(e % 97);
    int shift = e % D;
    for (int i = 0; i < B_e; i++) {
        const float *x = x_in + (size_t)i * (size_t)D;
        float *y = y_out + (size_t)i * (size_t)D;
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            int d_rot = (d + shift) % D;
            for (int j = 0; j < D; j++) {
                float w = scale * sinf((float)((e + 1) * 7 + d_rot * 13 + j * 3));
                acc += w * x[j];
            }
            y[d] = acc;
        }
    }
}

static void test_prefill_csr_grouping(void) {
    const int B = 64, E = 512, K = 16, D = 32;
    uint64_t rng = 0xCAFEBABE12345678ULL;

    int   *top_idx = (int *)malloc((size_t)(B * K) * sizeof(int));
    float *top_w   = (float *)malloc((size_t)(B * K) * sizeof(float));
    float *X       = (float *)malloc((size_t)(B * D) * sizeof(float));
    float *Y_naive = (float *)calloc((size_t)(B * D), sizeof(float));
    float *Y_csr   = (float *)calloc((size_t)(B * D), sizeof(float));
    CHECK(top_idx && top_w && X && Y_naive && Y_csr, "alloc prefill buffers");

    /* Generate random inputs and distinct top-K routing per token (Zipf-like skew) */
    for (int i = 0; i < B * D; i++) {
        X[i] = rng_f32(&rng) * 2.0f - 1.0f;
    }
    uint8_t *used = (uint8_t *)calloc((size_t)E, 1);
    CHECK(used != NULL, "alloc used");
    for (int b = 0; b < B; b++) {
        memset(used, 0, (size_t)E);
        float wsum = 0.0f;
        for (int k = 0; k < K; k++) {
            int e;
            do {
                /* Mix hot experts [0..63] and full range [0..511] */
                if ((rng_next(&rng) & 3u) != 0u) e = (int)(rng_next(&rng) % 64u);
                else                             e = (int)(rng_next(&rng) % (uint64_t)E);
            } while (used[e]);
            used[e] = 1;
            top_idx[b * K + k] = e;
            float w = 0.1f + rng_f32(&rng);
            top_w[b * K + k] = w;
            wsum += w;
        }
        for (int k = 0; k < K; k++) top_w[b * K + k] /= wsum;
    }
    free(used);

    /* Naive per-token execution */
    float *tmp_y = (float *)malloc((size_t)D * sizeof(float));
    CHECK(tmp_y != NULL, "alloc tmp_y");
    for (int b = 0; b < B; b++) {
        const float *xb = X + (size_t)b * (size_t)D;
        float *yb = Y_naive + (size_t)b * (size_t)D;
        for (int k = 0; k < K; k++) {
            int e = top_idx[b * K + k];
            float w = top_w[b * K + k];
            eval_expert_batch(e, xb, 1, D, tmp_y);
            for (int d = 0; d < D; d++) yb[d] += w * tmp_y[d];
        }
    }
    free(tmp_y);

    /* CSR grouped batched execution */
    int   *exp_offsets    = (int *)malloc((size_t)(E + 1) * sizeof(int));
    int   *exp_rows       = (int *)malloc((size_t)(B * K) * sizeof(int));
    float *exp_weights    = (float *)malloc((size_t)(B * K) * sizeof(float));
    int   *active_experts = (int *)malloc((size_t)E * sizeof(int));
    int   *load_count     = (int *)calloc((size_t)E, sizeof(int));
    float *x_contig       = (float *)malloc((size_t)(B * D) * sizeof(float));
    float *y_contig       = (float *)malloc((size_t)(B * D) * sizeof(float));
    CHECK(exp_offsets && exp_rows && exp_weights && active_experts &&
          load_count && x_contig && y_contig, "alloc CSR buffers");

    int n_active = hy4_prefill_group_experts(top_idx, top_w, B, K, E,
                                             exp_offsets, exp_rows, exp_weights,
                                             active_experts);
    CHECK(n_active > 0 && n_active <= E, "valid n_active");
    CHECK(exp_offsets[0] == 0 && exp_offsets[E] == B * K, "CSR total entries == B*K");

    /* Verify CSR offsets monotonicity and active_experts consistency */
    int check_active = 0;
    for (int e = 0; e < E; e++) {
        CHECK(exp_offsets[e] <= exp_offsets[e + 1], "offsets monotonic");
        if (exp_offsets[e + 1] > exp_offsets[e]) {
            CHECK(active_experts[check_active] == e, "active_experts matches non-empty");
            check_active++;
            /* Verify rows within each expert are ascending */
            for (int p = exp_offsets[e] + 1; p < exp_offsets[e + 1]; p++) {
                CHECK(exp_rows[p - 1] <= exp_rows[p], "exp_rows ascending per expert");
            }
        }
    }
    CHECK(check_active == n_active, "active count matches");

    /* Run batched GEMM once per active expert */
    for (int a = 0; a < n_active; a++) {
        int e = active_experts[a];
        int start = exp_offsets[e];
        int end   = exp_offsets[e + 1];
        int B_e   = end - start;
        CHECK(B_e > 0, "active expert has >= 1 token");

        load_count[e]++;
        hy4_prefill_gather_rows(X, D, exp_rows, start, end, x_contig);
        eval_expert_batch(e, x_contig, B_e, D, y_contig);
        hy4_prefill_scatter_add(Y_csr, D, y_contig, exp_rows, exp_weights, start, end);
    }

    /* Every active expert loaded ONCE, inactive loaded 0 times */
    int total_loads = 0;
    for (int e = 0; e < E; e++) {
        int expected = (exp_offsets[e + 1] > exp_offsets[e]) ? 1 : 0;
        CHECK(load_count[e] == expected, "each active expert loaded exactly once");
        total_loads += load_count[e];
    }
    CHECK(total_loads == n_active && total_loads < B * K,
          "eliminated redundant expert loads during prefill");

    /* Numerical exactness vs naive per-token routing */
    float max_err = 0.0f;
    for (int i = 0; i < B * D; i++) {
        float err = fabsf(Y_csr[i] - Y_naive[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-5f, "CSR batched output matches naive per-token sum");

    /* Edge cases: B=0, out-of-range IDs, and E > 1024 (heap cursor path) */
    CHECK(hy4_prefill_group_experts(top_idx, top_w, 0, K, E,
                                    exp_offsets, exp_rows, exp_weights, active_experts) == 0,
          "B=0 returns 0 active");
    CHECK(exp_offsets[E] == 0, "B=0 total entries == 0");

    {
        int big_E = 1500;
        int *big_off = (int *)malloc((size_t)(big_E + 1) * sizeof(int));
        int small_idx[4] = { -1, 1499, 1500, 1499 };
        float small_w[4] = { 0.5f, 0.25f, 0.5f, 0.75f };
        int small_rows[4];
        float small_outw[4];
        int na = hy4_prefill_group_experts(small_idx, small_w, 2, 2, big_E,
                                           big_off, small_rows, small_outw, NULL);
        CHECK(na == 1 && big_off[big_E] == 2, "heap cursor path & out-of-range skip");
        CHECK(small_rows[0] == 0 && small_rows[1] == 1, "valid rows preserved");
        CHECK(fabsf(small_outw[0] - 0.25f) < 1e-6f && fabsf(small_outw[1] - 0.75f) < 1e-6f,
              "valid weights preserved");
        free(big_off);
    }

    free(top_idx);
    free(top_w);
    free(X);
    free(Y_naive);
    free(Y_csr);
    free(exp_offsets);
    free(exp_rows);
    free(exp_weights);
    free(active_experts);
    free(load_count);
    free(x_contig);
    free(y_contig);
    printf("  [PASS] test_prefill_csr_grouping (B=%d E=%d K=%d -> %d/%d expert loads, max_err=%.2e)\n",
           B, E, K, total_loads, B * K, (double)max_err);
}

int main(void) {
    printf("Running test_hy4_warmstart...\n");
    test_usage_roundtrip_and_ranking();
    test_warmstart_parallel_waves();
    test_prefill_csr_grouping();
    printf("ALL PASS (%d checks)\n", g_checks);
    return 0;
}
