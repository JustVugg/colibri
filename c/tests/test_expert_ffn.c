/* expert_ffn.h: the SIMD kernels must reproduce the scalar reference bit for
 * bit (f32: same lane order; i8: exact integers), the reference must agree with
 * a double-precision dot, the pair->planar repack must round-trip, and a whole
 * layer through xf_moe_run must equal the per-token loop it replaces. */
#include <stdio.h>
#include <stdlib.h>
#include "../expert_ffn.h"
#include "../expert_jobs.h"

static unsigned g_seed = 12345;
static unsigned rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }
static float frand(void) { return ((int)(rnd() & 0xFFFF) - 32768) / 8192.f; }

/* signed-pairs container row (the converter's layout) with random int4 */
static void make_pairs(uint8_t *dst, int O, int I, int8_t *vals) {
    for (int o = 0; o < O; o++) for (int i = 0; i < I; i += 2) {
        int a = (int)(rnd() & 15) - 8, b = (int)(rnd() & 15) - 8;
        vals[(size_t)o * I + i] = (int8_t)a; vals[(size_t)o * I + i + 1] = (int8_t)b;
        dst[(size_t)o * I / 2 + i / 2] = (uint8_t)((a & 0xF) | ((b & 0xF) << 4));
    }
}
static void make_scales(float *sc, size_t n) { for (size_t i = 0; i < n; i++) sc[i] = 0.002f + (rnd() & 1023) / 65536.f; }

/* double-precision dot, and the magnitude of its terms: random rows cancel
 * almost completely, so an error is judged against what was summed, not
 * against the (near-zero) result */
static double dot_ref_d(const int8_t *v, const float *sc, const float *x, int I, double *mag) {
    double a = 0, m = 0;
    for (int g = 0; g < I / 64; g++) { double d = 0; for (int i = 0; i < 64; i++) { double t = (double)v[g * 64 + i] * x[g * 64 + i]; d += t; m += fabs(t) * sc[g]; } a += d * sc[g]; }
    *mag = m; return a;
}

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void test_row(int I, int O) {
    size_t rb = (size_t)I / 2; int ng = I / 64;
    uint8_t *pairs = malloc(rb * O), *planar = malloc(rb * O); int8_t *vals = malloc((size_t)I * O);
    float *sc = malloc(sizeof(float) * ng * O); float *x = malloc(sizeof(float) * I);
    make_pairs(pairs, O, I, vals); make_scales(sc, (size_t)ng * O); for (int i = 0; i < I; i++) x[i] = frand();
    xf_repack_pairs_signed(planar, pairs, O, I);
    for (int o = 0; o < O; o++) for (int i = 0; i < I; i++)
        if (xf_get(planar + o * rb, i) != vals[(size_t)o * I + i]) { CHECK(0, "repack I=%d O=%d row %d elem %d: %d != %d", I, O, o, i, xf_get(planar + o * rb, i), vals[(size_t)o * I + i]); return; }
    int8_t *xq = malloc(I); float *xsum = malloc(sizeof(float) * ng); float sx = xf_act_i8(x, I, xq, xsum);
    float *xdq = malloc(sizeof(float) * I); for (int i = 0; i < I; i++) xdq[i] = xq[i] * sx;
    double worst_f = 0, worst_i = 0;
    for (int o = 0; o < O; o++) {
        const uint8_t *w = planar + o * rb; const float *s = sc + (size_t)o * ng;
        float rf = xf_dot_f32_ref(w, s, x, I), kf = xf_dot_f32(w, s, x, I);
        CHECK(rf == kf, "f32 kernel != reference at I=%d O=%d row %d: %.9g vs %.9g", I, O, o, kf, rf);
        double mg, d = dot_ref_d(vals + (size_t)o * I, s, x, I, &mg), e = fabs(d - rf) / mg; if (e > worst_f) worst_f = e;
        float ri = xf_dot_i8_ref(w, s, xq, xsum, sx, I), ki = xf_dot_i8(w, s, xq, xsum, sx, I);
        CHECK(ri == ki, "i8 kernel != reference at I=%d O=%d row %d: %.9g vs %.9g", I, O, o, ki, ri);
        double mi, di = dot_ref_d(vals + (size_t)o * I, s, xdq, I, &mi), ei = fabs(di - ri) / mi; if (ei > worst_i) worst_i = ei;
    }
    CHECK(worst_f < 1e-6, "f32 vs double: err %.3g of the summed magnitude at I=%d", worst_f, I);
    CHECK(worst_i < 1e-6, "i8 vs double (on quantized x): err %.3g of the summed magnitude at I=%d", worst_i, I);
    printf("rows I=%5d O=%5d: f32 bit-exact, i8 bit-exact, worst err/magnitude f32 %.2e i8 %.2e\n", I, O, worst_f, worst_i);
    free(pairs); free(planar); free(vals); free(sc); free(x); free(xq); free(xsum); free(xdq);
}

/* the per-token loop xf_moe_run replaces, on the same planar weights */
static void naive_moe(float *out, const float *x, int S, int K, int H, int F, const int *idx, const float *val, const XfExpert *const *ex, int mode) {
    float *g = malloc(sizeof(float) * F), *u = malloc(sizeof(float) * F), *h = malloc(sizeof(float) * F), *y = malloc(sizeof(float) * H);
    int8_t *xq = malloc(H), *hq = malloc(F); float *xs = malloc(sizeof(float) * (H / 64)), *hs = malloc(sizeof(float) * (F / 64));
    if (mode == XF_MODE_R16 || mode == XF_MODE_A32) {   /* xf16_ref on the planar rows, activations per 32 (xf_act32_ref) */
        float *dx = malloc(sizeof(float) * (H / 32)), *hdx = malloc(sizeof(float) * (F / 32));
        int32_t *x16 = malloc(sizeof(int32_t) * (H / 16)), *h16 = malloc(sizeof(int32_t) * (F / 16));
        for (int s = 0; s < S; s++) {
            float *os = out + (size_t)s * H; memset(os, 0, sizeof(float) * H);
            xf_act32_ref(x + (size_t)s * H, H, xq, dx, x16);
            for (int k = 0; k < K; k++) {
                int i = s * K + k; if (idx[i] < 0) continue; const XfExpert *e = ex[i];
                for (int r = 0; r < F; r++) {
                    g[r] = xf16_ref(e->g4 + (size_t)r * H / 2, e->gs + (size_t)r * (H / 64), xq, dx, H);
                    u[r] = xf16_ref(e->u4 + (size_t)r * H / 2, e->us + (size_t)r * (H / 64), xq, dx, H);
                }
                xf_swiglu(h, g, u, F);
                xf_act32_ref(h, F, hq, hdx, h16);
                for (int r = 0; r < H; r++) y[r] = xf16_ref(e->d4 + (size_t)r * F / 2, e->ds + (size_t)r * (F / 64), hq, hdx, F);
                float w = val[i]; for (int d = 0; d < H; d++) os[d] += w * y[d];
            }
        }
        free(dx); free(hdx); free(x16); free(h16);
        free(g); free(u); free(h); free(y); free(xq); free(hq); free(xs); free(hs);
        return;
    }
    for (int s = 0; s < S; s++) {
        float *os = out + (size_t)s * H; memset(os, 0, sizeof(float) * H);
        const float *xs_ = x + (size_t)s * H; float sx = mode ? xf_act_i8(xs_, H, xq, xs) : 0.f;
        for (int k = 0; k < K; k++) {
            int i = s * K + k; if (idx[i] < 0) continue; const XfExpert *e = ex[i];
            for (int r = 0; r < F; r++) {
                if (mode) { g[r] = xf_dot_i8_ref(e->g4 + (size_t)r * H / 2, e->gs + (size_t)r * (H / 64), xq, xs, sx, H); u[r] = xf_dot_i8_ref(e->u4 + (size_t)r * H / 2, e->us + (size_t)r * (H / 64), xq, xs, sx, H); }
                else { g[r] = xf_dot_f32_ref(e->g4 + (size_t)r * H / 2, e->gs + (size_t)r * (H / 64), xs_, H); u[r] = xf_dot_f32_ref(e->u4 + (size_t)r * H / 2, e->us + (size_t)r * (H / 64), xs_, H); }
            }
            xf_swiglu(h, g, u, F);
            float shx = mode ? xf_act_i8(h, F, hq, hs) : 0.f;
            for (int r = 0; r < H; r++)
                y[r] = mode ? xf_dot_i8_ref(e->d4 + (size_t)r * F / 2, e->ds + (size_t)r * (F / 64), hq, hs, shx, F)
                            : xf_dot_f32_ref(e->d4 + (size_t)r * F / 2, e->ds + (size_t)r * (F / 64), h, F);
            float w = val[i]; for (int d = 0; d < H; d++) os[d] += w * y[d];
        }
    }
    free(g); free(u); free(h); free(y); free(xq); free(hq); free(xs); free(hs);
}

static void test_layer(int S, int K, int H, int F, int NE, int mode) {
    size_t gb = (size_t)F * H / 2, db = (size_t)H * F / 2;
    XfExpert *E = malloc(sizeof(XfExpert) * NE); uint8_t *tmp = malloc(gb); int8_t *vals = malloc((size_t)F * H);
    for (int e = 0; e < NE; e++) {
        uint8_t *g4 = malloc(gb), *u4 = malloc(gb), *d4 = malloc(db);
        float *gs = malloc(sizeof(float) * F * (H / 64)), *us = malloc(sizeof(float) * F * (H / 64)), *ds = malloc(sizeof(float) * H * (F / 64));
        make_pairs(tmp, F, H, vals); xf_repack_pairs_signed(g4, tmp, F, H);
        make_pairs(tmp, F, H, vals); xf_repack_pairs_signed(u4, tmp, F, H);
        make_pairs(tmp, H, F, vals); xf_repack_pairs_signed(d4, tmp, H, F);
        make_scales(gs, (size_t)F * (H / 64)); make_scales(us, (size_t)F * (H / 64)); make_scales(ds, (size_t)H * (F / 64));
        XfExpert x = { g4, u4, d4, gs, us, ds }; E[e] = x;
    }
    float *x = malloc(sizeof(float) * S * H); for (int i = 0; i < S * H; i++) x[i] = frand();
    int *idx = malloc(sizeof(int) * S * K); float *val = malloc(sizeof(float) * S * K); const XfExpert **ex = malloc(sizeof(void *) * S * K);
    for (int s = 0; s < S; s++) for (int k = 0; k < K; k++) {
        int i = s * K + k;
        idx[i] = (k == K - 1 && (s & 1)) ? -1 : (int)(rnd() % NE);   /* a hole in the routing now and then */
        for (int j = 0; j < k; j++) if (idx[i] >= 0 && idx[s * K + j] == idx[i]) idx[i] = (idx[i] + 1) % NE;
        val[i] = idx[i] < 0 ? 0.f : 0.05f + (rnd() & 255) / 512.f; ex[i] = idx[i] < 0 ? NULL : &E[idx[i]];
    }
    float *o1 = malloc(sizeof(float) * S * H), *o2 = malloc(sizeof(float) * S * H);
    void *scratch = malloc(xf_moe_scratch_bytes(S, K, H, F));
    naive_moe(o1, x, S, K, H, F, idx, val, ex, mode);
    XfExpert *E16 = NULL; const XfExpert **ex16 = NULL, **rex = ex;   /* rex: what the runner takes */
#ifdef XF16_ON
    if (mode == XF_MODE_R16) {   /* the runner takes the same experts in xf16 groups */
        E16 = malloc(sizeof(XfExpert) * NE); ex16 = malloc(sizeof(void *) * S * K);
        for (int e = 0; e < NE; e++) {
            uint8_t *g16 = malloc((size_t)(F / 16) * xf16_group_bytes(H)), *u16 = malloc((size_t)(F / 16) * xf16_group_bytes(H)), *d16 = malloc((size_t)(H / 16) * xf16_group_bytes(F));
            xf16_pack(g16, E[e].g4, E[e].gs, F, H); xf16_pack(u16, E[e].u4, E[e].us, F, H); xf16_pack(d16, E[e].d4, E[e].ds, H, F);
            XfExpert x16 = { g16, u16, d16, NULL, NULL, NULL }; E16[e] = x16;
        }
        for (int i = 0; i < S * K; i++) ex16[i] = idx[i] < 0 ? NULL : &E16[idx[i]];
        rex = ex16;
    }
#endif
    xf_moe_run(o2, x, S, K, H, F, idx, val, rex, mode, scratch);
    int bad = 0; for (int i = 0; i < S * H; i++) if (o1[i] != o2[i]) { if (!bad) printf("  first diff at %d: %.9g vs %.9g\n", i, o2[i], o1[i]); bad++; }
    CHECK(bad == 0, "layer S=%d K=%d H=%d F=%d mode=%d: %d of %d outputs differ from the per-token loop", S, K, H, F, mode, bad, S * H);
    printf("layer S=%2d K=%d H=%4d F=%4d mode=%d: bit-identical to the per-token loop\n", S, K, H, F, mode);
    /* the same batch cut into (token, expert) pairs, each added into out: the cut
     * qwen36 makes when its cache holds fewer experts than the batch routes to.
     * Every cut goes through xf_moe_add's one statement, so the bits must match
     * the whole run whether or not the build fuses the multiply-add. */
    float *o3 = calloc((size_t)S * H, sizeof(float)); void *sc1 = malloc(xf_moe_scratch_bytes(1, 1, H, F));
    for (int i = 0; i < S * K; i++) xf_moe_add(o3 + (size_t)(i / K) * H, x + (size_t)(i / K) * H, 1, 1, H, F, idx + i, val + i, rex + i, mode, sc1);
    bad = 0; for (int i = 0; i < S * H; i++) if (o3[i] != o2[i]) { if (!bad) printf("  first diff at %d: %.9g vs %.9g\n", i, o3[i], o2[i]); bad++; }
    CHECK(bad == 0, "layer S=%d K=%d H=%d F=%d mode=%d: %d of %d outputs differ when cut into pairs", S, K, H, F, mode, bad, S * H);
    printf("layer S=%2d K=%d H=%4d F=%4d mode=%d: bit-identical when cut into pairs\n", S, K, H, F, mode);
    free(o3); free(sc1);
    /* ... and cut into the runs a cache of cap experts allows (xf_rows_fit): each
     * run holds at most cap distinct experts, takes every row that fits, and the
     * sum is again the whole run's. */
    for (int cap = K; ; cap = cap + 5 < NE ? cap + 5 : NE) {
        float *o4 = calloc((size_t)S * H, sizeof(float)); int runs = 0;
        for (int s0 = 0, per; s0 < S; s0 += per, runs++) {
            per = xf_rows_fit(idx, s0, S, K, cap, S);
            int seen[XF_FIT_IDS] = {0}, distinct = 0, more = 0;
            for (int i = s0 * K; i < (s0 + per) * K; i++) if (idx[i] >= 0 && !seen[idx[i]]++) distinct++;
            if (s0 + per < S) for (int k = 0; k < K; k++) { int e = idx[(s0 + per) * K + k]; if (e >= 0 && !seen[e]++) more++; }
            CHECK(per >= 1 && s0 + per <= S, "cap=%d: run of %d rows at row %d of %d", cap, per, s0, S);
            CHECK(distinct <= cap, "cap=%d: the run at row %d holds %d distinct experts", cap, s0, distinct);
            CHECK(s0 + per == S || distinct + more > cap, "cap=%d: the run at row %d stops at %d experts with room for the next row's %d", cap, s0, distinct, more);
            xf_moe_add(o4 + (size_t)s0 * H, x + (size_t)s0 * H, per, K, H, F, idx + s0 * K, val + s0 * K, rex + s0 * K, mode, scratch);
        }
        bad = 0; for (int i = 0; i < S * H; i++) if (o4[i] != o2[i]) { if (!bad) printf("  first diff at %d: %.9g vs %.9g\n", i, o4[i], o2[i]); bad++; }
        CHECK(bad == 0, "layer S=%d K=%d mode=%d: %d of %d outputs differ when cut for a cache of %d", S, K, mode, bad, S * H, cap);
        printf("layer S=%2d K=%d H=%4d F=%4d mode=%d: bit-identical in %d runs for a cache of %d\n", S, K, H, F, mode, runs, cap);
        free(o4);
        if (cap >= NE) break;
    }
    /* ... and by expert, in expert_jobs.h's order: the rows' activations made once, groups of up to cap
     * experts by the team, then an expert a thread; each expert once for all its rows, the outputs a
     * row a pair and summed at the end. */
    uint8_t *res = calloc((size_t)NE, 1); for (int e = 0; e < NE; e += 3) res[e] = 1;
    int *row = malloc(sizeof(int) * S * K), *ids = malloc(sizeof(int) * S * K), *at = malloc(sizeof(int) * S * K);
    const XfExpert **pex = malloc(sizeof(void *) * S * K);
    float *ctb = malloc(sizeof(float) * S * K * H), *o5 = malloc(sizeof(float) * S * H);
    void *act = malloc(xf_rows_bytes(S, H));
    ExpertJobs w; CHECK(expert_jobs_plan(&w, idx, S * K, NE, res), "plan failed");
    for (int p = 0; p < w.first[w.n]; p++) { const int i = w.pair[p]; row[p] = i / K; ids[p] = idx[i]; pex[p] = rex[i]; at[i] = p; }
    xf_rows_act(act, x, S, H, mode);
    for (int cap = 1, alone = 0; !alone; cap = cap * 3 < NE ? cap * 3 : NE) {
        alone = cap >= NE;
        for (int way = 0; way <= alone; way++) {
            memset(ctb, 0, sizeof(float) * S * K * H); memset(o5, 0, sizeof(float) * S * H);
            #pragma omp parallel for schedule(dynamic, 1) if (way)
            for (int a = 0; a < w.n; a += way ? 1 : cap) {
                const int p0 = w.first[a], np = w.first[way ? a + 1 : a + cap < w.n ? a + cap : w.n] - p0;
                void *psc = malloc(xf_pairs_scratch_bytes((size_t)np, F));
                xf_pairs_compute(ctb + (size_t)p0 * H, x, act, S, row + p0, (size_t)np, 1, H, F, ids + p0, pex + p0, mode, psc);
                free(psc);
            }
            xf_moe_sum(o5, S, K, H, idx, val, NULL, ctb, at);
            bad = 0; for (int i = 0; i < S * H; i++) if (o5[i] != o2[i]) { if (!bad) printf("  first diff at %d: %.9g vs %.9g\n", i, o5[i], o2[i]); bad++; }
            CHECK(bad == 0, "layer S=%d K=%d mode=%d: %d of %d outputs differ by expert, %d at a time%s", S, K, mode, bad, S * H, way ? 1 : cap, way ? ", one a thread" : "");
        }
    }
    printf("layer S=%2d K=%d H=%4d F=%4d mode=%d: bit-identical by expert, by the team and one a thread\n", S, K, H, F, mode);
    expert_jobs_free(&w); free(o5); free(ctb); free(res); free(row); free(ids); free(at); free((void *)pex); free(act);
    if (E16) { for (int e = 0; e < NE; e++) { free((void *)E16[e].g4); free((void *)E16[e].u4); free((void *)E16[e].d4); } free(E16); free(ex16); }
    for (int e = 0; e < NE; e++) { free((void *)E[e].g4); free((void *)E[e].u4); free((void *)E[e].d4); free((void *)E[e].gs); free((void *)E[e].us); free((void *)E[e].ds); }
    free(E); free(tmp); free(vals); free(x); free(idx); free(val); free(ex); free(o1); free(o2); free(scratch);
}

/* The repack against its definition, with every byte value in every position
 * of a block: the SIMD paths must give exactly the scalar bytes. */
static void test_repack_bytes(void) {
    uint8_t src[XF_BLOCK_BYTES], dst[XF_BLOCK_BYTES];
    int bad = 0;
    for (int v = 0; v < 256; v++)
        for (int p = 0; p < XF_BLOCK_BYTES; p++) {
            for (int j = 0; j < XF_BLOCK_BYTES; j++) src[j] = (uint8_t)rnd();
            src[p] = (uint8_t)v;
            xf_repack_pairs_signed(dst, src, 1, XF_BLOCK);
            for (int k = 0; k < 32; k++) {
                unsigned lo = (src[k >> 1] >> ((k & 1) * 4)) & 0xF, hi = (src[16 + (k >> 1)] >> ((k & 1) * 4)) & 0xF;
                bad += dst[k] != (uint8_t)((lo ^ 8u) | ((hi ^ 8u) << 4));
            }
        }
    CHECK(!bad, "repack: %d bytes differ from the definition", bad);
#if defined(__AVX2__)
    const char *path = "AVX2";
#elif defined(XF_REPACK_NEON)
    const char *path = "NEON";
#else
    const char *path = "scalar";
#endif
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(XF_REPACK_NEON)
    CHECK(0, "repack: an AArch64 build that does not compile the NEON path");
#endif
    if (!bad) printf("repack path: %s, every byte value in every block position as defined\n", path);
}

/* Independent format oracle: decode the 64 signed elements first, then encode
 * their unsigned planar pairs. Do not share the implementation's SIMD shuffle
 * or compare only against the out-of-place implementation of the same helper. */
static void repack_oracle(uint8_t *dst, const uint8_t *src, size_t bytes) {
    for (size_t b = 0; b < bytes; b += XF_BLOCK_BYTES) {
        int values[XF_BLOCK];
        for (int k = 0; k < XF_BLOCK; k++) {
            int v = (src[b + k / 2] >> (4 * (k % 2))) & 15;
            values[k] = v >= 8 ? v - 16 : v;
        }
        for (int k = 0; k < XF_BLOCK_BYTES; k++)
            dst[b + k] = (uint8_t)((values[k] + 8) |
                                  ((values[k + XF_BLOCK_BYTES] + 8) << 4));
    }
}

static void test_repack_inplace_shape(int O, int I, int offset) {
    size_t bytes = (size_t)O * I / 2, prefix = 32 + (size_t)offset;
    uint8_t *src = malloc(bytes), *expected = malloc(bytes);
    uint8_t *allocation = malloc(prefix + bytes + 32);
    CHECK(src && expected && allocation, "in-place repack allocation");
    if (!src || !expected || !allocation) {
        free(src); free(expected); free(allocation); return;
    }
    for (size_t i = 0; i < bytes; i++)
        src[i] = (uint8_t)(i * 17 + (i / 32) * 23 + offset);
    repack_oracle(expected, src, bytes);
    memset(allocation, 0xa7, prefix + bytes + 32);
    uint8_t *actual = allocation + prefix;
    memcpy(actual, src, bytes);
    xf_repack_pairs_signed(actual, actual, O, I);
    CHECK(!memcmp(actual, expected, bytes), "in-place repack O=%d I=%d offset=%d", O, I, offset);
    int guard_bad = 0;
    for (size_t i = 0; i < prefix; i++) guard_bad += allocation[i] != 0xa7;
    for (size_t i = 0; i < 32; i++) guard_bad += actual[bytes + i] != 0xa7;
    CHECK(!guard_bad, "in-place repack O=%d I=%d offset=%d changed %d guard bytes", O, I, offset, guard_bad);
    free(src); free(expected); free(allocation);
}

/* Separate from the existing disjoint-buffer checks: complete aliasing is the
 * loader's contract. Partial overlap is deliberately unsupported. */
static void test_repack_inplace(void) {
    static const int offsets[] = {0, 1, 7, 15, 16, 31};
    uint8_t src[XF_BLOCK_BYTES], expected[XF_BLOCK_BYTES];
    uint8_t allocation[32 + 31 + XF_BLOCK_BYTES + 32];
    int bad = 0, guard_bad = 0;
    for (size_t oi = 0; oi < sizeof offsets / sizeof offsets[0]; oi++) {
        size_t prefix = 32 + (size_t)offsets[oi];
        uint8_t *actual = allocation + prefix;
        for (int v = 0; v < 256; v++) for (int p = 0; p < XF_BLOCK_BYTES; p++) {
            for (int j = 0; j < XF_BLOCK_BYTES; j++) src[j] = (uint8_t)(j * 37 + v * 19 + p);
            src[p] = (uint8_t)v;
            repack_oracle(expected, src, sizeof src);
            memset(allocation, 0xa7, sizeof allocation);
            memcpy(actual, src, sizeof src);
            xf_repack_pairs_signed(actual, actual, 1, XF_BLOCK);
            bad += memcmp(actual, expected, sizeof expected) != 0;
            for (size_t j = 0; j < prefix; j++) guard_bad += allocation[j] != 0xa7;
            for (size_t j = prefix + sizeof src; j < sizeof allocation; j++) guard_bad += allocation[j] != 0xa7;
        }
        test_repack_inplace_shape(3, 128, offsets[oi]);
        test_repack_inplace_shape(512, 2048, offsets[oi]);
        test_repack_inplace_shape(2048, 512, offsets[oi]);
    }
    CHECK(!bad && !guard_bad, "in-place repack: %d cases differ, %d guard bytes changed", bad, guard_bad);
    if (!bad && !guard_bad) printf("repack in-place: every byte/position, unaligned rows and expert shapes match independent oracle\n");
}

/* The scalar loop on every host, in place and between distinct buffers: an
 * AVX2 or AArch64 build takes no block of a whole row through it. */
static void test_repack_scalar(void) {
    uint8_t src[XF_BLOCK_BYTES], expected[XF_BLOCK_BYTES], out[XF_BLOCK_BYTES];
    uint8_t allocation[32 + XF_BLOCK_BYTES + 32];
    uint8_t *actual = allocation + 32;
    int bad = 0, guard_bad = 0;
    for (int v = 0; v < 256; v++) for (int p = 0; p < XF_BLOCK_BYTES; p++) {
        for (int j = 0; j < XF_BLOCK_BYTES; j++) src[j] = (uint8_t)(j * 37 + v * 19 + p);
        src[p] = (uint8_t)v;
        repack_oracle(expected, src, sizeof src);
        memset(allocation, 0xa7, sizeof allocation);
        memcpy(actual, src, sizeof src);
        xf_repack_blocks_scalar(actual, actual, 0, 1);
        bad += memcmp(actual, expected, sizeof expected) != 0;
        xf_repack_blocks_scalar(out, src, 0, 1);
        bad += memcmp(out, expected, sizeof expected) != 0;
        for (size_t j = 0; j < 32; j++) guard_bad += (allocation[j] != 0xa7) + (actual[XF_BLOCK_BYTES + j] != 0xa7);
    }
    CHECK(!bad && !guard_bad, "scalar repack: %d cases differ, %d guard bytes changed", bad, guard_bad);
    if (!bad && !guard_bad)
        printf("repack scalar loop: every byte/position, in place and between buffers, matches independent oracle\n");
}

int main(void) {
#ifdef XF_HAVE_AVX2
    printf("path: AVX2%s\n",
#ifdef XF_HAVE_VNNI
        " + VNNI");
#else
        " (maddubs)");
#endif
#elif defined(XF_HAVE_NEON_DOT)
    printf("path: NEON dotprod\n");
#elif defined(XF_HAVE_SSE2_INT16)
    printf("path: SSE2 int16 (PMADDWD)\n");
#else
    printf("path: scalar\n");
#endif
#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(XF_HAVE_NEON_DOT)
    CHECK(0, "i8: an AArch64 dotprod build that does not compile the NEON path");
#endif
    test_row(64, 8); test_row(128, 3); test_row(512, 2048); test_row(2048, 512); test_row(4096, 16);
    /* an unreachable routing (all -1) must zero the output */
    { int idx[4] = {-1, -1, -1, -1}; float val[4] = {0}; const XfExpert *ex[4] = {0}; float x[128], out[128]; void *sc = malloc(xf_moe_scratch_bytes(1, 4, 128, 64));
      for (int i = 0; i < 128; i++) { x[i] = 1.f; out[i] = 7.f; }
      xf_moe_run(out, x, 1, 4, 128, 64, idx, val, ex, 0, sc); int nz = 0; for (int i = 0; i < 128; i++) nz += out[i] != 0.f;
      CHECK(nz == 0, "unrouted token left %d non-zero outputs", nz); free(sc); }
    test_layer(1, 8, 2048, 512, 16, 0);
    test_layer(1, 8, 2048, 512, 16, 1);
    /* the cut by hand: K=2, rows {0,1} {1,2} {3,4} {0,-1} */
    { int r[8] = {0, 1, 1, 2, 3, 4, 0, -1};
      CHECK(xf_rows_fit(r, 0, 4, 2, 3, 4) == 2, "cap 3 takes 2 rows, got %d", xf_rows_fit(r, 0, 4, 2, 3, 4));
      CHECK(xf_rows_fit(r, 0, 4, 2, 2, 4) == 1, "cap 2 takes 1 row, got %d", xf_rows_fit(r, 0, 4, 2, 2, 4));
      CHECK(xf_rows_fit(r, 0, 4, 2, 5, 4) == 4, "cap 5 takes all 4 rows, got %d", xf_rows_fit(r, 0, 4, 2, 5, 4));
      CHECK(xf_rows_fit(r, 0, 4, 2, 5, 3) == 3, "max 3 stops at 3 rows, got %d", xf_rows_fit(r, 0, 4, 2, 5, 3));
      CHECK(xf_rows_fit(r, 2, 4, 2, 3, 4) == 2, "from row 2, cap 3 takes the last 2 rows, got %d", xf_rows_fit(r, 2, 4, 2, 3, 4));
      CHECK(xf_rows_fit(r, 0, 4, 2, 1, 4) == 1, "a cap below one row's experts still takes that row, got %d", xf_rows_fit(r, 0, 4, 2, 1, 4));
      int big[4] = {0, 1, XF_FIT_IDS, 2};
      CHECK(xf_rows_fit(big, 0, 2, 2, 8, 2) == 1, "an id past the table ends the run before its row, got %d", xf_rows_fit(big, 0, 2, 2, 8, 2)); }
    test_layer(7, 8, 2048, 512, 12, 0);   /* prompt rows sharing experts */
    test_layer(7, 8, 2048, 512, 12, 1);
    test_layer(40, 8, 2048, 512, 24, 0);  /* a prompt cut by what a cache holds */
    test_layer(40, 8, 2048, 512, 24, 1);
    test_layer(5, 4, 128, 192, 6, 0);
    test_layer(3, 2, 64, 64, 2, 1);
#ifdef XF16_ON   /* the rows interleaved by 16: a prompt past the pairs' batch of 64, an MTP verify, a token */
    test_layer(1, 8, 2048, 512, 16, XF_MODE_R16);
    test_layer(7, 8, 2048, 512, 12, XF_MODE_R16);
    test_layer(90, 8, 512, 128, 12, XF_MODE_R16);
    test_layer(5, 4, 128, 192, 6, XF_MODE_R16);
    test_layer(3, 2, 64, 64, 2, XF_MODE_R16);
    test_layer(1, 8, 2048, 512, 16, XF_MODE_A32);   /* the same numbers on planar experts */
    test_layer(7, 8, 2048, 512, 12, XF_MODE_A32);
    test_layer(90, 8, 512, 128, 12, XF_MODE_A32);
    test_layer(5, 4, 128, 192, 6, XF_MODE_A32);
#endif
    test_repack_bytes();   /* last: the tests above keep their random inputs */
    test_repack_inplace();
    test_repack_scalar();
    if (fails) { printf("%d failure(s)\n", fails); return 1; }
    printf("all passed\n"); return 0;
}
