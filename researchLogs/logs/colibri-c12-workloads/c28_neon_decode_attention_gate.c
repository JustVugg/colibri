/* C28 decode-attention NEON gate.
 *
 * C27 ruled out Accelerate SGEMV and fp32 KV mirrors: at 12K-49K context,
 * warm SGEMV was 0.36-0.39x the exact scalar fp16-cache loop, before mirror
 * maintenance and RAM costs. This gate instead targets the actual scalar
 * hot loops used by S=1 attention on Apple ARM:
 *     kv16_dot_lanes() and kv16_axpy(), each over head_dim=256.
 *
 * The NEON candidate holds the existing 32 independent reduction lanes in
 * eight float32x4 accumulators, then stores and performs the engine's exact
 * scalar halving tree. AXPY maps four independent fma lanes at a time.
 * Bit identity is required before timing is considered.
 *
 * Build/run only on an idle host, from repository root:
 *   clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include \
 *     researchLogs/logs/colibri-c12-workloads/c28_neon_decode_attention_gate.c \
 *     -Ic -o /tmp/c28-neon-attn -lm -L/opt/homebrew/opt/libomp/lib -lomp
 *   OMP_NUM_THREADS=6 /tmp/c28-neon-attn
 */
#include "kv16.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

#define HD 256
#define H 16
#define KVH 2
#define Q_PER_KV (H / KVH)

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static uint64_t rng = UINT64_C(0x243f6a8885a308d3);
static float frand(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((double)(int64_t)(rng >> 40) / 8388608.0 - 1.0);
}
static void *xalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n)) { fprintf(stderr, "OOM %zu\n", n); exit(2); }
    return p;
}
static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, sizeof u); return u; }
static void softmax(float *x, int n) {
    float mx = -INFINITY, sum = 0.f;
    for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

#if defined(__ARM_NEON) && defined(__aarch64__)
static inline float neon_dot_exact_lanes(const float *x, const uint16_t *w, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
#define C28_DOT(B, A) do { \
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(w + i + (B))); \
        (A) = vfmaq_f32((A), vld1q_f32(x + i + (B)), vcvt_f32_f16(h)); \
    } while (0)
        C28_DOT(0, a0); C28_DOT(4, a1); C28_DOT(8, a2); C28_DOT(12, a3);
        C28_DOT(16, a4); C28_DOT(20, a5); C28_DOT(24, a6); C28_DOT(28, a7);
#undef C28_DOT
    }
    float a[MATMUL_F32_LANES] = {0};
    vst1q_f32(a, a0); vst1q_f32(a + 4, a1); vst1q_f32(a + 8, a2); vst1q_f32(a + 12, a3);
    vst1q_f32(a + 16, a4); vst1q_f32(a + 20, a5); vst1q_f32(a + 24, a6); vst1q_f32(a + 28, a7);
    for (int j = 0; i + j < n; j++) a[j] = MATMUL_F32_MADD(a[j], x[i+j], kv16_to(w[i+j]));
    for (int h = MATMUL_F32_LANES / 2; h > 0; h >>= 1)
        for (int j = 0; j < h; j++) a[j] += a[j+h];
    return a[0];
}
static inline void neon_axpy_exact(const float *x, float a, const uint16_t *w, float *y, int n) {
    const float32x4_t va = vdupq_n_f32(a);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vreinterpret_f16_u16(vld1_u16(w + i));
        float32x4_t out = vfmaq_f32(vld1q_f32(y + i), va, vcvt_f32_f16(h));
        vst1q_f32(y + i, out);
    }
    for (; i < n; i++) y[i] = MATMUL_F32_MADD(y[i], a, kv16_to(w[i]));
    (void)x; /* signature mirrors dot/axpy call-site terminology */
}
#else
static inline float neon_dot_exact_lanes(const float *x, const uint16_t *w, int n) {
    return kv16_dot_lanes(x, w, n);
}
static inline void neon_axpy_exact(const float *x, float a, const uint16_t *w, float *y, int n) {
    (void)x; kv16_axpy(y, a, w, n);
}
#endif

typedef float (*Dot)(const float *, const uint16_t *, int);
typedef void (*Axpy)(const float *, float, const uint16_t *, float *, int);
static void scalar_axpy(const float *x, float a, const uint16_t *w, float *y, int n) {
    (void)x;
    kv16_axpy(y, a, w, n);
}

typedef struct {
    int T; const float *q; const uint16_t *k, *v; float *sc, *ctx; double checksum;
} Cell;
static void attention_once(Cell *c, Dot dot, Axpy axpy) {
    const float scale = 1.f / sqrtf((float)HD);
#pragma omp parallel for schedule(static)
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / Q_PER_KV;
        const float *q = c->q + (size_t)hh * HD;
        const uint16_t *k = c->k + (size_t)kvh * c->T * HD;
        const uint16_t *v = c->v + (size_t)kvh * c->T * HD;
        float *sc = c->sc + (size_t)hh * c->T, *ctx = c->ctx + (size_t)hh * HD;
        for (int t = 0; t < c->T; t++) sc[t] = dot(q, k + (size_t)t * HD, HD) * scale;
        softmax(sc, c->T);
        memset(ctx, 0, HD * sizeof *ctx);
        for (int t = 0; t < c->T; t++) axpy(q, sc[t], v + (size_t)t * HD, ctx, HD);
    }
}
static double timed(Cell *c, Dot d, Axpy a, int reps) {
    double t0 = now_s();
    for (int r = 0; r < reps; r++) {
        attention_once(c, d, a);
        c->checksum += c->ctx[0] + c->ctx[(H - 1) * HD + HD - 1];
    }
    return (now_s() - t0) / reps;
}

int main(void) {
    const int ts[] = {4096, 12288, 24576, 49152};
    const int reps[] = {20, 10, 5, 3};
    int failed = 0;
    /* Exactness first: random inputs and all relevant head widths. */
    for (int n = 1; n <= HD; n += n < 64 ? 1 : 17) {
        float x[HD], y0[HD], y1[HD]; uint16_t w[HD];
        for (int i = 0; i < n; i++) { x[i] = frand(); w[i] = kv16_from(frand()); y0[i] = y1[i] = frand(); }
        if (bits(kv16_dot_lanes(x, w, n)) != bits(neon_dot_exact_lanes(x, w, n))) failed++;
        kv16_axpy(y0, x[0], w, n); neon_axpy_exact(x, x[0], w, y1, n);
        if (memcmp(y0, y1, (size_t)n * sizeof(float))) failed++;
    }
    printf("c28 NEON decode-attention gate: exactness %s\n", failed ? "FAIL" : "PASS");
    if (failed) return 1;
    for (unsigned z = 0; z < sizeof(ts) / sizeof(*ts); z++) {
        int T = ts[z]; size_t kvn = (size_t)KVH * T * HD;
        Cell c = {.T = T};
        c.q=xalloc((size_t)H*HD*sizeof(float)); c.k=xalloc(kvn*sizeof(uint16_t)); c.v=xalloc(kvn*sizeof(uint16_t));
        c.sc=xalloc((size_t)H*T*sizeof(float)); c.ctx=xalloc((size_t)H*HD*sizeof(float));
        for (int i=0;i<H*HD;i++) ((float *)c.q)[i]=frand();
        for (size_t i=0;i<kvn;i++) { ((uint16_t *)c.k)[i]=kv16_from(frand()); ((uint16_t *)c.v)[i]=kv16_from(frand()); }
        double base=timed(&c,kv16_dot_lanes,scalar_axpy,reps[z]);
        double neon=timed(&c,neon_dot_exact_lanes,neon_axpy_exact,reps[z]);
        printf("T=%d reps=%d | scalar %.6fs | neon %.6fs | speedup %.2fx\n",T,reps[z],base,neon,base/neon);
        free((void *)c.q);free((void *)c.k);free((void *)c.v);free(c.sc);free(c.ctx);
    }
    return 0;
}
