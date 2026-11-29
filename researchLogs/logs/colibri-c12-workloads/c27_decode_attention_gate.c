/* C27 decode-attention go/no-go microbenchmark.
 *
 * The live agent observer shows decode attention growing sharply with context.
 * This harness compares the exact current S=1 engine shape:
 *   16 query heads / 2 KV heads, T fp16 K/V rows, 256 elements per head
 * against Accelerate SGEMV after widening K/V to fp32.
 *
 * Three measurements are reported:
 *   scalar       current kv16_dot_lanes + softmax + kv16_axpy, OMP over heads
 *   widen+sgemv  widen K/V on every decode token, then serial SGEMV calls
 *   warm-sgemv   serial SGEMV calls with a pre-widened mirror
 *   outer-sgemv  OMP over the 16 independent heads, as scalar does
 *
 * The warm cell is intentionally an upper bound: retaining fp32 K/V mirrors
 * costs 4 KiB per context token per full-attention layer for this model
 * (2 KV heads × K/V × 256 values × 4 bytes). It cannot be an engine candidate
 * unless the measured gain justifies a separate RAM-budget design.
 *
 * No engine code is used or changed by this benchmark. The numerical report
 * compares the SGEMV score/context result with the scalar fp16-cache path;
 * changing reduction order means bit identity is not expected.
 *
 * Build from repository root:
 *   clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include \
 *     researchLogs/logs/colibri-c12-workloads/c27_decode_attention_gate.c \
 *     -Ic -o /tmp/c27-decode-attn -lm -framework Accelerate \
 *     -L/opt/homebrew/opt/libomp/lib -lomp
 * Run only while the serving host is otherwise idle:
 *   OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 /tmp/c27-decode-attn
 */
#include "kv16.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static uint64_t rng_state = UINT64_C(0x6a09e667f3bcc909);
static float frand(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (float)((double)(int64_t)(rng_state >> 40) / 8388608.0 - 1.0);
}

static void *xalloc(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) {
        fprintf(stderr, "allocation failed: %zu bytes\n", bytes);
        exit(2);
    }
    return p;
}

static void softmax_row(float *x, int n) {
    float m = -INFINITY, sum = 0.f;
    for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

typedef struct {
    int T;
    const float *q;
    const uint16_t *kh, *vh;
    const float *kf, *vf;
    float *scores, *ctx;
    double checksum;
} Cell;

static void scalar_once(Cell *c) {
    const float scale = 1.f / sqrtf((float)HD);
#pragma omp parallel for schedule(static)
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / Q_PER_KV;
        const float *q = c->q + (size_t)hh * HD;
        const uint16_t *k = c->kh + (size_t)kvh * c->T * HD;
        const uint16_t *v = c->vh + (size_t)kvh * c->T * HD;
        float *sc = c->scores + (size_t)hh * c->T;
        float *cx = c->ctx + (size_t)hh * HD;
        for (int t = 0; t < c->T; t++)
            sc[t] = kv16_dot_lanes(q, k + (size_t)t * HD, HD) * scale;
        softmax_row(sc, c->T);
        memset(cx, 0, HD * sizeof(*cx));
        for (int t = 0; t < c->T; t++)
            kv16_axpy(cx, sc[t], v + (size_t)t * HD, HD);
    }
}

static void sgemv_once(Cell *c) {
    const float scale = 1.f / sqrtf((float)HD);
    /* Kept serial: Accelerate owns its thread pool. This is the analogous
     * scheduling policy to the adopted prefill SGEMM path. */
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / Q_PER_KV;
        const float *q = c->q + (size_t)hh * HD;
        const float *k = c->kf + (size_t)kvh * c->T * HD;
        const float *v = c->vf + (size_t)kvh * c->T * HD;
        float *sc = c->scores + (size_t)hh * c->T;
        float *cx = c->ctx + (size_t)hh * HD;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, c->T, HD, scale, k, HD, q, 1, 0.f, sc, 1);
        softmax_row(sc, c->T);
        cblas_sgemv(CblasRowMajor, CblasTrans, c->T, HD, 1.f, v, HD, sc, 1, 0.f, cx, 1);
    }
}

static void sgemv_once_outer_omp(Cell *c) {
    const float scale = 1.f / sqrtf((float)HD);
    /* This is the like-for-like scheduling check requested after C27 r1:
     * independent heads are dispatched exactly as scalar_once dispatches them.
     * Run this binary with VECLIB_MAXIMUM_THREADS=1 and =6 separately: the
     * former avoids nested BLAS pools, while the latter measures oversubscription. */
#pragma omp parallel for schedule(static)
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / Q_PER_KV;
        const float *q = c->q + (size_t)hh * HD;
        const float *k = c->kf + (size_t)kvh * c->T * HD;
        const float *v = c->vf + (size_t)kvh * c->T * HD;
        float *sc = c->scores + (size_t)hh * c->T;
        float *cx = c->ctx + (size_t)hh * HD;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, c->T, HD, scale, k, HD, q, 1, 0.f, sc, 1);
        softmax_row(sc, c->T);
        cblas_sgemv(CblasRowMajor, CblasTrans, c->T, HD, 1.f, v, HD, sc, 1, 0.f, cx, 1);
    }
}

static double elapsed(int reps, void (*fn)(Cell *), Cell *c) {
    double t0 = now_s();
    for (int i = 0; i < reps; i++) {
        fn(c);
        c->checksum += c->ctx[0] + c->ctx[(H - 1) * HD + HD - 1];
    }
    return now_s() - t0;
}

static void widen(Cell *c) {
    kv16_unpack((float *)c->kf, c->kh, (int64_t)KVH * c->T * HD);
    kv16_unpack((float *)c->vf, c->vh, (int64_t)KVH * c->T * HD);
}

static void maxdiff(const float *a, const float *b, size_t n, double *abs, double *rel) {
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > *abs) *abs = d;
        double r = d / (fabs((double)a[i]) > 0 ? fabs((double)a[i]) : 1.0);
        if (r > *rel) *rel = r;
    }
}

int main(void) {
    const int shapes[] = {4096, 12288, 24576, 49152};
    const int reps[] = {10, 5, 3, 2};
    printf("c27 decode-attention gate: hd=%d H=%d KVH=%d OMP=%s\n",
           HD, H, KVH,
#if defined(_OPENMP)
           "on"
#else
           "off"
#endif
    );
    volatile double total_checksum = 0;
    for (unsigned cell = 0; cell < sizeof(shapes) / sizeof(*shapes); cell++) {
        int T = shapes[cell], nrep = reps[cell];
        size_t kvn = (size_t)KVH * T * HD;
        Cell c = {.T = T};
        c.q = xalloc((size_t)H * HD * sizeof(float));
        c.kh = xalloc(kvn * sizeof(uint16_t));
        c.vh = xalloc(kvn * sizeof(uint16_t));
        c.kf = xalloc(kvn * sizeof(float));
        c.vf = xalloc(kvn * sizeof(float));
        c.scores = xalloc((size_t)H * T * sizeof(float));
        c.ctx = xalloc((size_t)H * HD * sizeof(float));
        for (int i = 0; i < H * HD; i++) ((float *)c.q)[i] = frand();
        for (size_t i = 0; i < kvn; i++) {
            ((uint16_t *)c.kh)[i] = kv16_from(frand());
            ((uint16_t *)c.vh)[i] = kv16_from(frand());
        }

        double scalar = elapsed(nrep, scalar_once, &c) / nrep;
        float *sc_ref = xalloc((size_t)H * T * sizeof(float));
        float *cx_ref = xalloc((size_t)H * HD * sizeof(float));
        memcpy(sc_ref, c.scores, (size_t)H * T * sizeof(float));
        memcpy(cx_ref, c.ctx, (size_t)H * HD * sizeof(float));

        double w0 = now_s();
        widen(&c);
        double widen_s = now_s() - w0;
        double warm = elapsed(nrep, sgemv_once, &c) / nrep;
        double outer = elapsed(nrep, sgemv_once_outer_omp, &c) / nrep;
        double sc_abs = 0, sc_rel = 0, cx_abs = 0, cx_rel = 0;
        maxdiff(sc_ref, c.scores, (size_t)H * T, &sc_abs, &sc_rel);
        maxdiff(cx_ref, c.ctx, (size_t)H * HD, &cx_abs, &cx_rel);
        printf("T=%d reps=%d | scalar %.6fs | widen %.6fs | serial-sgemv %.6fs"
               " | outer-omp-sgemv %.6fs | widen+serial %.6fs"
               " | serial speedup %.2fx | outer speedup %.2fx | cold speedup %.2fx"
               " | score maxdiff abs %.3e rel %.3e | ctx abs %.3e rel %.3e"
               " | fp32 mirror %.1f MiB\n",
               T, nrep, scalar, widen_s, warm, outer, widen_s + warm,
               scalar / warm, scalar / outer, scalar / (widen_s + warm),
               sc_abs, sc_rel, cx_abs, cx_rel,
               (double)(2 * kvn * sizeof(float)) / (1024.0 * 1024.0));
        total_checksum += c.checksum;
        free((void *)c.q); free((void *)c.kh); free((void *)c.vh);
        free((void *)c.kf); free((void *)c.vf); free(c.scores); free(c.ctx);
        free(sc_ref); free(cx_ref);
    }
    printf("checksum %.9g\n", (double)total_checksum);
    return total_checksum == 0; /* consume results without imposing a numerical gate here */
}
