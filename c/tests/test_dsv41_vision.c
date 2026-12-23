/* deepseek_v41.c: the CPU kernels of the vision tower give the bits of the code
 * they replace.
 *
 * - vision_rows against mvb_rows, and vision_rows_cpu (8 patches per tile) against
 *   mvb_cpu patch by patch, at the edges of the tiles and of the weight bands, with
 *   strided input and output (the padding of a strided output stays untouched).
 * - vision_attention_avx2 against a scalar reference that keeps the order and the
 *   rounding of the plain loop in vision_forward as GCC 13 builds it: a score is
 *   rounded products added in the order of d, then times the scale; an output is
 *   fused multiply-adds in the order of j. The plain loop itself is not the
 *   reference: whether a compiler contracts `dot += qi[d] * kj[d]` into an FMA is
 *   its own choice.
 *
 * Without AVX2 and FMA the kernels are not built: then only vision_rows (which is
 * mvb_rows there) is checked. */
#define main dsv41_main_unused
#include "../deepseek_v41.c"
#undef main

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails;
static void check(int ok, const char *what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) g_fails++;
}

static uint32_t g_rng = 20261218u;
static float uniform(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((g_rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

static uint16_t bf16_of(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void *alloc_or_die(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}

/* y = W x for `rows` patches through vision_rows, against mvb_rows and (with AVX2)
 * vision_rows_cpu against mvb_cpu patch by patch. Strides wider than the rows. */
static void check_rows(int O, int I, int rows) {
    const int xstride = I + 8, ystride = O + 3;
    uint16_t *weights = alloc_or_die((size_t)O * I * sizeof(uint16_t));
    float *x = alloc_or_die((size_t)rows * xstride * sizeof(float));
    float *y = alloc_or_die((size_t)rows * ystride * sizeof(float));
    float *ref = alloc_or_die((size_t)rows * ystride * sizeof(float));
    for (size_t i = 0; i < (size_t)O * I; i++) weights[i] = bf16_of(uniform() * 0.25f);
    for (size_t i = 0; i < (size_t)rows * xstride; i++) x[i] = uniform() * 4.0f;
    WB w = { .w = weights, .O = O, .I = I };

    memset(y, 0xa5, (size_t)rows * ystride * sizeof(float));
    memset(ref, 0xa5, (size_t)rows * ystride * sizeof(float));
    vision_rows(y, ystride, &w, x, xstride, rows);
    mvb_rows(ref, ystride, &w, x, xstride, rows);
    char msg[160];
    snprintf(msg, sizeof(msg), "vision_rows %dx%d, %d patches: the bits of mvb_rows, padding untouched", O, I, rows);
    check(memcmp(y, ref, (size_t)rows * ystride * sizeof(float)) == 0, msg);

#if defined(__AVX2__)
    if (I % 8 == 0) {
        memset(y, 0x5a, (size_t)rows * ystride * sizeof(float));
        vision_rows_cpu(y, ystride, &w, x, xstride, rows);
        int same = 1;
        for (int r = 0; r < rows; r++) {
            mvb_cpu(ref + (size_t)r * ystride, &w, x + (size_t)r * xstride);
            same &= memcmp(y + (size_t)r * ystride, ref + (size_t)r * ystride, (size_t)O * sizeof(float)) == 0;
            for (int o = O; o < ystride; o++) {
                uint32_t pad;
                memcpy(&pad, y + (size_t)r * ystride + o, sizeof(pad));
                same &= pad == 0x5a5a5a5au;
            }
        }
        snprintf(msg, sizeof(msg), "vision_rows_cpu %dx%d, %d patches: mvb_cpu's bits patch by patch", O, I, rows);
        check(same, msg);
    }
#endif
    free(weights); free(x); free(y); free(ref);
}

#if defined(__AVX2__) && defined(__FMA__)
/* The plain loop's order and rounding, written so that no compiler can change them:
 * the volatile product is rounded before the add, the value sum is fmaf. */
static void attention_reference(float *out, const float *q, const float *k, const float *val,
                                int n, int heads, int vd, float scale) {
    int hd = vd / heads;
    float *scores = alloc_or_die((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++)
        for (int h = 0; h < heads; h++) {
            const float *qi = q + (size_t)i * vd + (size_t)h * hd;
            float best = -INFINITY;
            for (int j = 0; j < n; j++) {
                const float *kj = k + (size_t)j * vd + (size_t)h * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) {
                    volatile float product = qi[d] * kj[d];
                    dot = dot + product;
                }
                scores[j] = dot * scale;
                if (scores[j] > best) best = scores[j];
            }
            float total = 0.0f;
            for (int j = 0; j < n; j++) { scores[j] = expf(scores[j] - best); total += scores[j]; }
            float *dst = out + (size_t)i * vd + (size_t)h * hd;
            for (int d = 0; d < hd; d++) dst[d] = 0.0f;
            for (int j = 0; j < n; j++) {
                const float *vj = val + (size_t)j * vd + (size_t)h * hd;
                float weight = scores[j] / total;
                for (int d = 0; d < hd; d++) dst[d] = fmaf(weight, vj[d], dst[d]);
            }
        }
    free(scores);
}

static void check_attention(int n, int heads) {
    const int vd = heads * 64;
    const size_t count = (size_t)n * vd;
    float *q = alloc_or_die(count * sizeof(float)), *k = alloc_or_die(count * sizeof(float));
    float *val = alloc_or_die(count * sizeof(float));
    float *out = alloc_or_die(count * sizeof(float)), *ref = alloc_or_die(count * sizeof(float));
    for (size_t i = 0; i < count; i++) { q[i] = uniform() * 3.0f; k[i] = uniform() * 3.0f; val[i] = uniform(); }
    float scale = 1.0f / sqrtf(64.0f);
    memset(out, 0xa5, count * sizeof(float));
    int done = vision_attention_avx2(out, q, k, val, n, heads, vd, scale);
    attention_reference(ref, q, k, val, n, heads, vd, scale);
    char msg[160];
    snprintf(msg, sizeof(msg), "vision_attention_avx2, %d patches, %d heads: the reference's bits", n, heads);
    check(done == 1 && memcmp(out, ref, count * sizeof(float)) == 0, msg);
    free(q); free(k); free(val); free(out); free(ref);
}
#endif

int main(void) {
    /* bands: 131072 / I rows, from 8 to 256. 8192 wide gives bands of 16 rows,
     * 40 outputs three bands, the last one short. Tiles: 8 patches. */
    static const int patches[] = { 1, 7, 8, 9, 16, 17 };
    for (size_t p = 0; p < sizeof(patches) / sizeof(patches[0]); p++) {
        check_rows(40, 8192, patches[p]);
        check_rows(300, 64, patches[p]);
        check_rows(24, 1024, patches[p]);
    }
    check_rows(33, 12, 9);   /* not a multiple of 8 wide: mvb_rows itself */
#if defined(__AVX2__) && defined(__FMA__)
    static const int sizes[] = { 1, 5, 63, 64, 65, 129 };
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) check_attention(sizes[s], 2);
    check_attention(70, 16);
    float none[96] = {0};
    check(vision_attention_avx2(none, none, none, none, 1, 2, 96, 1.0f) == 0,
          "vision_attention_avx2 leaves a head size other than 64 to the plain loop");
#else
    printf("SKIP vision_attention_avx2 and vision_rows_cpu: no AVX2 and FMA in this build\n");
#endif
    printf("%s: %d failure(s)\n", g_fails ? "FAIL" : "OK", g_fails);
    return g_fails != 0;
}
