/* Benchmark of the vision tower's CPU kernels in deepseek_v41.c, with random data at
 * the shapes of V4.1's vision tower (16 heads of 64, 32 layers, the aligner into 5120):
 *
 * - the projections: mvb_cpu once for each patch (what mvb_rows does on the CPU)
 *   against vision_rows_cpu (8 patches per tile), for qkv, o, w1 and w2 of a layer and
 *   the two matrices of the aligner;
 * - the attention of one layer: the plain loop of vision_forward (a copy below)
 *   against vision_attention_avx2.
 *
 * It prints the values that differ and the times, and adds them up for one image
 * (32 layers and the aligner). The copy of the plain loop is built by the compiler
 * at hand: GCC 13 gives it the kernel's bits, another compiler may contract its
 * score into an FMA. Needs AVX2 and FMA. From c/:
 *
 *   cc -O3 -march=native -fopenmp tests/bench_dsv41_vision.c -o bench_dsv41_vision -lm -lpthread
 *   OMP_NUM_THREADS=24 ./bench_dsv41_vision [patches, 6624] [aligner rows, 744] */
#define main dsv41_main_unused
#include "../deepseek_v41.c"
#undef main

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__) && defined(_OPENMP)
#include <omp.h>

typedef struct { const char *name; int O, I, xstride, aligner; } Shape;
static const Shape SHAPES[] = {
    {"qkv", 3072, 1024, 1024, 0}, {"o", 1024, 1024, 1024, 0}, {"w1", 5632, 1024, 1024, 0},
    {"w2", 1024, 2816, 5632, 0}, {"align_w1", 5120, 9216, 9216, 1}, {"align_w2", 5120, 5120, 5120, 1},
};

static uint32_t g_rng = 20261218u;
static float uniform(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((g_rng >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

static size_t differ(const float *a, const float *b, size_t n) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) count += memcmp(a + i, b + i, sizeof(float)) != 0;
    return count;
}

/* One projection: times of both kernels, the number of values that differ. */
static size_t one_projection(const Shape *s, int rows, double *t_old, double *t_new) {
    WB w = { .O = s->O, .I = s->I };
    w.w = xmalloc((size_t)s->O * s->I * sizeof(uint16_t), "bench weights");
    for (size_t i = 0; i < (size_t)s->O * s->I; i++) {
        float f = uniform() * 0.05f;
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        w.w[i] = (uint16_t)(u >> 16);
    }
    float *x = xmalloc((size_t)rows * s->xstride * sizeof(float), "bench input");
    for (size_t i = 0; i < (size_t)rows * s->xstride; i++) x[i] = uniform();
    float *a = xmalloc((size_t)rows * s->O * sizeof(float), "bench old");
    float *b = xmalloc((size_t)rows * s->O * sizeof(float), "bench new");
    double t0 = omp_get_wtime();
    for (int r = 0; r < rows; r++) mvb_cpu(a + (size_t)r * s->O, &w, x + (size_t)r * s->xstride);
    double t1 = omp_get_wtime();
    vision_rows_cpu(b, s->O, &w, x, s->xstride, rows);
    double t2 = omp_get_wtime();
    *t_old = t1 - t0;
    *t_new = t2 - t1;
    size_t count = differ(a, b, (size_t)rows * s->O);
    free(w.w); free(x); free(a); free(b);
    return count;
}

/* The plain loop of vision_forward, as it stands there. */
static void attention_loop(float *attended, const float *q, const float *k, const float *val,
                           int n, int heads, int vd, float scale) {
    int hd = vd / heads;
    #pragma omp parallel
    {
        float *scores = xmalloc((size_t)n * sizeof(float), "vision scores");
        #pragma omp for collapse(2) schedule(dynamic, 8)
        for (int i = 0; i < n; i++)
            for (int h = 0; h < heads; h++) {
                const float *qi = q + (size_t)i * vd + (size_t)h * hd;
                float best = -INFINITY;
                for (int j = 0; j < n; j++) {
                    const float *kj = k + (size_t)j * vd + (size_t)h * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; d++) dot += qi[d] * kj[d];
                    scores[j] = dot * scale;
                    if (scores[j] > best) best = scores[j];
                }
                float total = 0.0f;
                for (int j = 0; j < n; j++) { scores[j] = expf(scores[j] - best); total += scores[j]; }
                float *dst = attended + (size_t)i * vd + (size_t)h * hd;
                for (int d = 0; d < hd; d++) dst[d] = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float *vj = val + (size_t)j * vd + (size_t)h * hd;
                    float weight = scores[j] / total;
                    for (int d = 0; d < hd; d++) dst[d] += weight * vj[d];
                }
            }
        free(scores);
    }
}

static size_t one_attention(int n, double *t_old, double *t_new) {
    const int heads = 16, vd = 1024;
    const size_t count = (size_t)n * vd;
    float *q = xmalloc(count * sizeof(float), "bench q"), *k = xmalloc(count * sizeof(float), "bench k");
    float *val = xmalloc(count * sizeof(float), "bench v");
    float *a = xmalloc(count * sizeof(float), "bench old"), *b = xmalloc(count * sizeof(float), "bench new");
    for (size_t i = 0; i < count; i++) { q[i] = uniform() * 3.0f; k[i] = uniform() * 3.0f; val[i] = uniform(); }
    float scale = 1.0f / sqrtf(64.0f);
    double t0 = omp_get_wtime();
    attention_loop(a, q, k, val, n, heads, vd, scale);
    double t1 = omp_get_wtime();
    int done = vision_attention_avx2(b, q, k, val, n, heads, vd, scale);
    double t2 = omp_get_wtime();
    *t_old = t1 - t0;
    *t_new = t2 - t1;
    size_t diff = done ? differ(a, b, count) : count;
    free(q); free(k); free(val); free(a); free(b);
    return diff;
}

int main(int argc, char **argv) {
    int patches = argc > 1 ? atoi(argv[1]) : 6624, rows = argc > 2 ? atoi(argv[2]) : 744;
    if (patches < 1 || rows < 1) { fprintf(stderr, "usage: %s [patches] [aligner rows]\n", argv[0]); return 2; }
    double image_old = 0.0, image_new = 0.0, t_old, t_new;
    size_t bad = 0;
    for (size_t s = 0; s < sizeof(SHAPES) / sizeof(SHAPES[0]); s++) {
        const Shape *shape = &SHAPES[s];
        int n = shape->aligner ? rows : patches, times = shape->aligner ? 1 : 32;
        size_t diff = one_projection(shape, n, &t_old, &t_new);
        printf("%-9s %5d x %5d, %5d rows: mvb_cpu per patch %.3f s, vision_rows_cpu %.3f s, %zu values differ\n",
               shape->name, shape->O, shape->I, n, t_old, t_new, diff);
        bad += diff;
        image_old += times * t_old;
        image_new += times * t_new;
    }
    size_t diff = one_attention(patches, &t_old, &t_new);
    printf("attention %5d patches, 16 heads: plain loop %.3f s, vision_attention_avx2 %.3f s, %zu values differ\n",
           patches, t_old, t_new, diff);
    bad += diff;
    image_old += 32 * t_old;
    image_new += 32 * t_new;
    printf("threads=%d, one image (32 layers and the aligner): before %.1f s, after %.1f s\n",
           omp_get_max_threads(), image_old, image_new);
    return bad != 0;
}
#else
int main(void) {
    printf("bench_dsv41_vision needs AVX2, FMA and OpenMP\n");
    return 2;
}
#endif
