/* test_mxfp4_cpu: quant.h's CPU MXFP4 matmuls (Kimi K3's and MiMo's routed experts) against a double reference of the
 * same codes and scales: matmul_mxfp4 (float activations; AVX2, NEON or the scalar loop) within float rounding, and
 * matmul_mxfp4_i8 (activations quantized per 32 by mxfp4_qx; AVX2, NEON's sdot or the scalar loop) against the
 * reference on those quantized activations. Rows a whole number of groups and not (the scalar tail). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../quant.h"

static int fails;
static unsigned rng = 12345;
static unsigned rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }
static float frnd(void) { return (float)((int)(rnd() % 2001) - 1000) / 1000.0f; }

static double wv(const uint8_t *q4, const uint8_t *e8, int I, int o, int i) {
    const uint8_t b = q4[(size_t)o * ((I + 1) / 2) + i / 2];
    const int nib = (i & 1) ? b >> 4 : b & 15;
    return (double)mx4_lut[nib] * ldexp(1.0, (int)e8[(size_t)o * ((I + 31) / 32) + i / 32] - 127);
}

static void one(int S, int I, int O) {
    const int rb = (I + 1) / 2, ng = (I + 31) / 32;
    uint8_t *q4 = malloc((size_t)O * rb), *e8 = malloc((size_t)O * ng);
    float *x = malloc((size_t)S * I * sizeof(float)), *y = malloc((size_t)S * O * sizeof(float));
    for (size_t i = 0; i < (size_t)O * rb; i++) q4[i] = (uint8_t)rnd();
    for (size_t i = 0; i < (size_t)O * ng; i++) e8[i] = (uint8_t)(120 + rnd() % 10);
    for (size_t i = 0; i < (size_t)S * I; i++) x[i] = frnd();
    double worst = 0, scale = 0;
    matmul_mxfp4(y, x, q4, e8, S, I, O);
    for (int s = 0; s < S; s++)
        for (int o = 0; o < O; o++) {
            double r = 0;
            for (int i = 0; i < I; i++) r += (double)x[(size_t)s * I + i] * wv(q4, e8, I, o, i);
            if (fabs(r) > scale) scale = fabs(r);
            double e = fabs(y[(size_t)s * O + o] - r);
            if (e > worst) worst = e;
        }
    const double rel = scale > 0 ? worst / scale : worst;
    printf("  matmul_mxfp4     S %d I %4d O %3d: worst error %.2e of the largest output\n", S, I, O, rel);
    if (!(rel < 1e-5)) { printf("FAIL: matmul_mxfp4 S %d I %d O %d (%.3g)\n", S, I, O, rel); fails++; }
    {   /* a batch decodes a group once for up to four rows (mx4_dot_n): every row keeps mx4_dot_row's bytes */
        int diff = 0;
        for (int s = 0; s < S; s++)
            for (int o = 0; o < O; o++) {
                const float one = mx4_dot_row(q4 + (size_t)o * rb, e8 + (size_t)o * ng, x + (size_t)s * I, I);
                diff += memcmp(&one, &y[(size_t)s * O + o], sizeof one) != 0;
            }
        if (diff) { printf("FAIL: matmul_mxfp4 S %d I %d O %d: %d outputs differ from mx4_dot_row\n", S, I, O, diff); fails++; }
    }
    if (I % 32 == 0) {   /* the int8 path: the same quantized activations as the kernel, through mxfp4_qx */
        int8_t *xq = malloc((size_t)S * I); float *xsc = malloc((size_t)S * ng * sizeof(float));
        mxfp4_qx(x, S, I, xq, xsc);
        matmul_mxfp4_i8(y, x, q4, e8, S, I, O);
        worst = 0; scale = 0;
        for (int s = 0; s < S; s++)
            for (int o = 0; o < O; o++) {
                double r = 0;
                for (int i = 0; i < I; i++)
                    r += (double)xq[(size_t)s * I + i] * xsc[(size_t)s * ng + i / 32] * wv(q4, e8, I, o, i);
                if (fabs(r) > scale) scale = fabs(r);
                double e = fabs(y[(size_t)s * O + o] - r);
                if (e > worst) worst = e;
            }
        const double r2 = scale > 0 ? worst / scale : worst;
        printf("  matmul_mxfp4_i8  S %d I %4d O %3d: worst error %.2e of the largest output\n", S, I, O, r2);
        if (!(r2 < 1e-5)) { printf("FAIL: matmul_mxfp4_i8 S %d I %d O %d (%.3g)\n", S, I, O, r2); fails++; }
        free(xq); free(xsc);
    }
    free(q4); free(e8); free(x); free(y);
}

int main(void) {
    static const int shapes[][3] = {{1, 64, 8}, {1, 2048, 17}, {3, 512, 9}, {2, 4096, 5}, {1, 48, 6}, {2, 100, 3}, {9, 256, 7}, {5, 96, 4}};
    for (size_t k = 0; k < sizeof shapes / sizeof *shapes; k++) one(shapes[k][0], shapes[k][1], shapes[k][2]);
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
