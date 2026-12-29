/* test_iq_q8k: the low-bit rows against a Q8_K activation (gq_dot_iq_q8k, ggml_quants.h: IQ1_S, IQ1_M, IQ2_XXS), the
 * host pool's decode dots.
 *
 *   test_iq_q8k        for each type, rows with random codes and scales against random activations: the kernel
 *                      against the same sum in double (the row dequantized by gq_dequant_row times the activation's
 *                      Q8_K codes and scale, block by block), within 1e-5 of the sum of the terms' magnitudes - an
 *                      index, sign or scale taken wrong is off by far more. Run with the pdep form (BMI2, GQ_PDEP_FAST)
 *                      and without (-mno-bmi2) to cover both. Exit 0 on a build without AVX2, where it is not taken.
 *
 *   gcc -O3 -march=native -I. tests/test_iq_q8k.c -lm */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../ggml_quants.h"

#ifndef GQ_IQ1S_Q8K
int main(void) { puts("test_iq_q8k: no AVX2 in this build, nothing to check (gq_dot_iq_q8k is not built)"); return 0; }
#else
static uint64_t rng = 88172645463325252ULL;
static inline uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }
static uint16_t f16_of(float v) { return (uint16_t)_cvtss_sh(v, 0); }
/* a row of n of type t: random codes, f16 scales in a sane range */
static void fill(int t, uint8_t *b, int n) {
    const int bs = t == GQ_IQ1_S ? 50 : t == GQ_IQ1_M ? 56 : 66;
    for (int k = 0; k < bs * (n / 256); k++) b[k] = (uint8_t)rnd();
    for (int i = 0; i < n / 256; i++, b += bs) {
        const uint16_t d = f16_of(0.001f + (rnd() % 1000) * 1e-5f);
        if (t == GQ_IQ1_M)   /* the block's f16 scale in the top nibbles of its four scale words */
            for (int k = 0; k < 4; k++) b[48 + 2 * k + 1] = (uint8_t)((b[48 + 2 * k + 1] & 0x0f) | (((d >> (4 * k)) & 0xf) << 4));
        else memcpy(b, &d, 2);
    }
}
int main(void) {
    const int types[] = {GQ_IQ1_S, GQ_IQ1_M, GQ_IQ2_XXS}, widths[] = {256, 1024, 5120};
    const char *names[] = {"IQ1_S", "IQ1_M", "IQ2_XXS"};
    int bad = 0;
    for (int ti = 0; ti < 3; ti++)
        for (int wi = 0; wi < 3; wi++) {
            const int t = types[ti], n = widths[wi], R = 64;
            const size_t rb = (size_t)gq_row_bytes(t, n);
            uint8_t *w = malloc(rb * R); float *x = malloc(n * sizeof(float)), *wf = malloc(n * sizeof(float));
            gq_q8k *q = malloc(sizeof(gq_q8k) * (n / 256));
            for (int r = 0; r < R; r++) fill(t, w + r * rb, n);
            for (int i = 0; i < n; i++) x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f * (i % 97 == 0 ? 8.f : 1.f);
            gq_q8k_set(x, n, q);
            double worst = 0;
            for (int r = 0; r < R; r++) {
                gq_dequant_row(t, w + r * rb, wf, n);
                double ref = 0, mag = 0;
                for (int i = 0; i < n; i++) {
                    const double v = (double)wf[i] * q[i / 256].qs[i % 256] * q[i / 256].d;
                    ref += v; mag += fabs(v);
                }
                const double got = gq_dot_iq_q8k(t, n, w + r * rb, q), e = mag > 0 ? fabs(got - ref) / mag : fabs(got);
                if (e > worst) worst = e;
            }
            const int ok = worst < 1e-5;
            bad += !ok;
            printf("%-8s n %5d: worst |kernel - double| / sum |terms| %.2e %s\n", names[ti], n, worst, ok ? "ok" : "FAIL");
            free(w); free(x); free(wf); free(q);
        }
    printf("test_iq_q8k: %s (pdep %s)\n", bad ? "FAILED" : "all ok", GQ_PDEP_FAST ? "on" : "off");
    return bad != 0;
}
#endif
