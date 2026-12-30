/* test_gq_q8k_set: bit-exactness of gq_q8k_set (ggml_quants.h) against the scalar reference.
 *
 * Covers zero and signed-zero blocks (verifying stale output fields are cleared), single-element
 * position sweeps across all 256 lanes and both signs, opposite-sign first-index tie-breaking
 * across every intra-vector / 32-chunk / endpoint boundary, exact half-integer ties-to-even values
 * and all four IEEE-754 rounding modes (FE_TONEAREST / FE_TOWARDZERO / FE_UPWARD / FE_DOWNWARD),
 * saturation bounds (qs in [-128, 127], bsums in [-2048, 2032]), NaN-tolerant max scan, tail/short
 * n (< 256 and non-multiples of 256), unaligned buffers, and large random stress batches.
 *
 *   gcc -O3 -march=native -I. tests/test_gq_q8k_set.c -lm */
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../ggml_quants.h"

#if defined(__GNUC__) || defined(__clang__)
#define GQ_TEST_NOINLINE __attribute__((noinline))
#else
#define GQ_TEST_NOINLINE
#endif

GQ_TEST_NOINLINE static void gq_q8k_set_ref(const float *x, int n, gq_q8k *y) {
    for (int i = 0; i < n / 256; i++, x += 256) {
        float mx = 0.f, amax = 0.f;
        for (int j = 0; j < 256; j++) {
            const float a = fabsf(x[j]);
            if (a > amax) {
                amax = a;
                mx = x[j];
            }
        }
        if (!amax) {
            y[i].d = 0.f;
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, sizeof y[i].bsums);
            continue;
        }
        const float is = -127.f / mx;
        for (int j = 0; j < 256; j++) {
            const int v = (int)nearbyintf(is * x[j]);
            y[i].qs[j] = (int8_t)(v > 127 ? 127 : v);
        }
        for (int j = 0; j < 16; j++) {
            int sm = 0;
            for (int k = 0; k < 16; k++) sm += y[i].qs[j * 16 + k];
            y[i].bsums[j] = (int16_t)sm;
        }
        y[i].d = 1.f / is;
    }
}

static uint64_t rng = 0x5EED1234CAFEBABEULL;
static inline uint32_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)rng;
}

GQ_TEST_NOINLINE static int compare_case(const char *name, const float *x, int n) {
    const int nb = n / 256;
    const size_t alloc_b = (size_t)(nb + 2);
    gq_q8k *got = (gq_q8k *)malloc(alloc_b * sizeof(gq_q8k));
    gq_q8k *ref = (gq_q8k *)malloc(alloc_b * sizeof(gq_q8k));
    if (!got || !ref) {
        fprintf(stderr, "test_gq_q8k_set: oom in %s\n", name);
        free(got);
        free(ref);
        return 1;
    }
    /* Poison output buffers with sentinel bytes to verify zero-blocks and guard slots. */
    memset(got, 0x5A, alloc_b * sizeof(gq_q8k));
    memset(ref, 0x5A, alloc_b * sizeof(gq_q8k));

    gq_q8k_set(x, n, got + 1);
    gq_q8k_set_ref(x, n, ref + 1);

    int bad = 0;
    if (memcmp(got, ref, sizeof(gq_q8k)) != 0 || memcmp(got + nb + 1, ref + nb + 1, sizeof(gq_q8k)) != 0) {
        fprintf(stderr, "FAIL [%s]: out-of-bounds write past [0..%d)\n", name, nb);
        bad++;
    }
    for (int i = 0; i < nb; i++) {
        const gq_q8k *a = &got[i + 1], *b = &ref[i + 1];
        if (memcmp(&a->d, &b->d, sizeof(float)) != 0) {
            uint32_t da, db;
            memcpy(&da, &a->d, 4);
            memcpy(&db, &b->d, 4);
            fprintf(stderr, "FAIL [%s] blk %d: d got=0x%08x (%.9g) ref=0x%08x (%.9g)\n", name, i, da, a->d, db, b->d);
            bad++;
        }
        if (memcmp(a->qs, b->qs, 256) != 0) {
            for (int j = 0; j < 256; j++) {
                if (a->qs[j] != b->qs[j]) {
                    fprintf(stderr, "FAIL [%s] blk %d qs[%d]: got=%d ref=%d\n", name, i, j, (int)a->qs[j],
                            (int)b->qs[j]);
                    break;
                }
            }
            bad++;
        }
        if (memcmp(a->bsums, b->bsums, sizeof a->bsums) != 0) {
            for (int g = 0; g < 16; g++) {
                if (a->bsums[g] != b->bsums[g]) {
                    fprintf(stderr, "FAIL [%s] blk %d bsums[%d]: got=%d ref=%d\n", name, i, g, (int)a->bsums[g],
                            (int)b->bsums[g]);
                    break;
                }
            }
            bad++;
        }
        if (bad >= 6) break;
    }
    free(got);
    free(ref);
    return bad;
}

static int test_adversarial_24(void) {
    float x[24 * 256];
    memset(x, 0, sizeof x);
    /* Block 0: all +0.0 */
    /* Block 1: all -0.0 */
    for (int j = 0; j < 256; j++) x[1 * 256 + j] = -0.0f;
    /* Block 2: constant +1.0 */
    for (int j = 0; j < 256; j++) x[2 * 256 + j] = 1.0f;
    /* Block 3: constant -1.0 */
    for (int j = 0; j < 256; j++) x[3 * 256 + j] = -1.0f;
    /* Block 4: exact half-integers with mx = +127.0 (is = -1.0) */
    x[4 * 256 + 0] = 127.0f;
    for (int j = 1; j < 256; j++) x[4 * 256 + j] = (float)(j - 128) + 0.5f;
    /* Block 5: exact half-integers with mx = -127.0 (is = +1.0) */
    x[5 * 256 + 0] = -127.0f;
    for (int j = 1; j < 256; j++) x[5 * 256 + j] = (float)(j - 128) + 0.5f;
    /* Block 6..13: opposite-sign ties across lane, 8-vector, 32-chunk, and endpoint boundaries */
    x[6 * 256 + 3] = 5.0f;
    x[6 * 256 + 5] = -5.0f;
    x[6 * 256 + 10] = 2.5f;
    x[7 * 256 + 3] = -5.0f;
    x[7 * 256 + 5] = 5.0f;
    x[7 * 256 + 10] = 2.5f;
    x[8 * 256 + 7] = 9.0f;
    x[8 * 256 + 8] = -9.0f;
    x[8 * 256 + 128] = 4.5f;
    x[9 * 256 + 31] = -9.0f;
    x[9 * 256 + 32] = 9.0f;
    x[9 * 256 + 128] = -4.5f;
    x[10 * 256 + 0] = -7.0f;
    x[10 * 256 + 255] = 7.0f;
    x[10 * 256 + 127] = 3.5f;
    x[11 * 256 + 120] = 13.0f;
    x[11 * 256 + 255] = -13.0f;
    x[11 * 256 + 64] = -6.5f;
    /* Block 12..13: extreme bsums (+2032 and -2032) */
    x[12 * 256 + 0] = 1.0f;
    for (int j = 1; j < 256; j++) x[12 * 256 + j] = -1.0f;
    x[13 * 256 + 0] = -1.0f;
    for (int j = 1; j < 256; j++) x[13 * 256 + j] = 1.0f;
    /* Block 14: large and small normal scales */
    for (int j = 0; j < 256; j++) x[14 * 256 + j] = ((j & 1) ? -1e-20f : 1e-20f) * (float)(j + 1);
    for (int j = 0; j < 256; j++) x[15 * 256 + j] = ((j & 1) ? 1e20f : -1e20f) * (float)(256 - j);
    /* Block 16..23: dense pseudo-random blocks */
    for (int b = 16; b < 24; b++) {
        for (int j = 0; j < 256; j++) {
            x[b * 256 + j] = ((int)(rnd() % 20001) - 10000) * 1e-4f * (j % 37 == 0 ? 11.f : 1.f);
        }
    }
    return compare_case("adversarial_24", x, 24 * 256);
}

static int test_position_and_tie_sweeps(void) {
    int bad = 0;
    /* Every single index 0..255 with both + and - sign */
    float *pos = (float *)calloc(512 * 256, sizeof(float));
    if (!pos) return 1;
    for (int p = 0; p < 256; p++) {
        pos[(size_t)(2 * p) * 256 + p] = 3.75f;
        pos[(size_t)(2 * p + 1) * 256 + p] = -3.75f;
    }
    bad += compare_case("pos_sweep_512", pos, 512 * 256);
    free(pos);

    /* Adjacent and strided opposite-sign ties across all 255 adjacent pairs */
    float *ties = (float *)calloc(255 * 256, sizeof(float));
    if (!ties) return 1;
    for (int p = 0; p < 255; p++) {
        const float s = (p & 1) ? -6.25f : 6.25f;
        ties[(size_t)p * 256 + p] = s;
        ties[(size_t)p * 256 + p + 1] = -s;
        ties[(size_t)p * 256 + ((p + 17) & 255)] = 0.25f * s;
    }
    bad += compare_case("adj_tie_sweep_255", ties, 255 * 256);
    free(ties);
    return bad;
}

static int test_nan_scan(void) {
    /* Verify NaN lanes do not poison amax or break valid max detection. */
    float x[4 * 256];
    const float qnan = nanf("");
    /* Block 0: all NaN => amax == 0 => zeroed block */
    for (int j = 0; j < 256; j++) x[j] = qnan;
    gq_q8k got[4];
    memset(got, 0x5A, sizeof got);
    gq_q8k_set(x, 256, got);
    if (got[0].d != 0.f) {
        fprintf(stderr, "FAIL [nan_all]: expected d == 0, got %g\n", got[0].d);
        return 1;
    }
    for (int j = 0; j < 256; j++) {
        if (got[0].qs[j] != 0) {
            fprintf(stderr, "FAIL [nan_all]: qs[%d] == %d\n", j, (int)got[0].qs[j]);
            return 1;
        }
    }
    for (int g = 0; g < 16; g++) {
        if (got[0].bsums[g] != 0) {
            fprintf(stderr, "FAIL [nan_all]: bsums[%d] == %d\n", g, (int)got[0].bsums[g]);
            return 1;
        }
    }
    /* Block 1: NaN at lane 0, finite max -4.0 at lane 255, other lanes finite 1.0 */
    for (int j = 0; j < 256; j++) x[256 + j] = 1.0f;
    x[256 + 0] = qnan;
    x[256 + 255] = -4.0f;
    gq_q8k_set(x + 256, 256, got + 1);
    const float expect_d = 1.f / (-127.f / -4.0f);
    if (memcmp(&got[1].d, &expect_d, sizeof(float)) != 0 || got[1].qs[255] != -127) {
        fprintf(stderr, "FAIL [nan_lane0]: d=%g expect=%g qs[255]=%d\n", got[1].d, expect_d, (int)got[1].qs[255]);
        return 1;
    }
    /* Block 2: true max -4.0 precedes NaN in the SAME lane of every accumulator (m0..m3).
     * Reversing _mm256_max_ps(abs_v, acc) lets NaN overwrite the accumulator and lose -4.0. */
    for (int acc = 0; acc < 4; acc++) {
        for (int j = 0; j < 256; j++) x[j] = 1.0f;
        x[acc * 8] = -4.0f;
        x[32 + acc * 8] = qnan;
        gq_q8k_set(x, 256, got + 2);
        if (memcmp(&got[2].d, &expect_d, sizeof(float)) != 0 || got[2].qs[acc * 8] != -127) {
            fprintf(stderr, "FAIL [nan_after_max_acc%d]: d=%g expect=%g qs=%d\n", acc, got[2].d, expect_d,
                    (int)got[2].qs[acc * 8]);
            return 1;
        }
    }
    return 0;
}

static int test_rounding_modes_and_edges(void) {
    int bad = 0;
    float x[4 * 256 + 17];
    for (int i = 0; i < 4 * 256 + 17; i++) {
        x[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f;
    }
    /* Exact half-integers + opposite-sign tie in block 0 */
    x[0] = 127.f;
    x[1] = -127.f;
    x[2] = 0.5f;
    x[3] = 1.5f;
    x[4] = -0.5f;
    x[5] = -1.5f;
    /* Non-power-of-two mx where is * mx can exceed 127 by 1 ULP under directed rounding */
    x[256 + 0] = 3.0f;
    x[256 + 1] = -3.0f;

    /* Unaligned input pointer + tail lengths (0, 1, 255, 257, 4*256 + 13) */
    bad += compare_case("len_0", x, 0);
    bad += compare_case("len_255", x, 255);
    bad += compare_case("len_257_unaligned", x + 1, 257);
    bad += compare_case("len_1037_unaligned", x + 3, 4 * 256 + 13);

    /* Check FE_TONEAREST and directed rounding modes */
    const int modes[] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
    const char *mnames[] = {"round_tonearest", "round_towardzero", "round_upward", "round_downward"};
    const int saved = fegetround();
    for (int mi = 0; mi < 4; mi++) {
        if (fesetround(modes[mi]) == 0) {
            bad += compare_case(mnames[mi], x, 4 * 256);
        }
    }
    fesetround(saved);
    return bad;
}

static int test_random_stress(void) {
    const int n_blocks = 1024;
    float *x = (float *)malloc((size_t)n_blocks * 256 * sizeof(float));
    if (!x) return 1;
    for (int i = 0; i < n_blocks * 256; i++) {
        float v = ((int)(rnd() % 40001) - 20000) * 1e-4f;
        if ((rnd() % 97) == 0) v *= 16.f;
        x[i] = v;
    }
    int bad = compare_case("random_stress_1024blk", x, n_blocks * 256);
    free(x);
    return bad;
}

int main(void) {
    int bad = 0;
    bad += test_adversarial_24();
    bad += test_position_and_tie_sweeps();
    bad += test_nan_scan();
    bad += test_rounding_modes_and_edges();
    bad += test_random_stress();
    printf("test_gq_q8k_set: %s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}
