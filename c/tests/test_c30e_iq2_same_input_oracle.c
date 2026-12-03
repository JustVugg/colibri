/* Diagnostic oracle for native IQ2_XXS GEMV/GEMM divergence.
 *
 * This independently decodes the packed byte fields and computes each
 * quantized-weight/quantized-activation dot in double precision. It is not a
 * replacement for gq_matmul's established CPU reference and introduces no new
 * acceptance tolerance. It shares the repository's canonical IQ2 grid/sign
 * tables, so it tests field layout, scaling, activation identity and reduction,
 * not table provenance. Run on Apple Silicon with Metal and libomp.
 */
#include "../backend_metal.h"
#include "../ggml_quants.h"
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(NDEBUG)
#error "diagnostic assertions must be enabled"
#endif

enum { I = 2048, O = 512, BATCH = 2, PAGE = 16384 };
static uint32_t rng = 0x9e3779b9u;
static uint32_t next_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
}
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v,p,2); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v,p,4); return v; }
static float half_value(uint16_t h) { return gq_f16(h); }

/* Independent scalar reconstruction: each GGUF block is 66 bytes/256 values;
 * one byte of index per 8-grid, one seven-bit sign selector, and one shared
 * scale nibble per 32 values. */
static double oracle_row(const uint8_t *weight, const int8_t *xq,
                         const float *dx, int input_size) {
    double sum = 0.0;
    for (int block = 0; block < input_size / 256; ++block) {
        const uint8_t *w = weight + (size_t)block * 66;
        const double d = (double)half_value(rd16(w));
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t *packed = w + 2 + (size_t)sb * 8;
            const uint32_t indices = rd32(packed);
            const uint32_t metadata = rd32(packed + 4);
            const unsigned scale_nibble = metadata >> 28;
            const double rational_scale = d * (double)(1u + 2u * scale_nibble) / 8.0;
            int32_t dot = 0;
            for (int lane = 0; lane < 4; ++lane) {
                const unsigned index = (indices >> (8 * lane)) & 0xffu;
                const unsigned sign_index = (metadata >> (7 * lane)) & 0x7fu;
                const uint8_t sign_mask = GGML_KSIGNS_IQ2XS[sign_index];
                for (int j = 0; j < 8; ++j) {
                    const int weight_code = GGML_IQ2XXS_GRID[index * 8u + (unsigned)j];
                    const int signed_code = (sign_mask & (1u << j)) ? -weight_code : weight_code;
                    const int activation_code = xq[block * 256 + sb * 32 + lane * 8 + j];
                    dot += signed_code * activation_code;
                }
            }
            const float activation_scale = dx[block * 8 + sb];
            sum += (double)dot * rational_scale * (double)activation_scale;
        }
    }
    return sum;
}

/* Reconstruct the per-subblock int dot and apply float32-decoded scale factors,
 * but sum those terms in double. This separates scale/decode semantics from the
 * final reduction order while remaining distinct from the CPU SIMD reduction. */
static long double oracle_elementwise_row(const uint8_t *weight, const int8_t *xq,
                                          const float *dx, int input_size) {
    long double sum = 0.0L;
    for (int block = 0; block < input_size / 256; ++block) {
        const uint8_t *w = weight + (size_t)block * 66;
        const long double d = (long double)half_value(rd16(w));
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t *packed = w + 2 + (size_t)sb * 8;
            const uint32_t indices = rd32(packed), metadata = rd32(packed + 4);
            const unsigned nibble = metadata >> 28;
            const long double scale = d * (0.5L + (long double)nibble) * 0.25L *
                                      (long double)dx[block * 8 + sb];
            for (int lane = 0; lane < 4; ++lane) {
                const unsigned index = (indices >> (8 * lane)) & 0xffu;
                const unsigned sign_index = (metadata >> (7 * lane)) & 0x7fu;
                const uint8_t signs = GGML_KSIGNS_IQ2XS[sign_index];
                for (int j = 0; j < 8; ++j) {
                    int code = GGML_IQ2XXS_GRID[index * 8u + (unsigned)j];
                    if (signs & (1u << j)) code = -code;
                    sum += scale * (long double)code *
                           (long double)xq[block * 256 + sb * 32 + lane * 8 + j];
                }
            }
        }
    }
    return sum;
}

static double oracle_float_scale_row(const uint8_t *weight, const int8_t *xq,
                                     const float *dx, int input_size) {
    double sum = 0.0;
    for (int block = 0; block < input_size / 256; ++block) {
        const uint8_t *w = weight + (size_t)block * 66;
        const float d = half_value(rd16(w));
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t *packed = w + 2 + (size_t)sb * 8;
            const uint32_t indices = rd32(packed), metadata = rd32(packed + 4);
            const unsigned nibble = metadata >> 28;
            const float block_scale = d * (0.5f + (float)nibble) * 0.25f;
            int32_t dot = 0;
            for (int lane = 0; lane < 4; ++lane) {
                const unsigned index = (indices >> (8 * lane)) & 0xffu;
                const unsigned sign_index = (metadata >> (7 * lane)) & 0x7fu;
                const uint8_t signs = GGML_KSIGNS_IQ2XS[sign_index];
                for (int j = 0; j < 8; ++j) {
                    int code = GGML_IQ2XXS_GRID[index * 8u + (unsigned)j];
                    if (signs & (1u << j)) code = -code;
                    dot += code * (int)xq[block * 256 + sb * 32 + lane * 8 + j];
                }
            }
            sum += (double)dot * (double)(block_scale * dx[block * 8 + sb]);
        }
    }
    return sum;
}

static void scalar_quant(const float *x, int8_t *q, float *d, int n) {
    assert(n % 32 == 0);
    for (int b = 0; b < n / 32; ++b) {
        const float *v = x + b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) if (fabsf(v[j]) > amax) amax = fabsf(v[j]);
        d[b] = amax / 127.f;
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        for (int j = 0; j < 32; ++j) {
            long rounded = lrintf(v[j] * inv);
            if (rounded > 127) rounded = 127;
            if (rounded < -127) rounded = -127;
            q[b * 32 + j] = (int8_t)rounded;
        }
    }
}

static void fill_weights(uint8_t *weights, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) weights[i] = (uint8_t)next_u32();
    for (int o = 0; o < O; ++o)
        for (int b = 0; b < I / 256; ++b) {
            uint8_t *block = weights + (size_t)o * (I / 256) * 66 + b * 66;
            block[0] = 0x00; block[1] = 0x3c; /* finite half 1.0 */
        }
}
static int bits_equal(float a, float b) { return memcmp(&a,&b,sizeof a)==0; }

int main(void) {
    assert(fesetround(FE_TONEAREST) == 0);
    const size_t weight_bytes = (size_t)O * (I / 256) * 66;
    const size_t alloc_bytes = (weight_bytes + PAGE - 1) & ~(size_t)(PAGE - 1);
    void *aligned = NULL;
    assert(posix_memalign(&aligned, PAGE, alloc_bytes) == 0 && aligned);
    uint8_t *weights = aligned;
    memset(weights, 0, alloc_bytes);
    fill_weights(weights, weight_bytes);

    float x[BATCH * I];
    for (int row = 0; row < BATCH; ++row)
        for (int i = 0; i < I; ++i) {
            const int centered = (int)(next_u32() % 2001u) - 1000;
            x[row * I + i] = (float)centered * 0.001f + (float)row * 0.013f;
        }
    gq_act activation = {0};
    assert(gq_act_set(&activation, x, BATCH, I) == 0);
    int8_t expected_q[BATCH * I];
    float expected_d[BATCH * (I / 32)];
    for (int row = 0; row < BATCH; ++row)
        scalar_quant(x + row * I, expected_q + row * I,
                     expected_d + row * (I / 32), I);
    assert(memcmp(expected_q, activation.q, sizeof expected_q) == 0);
    assert(memcmp(expected_d, activation.d, sizeof expected_d) == 0);

    float cpu_rows[BATCH * O], cpu_single[BATCH * O];
    float gpu_row[O], gpu_batch[BATCH * O];
    gq_matmul_act(cpu_rows, &activation, weights, GQ_IQ2_XXS, O);
    int cpu_rowdiff = 0;
    for (int r = 0; r < BATCH; ++r) {
        gq_act one = activation;
        one.S = 1;
        one.q = activation.q + (int64_t)r * I;
        one.d = activation.d + (int64_t)r * (I / 32);
        one.s = activation.s + (int64_t)r * (I / 16);
        one.l4 = activation.l4 + (int64_t)r * (I / 4);
        gq_matmul_act(cpu_single + r * O, &one, weights, GQ_IQ2_XXS, O);
        const uint8_t *row_weight = weights;
        const double exact = oracle_row(row_weight, activation.q + r * I,
                                        activation.d + r * (I / 32), I);
        const long double elementwise = oracle_elementwise_row(row_weight,
                                        activation.q + r * I,
                                        activation.d + r * (I / 32), I);
        assert(fabsl((long double)exact - elementwise) <=
               1e-10L * (1.0L + fabsl(elementwise)));
        for (int o = 0; o < O; ++o)
            cpu_rowdiff |= !bits_equal(cpu_single[r * O + o], cpu_rows[r * O + o]);
        printf("activation_row=%d cpu_s1_o0=%.9g cpu_s2_o0=%.9g "
               "oracle_o0=%.12g elementwise_o0=%.12Lg\n", r,
               cpu_single[r * O], cpu_rows[r * O],
               oracle_float_scale_row(weights, activation.q + r * I,
                   activation.d + r * (I / 32), I), elementwise);
    }

    assert(coli_metal_init());
    assert(coli_metal_register_checked(weights, alloc_bytes));
    assert(coli_metal_iq2_xxs_gemv(NULL, gpu_row, activation.q, activation.d,
                                   weights, I, O));
    assert(coli_metal_iq2_xxs_gemm(NULL, gpu_batch, activation.q, activation.d,
                                   weights, BATCH, I, O));
    int gpu_rowdiff = 0;
    double max_cpu_s1_oracle = 0.0, max_cpu_s2_oracle = 0.0;
    double max_metal_s2_oracle = 0.0, signal = 0.0;
    for (int o = 0; o < O; ++o)
        gpu_rowdiff |= !bits_equal(gpu_row[o], gpu_batch[o]);
    for (int r = 0; r < BATCH; ++r) for (int o = 0; o < O; ++o) {
        const uint8_t *row_weight = weights + (size_t)o * (I / 256) * 66;
        const double oracle = oracle_float_scale_row(row_weight,
            activation.q + (int64_t)r * I,
            activation.d + (int64_t)r * (I / 32), I);
        const double ec1 = fabs((double)cpu_single[r * O + o] - oracle);
        const double ec2 = fabs((double)cpu_rows[r * O + o] - oracle);
        const double em2 = fabs((double)gpu_batch[r * O + o] - oracle);
        if (ec1 > max_cpu_s1_oracle) max_cpu_s1_oracle = ec1;
        if (ec2 > max_cpu_s2_oracle) max_cpu_s2_oracle = ec2;
        if (em2 > max_metal_s2_oracle) max_metal_s2_oracle = em2;
        if (fabs(oracle) > signal) signal = fabs(oracle);
    }
    printf("cpu_S1_vs_S2_bitwise=%s metal_S1_vs_S2_row0_bitwise=%s "
           "max_abs_cpu_s1_vs_oracle=%.9g max_abs_cpu_s2_vs_oracle=%.9g "
           "max_abs_metal_s2_vs_oracle=%.9g normalized_by_peak=%.9g/%.9g/%.9g\n",
           cpu_rowdiff ? "different" : "identical",
           gpu_rowdiff ? "different" : "identical",
           max_cpu_s1_oracle, max_cpu_s2_oracle, max_metal_s2_oracle,
           max_cpu_s1_oracle / (signal + 1e-12),
           max_cpu_s2_oracle / (signal + 1e-12),
           max_metal_s2_oracle / (signal + 1e-12));
    assert(!cpu_rowdiff);
    assert(!gpu_rowdiff);

    /* Mutation controls establish that the independent calculation consumes
     * packed weights and exact activation codes, not a cached CPU/GPU result. */
    const double before_w = oracle_float_scale_row(weights, activation.q, activation.d, I);
    uint8_t saved = weights[2];
    weights[2] ^= 1u;
    const double after_w = oracle_float_scale_row(weights, activation.q, activation.d, I);
    weights[2] = saved;
    int8_t changed_q[I]; memcpy(changed_q, activation.q, sizeof changed_q);
    changed_q[0] = changed_q[0] == 127 ? 126 : (int8_t)(changed_q[0] + 1);
    const double before_x = oracle_float_scale_row(weights, activation.q, activation.d, I);
    const double after_x = oracle_float_scale_row(weights, changed_q, activation.d, I);
    printf("mutation_delta_weight=%.12g mutation_delta_activation=%.12g\n",
           after_w - before_w, after_x - before_x);
    assert(after_w != before_w);
    assert(after_x != before_x);

    coli_metal_unregister(weights);
    coli_metal_shutdown();
    gq_act_free(&activation);
    free(weights);
    return 0;
}
