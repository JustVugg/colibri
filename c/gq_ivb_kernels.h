#ifndef GQ_IVB_KERNELS_H
#define GQ_IVB_KERNELS_H
/* gq_ivb_kernels.h -- 128-bit integer-dot kernels for Ivy Bridge / Sandy Bridge-class x86
 * (SSSE3 + SSE4.1, F16C optional; no AVX2, no FMA). Included from ggml_quants.h after
 * gq_f16, gq_rd16, gq_scale_min_k4, GGML_KVALUES_IQ4NL and coli_fmaf_exact are defined.
 *
 * Same integer products as the AVX2 kernels (|w| * sign(x, w) through pmaddubsw/pmaddwd:
 * |w| <= 128 and |x| <= 127 keep every pair sum under 32767). The float steps are mul + add
 * in a fixed per-row order, so a row's bits do not depend on S, as with the AVX2 kernels, but
 * they are not the AVX2/FMA bits (one extra rounding a block). Compiled out when AVX2 and FMA
 * are both on: those builds keep their own kernels. */
#if defined(__SSSE3__) && defined(__SSE4_1__) && !(defined(__AVX2__) && defined(__FMA__))
#define GQ_IVB 1
#include <immintrin.h>
#define GQ_IVB_ROWS 4   /* activation rows a kernel takes at once (GQ_FUSED_ROWS) */

/* 16 int8 weights x 16 int8 activations -> 4 int32 lanes of 4 products each (w signed) */
static inline __m128i gq_ivb_dp16(__m128i w, __m128i x) {
    return _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(w, w), _mm_sign_epi8(x, w)), _mm_set1_epi16(1));
}
/* same with unsigned weights (0..127), no sign step */
static inline __m128i gq_ivb_dpu16(__m128i u, __m128i x) {
    return _mm_madd_epi16(_mm_maddubs_epi16(u, x), _mm_set1_epi16(1));
}
static inline float gq_ivb_hsum(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(v);
}
/* acc + float(p) * sc */
static inline __m128 gq_ivb_acc(__m128 acc, __m128i p, float sc) {
    return _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(p), _mm_set1_ps(sc)));
}

/* One block of 32 activations quantized as gq_quant_act_ref does: same amax, d, 1/d, rounding
 * (cvtps = lrintf in the current mode), clamp to +-127; byte for byte its codes, scales, sums. */
static inline void gq_ivb_quant_block(const float *v, int8_t *q, float *d, int32_t *s16) {
    const __m128 sign = _mm_set1_ps(-0.f);
    __m128 f[8], m;
    for (int k = 0; k < 8; k++) f[k] = _mm_loadu_ps(v + 4 * k);
    m = _mm_andnot_ps(sign, f[0]);
    for (int k = 1; k < 8; k++) m = _mm_max_ps(m, _mm_andnot_ps(sign, f[k]));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    const float amax = _mm_cvtss_f32(m);
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    *d = amax / 127.f;
    const __m128 idv = _mm_set1_ps(id);
    const __m128i lo = _mm_set1_epi32(-127), hi = _mm_set1_epi32(127);
    __m128i c[8];
    for (int k = 0; k < 8; k++)
        c[k] = _mm_min_epi32(_mm_max_epi32(_mm_cvtps_epi32(_mm_mul_ps(f[k], idv)), lo), hi);
    _mm_storeu_si128((__m128i *)q,        _mm_packs_epi16(_mm_packs_epi32(c[0], c[1]), _mm_packs_epi32(c[2], c[3])));
    _mm_storeu_si128((__m128i *)(q + 16), _mm_packs_epi16(_mm_packs_epi32(c[4], c[5]), _mm_packs_epi32(c[6], c[7])));
    if (s16) {
        __m128i t0 = _mm_add_epi32(_mm_add_epi32(c[0], c[1]), _mm_add_epi32(c[2], c[3]));
        __m128i t1 = _mm_add_epi32(_mm_add_epi32(c[4], c[5]), _mm_add_epi32(c[6], c[7]));
        __m128i u = _mm_hadd_epi32(t0, t1);
        u = _mm_hadd_epi32(u, u);
        s16[0] = _mm_cvtsi128_si32(u); s16[1] = _mm_extract_epi32(u, 1);
    }
}

/* y[s * ystride] = row . x_s for S (1..GQ_IVB_ROWS) activation rows. xq/dx/xs are the rows'
 * codes (I each), scales (I/32) and 16-sums (I/16), s apart. S is a constant at each call. */
#define GQ_IVB_VACC() __m128 vacc[GQ_IVB_ROWS]; for (int s_ = 0; s_ < S; s_++) vacc[s_] = _mm_setzero_ps()
#define GQ_IVB_STORE() for (int s_ = 0; s_ < S; s_++) y[(int64_t)s_ * ystride] = gq_ivb_hsum(vacc[s_])
#define GQ_IVB_X(s, off) _mm_loadu_si128((const __m128i *)(xq + (int64_t)(s) * I + (off)))
#define GQ_IVB_DX(s, b) dx[(int64_t)(s) * (I / 32) + (b)]

static inline __attribute__((always_inline)) void gq_ivb_q8_0_body(float *y, int ystride, const uint8_t *row,
        const int8_t *xq, const float *dx, int I, const int S) {
    GQ_IVB_VACC();
    for (int64_t b = 0; b < I / 32; b++) {
        const uint8_t *blk = row + b * 34; const float d = gq_f16(gq_rd16(blk));
        const __m128i w0 = _mm_loadu_si128((const __m128i *)(blk + 2)), w1 = _mm_loadu_si128((const __m128i *)(blk + 18));
        for (int s = 0; s < S; s++) {
            const __m128i p = _mm_add_epi32(gq_ivb_dp16(w0, GQ_IVB_X(s, b * 32)), gq_ivb_dp16(w1, GQ_IVB_X(s, b * 32 + 16)));
            vacc[s] = gq_ivb_acc(vacc[s], p, d * GQ_IVB_DX(s, b));
        }
    }
    GQ_IVB_STORE();
}

static inline __attribute__((always_inline)) void gq_ivb_iq4_xs_body(float *y, int ystride, const uint8_t *row,
        const int8_t *xq, const float *dx, int I, const int S) {
    const __m128i tab = _mm_loadu_si128((const __m128i *)GGML_KVALUES_IQ4NL), m4 = _mm_set1_epi8(0x0F);
    GQ_IVB_VACC();
    for (int64_t blk = 0; blk < I / 256; blk++) {
        const uint8_t *b = row + blk * 136; const float d = gq_f16(gq_rd16(b));
        const uint16_t sh = gq_rd16(b + 2); const uint8_t *sl = b + 4, *qs = b + 8;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            const float sc = d * (float)(ls - 32);
            const __m128i v = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
            const __m128i lo = _mm_shuffle_epi8(tab, _mm_and_si128(v, m4));                      /* elements 0..15  */
            const __m128i hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(v, 4), m4));   /* elements 16..31 */
            const int64_t xb = blk * 8 + ib;
            for (int s = 0; s < S; s++) {
                const __m128i p = _mm_add_epi32(gq_ivb_dp16(lo, GQ_IVB_X(s, xb * 32)), gq_ivb_dp16(hi, GQ_IVB_X(s, xb * 32 + 16)));
                vacc[s] = gq_ivb_acc(vacc[s], p, sc * GQ_IVB_DX(s, xb));
            }
        }
    }
    GQ_IVB_STORE();
}

/* Q4_K: 8 groups of 32 (scale s_g, min m_g); the min term is the reference's, fma for fma */
static inline __attribute__((always_inline)) void gq_ivb_q4_k_body(float *y, int ystride, const uint8_t *row,
        const int8_t *xq, const float *dx, const int32_t *xs, int I, const int S) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    float mn[GQ_IVB_ROWS];
    GQ_IVB_VACC();
    for (int s = 0; s < S; s++) mn[s] = 0.f;
    for (int64_t blk = 0; blk < I / 256; blk++) {
        const uint8_t *b = row + blk * 144;
        const float d = gq_f16(gq_rd16(b)), dmin = gq_f16(gq_rd16(b + 2));
        const uint8_t *sc = b + 4, *qs = b + 16;
        for (int g = 0; g < 8; g++) {
            int sg_i, mg_i; gq_scale_min_k4(sc, g, &sg_i, &mg_i);
            const float sg = d * (float)sg_i, mg = dmin * (float)mg_i;
            __m128i v0 = _mm_loadu_si128((const __m128i *)(qs + (g >> 1) * 32));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(qs + (g >> 1) * 32 + 16));
            if (g & 1) { v0 = _mm_srli_epi16(v0, 4); v1 = _mm_srli_epi16(v1, 4); }
            v0 = _mm_and_si128(v0, m4); v1 = _mm_and_si128(v1, m4);   /* unsigned 0..15 */
            const int64_t xb = blk * 8 + g;
            for (int s = 0; s < S; s++) {
                const __m128i p = _mm_add_epi32(gq_ivb_dpu16(v0, GQ_IVB_X(s, xb * 32)), gq_ivb_dpu16(v1, GQ_IVB_X(s, xb * 32 + 16)));
                const float dxb = GQ_IVB_DX(s, xb);
                vacc[s] = gq_ivb_acc(vacc[s], p, sg * dxb);
                const int32_t *x16 = xs + (int64_t)s * (I / 16);
                mn[s] = coli_fmaf_exact(dxb, coli_fmaf_exact(mg, (float)x16[2 * xb], mg * (float)x16[2 * xb + 1]), mn[s]);
            }
        }
    }
    for (int s = 0; s < S; s++) y[(int64_t)s * ystride] = gq_ivb_hsum(vacc[s]) - mn[s];
}

/* Q6_K: ql[128] low/high nibbles, qh[64] 2-bit tops, 16 int8 scales; 16-element groups.
 * Quarter sh of half c: ql bytes (c*64 + (sh&1)*32 + j), nibble sh>>1, qh bits 2*sh of byte c*32 + j. */
static inline __attribute__((always_inline)) void gq_ivb_q6_k_body(float *y, int ystride, const uint8_t *row,
        const int8_t *xq, const float *dx, int I, const int S) {
    const __m128i m4 = _mm_set1_epi8(0x0F), m3 = _mm_set1_epi8(3), b32 = _mm_set1_epi8(32);
    GQ_IVB_VACC();
    for (int64_t blk = 0; blk < I / 256; blk++) {
        const uint8_t *b = row + blk * 210, *ql = b, *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192); const float d = gq_f16(gq_rd16(b + 208));
        for (int c = 0; c < 2; c++)
            for (int sh = 0; sh < 4; sh++) {
                const int64_t xb = blk * 8 + c * 4 + sh;
                for (int h = 0; h < 2; h++) {
                    __m128i lo = _mm_loadu_si128((const __m128i *)(ql + c * 64 + (sh & 1) * 32 + h * 16));
                    if (sh >> 1) lo = _mm_srli_epi16(lo, 4);
                    lo = _mm_and_si128(lo, m4);
                    __m128i hb = _mm_loadu_si128((const __m128i *)(qh + c * 32 + h * 16));
                    hb = _mm_and_si128(_mm_srl_epi16(hb, _mm_cvtsi32_si128(2 * sh)), m3);
                    const __m128i w = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hb, 4)), b32);   /* -32..31 */
                    const float sg = d * (float)sc[c * 8 + sh * 2 + h];
                    for (int s = 0; s < S; s++)
                        vacc[s] = gq_ivb_acc(vacc[s], gq_ivb_dp16(w, GQ_IVB_X(s, xb * 32 + h * 16)), sg * GQ_IVB_DX(s, xb));
                }
            }
    }
    GQ_IVB_STORE();
}

#define GQ_IVB_SWITCH(F, ...) switch (n) { \
    case 1: F(__VA_ARGS__, 1); break; case 2: F(__VA_ARGS__, 2); break; \
    case 3: F(__VA_ARGS__, 3); break; default: F(__VA_ARGS__, 4); break; }

/* Rows of the types above against `S` activation rows; 1 when handled. Whole 256-blocks only
 * for the K/IQ types (the callers' I is a multiple of 32; others take the generic path). */
static inline int gq_ivb_row_all(float *y, int ystride, int S, const uint8_t *row, int t, int I,
                                 const int8_t *aq, const float *ad, const int32_t *as) {
    if (t == GQ_Q8_0) { if (I % 32) return 0; }
    else if (t == GQ_IQ4_XS || t == GQ_Q4_K || t == GQ_Q6_K) { if (I % 256) return 0; }
    else return 0;
    for (int s0 = 0; s0 < S; s0 += GQ_IVB_ROWS) {
        const int n = S - s0 < GQ_IVB_ROWS ? S - s0 : GQ_IVB_ROWS;
        float *ys = y + (int64_t)s0 * ystride; const int8_t *xq = aq + (int64_t)s0 * I;
        const float *dx = ad + (int64_t)s0 * (I / 32); const int32_t *xs = as + (int64_t)s0 * (I / 16);
        (void)xs;
        switch (t) {
        case GQ_Q8_0:   { GQ_IVB_SWITCH(gq_ivb_q8_0_body, ys, ystride, row, xq, dx, I) } break;
        case GQ_IQ4_XS: { GQ_IVB_SWITCH(gq_ivb_iq4_xs_body, ys, ystride, row, xq, dx, I) } break;
        case GQ_Q6_K:   { GQ_IVB_SWITCH(gq_ivb_q6_k_body, ys, ystride, row, xq, dx, I) } break;
        default:        { GQ_IVB_SWITCH(gq_ivb_q4_k_body, ys, ystride, row, xq, dx, xs, I) } break;
        }
    }
    return 1;
}

/* generic int8 weights (gq_unpack_row's output) . one activation row; gq_dot_i8's non-min sum */
static inline float gq_ivb_dot_i8(const int8_t *w8, const float *sw, const int8_t *xq, const float *dx, int64_t n) {
    __m128 vacc = _mm_setzero_ps();
    for (int64_t b = 0; b < n / 32; b++) {
        const float d = dx[b];
        const __m128i p0 = gq_ivb_dp16(_mm_loadu_si128((const __m128i *)(w8 + b * 32)), _mm_loadu_si128((const __m128i *)(xq + b * 32)));
        const __m128i p1 = gq_ivb_dp16(_mm_loadu_si128((const __m128i *)(w8 + b * 32 + 16)), _mm_loadu_si128((const __m128i *)(xq + b * 32 + 16)));
        vacc = gq_ivb_acc(vacc, p0, sw[2 * b] * d);
        vacc = gq_ivb_acc(vacc, p1, sw[2 * b + 1] * d);
    }
    return gq_ivb_hsum(vacc);
}
#undef GQ_IVB_VACC
#undef GQ_IVB_STORE
#undef GQ_IVB_X
#undef GQ_IVB_DX
#endif /* SSSE3 && SSE4.1 && !(AVX2 && FMA) */
#endif /* GQ_IVB_KERNELS_H */
