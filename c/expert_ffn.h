/* expert_ffn.h — the routed-expert FFN kernel shared by the MoE engines.
 *
 * One weight layout, one activation contract, one way of running a layer:
 *
 *   layout   "planar unsigned int4, gs=64": a row of I weights (I % 64 == 0) is
 *            I/64 blocks of 32 bytes; byte k of a block holds element k in its
 *            low nibble and element k+32 in its high nibble, both stored as
 *            v+8 (0..15). One f32 scale per (row, block), row-major [O][I/64].
 *            The same layout quant.h calls "fmt 4 planar" (K1b): `and 0x0F`
 *            yields elements 0..31 already in order, `srli 4` the other 32,
 *            so no unpack instruction is ever paid, and the unsigned nibbles
 *            feed vpdpbusd natively through dot(v,x) = dot(u,x) - 8*sum(x).
 *   f32      activations stay f32 (default): the weight is exact in f32, one
 *            fma per element, one fma per block for the scale. The only
 *            difference from a pair-layout f32 kernel is accumulation order.
 *   i8       activations quantized once per token to int8 with one scale per
 *            row plus the per-block sums (opt-in, `mode` 1): integer dots,
 *            2 dpbusd per block. Not bit-identical to f32: same policy as
 *            IDOT elsewhere in the tree (opt-in until an ablation blesses it).
 *   layer    xf_moe_run() runs a whole MoE layer: gate+up fused over the
 *            experts the routing touched, silu, down, then the K contributions
 *            of each token summed in rank order. Threads split (expert, row
 *            chunk) items, so a layer costs two OpenMP regions instead of
 *            3*K, and a prompt row never re-reads a weight another row of the
 *            same expert just used.
 *
 * Why it exists: measured on the real Qwen3.6 container at full residency the
 * MoE cost 34 ms/token in steady state against a DRAM floor of 17 ms for the
 * int8-unpacked experts it was reading and 9 ms for the int4 bytes actually
 * on disk. Unpacking int4 to int8 at load doubled both the bytes per token
 * and the resident set; per-GEMV OpenMP regions (24 per layer) and one
 * reduction per 64-block did the rest. The same shape (int4 experts, f32
 * hidden state, top-k routing) is every engine here, which is why this is a
 * header and not a function in one of them.
 *
 * Header-only, all static, pure compute: no Model, no I/O, no allocation
 * beyond what the caller hands in. AVX2/FMA, AVX-VNNI or AVX512-VNNI where built,
 * an SSE2 i8 kernel where AVX2+FMA are not, an AArch64 dotprod i8 kernel,
 * with a scalar fallback that defines
 * the numerics every SIMD path must reproduce (f32 paths: same per-lane
 * accumulation order; i8 paths: exact integer sums and the same fmaf per lane
 * and block, so identical by construction; the SSE2 one makes that fmaf in
 * double, see its comment). */
#ifndef COLI_EXPERT_FFN_H
#define COLI_EXPERT_FFN_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "fma_compat.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define XF_BLOCK 64                       /* elements per planar block and per scale group */
#define XF_BLOCK_BYTES 32

/* ---- layout helpers ------------------------------------------------------- */

static inline size_t xf_row_bytes(int I) { return (size_t)I / 2; }
static inline int    xf_groups(int I)    { return I / XF_BLOCK; }
static inline int    xf_layout_ok(int I) { return I > 0 && (I % XF_BLOCK) == 0; }

/* Blocks b..n-1 of a row through the scalar loop, in the layout of
 * xf_repack_row_pairs_signed below: the blocks its SIMD paths do not take, or
 * all of them without SIMD; tests/test_expert_ffn.c checks it on every host.
 * src and dst may be identical (in-place), otherwise they may not overlap. */
static inline void xf_repack_blocks_scalar(uint8_t *dst, const uint8_t *src, int b, int n) {
    for (; b < n; b++) {
        const uint8_t *s = src + (size_t)b * XF_BLOCK_BYTES;
        uint8_t *d = dst + (size_t)b * XF_BLOCK_BYTES;
        /* In-place output byte k can overwrite a pair needed by a later k.
         * Preserve this one block; no expert-sized temporary is necessary. */
        uint8_t saved[XF_BLOCK_BYTES];
        if (d == s) { memcpy(saved, s, sizeof saved); s = saved; }
        for (int k = 0; k < 32; k++) {
            /* element k of the block: byte k/2, nibble k&1; element k+32: byte 16 + k/2 */
            unsigned lo = (unsigned)(s[k >> 1]      >> ((k & 1) * 4)) & 0xF;
            unsigned hi = (unsigned)(s[16 + (k >> 1)] >> ((k & 1) * 4)) & 0xF;
            /* signed 4-bit -> v+8 is the nibble xor 8 */
            d[k] = (uint8_t)((lo ^ 8u) | ((hi ^ 8u) << 4));
        }
    }
}

/* Repack one row from the "signed pairs" container layout (byte j = element
 * 2j in the low nibble, 2j+1 in the high nibble, two's-complement 4-bit — the
 * qwen36 converter's pack_int4) into planar unsigned. src and dst may be
 * identical (in-place), otherwise they may not overlap. I % 64 == 0.
 * SIMD paths load each complete 32-byte block before storing it. */
static inline void xf_repack_row_pairs_signed(uint8_t *dst, const uint8_t *src, int I) {
    int b = 0;
#if defined(__AVX2__)
    /* 16 pair bytes hold elements 0..31: the low nibbles are the even ones,
     * the high nibbles the odd ones, so interleaving the two nibble vectors
     * byte-wise puts elements 0..31 in order. Same for 32..63 from the next 16
     * bytes; xor 8 turns the signed nibble into v+8; the block is lo | hi<<4. */
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i e8 = _mm256_set1_epi8(8);
    for (; b < I / XF_BLOCK; b++) {
        const uint8_t *s = src + (size_t)b * XF_BLOCK_BYTES;
        __m128i a = _mm_loadu_si128((const __m128i *)s), c = _mm_loadu_si128((const __m128i *)(s + 16));
        __m128i al = _mm_and_si128(a, m4), ah = _mm_and_si128(_mm_srli_epi16(a, 4), m4);
        __m128i cl = _mm_and_si128(c, m4), ch = _mm_and_si128(_mm_srli_epi16(c, 4), m4);
        __m256i e0 = _mm256_set_m128i(_mm_unpackhi_epi8(al, ah), _mm_unpacklo_epi8(al, ah));   /* elements 0..31 */
        __m256i e1 = _mm256_set_m128i(_mm_unpackhi_epi8(cl, ch), _mm_unpacklo_epi8(cl, ch));   /* elements 32..63 */
        e0 = _mm256_xor_si256(e0, e8); e1 = _mm256_xor_si256(e1, e8);
        _mm256_storeu_si256((__m256i *)(dst + (size_t)b * XF_BLOCK_BYTES), _mm256_or_si256(e0, _mm256_slli_epi16(e1, 4)));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
#define XF_REPACK_NEON 1   /* this path is compiled in: tests/test_expert_ffn.c checks it on AArch64 */
    /* The same pairing, built directly: byte j of `even` is element 2j in the
     * low nibble and element 32+2j in the high one, `odd` the same for 2j+1,
     * so zipping them byte-wise gives elements k | k+32 in order; xor 0x88 is
     * the xor 8 of both nibbles. Called on every expert read from disk.
     * vzip1q/vzip2q are AArch64 instructions: 32-bit ARM takes the loop below. */
    const uint8x16_t m4 = vdupq_n_u8(0x0F), mh = vdupq_n_u8(0xF0), e8 = vdupq_n_u8(0x88);
    for (; b < I / XF_BLOCK; b++) {
        const uint8_t *s = src + (size_t)b * XF_BLOCK_BYTES;
        uint8_t *d = dst + (size_t)b * XF_BLOCK_BYTES;
        uint8x16_t a = vld1q_u8(s), c = vld1q_u8(s + 16);
        uint8x16_t even = vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(c, 4));
        uint8x16_t odd = vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(c, mh));
        vst1q_u8(d, veorq_u8(vzip1q_u8(even, odd), e8));
        vst1q_u8(d + 16, veorq_u8(vzip2q_u8(even, odd), e8));
    }
#endif
    xf_repack_blocks_scalar(dst, src, b, I / XF_BLOCK);
}
static inline void xf_repack_pairs_signed(uint8_t *dst, const uint8_t *src, int O, int I) {
    for (int o = 0; o < O; o++)
        xf_repack_row_pairs_signed(dst + (size_t)o * xf_row_bytes(I), src + (size_t)o * xf_row_bytes(I), I);
}
/* Decode one element from a planar row (tests and scalar paths). */
static inline int xf_get(const uint8_t *row, int i) {
    const uint8_t *blk = row + (size_t)(i / XF_BLOCK) * XF_BLOCK_BYTES;
    int k = i % XF_BLOCK;
    unsigned u = k < 32 ? (blk[k] & 0xF) : (blk[k - 32] >> 4);
    return (int)u - 8;
}

/* ---- activation contract for the i8 mode ---------------------------------- */

/* Quantize x[I] to int8 with one scale (amax/127), and the per-block sums as
 * f32 (exact: |sum| <= 64*127). Returns the scale. */
static inline float xf_act_i8(const float *x, int I, int8_t *xq, float *xsum) {
    float am = 0.f;
    for (int i = 0; i < I; i++) { float a = fabsf(x[i]); if (a > am) am = a; }
    float s = am > 0.f ? am / 127.f : 1.f, inv = 1.f / s;
    for (int i = 0; i < I; i++) xq[i] = (int8_t)lrintf(x[i] * inv);
    for (int g = 0; g < I / XF_BLOCK; g++) {
        int32_t t = 0;
        for (int i = 0; i < XF_BLOCK; i++) t += xq[g * XF_BLOCK + i];
        xsum[g] = (float)t;
    }
    return s;
}

/* ---- scalar reference kernels (the numerics contract) --------------------- */

/* f32: per block, 8 lanes l=0..7 accumulate elements l, l+8, ..., l+56 in
 * order with fma; the 8 lane sums are scaled by the block scale into 8 lane
 * accumulators; the row ends with the fixed 8->1 tree of xf_hsum8. The SIMD
 * paths reproduce exactly this. The fma is coli_fmaf (fma_compat.h): fmaf where
 * the CPU fuses, the build the AVX2 path needs; without FMA (QWEN_EXPERT_ACT=f32,
 * Qwen3.8's int4 experts) fmaf is glibc's software emulation, one call an
 * element, where coli_fmaf rounds the exact double sum (#2606): Qwen3.6 with
 * QWEN_EXPERT_ACT=f32 built for Sandy Bridge, glibc's fmaf in software, 0.59 ->
 * 2.9 tok/s. There xf_dot_f32_dbl_rows below makes those operations in vectors. */
static inline float xf_hsum8_scalar(const float *l) {
    float a0 = l[0] + l[4], a1 = l[1] + l[5], a2 = l[2] + l[6], a3 = l[3] + l[7];
    float b0 = a0 + a2, b1 = a1 + a3;
    return b0 + b1;
}
static inline float xf_dot_f32_ref(const uint8_t *w, const float *sc, const float *x, int I) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = 0; g < I / XF_BLOCK; g++) {
        const uint8_t *blk = w + (size_t)g * XF_BLOCK_BYTES;
        const float *xb = x + g * XF_BLOCK;
        float lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < XF_BLOCK; i++) {
            int v = (i < 32 ? (blk[i] & 0xF) : (blk[i - 32] >> 4)) - 8;
            lane[i & 7] = coli_fmaf((float)v, xb[i], lane[i & 7]);
        }
        for (int l = 0; l < 8; l++) acc[l] = coli_fmaf(lane[l], sc[g], acc[l]);
    }
    return xf_hsum8_scalar(acc);
}
/* i8: y = sx * sum_g sc[g] * (dot_u(g) - 8*xsum[g]); the per-block integer
 * dot is exact, then one f32 fma per block per lane exactly as the f32 path
 * (the 8 lanes hold the 8 int32 partial sums vpdpbusd produces: lane l sums
 * elements 4l..4l+3 and 32+4l..32+4l+3 of the block). */
static inline float xf_dot_i8_ref(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float corr = 0.f;
    for (int g = 0; g < I / XF_BLOCK; g++) {
        const uint8_t *blk = w + (size_t)g * XF_BLOCK_BYTES;
        const int8_t *xb = xq + g * XF_BLOCK;
        int32_t lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 32; k++) {
            lane[k >> 2] += (int32_t)(blk[k] & 0xF) * xb[k];
            lane[k >> 2] += (int32_t)(blk[k] >> 4)  * xb[k + 32];
        }
        for (int l = 0; l < 8; l++) acc[l] = coli_fmaf_exact((float)lane[l], sc[g], acc[l]);   /* fmaf's bits, inline without FMA */
        corr = coli_fmaf_exact(sc[g], xsum[g], corr);
    }
    return (xf_hsum8_scalar(acc) - 8.f * corr) * sx;
}

/* ---- SIMD kernels ---------------------------------------------------------- */

#if defined(__AVX2__) && defined(__FMA__)
#define XF_HAVE_AVX2 1
static inline float xf_hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 a = _mm_add_ps(lo, hi);                       /* l+l+4 */
    __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));       /* (0+4)+(2+6), (1+5)+(3+7) */
    __m128 c = _mm_add_ss(b, _mm_shuffle_ps(b, b, 1));
    return _mm_cvtss_f32(c);
}
/* nibbles of one 32-byte block as two 32-lane signed int8 vectors (v = u-8) */
static inline void xf_nib_s8(__m256i bb, __m256i *lo, __m256i *hi) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), e8 = _mm256_set1_epi8(8);
    *lo = _mm256_sub_epi8(_mm256_and_si256(bb, m4), e8);
    *hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(bb, 4), m4), e8);
}
/* No 512-bit f32 path on purpose: element i must land in lane i&7 in the
 * reference's order, and folding 16 lanes onto 8 changes the fma order. The
 * i8 path is exact integers and could widen; it is DRAM-bound already. */

/* f32 row dot, AVX2: 8 lanes per element octet, lane = i&7 */
static inline float xf_dot_f32_avx2(const uint8_t *w, const float *sc, const float *x, int I) {
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < I / XF_BLOCK; g++) {
        __m256i bb = _mm256_loadu_si256((const __m256i *)(w + (size_t)g * XF_BLOCK_BYTES));
        __m256i lo, hi; xf_nib_s8(bb, &lo, &hi);
        const float *xb = x + g * XF_BLOCK;
        __m128i lo0 = _mm256_castsi256_si128(lo), lo1 = _mm256_extracti128_si256(lo, 1);
        __m128i hi0 = _mm256_castsi256_si128(hi), hi1 = _mm256_extracti128_si256(hi, 1);
        __m256 lane = _mm256_setzero_ps();
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),                    _mm256_loadu_ps(xb),      lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), _mm256_loadu_ps(xb + 8),  lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)),                    _mm256_loadu_ps(xb + 16), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), _mm256_loadu_ps(xb + 24), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),                    _mm256_loadu_ps(xb + 32), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), _mm256_loadu_ps(xb + 40), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)),                    _mm256_loadu_ps(xb + 48), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), _mm256_loadu_ps(xb + 56), lane);
        acc = _mm256_fmadd_ps(lane, _mm256_set1_ps(sc[g]), acc);
    }
    return xf_hsum8(acc);
}

/* i8 row dot: unsigned nibbles x int8 activations, 8 int32 lanes per block */
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define XF_HAVE_VNNI 1
#if defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
#define xf_dpbusd(acc, u, x) _mm256_dpbusd_avx_epi32(acc, u, x)
#else
#define xf_dpbusd(acc, u, x) _mm256_dpbusd_epi32(acc, u, x)
#endif
#else
static inline __m256i xf_dpbusd(__m256i acc, __m256i u, __m256i x) {
    /* u <= 15, |x| <= 127: a pair sum fits int16 (<= 3810) */
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1)));
}
#endif
static inline float xf_dot_i8_avx2(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), z = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    int ng = I / XF_BLOCK, g = 0;
    for (; g < ng; g++) {
        __m256i bb = _mm256_loadu_si256((const __m256i *)(w + (size_t)g * XF_BLOCK_BYTES));
        const int8_t *xb = xq + g * XF_BLOCK;
        __m256i d = xf_dpbusd(z, _mm256_and_si256(bb, m4), _mm256_loadu_si256((const __m256i *)xb));
        d = xf_dpbusd(d, _mm256_and_si256(_mm256_srli_epi16(bb, 4), m4), _mm256_loadu_si256((const __m256i *)(xb + 32)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sc[g]), acc);
    }
    /* corr = sum_g sc[g]*xsum[g] in the scalar reference's order (sequential fma) */
    float c = 0.f;
    for (g = 0; g < ng; g++) c = fmaf(sc[g], xsum[g], c);
    return (xf_hsum8(acc) - 8.f * c) * sx;
}
#endif /* AVX2 */

#if !defined(XF_HAVE_AVX2) && defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define XF_HAVE_NEON_DOT 1
/* i8 row dot with SDOT (Apple silicon, Armv8.2+ dotprod). A nibble (<= 15) is
 * a valid int8, so vdotq_s32 of nibbles and activations gives the reference's
 * integer lane sums exactly: lanes 0-3 from bytes 0..15 (elements 4l..4l+3
 * and 32+4l..32+4l+3), lanes 4-7 from bytes 16..31. The f32 part is the
 * reference's per-lane fma, its correction and its 8->1 tree, in the same
 * order, so the result is the same bits as xf_dot_i8_ref. */
static inline float xf_dot_i8_neon(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    int ng = I / XF_BLOCK, g = 0;
    for (; g < ng; g++) {
        const uint8_t *blk = w + (size_t)g * XF_BLOCK_BYTES;
        const int8_t *xb = xq + g * XF_BLOCK;
        uint8x16_t b0 = vld1q_u8(blk), b1 = vld1q_u8(blk + 16);
        int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(b0, m4)), hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(b1, m4)), hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        int32x4_t d0 = vdotq_s32(vdotq_s32(z, lo0, vld1q_s8(xb)),      hi0, vld1q_s8(xb + 32));
        int32x4_t d1 = vdotq_s32(vdotq_s32(z, lo1, vld1q_s8(xb + 16)), hi1, vld1q_s8(xb + 48));
        float32x4_t s = vdupq_n_f32(sc[g]);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(d0), s);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(d1), s);
    }
    /* corr = sum_g sc[g]*xsum[g] in the scalar reference's order (sequential fma) */
    float c = 0.f;
    for (g = 0; g < ng; g++) c = fmaf(sc[g], xsum[g], c);
    float32x4_t a = vaddq_f32(acc0, acc1);                         /* l+l+4 */
    float32x2_t b = vadd_f32(vget_low_f32(a), vget_high_f32(a));   /* (0+4)+(2+6), (1+5)+(3+7) */
    float h = vget_lane_f32(b, 0) + vget_lane_f32(b, 1);
    return (h - 8.f * c) * sx;
}
#endif /* NEON dotprod */

/* ---- SSE2 i8 kernel (PMADDWD, exact fmaf emulation) -----------------------
 * Builds without AVX2+FMA on x86-64 (no -mavx2 -mfma: Ivy Bridge, Sandy Bridge, a
 * plain -march=x86-64): the numbers of xf_dot_i8_ref, bit for bit, at SSE2.
 *
 * The integer part. A block's nibbles are widened to int16 (0..15) and meet the
 * activations through PMADDWD, int16 x int16 pairs summed into int32. The int8
 * activations are widened by unpacking them into the HIGH byte of each int16
 * (x << 8, no sign-extension instruction); every product is then 256 times the
 * true one, so the 4-element lane sums come out x256 and one arithmetic shift
 * by 8 is exact. Worst case |x| = 128: 15 * 32768 per product, 8 per lane,
 * 3.9e6 < 2^31. A lane l = 0..7 sums elements 4l..4l+3 and 32+4l..32+4l+3 of the
 * block, as in xf_dot_i8_ref.
 *
 * The float part. The reference ends every lane of every block with
 * fmaf(lane, sc, acc): a correctly rounded float result of lane*sc + acc, which
 * without hardware FMA is a libm call that spends most of the row's time in
 * fenv. Here it is made exactly, two lanes to an SSE register, in double:
 *   - lane*sc is exact in a double (|lane| < 2^14, sc has 24 bits: 38 bits);
 *   - s = p + acc and the exact error e of that sum (Knuth's TwoSum);
 *   - the exact sum p + acc is rounded TO ODD at double precision, which is
 *     s itself if e == 0, else the neighbour of the exact value that has an odd
 *     last bit: s | 1 when e has the sign of s (the exact value is farther from
 *     zero than s), (s - 1) | 1 when it is nearer (integers on the bit patterns);
 *   - rounding to odd at 53 bits and then to nearest-even at 24 is the
 *     correctly rounded float result (Boldo and Melquiond, Theorem 3: at least
 *     two extra precision bits and two extra bits below the smallest float
 *     subnormal). Both a float*float product (at most 48 significant bits) and
 *     the TwoSum residual fit exactly in double, without double overflow or
 *     underflow. This includes the correction product sc*xsum, not just lanes.
 *     The result is the one fmaf returns, subnormal results and ties included.
 * Between blocks the accumulators stay doubles holding exact float values. The
 * order of every operation is the reference's: eight lane accumulators, the
 * correction sum_g fmaf(sc, xsum, .) in block order, xf_hsum8_scalar's tree,
 * (hsum - 8 corr) * sx. Only a non-finite sc or xsum can differ (the NaN payload
 * and sign, not that the result is a NaN); real scales and sums are finite.
 * No hardware FMA, no -ffast-math, no libm call. Needs round-to-nearest with
 * gradual underflow; dispatch falls back for other MXCSR modes. Do not select
 * this emulation when the compiler can contract its TwoSum operations into FMA.
 * See Boldo and Melquiond, doi:10.1109/TC.2007.70819. */
#if !defined(XF_HAVE_AVX2) && !defined(__FMA__) && !defined(__FAST_MATH__) && defined(__SSE2__) && (defined(__x86_64__) || defined(__SSE2_MATH__))
#define XF_HAVE_SSE2_INT16 1

/* fmaf(a, b, c) in both lanes: p = a*b EXACT in double (the caller's guarantee),
 * c a float held in a double; the result is the float fmaf returns, held in a double */
static inline __m128d xf_fmaf2_sse2(__m128d p, __m128d c) {
    const __m128d sign = _mm_set1_pd(-0.0);
    __m128d s  = _mm_add_pd(p, c);
    __m128d bb = _mm_sub_pd(s, p);
    __m128d e  = _mm_add_pd(_mm_sub_pd(p, _mm_sub_pd(s, bb)), _mm_sub_pd(c, bb));
    __m128i m  = _mm_castpd_si128(_mm_cmplt_pd(_mm_setzero_pd(), _mm_andnot_pd(sign, e)));    /* |e| > 0 (false for NaN) */
    __m128i nearer = _mm_srai_epi32(_mm_castpd_si128(_mm_xor_pd(e, s)), 31);                  /* sign(e) != sign(s), high dwords */
    nearer = _mm_shuffle_epi32(nearer, _MM_SHUFFLE(3, 3, 1, 1));
    __m128i si = _mm_add_epi64(_mm_castpd_si128(s), _mm_and_si128(nearer, m));                /* s - 1 when nearer and inexact */
    si = _mm_or_si128(si, _mm_and_si128(m, _mm_set_epi32(0, 1, 0, 1)));                       /* | 1 when inexact */
    return _mm_cvtps_pd(_mm_cvtpd_ps(_mm_castsi128_pd(si)));
}

/* x[0..7] of an activation block as int16, each in the high byte: x * 256 */
static inline __m128i xf_x8_hi_sse2(const int8_t *p) {
    return _mm_unpacklo_epi8(_mm_setzero_si128(), _mm_loadl_epi64((const __m128i *)p));
}
/* eight int32 lane sums of a block from the pair sums (times 256) of its four 8-byte groups */
static inline void xf_lanes_sse2(__m128i q0, __m128i q1, __m128i q2, __m128i q3, __m128i *l03, __m128i *l47) {
    __m128 a = _mm_castsi128_ps(q0), b = _mm_castsi128_ps(q1), c = _mm_castsi128_ps(q2), d = _mm_castsi128_ps(q3);
    *l03 = _mm_srai_epi32(_mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0))),
                                        _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)))), 8);
    *l47 = _mm_srai_epi32(_mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(c, d, _MM_SHUFFLE(2, 0, 2, 0))),
                                        _mm_castps_si128(_mm_shuffle_ps(c, d, _MM_SHUFFLE(3, 1, 3, 1)))), 8);
}

static inline float xf_dot_i8_sse2_int16(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
    const int ng = I / XF_BLOCK;
    const __m128i m4 = _mm_set1_epi8(0x0F), zero = _mm_setzero_si128();
    __m128d a01 = _mm_setzero_pd(), a23 = a01, a45 = a01, a67 = a01, cr = a01;   /* lanes 0..7 and the correction */

    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = w + (size_t)g * XF_BLOCK_BYTES;
        const int8_t *xb = xq + (size_t)g * XF_BLOCK;
        const __m128i b0 = _mm_loadu_si128((const __m128i *)blk), b1 = _mm_loadu_si128((const __m128i *)(blk + 16));
        const __m128i lo0 = _mm_and_si128(b0, m4), lo1 = _mm_and_si128(b1, m4);                       /* elements 0..15, 16..31 */
        const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), m4), hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), m4);   /* 32..47, 48..63 */
        __m128i q0 = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo0, zero), xf_x8_hi_sse2(xb)),
                                   _mm_madd_epi16(_mm_unpacklo_epi8(hi0, zero), xf_x8_hi_sse2(xb + 32)));
        __m128i q1 = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi8(lo0, zero), xf_x8_hi_sse2(xb + 8)),
                                   _mm_madd_epi16(_mm_unpackhi_epi8(hi0, zero), xf_x8_hi_sse2(xb + 40)));
        __m128i q2 = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi8(lo1, zero), xf_x8_hi_sse2(xb + 16)),
                                   _mm_madd_epi16(_mm_unpacklo_epi8(hi1, zero), xf_x8_hi_sse2(xb + 48)));
        __m128i q3 = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi8(lo1, zero), xf_x8_hi_sse2(xb + 24)),
                                   _mm_madd_epi16(_mm_unpackhi_epi8(hi1, zero), xf_x8_hi_sse2(xb + 56)));
        __m128i l03, l47;
        xf_lanes_sse2(q0, q1, q2, q3, &l03, &l47);

        const __m128d s = _mm_set1_pd((double)sc[g]);
        a01 = xf_fmaf2_sse2(_mm_mul_pd(_mm_cvtepi32_pd(l03), s), a01);
        a23 = xf_fmaf2_sse2(_mm_mul_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32(l03, _MM_SHUFFLE(1, 0, 3, 2))), s), a23);
        a45 = xf_fmaf2_sse2(_mm_mul_pd(_mm_cvtepi32_pd(l47), s), a45);
        a67 = xf_fmaf2_sse2(_mm_mul_pd(_mm_cvtepi32_pd(_mm_shuffle_epi32(l47, _MM_SHUFFLE(1, 0, 3, 2))), s), a67);
        cr  = xf_fmaf2_sse2(_mm_mul_pd(s, _mm_set1_pd((double)xsum[g])), cr);
    }
    float acc[8];
    _mm_storeu_ps(acc,     _mm_movelh_ps(_mm_cvtpd_ps(a01), _mm_cvtpd_ps(a23)));
    _mm_storeu_ps(acc + 4, _mm_movelh_ps(_mm_cvtpd_ps(a45), _mm_cvtpd_ps(a67)));
    return (xf_hsum8_scalar(acc) - 8.f * _mm_cvtss_f32(_mm_cvtpd_ps(cr))) * sx;
}
#endif /* SSE2 i8 */

/* ---- AVX i8 kernel (no AVX2, no FMA: Sandy Bridge, Ivy Bridge) --------------
 * The SSE2 kernel's numbers, which are xf_dot_i8_ref's, where the build has AVX
 * and SSSE3 but not AVX2+FMA. Three things differ from the SSE2 kernel, none in
 * the result:
 *   - a block's 8 lane sums come from PMADDUBSW + PMADDWD on its two 16-byte
 *     halves (a pair sum is at most 2 * 15 * 128 = 3840, inside int16), exact as
 *     any integer path is;
 *   - the emulated fmaf holds four lanes in a 256-bit double register, and takes
 *     the short way where it is safe: the double sum s rounded to float IS the
 *     correctly rounded fmaf unless s lies exactly on the midpoint of two floats
 *     (rounding to double is monotone, so the exact sum and s are on the same
 *     side of every midpoint that s is not). A float midpoint held in a double
 *     has its low 28 mantissa bits zero, among the normal floats and among the
 *     subnormal ones (there more than 28), so a lane with those bits zero is
 *     suspect and its block is redone by xf_fmaf4_avx, the SSE2 kernel's TwoSum
 *     and rounding to odd in four lanes. On real rows about one lane in 2^28 is
 *     suspect, plus every lane whose sum is exactly a float (an all-zero
 *     activation block; an infinite or NaN sum) where both ways give the bits;
 *   - two weight rows run interleaved against one activation row (gate and up
 *     of a row, two down rows): a row's chain of emulated fmafs is some 25
 *     cycles a block, and a second row fills the gaps. Each row's operations
 *     and their order are the single row's; the rows' correction chains share
 *     a register, one lane each.
 * The same conditions as the SSE2 kernel: round to nearest with gradual
 * underflow (the dispatch checks MXCSR and falls back), no FMA contraction.
 * tests/test_xf_sse2_int16.c built for Sandy Bridge (tests/test_xf_avx_i8)
 * checks both fmaf forms against libm and the kernel against xf_dot_i8_ref. */
#if defined(XF_HAVE_SSE2_INT16) && defined(__AVX__) && defined(__SSSE3__)
#define XF_HAVE_AVX_I8 1
/* fmaf(a, b, c) in four lanes, p = a*b EXACT in double, c a float held in a double:
 * the float fmaf returns, held in a double (xf_fmaf2_sse2 in four lanes) */
static inline __m256d xf_fmaf4_avx(__m256d p, __m256d c) {
    __m256d s  = _mm256_add_pd(p, c);
    __m256d bb = _mm256_sub_pd(s, p);
    __m256d e  = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(s, bb)), _mm256_sub_pd(c, bb));   /* s + e == p + c */
    __m256d ne = _mm256_cmp_pd(e, _mm256_setzero_pd(), _CMP_NEQ_OQ);                            /* inexact; false when s is not finite (e is NaN) */
    __m256d sg = _mm256_xor_pd(e, s);                                                           /* sign bit set: the exact value is nearer zero than s */
    /* rounding to odd on the bit patterns, 128 bits at a time (AVX has no 256-bit integers):
     * u = (u - (inexact & nearer)) | inexact */
    __m128i s0 = _mm_castpd_si128(_mm256_castpd256_pd128(s)),  s1 = _mm_castpd_si128(_mm256_extractf128_pd(s, 1));
    __m128i n0 = _mm_srli_epi64(_mm_castpd_si128(_mm256_castpd256_pd128(ne)), 63), n1 = _mm_srli_epi64(_mm_castpd_si128(_mm256_extractf128_pd(ne, 1)), 63);
    __m128i g0 = _mm_srli_epi64(_mm_castpd_si128(_mm256_castpd256_pd128(sg)), 63), g1 = _mm_srli_epi64(_mm_castpd_si128(_mm256_extractf128_pd(sg, 1)), 63);
    s0 = _mm_or_si128(_mm_sub_epi64(s0, _mm_and_si128(g0, n0)), n0);
    s1 = _mm_or_si128(_mm_sub_epi64(s1, _mm_and_si128(g1, n1)), n1);
    __m256d r = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(s0)), _mm_castsi128_pd(s1), 1);
    return _mm256_cvtps_pd(_mm256_cvtpd_ps(r));
}
/* The short way: the double sum rounded to float, right for every lane that is not suspect.
 * *hit collects the suspect lanes (ones in the low dword of the lane's 64 bits; lanes 2 and 3
 * only with `upper`: the correction register leaves them zero, which always looks suspect).
 * The caller redoes a block with a hit through xf_fmaf4_avx. */
static inline __attribute__((always_inline)) __m256d xf_fmaf4_fast_avx(__m256d p, __m256d c, __m128i *hit, const int upper) {
    __m256d s = _mm256_add_pd(p, c);
    __m256d t = _mm256_and_pd(s, _mm256_castsi256_pd(_mm256_set1_epi64x(0x0FFFFFFF)));
    const __m128i z = _mm_setzero_si128();
    *hit = _mm_or_si128(*hit, _mm_cmpeq_epi32(_mm_castpd_si128(_mm256_castpd256_pd128(t)), z));
    if (upper) *hit = _mm_or_si128(*hit, _mm_cmpeq_epi32(_mm_castpd_si128(_mm256_extractf128_pd(t, 1)), z));
    return _mm256_cvtps_pd(_mm256_cvtpd_ps(s));
}
/* 16 nibbles (0..15, a byte each) x 16 int8 -> 4 int32 sums of 4 products, added to acc */
static inline __m128i xf_dp16_ssse3(__m128i acc, __m128i u, __m128i x) {
    return _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(u, x), _mm_set1_epi16(1)));
}
/* n = 1 or 2 weight rows against one activation row: y[r] = xf_dot_i8_ref(w[r], sc[r], xq, xsum, sx, I) */
static inline __attribute__((always_inline)) void xf_dot_i8_avx_n(float *y, const uint8_t *const *w, const float *const *sc,
                                                                  const int8_t *xq, const float *xsum, float sx, int I, const int n) {
    const __m128i m4 = _mm_set1_epi8(0x0F), z = _mm_setzero_si128();
    __m256d alo[2], ahi[2], corr = _mm256_setzero_pd();              /* lanes 0..3 and 4..7 of each row; the rows' corrections */
    for (int r = 0; r < n; r++) { alo[r] = _mm256_setzero_pd(); ahi[r] = _mm256_setzero_pd(); }
    const int ng = I / XF_BLOCK;
    for (int g = 0; g < ng; g++) {
        const int8_t *xb = xq + (size_t)g * XF_BLOCK;
        const __m128i x0 = _mm_loadu_si128((const __m128i *)xb),        x1 = _mm_loadu_si128((const __m128i *)(xb + 16));
        const __m128i x2 = _mm_loadu_si128((const __m128i *)(xb + 32)), x3 = _mm_loadu_si128((const __m128i *)(xb + 48));
        float scg[4] = {0.f, 0.f, 0.f, 0.f};
        __m256d plo[2], phi[2], nlo[2], nhi[2];
        __m128i hit = z, hitc = z;
        for (int r = 0; r < n; r++) {
            const uint8_t *blk = w[r] + (size_t)g * XF_BLOCK_BYTES;
            const __m128i b0 = _mm_loadu_si128((const __m128i *)blk), b1 = _mm_loadu_si128((const __m128i *)(blk + 16));
            const __m128i d0 = xf_dp16_ssse3(xf_dp16_ssse3(z, _mm_and_si128(b0, m4), x0), _mm_and_si128(_mm_srli_epi16(b0, 4), m4), x2);   /* lanes 0..3 */
            const __m128i d1 = xf_dp16_ssse3(xf_dp16_ssse3(z, _mm_and_si128(b1, m4), x1), _mm_and_si128(_mm_srli_epi16(b1, 4), m4), x3);   /* lanes 4..7 */
            const __m256d s = _mm256_set1_pd((double)sc[r][g]);
            plo[r] = _mm256_mul_pd(_mm256_cvtepi32_pd(d0), s); phi[r] = _mm256_mul_pd(_mm256_cvtepi32_pd(d1), s);   /* exact: 14 + 24 bits */
            nlo[r] = xf_fmaf4_fast_avx(plo[r], alo[r], &hit, 1);
            nhi[r] = xf_fmaf4_fast_avx(phi[r], ahi[r], &hit, 1);
            scg[r] = sc[r][g];
        }
        /* corr[r] = fmaf(sc[r][g], xsum[g], corr[r]), row r in lane r */
        const __m256d pc = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(scg)), _mm256_set1_pd((double)xsum[g]));
        __m256d nc = xf_fmaf4_fast_avx(pc, corr, &hitc, 0);
        if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(hit)) & 5, 0))        /* bits 0 and 2: the low dwords of the two lanes of a half */
            for (int r = 0; r < n; r++) { nlo[r] = xf_fmaf4_avx(plo[r], alo[r]); nhi[r] = xf_fmaf4_avx(phi[r], ahi[r]); }
        /* the correction on its own: a block sum of few bits (0, 1, 2, 3, 4, 6...) makes its product
         * exactly a float far more often than a lane's is */
        if (_mm_movemask_ps(_mm_castsi128_ps(hitc)) & (n > 1 ? 5 : 1)) nc = xf_fmaf4_avx(pc, corr);
        for (int r = 0; r < n; r++) { alo[r] = nlo[r]; ahi[r] = nhi[r]; }
        corr = nc;
    }
    float c[4]; _mm_storeu_ps(c, _mm256_cvtpd_ps(corr));
    for (int r = 0; r < n; r++) {
        float l[8];
        _mm_storeu_ps(l, _mm256_cvtpd_ps(alo[r])); _mm_storeu_ps(l + 4, _mm256_cvtpd_ps(ahi[r]));
        y[r] = (xf_hsum8_scalar(l) - 8.f * c[r]) * sx;
    }
}
static inline float xf_dot_i8_avx(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
    float y; xf_dot_i8_avx_n(&y, &w, &sc, xq, xsum, sx, I, 1); return y;
}
/* two weight rows against one activation row: *y0 and *y1 are xf_dot_i8's bits for each */
static inline void xf_dot_i8_pair_avx(float *y0, float *y1, const uint8_t *w0, const float *sc0, const uint8_t *w1, const float *sc1,
                                      const int8_t *xq, const float *xsum, float sx, int I) {
    const uint8_t *w[2] = {w0, w1}; const float *sc[2] = {sc0, sc1}; float y[2];
    xf_dot_i8_avx_n(y, w, sc, xq, xsum, sx, I, 2);
    *y0 = y[0]; *y1 = y[1];
}
#endif /* AVX i8 */

/* f32, x86 without FMA (Sandy Bridge, Ivy Bridge, the x86-64 baseline and v2). There coli_fmaf is
 * (float)((double)a * b + c) (fma_compat.h): the product is exact in double, the sum rounds once in
 * double and once to float. The reference makes that one element at a time, a code widened to float
 * and the operation in scalar registers; this kernel makes the very same operations lane by lane,
 * the 8 lanes of a block in two AVX double vectors (four SSE2 ones without AVX), the 64 codes of a
 * block widened once for every activation row it serves, so its bits are xf_dot_f32_ref's
 * (tests/test_xf_f32_nofma). Qwen3.8's int4-g64 experts on a Xeon E5-2690 v1 took 427 ms a forward
 * in the reference against 173 for the FP8 experts they replace, though they read 44% fewer bytes
 * (#2715). */
#if !defined(XF_HAVE_AVX2) && !defined(__FMA__) && !defined(__FAST_MATH__) && defined(__SSE2__) && \
    (defined(__x86_64__) || defined(__SSE2_MATH__)) && !defined(FP_FAST_FMAF) && !defined(__FP_FAST_FMAF)
#define XF_HAVE_F32_DBL 1
#define XF_F32_ROWS_DBL 4   /* rows a call: xf_dot_f32_rows' chunk */
/* the 64 codes of a block as int32 v - 8, element order: e[j] holds elements 4j..4j+3 */
static inline void xf_blk_i32_sse2(const uint8_t *blk, __m128i e[16]) {
    const __m128i m4 = _mm_set1_epi8(0x0F), e8 = _mm_set1_epi16(8), z = _mm_setzero_si128();
    const __m128i b0 = _mm_loadu_si128((const __m128i *)blk), b1 = _mm_loadu_si128((const __m128i *)(blk + 16));
    const __m128i n[4] = { _mm_and_si128(b0, m4), _mm_and_si128(b1, m4),                        /* elements 0..15, 16..31 */
                           _mm_and_si128(_mm_srli_epi16(b0, 4), m4), _mm_and_si128(_mm_srli_epi16(b1, 4), m4) };   /* 32..63 */
    for (int q = 0; q < 4; q++) {
        const __m128i lo = _mm_sub_epi16(_mm_unpacklo_epi8(n[q], z), e8), hi = _mm_sub_epi16(_mm_unpackhi_epi8(n[q], z), e8);
        e[4 * q + 0] = _mm_srai_epi32(_mm_unpacklo_epi16(lo, lo), 16);
        e[4 * q + 1] = _mm_srai_epi32(_mm_unpackhi_epi16(lo, lo), 16);
        e[4 * q + 2] = _mm_srai_epi32(_mm_unpacklo_epi16(hi, hi), 16);
        e[4 * q + 3] = _mm_srai_epi32(_mm_unpackhi_epi16(hi, hi), 16);
    }
}
#ifdef __AVX__
/* coli_fmaf in four lanes: p exact (a product of two floats), c a float held in a double */
#define XF_DFMA4(p, c) _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_add_pd((p), (c))))
/* one block's step k for one row: lanes 0..3 and 4..7 (wd its 16 code vectors, xb its 64 activations) */
#define XF_DSTEP4(l0, l1, wd, xb, k) \
    (l0 = XF_DFMA4(_mm256_mul_pd((wd)[2 * (k)],     _mm256_cvtps_pd(_mm_loadu_ps((xb) + 8 * (k)))),     l0), \
     l1 = XF_DFMA4(_mm256_mul_pd((wd)[2 * (k) + 1], _mm256_cvtps_pd(_mm_loadu_ps((xb) + 8 * (k) + 4))), l1))
static inline void xf_blk_dbl_avx(const uint8_t *blk, __m256d wd[16]) {
    __m128i e[16]; xf_blk_i32_sse2(blk, e);
    for (int j = 0; j < 16; j++) wd[j] = _mm256_cvtepi32_pd(e[j]);
}
static inline void xf_dot_f32_dbl_rows(float *y, int ystride, const uint8_t *w, const float *sc,
                                       const float *const *x, int I, int S) {
    __m256d acc[XF_F32_ROWS_DBL][2];
    for (int s = 0; s < S; s++) acc[s][0] = acc[s][1] = _mm256_setzero_pd();
    const int ng = I / XF_BLOCK;
    int g = 0;
    /* Four blocks at a time: a block's lanes start from zero, so the four are independent chains
     * (each rounds to float at every step, the latency the single chain waited on) until each joins
     * the row's accumulators, in block order. */
    for (; g + 4 <= ng; g += 4) {
        __m256d wd[4][16];
        for (int b = 0; b < 4; b++) xf_blk_dbl_avx(w + (size_t)(g + b) * XF_BLOCK_BYTES, wd[b]);
        for (int s = 0; s < S; s++) {
            const float *xb = x[s] + g * XF_BLOCK;
            __m256d a0 = _mm256_setzero_pd(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
            for (int k = 0; k < 8; k++) {
                XF_DSTEP4(a0, a1, wd[0], xb, k);
                XF_DSTEP4(b0, b1, wd[1], xb + XF_BLOCK, k);
                XF_DSTEP4(c0, c1, wd[2], xb + 2 * XF_BLOCK, k);
                XF_DSTEP4(d0, d1, wd[3], xb + 3 * XF_BLOCK, k);
            }
            __m256d sd = _mm256_set1_pd((double)sc[g]);
            acc[s][0] = XF_DFMA4(_mm256_mul_pd(a0, sd), acc[s][0]); acc[s][1] = XF_DFMA4(_mm256_mul_pd(a1, sd), acc[s][1]);
            sd = _mm256_set1_pd((double)sc[g + 1]);
            acc[s][0] = XF_DFMA4(_mm256_mul_pd(b0, sd), acc[s][0]); acc[s][1] = XF_DFMA4(_mm256_mul_pd(b1, sd), acc[s][1]);
            sd = _mm256_set1_pd((double)sc[g + 2]);
            acc[s][0] = XF_DFMA4(_mm256_mul_pd(c0, sd), acc[s][0]); acc[s][1] = XF_DFMA4(_mm256_mul_pd(c1, sd), acc[s][1]);
            sd = _mm256_set1_pd((double)sc[g + 3]);
            acc[s][0] = XF_DFMA4(_mm256_mul_pd(d0, sd), acc[s][0]); acc[s][1] = XF_DFMA4(_mm256_mul_pd(d1, sd), acc[s][1]);
        }
    }
    for (; g < ng; g++) {
        __m256d wd[16]; xf_blk_dbl_avx(w + (size_t)g * XF_BLOCK_BYTES, wd);
        const __m256d scd = _mm256_set1_pd((double)sc[g]);
        for (int s = 0; s < S; s++) {
            const float *xb = x[s] + g * XF_BLOCK;
            __m256d l0 = _mm256_setzero_pd(), l1 = _mm256_setzero_pd();   /* lanes 0..3, 4..7 */
            for (int k = 0; k < 8; k++) XF_DSTEP4(l0, l1, wd, xb, k);
            acc[s][0] = XF_DFMA4(_mm256_mul_pd(l0, scd), acc[s][0]);
            acc[s][1] = XF_DFMA4(_mm256_mul_pd(l1, scd), acc[s][1]);
        }
    }
    for (int s = 0; s < S; s++) {
        float a[8];
        _mm_storeu_ps(a, _mm256_cvtpd_ps(acc[s][0])); _mm_storeu_ps(a + 4, _mm256_cvtpd_ps(acc[s][1]));
        y[(size_t)s * ystride] = xf_hsum8_scalar(a);
    }
}
#else
#define XF_DFMA2(p, c) _mm_cvtps_pd(_mm_cvtpd_ps(_mm_add_pd((p), (c))))
static inline void xf_dot_f32_dbl_rows(float *y, int ystride, const uint8_t *w, const float *sc,
                                       const float *const *x, int I, int S) {
    __m128d acc[XF_F32_ROWS_DBL][4];
    for (int s = 0; s < S; s++) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = _mm_setzero_pd();
    const int ng = I / XF_BLOCK;
    /* two blocks at a time, as the AVX form's four: independent chains until each joins acc in block order */
    for (int g = 0; g < ng; g += 2) {
        const int nb = ng - g < 2 ? ng - g : 2;
        __m128d wd[2][32];   /* elements 2j, 2j+1 */
        for (int b = 0; b < nb; b++) {
            __m128i e[16]; xf_blk_i32_sse2(w + (size_t)(g + b) * XF_BLOCK_BYTES, e);
            for (int j = 0; j < 16; j++) { wd[b][2 * j] = _mm_cvtepi32_pd(e[j]); wd[b][2 * j + 1] = _mm_cvtepi32_pd(_mm_shuffle_epi32(e[j], _MM_SHUFFLE(1, 0, 3, 2))); }
        }
        for (int s = 0; s < S; s++) {
            __m128d l[2][4];   /* a block's lanes 0-1, 2-3, 4-5, 6-7 */
            for (int b = 0; b < 2; b++) for (int q = 0; q < 4; q++) l[b][q] = _mm_setzero_pd();
            for (int k = 0; k < 8; k++)
                for (int b = 0; b < nb; b++) {
                    const float *xb = x[s] + (g + b) * XF_BLOCK;
                    const __m128 x0 = _mm_loadu_ps(xb + 8 * k), x1 = _mm_loadu_ps(xb + 8 * k + 4);
                    l[b][0] = XF_DFMA2(_mm_mul_pd(wd[b][4 * k],     _mm_cvtps_pd(x0)),                    l[b][0]);
                    l[b][1] = XF_DFMA2(_mm_mul_pd(wd[b][4 * k + 1], _mm_cvtps_pd(_mm_movehl_ps(x0, x0))), l[b][1]);
                    l[b][2] = XF_DFMA2(_mm_mul_pd(wd[b][4 * k + 2], _mm_cvtps_pd(x1)),                    l[b][2]);
                    l[b][3] = XF_DFMA2(_mm_mul_pd(wd[b][4 * k + 3], _mm_cvtps_pd(_mm_movehl_ps(x1, x1))), l[b][3]);
                }
            for (int b = 0; b < nb; b++) {
                const __m128d scd = _mm_set1_pd((double)sc[g + b]);
                for (int q = 0; q < 4; q++) acc[s][q] = XF_DFMA2(_mm_mul_pd(l[b][q], scd), acc[s][q]);
            }
        }
    }
    for (int s = 0; s < S; s++) {
        float a[8];
        _mm_storeu_ps(a,     _mm_movelh_ps(_mm_cvtpd_ps(acc[s][0]), _mm_cvtpd_ps(acc[s][1])));
        _mm_storeu_ps(a + 4, _mm_movelh_ps(_mm_cvtpd_ps(acc[s][2]), _mm_cvtpd_ps(acc[s][3])));
        y[(size_t)s * ystride] = xf_hsum8_scalar(a);
    }
}
#endif
#endif /* f32 without FMA */

/* ---- dispatch -------------------------------------------------------------- */

static inline float xf_dot_f32(const uint8_t *w, const float *sc, const float *x, int I) {
#ifdef XF_HAVE_AVX2
    return xf_dot_f32_avx2(w, sc, x, I);
#elif defined(XF_HAVE_F32_DBL)
    float y; const float *xs[1] = { x };
    xf_dot_f32_dbl_rows(&y, 1, w, sc, xs, I, 1);
    return y;
#else
    return xf_dot_f32_ref(w, sc, x, I);
#endif
}
/* xf_dot_f32 for up to XF_F32_ROWS activation rows of one weight row (x[s] each): a
 * block's nibbles widened to floats once, then every row's fmas in xf_dot_f32_avx2's
 * order, so each row's bits are xf_dot_f32's whatever S. With an MTP verify's rows the
 * widening (16 conversions a block) is paid once instead of once a row. */
#define XF_F32_ROWS 4
#ifdef XF_HAVE_AVX2
static inline __attribute__((always_inline)) void xf_dot_f32_rows_body(float *y, int ystride, const uint8_t *w, const float *sc,
                                                                      const float *const *x, int I, const int S) {
    __m256 acc[XF_F32_ROWS];
    for (int s = 0; s < S; s++) acc[s] = _mm256_setzero_ps();
    for (int g = 0; g < I / XF_BLOCK; g++) {
        __m256i bb = _mm256_loadu_si256((const __m256i *)(w + (size_t)g * XF_BLOCK_BYTES));
        __m256i lo, hi; xf_nib_s8(bb, &lo, &hi);
        __m128i lo0 = _mm256_castsi256_si128(lo), lo1 = _mm256_extracti128_si256(lo, 1);
        __m128i hi0 = _mm256_castsi256_si128(hi), hi1 = _mm256_extracti128_si256(hi, 1);
        const __m256 wf[8] = {
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))) };
        const __m256 scv = _mm256_set1_ps(sc[g]);
        for (int s = 0; s < S; s++) {
            const float *xb = x[s] + g * XF_BLOCK;
            __m256 lane = _mm256_setzero_ps();
            for (int k = 0; k < 8; k++) lane = _mm256_fmadd_ps(wf[k], _mm256_loadu_ps(xb + 8 * k), lane);
            acc[s] = _mm256_fmadd_ps(lane, scv, acc[s]);
        }
    }
    for (int s = 0; s < S; s++) y[(size_t)s * ystride] = xf_hsum8(acc[s]);
}
#endif
static inline void xf_dot_f32_rows(float *y, int ystride, const uint8_t *w, const float *sc, const float *const *x, int I, int S) {
    for (int s0 = 0; s0 < S; s0 += XF_F32_ROWS) {
        const int n = S - s0 < XF_F32_ROWS ? S - s0 : XF_F32_ROWS;
#ifdef XF_HAVE_AVX2
        switch (n) {
        case 1: xf_dot_f32_rows_body(y + (size_t)s0 * ystride, ystride, w, sc, x + s0, I, 1); break;
        case 2: xf_dot_f32_rows_body(y + (size_t)s0 * ystride, ystride, w, sc, x + s0, I, 2); break;
        case 3: xf_dot_f32_rows_body(y + (size_t)s0 * ystride, ystride, w, sc, x + s0, I, 3); break;
        default: xf_dot_f32_rows_body(y + (size_t)s0 * ystride, ystride, w, sc, x + s0, I, 4); break;
        }
#elif defined(XF_HAVE_F32_DBL)
        xf_dot_f32_dbl_rows(y + (size_t)s0 * ystride, ystride, w, sc, x + s0, I, n);
#else
        for (int s = 0; s < n; s++) y[(size_t)(s0 + s) * ystride] = xf_dot_f32_ref(w, sc, x[s0 + s], I);
#endif
    }
}
static inline float xf_dot_i8(const uint8_t *w, const float *sc, const int8_t *xq, const float *xsum, float sx, int I) {
#ifdef XF_HAVE_AVX2
    return xf_dot_i8_avx2(w, sc, xq, xsum, sx, I);
#elif defined(XF_HAVE_NEON_DOT)
    return xf_dot_i8_neon(w, sc, xq, xsum, sx, I);
#elif defined(XF_HAVE_SSE2_INT16)
    /* RC (rounding control), FTZ (flush to zero), DAZ (denormals are zero).
     * Preserve the reference's behavior outside the emulation's assumptions. */
    if (_mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | 0x0040))
        return xf_dot_i8_ref(w, sc, xq, xsum, sx, I);
#ifdef XF_HAVE_AVX_I8
    return xf_dot_i8_avx(w, sc, xq, xsum, sx, I);
#else
    return xf_dot_i8_sse2_int16(w, sc, xq, xsum, sx, I);
#endif
#else
    return xf_dot_i8_ref(w, sc, xq, xsum, sx, I);
#endif
}

/* n (1..XF_MAX_ROWS) activation rows against one weight row, y[r*ystride] =
 * xf_dot_i8(w, sc, xq + r*I, xsum + r*(I/64), sx[r], I): each block's nibbles split
 * once for every row (an MTP verify of 3 rows decoded the row 3 times), each row's
 * arithmetic xf_dot_i8's, so the bits are its. */
#define XF_MAX_ROWS 4
#ifdef XF_HAVE_AVX2
static inline __attribute__((always_inline)) void xf_dot_i8_rows_body(float *y, int ystride, const uint8_t *w, const float *sc,
                                                                      const int8_t *xq, const float *xsum, const float *sx, int I, const int n) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), z = _mm256_setzero_si256();
    __m256 acc[XF_MAX_ROWS];
    for (int r = 0; r < n; r++) acc[r] = _mm256_setzero_ps();
    const int ng = I / XF_BLOCK;
    for (int g = 0; g < ng; g++) {
        __m256i bb = _mm256_loadu_si256((const __m256i *)(w + (size_t)g * XF_BLOCK_BYTES));
        __m256i lo = _mm256_and_si256(bb, m4), hi = _mm256_and_si256(_mm256_srli_epi16(bb, 4), m4);
        __m256 scg = _mm256_set1_ps(sc[g]);
        for (int r = 0; r < n; r++) {
            const int8_t *xb = xq + (size_t)r * I + g * XF_BLOCK;
            __m256i d = xf_dpbusd(z, lo, _mm256_loadu_si256((const __m256i *)xb));
            d = xf_dpbusd(d, hi, _mm256_loadu_si256((const __m256i *)(xb + 32)));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), scg, acc[r]);
        }
    }
    for (int r = 0; r < n; r++) {
        const float *xs = xsum + (size_t)r * ng;
        float c = 0.f;
        for (int g = 0; g < ng; g++) c = fmaf(sc[g], xs[g], c);
        y[(size_t)r * ystride] = (xf_hsum8(acc[r]) - 8.f * c) * sx[r];
    }
}
#endif
static inline void xf_dot_i8_rows(float *y, int ystride, const uint8_t *w, const float *sc, const int8_t *xq,
                                  const float *xsum, const float *sx, int I, int n) {
#ifdef XF_HAVE_AVX2
    switch (n) {
    case 1: xf_dot_i8_rows_body(y, ystride, w, sc, xq, xsum, sx, I, 1); break;
    case 2: xf_dot_i8_rows_body(y, ystride, w, sc, xq, xsum, sx, I, 2); break;
    case 3: xf_dot_i8_rows_body(y, ystride, w, sc, xq, xsum, sx, I, 3); break;
    default: xf_dot_i8_rows_body(y, ystride, w, sc, xq, xsum, sx, I, 4); break;
    }
#else
    for (int r = 0; r < n; r++)
        y[(size_t)r * ystride] = xf_dot_i8(w, sc, xq + (size_t)r * I, xsum + (size_t)r * (I / XF_BLOCK), sx[r], I);
#endif
}

/* ---- rows interleaved by 16 (xf16_*) ------------------------------------------
 * The row kernels above keep a float lane sum per row, one fma per element (f32) or
 * one per block (i8), and pay the nibble widening once per activation row: a
 * prompt's rows cost as many passes as there are rows. Here 16 rows share a
 * register (lane r = row r). A group of 16 rows holds, per 64 inputs (block b),
 *   64 bytes   the 16 rows' f32 scales of b
 *   512 bytes  words W = 0..7 of 64 bytes, row r's four bytes at 4r: bytes 4W..4W+3
 *              of its planar block (low nibbles elements 4W..4W+3, high 32+4W..)
 * so quad W of the 16 rows is one mask and quad 8+W a shift and a mask, each one
 * vpdpbusd against the activation's broadcast quad. The same bytes as the rows
 * and their scales.
 * Activations: int8 per 32 with a scale per 32 and the sums per 16 (xf_act32: the
 * GGUF kernels' gq_quant_act, byte for byte), not the i8 mode's one per row.
 * Numerics: per 32 inputs the exact integer sum (u - 8) x, p0 and p1 for the two
 * halves of a block, then y = fma(fma(p1, dx1, p0 * dx0), scale, y) block by
 * block: xf16_ref, the bits of every SIMD path whatever S. */
#define XF16_BLOCK_BYTES 576
static inline size_t xf16_group_bytes(int I) { return (size_t)(I / XF_BLOCK) * XF16_BLOCK_BYTES; }
/* rows (whole groups) of planar codes w [rows][I/2] and scales sc [rows][I/64] into dst */
static void xf16_pack(uint8_t *dst, const uint8_t *w, const float *sc, int rows, int I) {
    const size_t rb = xf_row_bytes(I); const int nb = I / XF_BLOCK;
    for (int g = 0; g < rows / 16; g++)
        for (int b = 0; b < nb; b++) {
            uint8_t *o = dst + ((size_t)g * nb + b) * XF16_BLOCK_BYTES;
            for (int r = 0; r < 16; r++) {
                const uint8_t *blk = w + (size_t)(16 * g + r) * rb + (size_t)b * XF_BLOCK_BYTES;
                memcpy(o + 4 * r, sc + (size_t)(16 * g + r) * nb + b, 4);
                for (int W = 0; W < 8; W++) memcpy(o + 64 + 64 * W + 4 * r, blk + 4 * W, 4);
            }
        }
}
/* the inverse: planar codes and scales back from the groups */
static void xf16_unpack(uint8_t *w, float *sc, const uint8_t *src, int rows, int I) {
    const size_t rb = xf_row_bytes(I); const int nb = I / XF_BLOCK;
    for (int g = 0; g < rows / 16; g++)
        for (int b = 0; b < nb; b++) {
            const uint8_t *o = src + ((size_t)g * nb + b) * XF16_BLOCK_BYTES;
            for (int r = 0; r < 16; r++) {
                uint8_t *blk = w + (size_t)(16 * g + r) * rb + (size_t)b * XF_BLOCK_BYTES;
                memcpy(sc + (size_t)(16 * g + r) * nb + b, o + 4 * r, 4);
                for (int W = 0; W < 8; W++) memcpy(blk + 4 * W, o + 64 + 64 * W + 4 * r, 4);
            }
        }
}
/* x[I] as int8 per 32: scale amax/127 per 32 (dx), the codes rounded as lrintf and
 * clamped to +-127, the sums of every 16 codes (xs); ggml_quants.h's gq_quant_act */
static inline void xf_act32_ref(const float *x, int I, int8_t *xq, float *dx, int32_t *xs) {
    for (int b = 0; b < I / 32; b++) {
        const float *v = x + b * 32; float amax = 0.f;
        for (int i = 0; i < 32; i++) { float a = fabsf(v[i]); if (a > amax) amax = a; }
        const float id = amax > 0.f ? 127.f / amax : 0.f;
        dx[b] = amax / 127.f;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)lrintf(v[i] * id); if (q > 127) q = 127; if (q < -127) q = -127;
            xq[b * 32 + i] = (int8_t)q; if (i < 16) s0 += q; else s1 += q;
        }
        xs[2 * b] = s0; xs[2 * b + 1] = s1;
    }
}
/* row r of a group (rows at w, scales at sc as xf16_pack takes them) against one row */
static inline float xf16_ref(const uint8_t *w, const float *sc, const int8_t *xq, const float *dx, int I) {
    float acc = 0.f;
    for (int b = 0; b < I / XF_BLOCK; b++) {
        const uint8_t *blk = w + (size_t)b * XF_BLOCK_BYTES; const int8_t *xb = xq + (size_t)b * XF_BLOCK;
        int32_t p0 = 0, p1 = 0;
        for (int k = 0; k < 32; k++) { p0 += ((int)(blk[k] & 15) - 8) * xb[k]; p1 += ((int)(blk[k] >> 4) - 8) * xb[32 + k]; }
        acc = fmaf(fmaf((float)p1, dx[2 * b + 1], (float)p0 * dx[2 * b]), sc[b], acc);
    }
    return acc;
}
#if defined(__AVX2__) && defined(__FMA__)
#define XF16_ON 1   /* the interleaved form has kernels in this build: the engines may make it */
static inline int32_t xf16_ld32(const int8_t *p) { int32_t v; memcpy(&v, p, 4); return v; }
/* gq_quant_block_avx2's codes, scale and sums for a block of 32: its bits */
static inline void xf_act32_block(const float *v, int8_t *q, float *d, int32_t *s16) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    const __m256 v0 = _mm256_loadu_ps(v), v1 = _mm256_loadu_ps(v + 8), v2 = _mm256_loadu_ps(v + 16), v3 = _mm256_loadu_ps(v + 24);
    const __m256 a = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                                   _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m)); m = _mm_max_ss(m, _mm_movehdup_ps(m));
    const float amax = _mm_cvtss_f32(m);
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    *d = amax / 127.f;
    const __m256 idv = _mm256_set1_ps(id);
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, idv)), lo), hi);
    const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, idv)), lo), hi);
    const __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, idv)), lo), hi);
    const __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, idv)), lo), hi);
    const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
    _mm256_storeu_si256((__m256i *)q, _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    __m256i t0 = _mm256_add_epi32(q0, q1), t1 = _mm256_add_epi32(q2, q3);
    __m128i u0 = _mm_add_epi32(_mm256_castsi256_si128(t0), _mm256_extracti128_si256(t0, 1));
    __m128i u1 = _mm_add_epi32(_mm256_castsi256_si128(t1), _mm256_extracti128_si256(t1, 1));
    u0 = _mm_hadd_epi32(u0, u1); u0 = _mm_hadd_epi32(u0, u0);
    s16[0] = _mm_cvtsi128_si32(u0); s16[1] = _mm_extract_epi32(u0, 1);
}
static inline void xf_act32(const float *x, int I, int8_t *xq, float *dx, int32_t *xs) {
    for (int b = 0; b < I / 32; b++) xf_act32_block(x + b * 32, xq + b * 32, dx + b, xs + 2 * b);
}
/* xf16_ref's numbers on a planar row (XF_MODE_A32, for slots a device reads as rows):
 * against one activation row (xf_act32's codes, scales and sums per 16), the unsigned dot
 * of each half on 8 int32 lanes, four blocks' eight sums reduced at once, then xf16_ref's
 * float steps in its order */
static inline float xf_dot_a32(const uint8_t *w, const float *sc, const int8_t *xq, const float *dx, const int32_t *xs, int I) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), z = _mm256_setzero_si256();
    const int nb = I / XF_BLOCK;
    float acc = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int nj = nb - b0 < 4 ? nb - b0 : 4;
        __m256i v[8];
        for (int j = 0; j < 4; j++) {
            if (j >= nj) { v[2 * j] = v[2 * j + 1] = z; continue; }
            const __m256i bb = _mm256_loadu_si256((const __m256i *)(w + (size_t)(b0 + j) * XF_BLOCK_BYTES));
            const int8_t *xb = xq + (size_t)(b0 + j) * XF_BLOCK;
            v[2 * j]     = xf_dpbusd(z, _mm256_and_si256(bb, m4), _mm256_loadu_si256((const __m256i *)xb));
            v[2 * j + 1] = xf_dpbusd(z, _mm256_and_si256(_mm256_srli_epi16(bb, 4), m4), _mm256_loadu_si256((const __m256i *)(xb + 32)));
        }
        const __m256i h0 = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        const __m256i h1 = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
        int32_t p[8];
        _mm256_storeu_si256((__m256i *)p, _mm256_add_epi32(_mm256_permute2x128_si256(h0, h1, 0x20), _mm256_permute2x128_si256(h0, h1, 0x31)));
        for (int j = 0; j < nj; j++) {
            const int b = b0 + j; const int32_t *x16 = xs + 4 * (size_t)b;
            const int32_t p0 = p[2 * j] - 8 * (x16[0] + x16[1]), p1 = p[2 * j + 1] - 8 * (x16[2] + x16[3]);
            acc = fmaf(fmaf((float)p1, dx[2 * b + 1], (float)p0 * dx[2 * b]), sc[b], acc);
        }
    }
    return acc;
}
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
/* the 16 rows of a group against S <= 8 activation rows: y[s][o .. o + 15] */
static inline __attribute__((always_inline)) void xf16_body512(float *const *y, int o, const uint8_t *grp, const int8_t *const *xq,
                                                              const float *const *dx, const int32_t *const *xs, int I, const int S) {
    const __m512i m4 = _mm512_set1_epi8(15);
    __m512 acc[8];
    for (int s = 0; s < S; s++) acc[s] = _mm512_setzero_ps();
    for (int b = 0; b < I / XF_BLOCK; b++) {
        const uint8_t *g = grp + (size_t)b * XF16_BLOCK_BYTES;
        const __m512 sv = _mm512_loadu_ps((const float *)g);
        __m512i lo[8], hi[8];
        for (int W = 0; W < 8; W++) {
            const __m512i v = _mm512_loadu_si512(g + 64 + 64 * W);
            lo[W] = _mm512_and_si512(v, m4); hi[W] = _mm512_and_si512(_mm512_srli_epi16(v, 4), m4);
        }
        for (int s = 0; s < S; s++) {
            const int8_t *xb = xq[s] + (size_t)b * XF_BLOCK;
            __m512i p0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo[0], _mm512_set1_epi32(xf16_ld32(xb)));
            __m512i p1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), hi[0], _mm512_set1_epi32(xf16_ld32(xb + 32)));
            for (int W = 1; W < 8; W++) {
                p0 = _mm512_dpbusd_epi32(p0, lo[W], _mm512_set1_epi32(xf16_ld32(xb + 4 * W)));
                p1 = _mm512_dpbusd_epi32(p1, hi[W], _mm512_set1_epi32(xf16_ld32(xb + 32 + 4 * W)));
            }
            const int32_t *x16 = xs[s] + 4 * (size_t)b; const float *d = dx[s] + 2 * (size_t)b;
            p0 = _mm512_sub_epi32(p0, _mm512_set1_epi32(8 * (x16[0] + x16[1])));
            p1 = _mm512_sub_epi32(p1, _mm512_set1_epi32(8 * (x16[2] + x16[3])));
            const __m512 t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_set1_ps(d[1]), _mm512_mul_ps(_mm512_cvtepi32_ps(p0), _mm512_set1_ps(d[0])));
            acc[s] = _mm512_fmadd_ps(t, sv, acc[s]);
        }
    }
    for (int s = 0; s < S; s++) _mm512_storeu_ps(y[s] + o, acc[s]);
}
#define XF16_SMAX 8
#else
/* half h (rows 8h .. 8h+7) of a group against S <= 4 activation rows */
static inline __attribute__((always_inline)) void xf16_body256(float *const *y, int o, const uint8_t *grp, const int8_t *const *xq,
                                                              const float *const *dx, const int32_t *const *xs, int I, const int S, const int h) {
    const __m256i m4 = _mm256_set1_epi8(15);
    __m256 acc[4];
    for (int s = 0; s < S; s++) acc[s] = _mm256_setzero_ps();
    for (int b = 0; b < I / XF_BLOCK; b++) {
        const uint8_t *g = grp + (size_t)b * XF16_BLOCK_BYTES;
        const __m256 sv = _mm256_loadu_ps((const float *)g + 8 * h);
        __m256i lo[8], hi[8];
        for (int W = 0; W < 8; W++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(g + 64 + 64 * W + 32 * h));
            lo[W] = _mm256_and_si256(v, m4); hi[W] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
        }
        for (int s = 0; s < S; s++) {
            const int8_t *xb = xq[s] + (size_t)b * XF_BLOCK;
            __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
            for (int W = 0; W < 8; W++) {
                p0 = xf_dpbusd(p0, lo[W], _mm256_set1_epi32(xf16_ld32(xb + 4 * W)));
                p1 = xf_dpbusd(p1, hi[W], _mm256_set1_epi32(xf16_ld32(xb + 32 + 4 * W)));
            }
#else   /* codes <= 15: two maddubs add in 16 bits below 2^15 */
            const __m256i one = _mm256_set1_epi16(1);
            for (int W = 0; W < 8; W += 2) {
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lo[W], _mm256_set1_epi32(xf16_ld32(xb + 4 * W))),
                         _mm256_maddubs_epi16(lo[W + 1], _mm256_set1_epi32(xf16_ld32(xb + 4 * W + 4)))), one));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(hi[W], _mm256_set1_epi32(xf16_ld32(xb + 32 + 4 * W))),
                         _mm256_maddubs_epi16(hi[W + 1], _mm256_set1_epi32(xf16_ld32(xb + 36 + 4 * W)))), one));
            }
#endif
            const int32_t *x16 = xs[s] + 4 * (size_t)b; const float *d = dx[s] + 2 * (size_t)b;
            p0 = _mm256_sub_epi32(p0, _mm256_set1_epi32(8 * (x16[0] + x16[1])));
            p1 = _mm256_sub_epi32(p1, _mm256_set1_epi32(8 * (x16[2] + x16[3])));
            const __m256 t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d[1]), _mm256_mul_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d[0])));
            acc[s] = _mm256_fmadd_ps(t, sv, acc[s]);
        }
    }
    for (int s = 0; s < S; s++) _mm256_storeu_ps(y[s] + o + 8 * h, acc[s]);
}
#define XF16_SMAX 4
#endif
/* the group grp (rows o .. o + 15 of its matrix) against S activation rows: y[s][o ..],
 * xq[s] / dx[s] / xs[s] each row's codes, scales per 32 and sums per 16 (xf_act32) */
static void xf16_rows(float *const *y, int o, const uint8_t *grp, const int8_t *const *xq, const float *const *dx,
                      const int32_t *const *xs, int I, int S) {
    for (int s0 = 0; s0 < S; s0 += XF16_SMAX) {
        const int n = S - s0 < XF16_SMAX ? S - s0 : XF16_SMAX;
#if XF16_SMAX == 8
#define XF16_CALL(N) xf16_body512(y + s0, o, grp, xq + s0, dx + s0, xs + s0, I, N)
#else
#define XF16_CALL(N) do { xf16_body256(y + s0, o, grp, xq + s0, dx + s0, xs + s0, I, N, 0); xf16_body256(y + s0, o, grp, xq + s0, dx + s0, xs + s0, I, N, 1); } while (0)
#endif
        switch (n) { case 1: XF16_CALL(1); break; case 2: XF16_CALL(2); break; case 3: XF16_CALL(3); break;
                     case 4: XF16_CALL(4); break; default: XF16_CALL(n); break; }
#undef XF16_CALL
    }
}
#endif /* AVX2 */

/* ---- one expert ------------------------------------------------------------- */

typedef struct {
    const uint8_t *g4, *u4, *d4;   /* planar rows: gate/up [F][H], down [H][F] */
    const float *gs, *us, *ds;     /* block scales: [F][H/64], [F][H/64], [H][F/64] */
} XfExpert;

/* Activations of one token, prepared once per layer (both modes carry x). */
typedef struct {
    const float *x;      /* [H] f32 */
    const int8_t *xq;    /* [H] int8, i8 mode */
    const float *xsum;   /* [H/64] block sums, i8 mode */
    float sx;            /* activation scale, i8 mode */
} XfAct;

/* gate+up rows [r0,r1) of one expert for one token: g[r], u[r]. Both matrices
 * share the activation, so their rows are interleaved in the same pass. */
static inline void xf_gate_up_rows(float *g, float *u, const XfExpert *e, const XfAct *a, int H, int r0, int r1, int mode) {
    size_t rb = xf_row_bytes(H); int ng = xf_groups(H);
#ifdef XF_HAVE_AVX_I8
    /* gate and up of a row in one pass, under the conditions xf_dot_i8 asks of MXCSR */
    if (mode && !(_mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | 0x0040))) {
        for (int r = r0; r < r1; r++)
            xf_dot_i8_pair_avx(&g[r], &u[r], e->g4 + (size_t)r * rb, e->gs + (size_t)r * ng, e->u4 + (size_t)r * rb, e->us + (size_t)r * ng,
                               a->xq, a->xsum, a->sx, H);
        return;
    }
#endif
    for (int r = r0; r < r1; r++) {
        const uint8_t *wg = e->g4 + (size_t)r * rb, *wu = e->u4 + (size_t)r * rb;
        const float *sg = e->gs + (size_t)r * ng, *su = e->us + (size_t)r * ng;
        if (mode) { g[r] = xf_dot_i8(wg, sg, a->xq, a->xsum, a->sx, H); u[r] = xf_dot_i8(wu, su, a->xq, a->xsum, a->sx, H); }
        else      { g[r] = xf_dot_f32(wg, sg, a->x, H);                 u[r] = xf_dot_f32(wu, su, a->x, H); }
    }
}
/* silu(g)*u over [0,F): the hidden row, in the engines' historical form */
static inline void xf_swiglu(float *h, const float *g, const float *u, int F) {
    for (int i = 0; i < F; i++) { float gv = g[i]; h[i] = (gv / (1.f + expf(-gv))) * u[i]; }
}
/* down rows [r0,r1) of one expert for one hidden row */
static inline void xf_down_rows(float *y, const XfExpert *e, const XfAct *h, int F, int r0, int r1, int mode) {
    size_t rb = xf_row_bytes(F); int ng = xf_groups(F);
#ifdef XF_HAVE_AVX_I8
    /* two down rows a pass (an odd last row falls to the loop below) */
    if (mode && !(_mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | 0x0040)))
        for (; r0 + 2 <= r1; r0 += 2)
            xf_dot_i8_pair_avx(&y[r0], &y[r0 + 1], e->d4 + (size_t)r0 * rb, e->ds + (size_t)r0 * ng,
                               e->d4 + (size_t)(r0 + 1) * rb, e->ds + (size_t)(r0 + 1) * ng, h->xq, h->xsum, h->sx, F);
#endif
    for (int r = r0; r < r1; r++) {
        const uint8_t *wd = e->d4 + (size_t)r * rb; const float *sd = e->ds + (size_t)r * ng;
        y[r] = mode ? xf_dot_i8(wd, sd, h->xq, h->xsum, h->sx, F) : xf_dot_f32(wd, sd, h->x, F);
    }
}

/* ---- one layer ---------------------------------------------------------------
 *
 * S tokens, K routed experts each. idx[s*K+k] is the expert id (or -1), val the
 * router weight, experts[s*K+k] the resident expert (NULL iff idx < 0).
 * out[s][H] = sum_k val[s][k] * expert_k(x[s]) accumulated in k order, as the
 * per-token loops it replaces did. xf_moe_add adds that sum into out instead of
 * overwriting it: a caller that cuts one layer into several runs (qwen36, when
 * its cache holds fewer experts than the batch routes to) sends every cut
 * through the same statement, so the bits cannot depend on where it cut, whether
 * or not the compiler fuses that multiply-add. xf_moe_run zeroes out first.
 * Callers own `scratch` (xf_moe_scratch_bytes).
 *
 * Work is split into (expert, row chunk) items twice: gate+up over F rows, then
 * down over H rows. A prompt of S rows routed to the same expert reads that
 * expert's weights from DRAM once per chunk, the other rows hit cache.
 *
 * xf_pairs_compute is the same work on a list of n pairs, pair i the row row[i] of
 * x through experts[i], the rows' activations made once before it (xf_rows_act): the
 * threads of a team take an expert each (expert_jobs.h), and xf_moe_sum adds the
 * outputs at the end. */
static inline size_t xf_rows_bytes(int S, int H) {   /* S rows' activations */
    size_t b = (size_t)S * ((size_t)H + 64) + (size_t)S * (size_t)(H / XF_BLOCK) * sizeof(float) /* xq, xsum */
             + (size_t)S * (H / 32 + H / 16) * 4 + 256;                                          /* XF_MODE_R16 */
    return (b + 63) & ~(size_t)63;
}
static inline size_t xf_pairs_scratch_bytes(size_t n, int F) {   /* the outputs in the caller's ctb */
    return n * 2 * (size_t)F * sizeof(float)                       /* g,u per pair */
         + n * (size_t)F * sizeof(float)                           /* h per pair */
         + n * ((size_t)F + 64) + n * (size_t)(F / XF_BLOCK) * sizeof(float) /* hq, hsum (i8 mode) */
         + n * sizeof(int) * 4 + 4096
         + n * (size_t)(F / 32 + F / 16) * 4 + n * sizeof(int) * 3 + 1024;   /* XF_MODE_R16 */
}
static inline size_t xf_moe_scratch_bytes(int S, int K, int H, int F) {
    size_t n = (size_t)S * K;
    return xf_rows_bytes(S, H) + xf_pairs_scratch_bytes(n, F) + n * (size_t)H * sizeof(float);   /* contrib per (s,k) */
}

/* How many rows from s0 one run can take when the caller's cache holds `cap`
 * experts at once: the longest stretch whose distinct experts number at most
 * cap, at most `max` rows, never fewer than one (a caller whose cap is below K
 * cuts that row into pairs itself). The rows of a run that share an expert read
 * it once per chunk, so the cut decides how often a prompt reads its experts;
 * the bits do not depend on it (xf_moe_add). An id of XF_FIT_IDS or more ends
 * the run before its row. */
#define XF_FIT_IDS 1024
static inline int xf_rows_fit(const int *idx, int s0, int S, int K, int cap, int max) {
    uint8_t seen[XF_FIT_IDS] = {0};
    int distinct = 0, rows = 0;
    for (; s0 + rows < S && rows < max; rows++) {
        const int *r = idx + (size_t)(s0 + rows) * K;
        int add = 0;
        for (int k = 0; k < K; k++) {
            int e = r[k];
            if (e < 0) continue;
            if (e >= XF_FIT_IDS) return rows > 0 ? rows : 1;
            if (!seen[e]) { seen[e] = 1; add++; }
        }
        if (distinct + add > cap) break;
        distinct += add;
    }
    return rows > 0 ? rows : 1;
}

/* mode XF_MODE_R16: the experts' matrices in xf16 groups (XfExpert g4/u4/d4 the groups,
 * the scales inside them), the activations per 32 (xf_act32). XF_MODE_A32: the same
 * numbers on planar experts (xf_dot_a32), for slots a device reads as rows. Made only
 * where XF16_ON. */
#define XF_MODE_R16 2
#define XF_MODE_A32 3
#ifdef XF_Q36_AMX
#include "expert_ffn_amx.h"
#endif
#ifdef XF16_ON
/* xf_pairs_compute's work in that mode: the same (expert, row chunk) items, rows by 16, each
 * expert's routed rows handed to the kernel as pointers (no gather) */
static inline float *xf_pairs_compute_r16(float *ctb_out, const void *act, int S, const int *row, size_t n, int K, int H, int F,
                                          const int *idx, const XfExpert *const *experts, void *scratch, int planar,
                                          float *add_out, const float *add_val) {
    char *p = (char *)act;
#define XF_TAKE(T, count) ((T *)p); p += (((size_t)(count) * sizeof(T)) + 63) & ~(size_t)63
    const int8_t *xq   = XF_TAKE(int8_t, (size_t)S * H);   /* as xf_rows_act left them */
    const float *xdx   = XF_TAKE(float, (size_t)S * (H / 32));
    const int32_t *xxs = XF_TAKE(int32_t, (size_t)S * (H / 16));
    p = (char *)scratch;
    float *g     = XF_TAKE(float, n * F);
    float *u     = XF_TAKE(float, n * F);
    float *h     = XF_TAKE(float, n * F);
    float *ctb   = XF_TAKE(float, ctb_out ? 0 : n * H);
    int8_t *hq   = XF_TAKE(int8_t, n * F);
    float *hdx   = XF_TAKE(float, n * (F / 32));
    int32_t *hxs = XF_TAKE(int32_t, n * (F / 16));
    int *uniq    = XF_TAKE(int, n);          /* distinct expert ids, in first-seen order */
    int *head    = XF_TAKE(int, n);
    int *next    = XF_TAKE(int, n);
    int *start   = XF_TAKE(int, n + 1);      /* expert j's pairs: ord[start[j] .. start[j+1]) */
    int *ord     = XF_TAKE(int, n);
#undef XF_TAKE
    if (ctb_out) ctb = ctb_out;

    int nu = 0, *tail = start;               /* the last pair of each chain, until the offsets take its place */
    for (int i = 0; i < (int)n; i++) {
        next[i] = -1;
        if (idx[i] < 0 || !experts[i]) continue;
        int j = 0; for (; j < nu; j++) if (uniq[j] == idx[i]) break;
        if (j == nu) { uniq[nu] = idx[i]; head[nu] = i; nu++; }
        else next[tail[j]] = i;
        tail[j] = i;
    }
    if (nu == 0) return NULL;
    start[0] = 0;
    for (int j = 0; j < nu; j++) { int c = start[j]; for (int i = head[j]; i >= 0; i = next[i]) ord[c++] = i; start[j + 1] = c; }

    int T = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) T = omp_get_max_threads();   /* else the call is one thread's (expert_jobs.h) */
#endif
    /* chunking as xf_pairs_compute's, rows in multiples of 16 */
#ifdef COLI_SYCL
    /* a decode token has a few big items: eight a thread, so the last one of a thread is a small share */
    const int per_thr = S == 1 ? 8 : 4;
#else
    const int per_thr = 4;
    (void)add_out; (void)add_val;
#endif
    int cF = (per_thr * T + nu - 1) / nu; if (cF < 1) cF = 1; if (cF > F / 16) cF = F / 16 > 0 ? F / 16 : 1;
    int cH = (per_thr * T + nu - 1) / nu; if (cH < 1) cH = 1; if (cH > H / 16) cH = H / 16 > 0 ? H / 16 : 1;
    int rowsF = (F + cF - 1) / cF; rowsF = (rowsF + 15) & ~15; cF = (F + rowsF - 1) / rowsF;
    int rowsH = (H + cH - 1) / cH; rowsH = (rowsH + 15) & ~15; cH = (H + rowsH - 1) / rowsH;
    const size_t gbH = xf16_group_bytes(H), gbF = xf16_group_bytes(F);
#ifdef XF_AMX_A32
    const int amx_min = planar && S > 1 && xf_layout_ok(H) && xf_layout_ok(F) ? xf_amx_min_rows() : 0;
#endif
#define XF16_PAIRS 64
#ifdef COLI_SYCL
    /* one region for the phases (a fork a layer, not four): phase 1 gate+up for every (expert, chunk),
     * all rows routed to that expert; the hidden rows; phase 2 down; the rank-order sum if asked */
    #pragma omp parallel
    {
    #pragma omp for schedule(dynamic, 1)
#else
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int it = 0; it < nu * cF; it++) {
        int e = it / cF, c = it % cF;
        int r0 = c * rowsF, r1 = r0 + rowsF; if (r1 > F) r1 = F;
        const XfExpert *ex = experts[ord[start[e]]];
        for (int j0 = start[e]; j0 < start[e + 1]; j0 += XF16_PAIRS) {
            const int m = start[e + 1] - j0 < XF16_PAIRS ? start[e + 1] - j0 : XF16_PAIRS;
            float *yg[XF16_PAIRS], *yu[XF16_PAIRS]; const int8_t *xp[XF16_PAIRS]; const float *dp[XF16_PAIRS]; const int32_t *sp[XF16_PAIRS];
            for (int j = 0; j < m; j++) {
                const int i = ord[j0 + j], s = row ? row[i] : i / K;
                yg[j] = g + (size_t)i * F; yu[j] = u + (size_t)i * F;
                xp[j] = xq + (size_t)s * H; dp[j] = xdx + (size_t)s * (H / 32); sp[j] = xxs + (size_t)s * (H / 16);
            }
#ifdef XF_AMX_A32
            if (amx_min && m >= amx_min) {
                xf_amx_a32_rows(yg, ex->g4, ex->gs, xp, dp, H, m, r0, r1);
                xf_amx_a32_rows(yu, ex->u4, ex->us, xp, dp, H, m, r0, r1);
                if (c == 0) __atomic_fetch_add(&xf_amx_used, 1, __ATOMIC_RELAXED);
                continue;
            }
#endif
            if (planar)
                for (int o = r0; o < r1; o++) {
                    const uint8_t *wg = ex->g4 + (size_t)o * xf_row_bytes(H), *wu = ex->u4 + (size_t)o * xf_row_bytes(H);
                    const float *sg = ex->gs + (size_t)o * (H / XF_BLOCK), *su = ex->us + (size_t)o * (H / XF_BLOCK);
                    for (int j = 0; j < m; j++) { yg[j][o] = xf_dot_a32(wg, sg, xp[j], dp[j], sp[j], H); yu[j][o] = xf_dot_a32(wu, su, xp[j], dp[j], sp[j], H); }
                }
            else
                for (int o = r0; o < r1; o += 16) {
                    xf16_rows(yg, o, ex->g4 + (size_t)(o / 16) * gbH, xp, dp, sp, H, m);
                    xf16_rows(yu, o, ex->u4 + (size_t)(o / 16) * gbH, xp, dp, sp, H, m);
                }
        }
    }
    /* hidden rows, quantized once per pair */
#ifdef COLI_SYCL
    #pragma omp for schedule(static)
#else
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < (int)n; i++) {
        if (idx[i] < 0 || !experts[i]) continue;
        xf_swiglu(h + (size_t)i * F, g + (size_t)i * F, u + (size_t)i * F, F);
        xf_act32(h + (size_t)i * F, F, hq + (size_t)i * F, hdx + (size_t)i * (F / 32), hxs + (size_t)i * (F / 16));
    }
    /* phase 2: down for every (expert, chunk) */
#ifdef COLI_SYCL
    #pragma omp for schedule(dynamic, 1)
#else
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int it = 0; it < nu * cH; it++) {
        int e = it / cH, c = it % cH;
        int r0 = c * rowsH, r1 = r0 + rowsH; if (r1 > H) r1 = H;
        const XfExpert *ex = experts[ord[start[e]]];
        for (int j0 = start[e]; j0 < start[e + 1]; j0 += XF16_PAIRS) {
            const int m = start[e + 1] - j0 < XF16_PAIRS ? start[e + 1] - j0 : XF16_PAIRS;
            float *yd[XF16_PAIRS]; const int8_t *xp[XF16_PAIRS]; const float *dp[XF16_PAIRS]; const int32_t *sp[XF16_PAIRS];
            for (int j = 0; j < m; j++) {
                const int i = ord[j0 + j];
                yd[j] = ctb + (size_t)i * H; xp[j] = hq + (size_t)i * F; dp[j] = hdx + (size_t)i * (F / 32); sp[j] = hxs + (size_t)i * (F / 16);
            }
#ifdef XF_AMX_A32
            if (amx_min && m >= amx_min) {
                xf_amx_a32_rows(yd, ex->d4, ex->ds, xp, dp, F, m, r0, r1);
                continue;
            }
#endif
            if (planar)
                for (int o = r0; o < r1; o++) {
                    const uint8_t *wd = ex->d4 + (size_t)o * xf_row_bytes(F); const float *sd = ex->ds + (size_t)o * (F / XF_BLOCK);
                    for (int j = 0; j < m; j++) yd[j][o] = xf_dot_a32(wd, sd, xp[j], dp[j], sp[j], F);
                }
            else
                for (int o = r0; o < r1; o += 16) xf16_rows(yd, o, ex->d4 + (size_t)(o / 16) * gbF, xp, dp, sp, F, m);
        }
    }
#ifdef COLI_SYCL
    if (add_out) {   /* out[s] += sum_k val[s][k] * ctb[s][k], k in rank order, each output alone */
        const int nb = (H + 255) / 256;
        #pragma omp for schedule(static)
        for (int it = 0; it < S * nb; it++) {
            const int s = it / nb, d0 = (it % nb) * 256, d1 = d0 + 256 < H ? d0 + 256 : H;
            float *os = add_out + (size_t)s * H;
            for (int k = 0; k < K; k++) {
                const int i = s * K + k; if (idx[i] < 0 || !experts[i]) continue;
                const float w = add_val[i]; const float *c = ctb + (size_t)i * H;
                for (int d = d0; d < d1; d++) os[d] += w * c[d];
            }
        }
    }
    }
#endif
#undef XF16_PAIRS
    return ctb;
}
#endif

/* The activations of the S rows of x as xf_pairs_compute takes them in this mode, in act
 * (xf_rows_bytes): once per row, however many calls share them. */
static inline void xf_rows_act(void *act, const float *x, int S, int H, int mode) {
    char *p = (char *)act;
#define XF_TAKE(T, count) ((T *)p); p += (((size_t)(count) * sizeof(T)) + 63) & ~(size_t)63
    int8_t *xq = XF_TAKE(int8_t, (size_t)S * H);
#ifdef XF16_ON
    if (mode == XF_MODE_R16 || mode == XF_MODE_A32) {
        float *xdx   = XF_TAKE(float, (size_t)S * (H / 32));
        int32_t *xxs = XF_TAKE(int32_t, (size_t)S * (H / 16));
        #pragma omp parallel for schedule(static) if (S >= 8)
        for (int s = 0; s < S; s++) xf_act32(x + (size_t)s * H, H, xq + (size_t)s * H, xdx + (size_t)s * (H / 32), xxs + (size_t)s * (H / 16));
        return;
    }
#endif
    float *xsum = XF_TAKE(float, (size_t)S * (H / XF_BLOCK));
    float *xsx  = XF_TAKE(float, S);
#undef XF_TAKE
    if (!mode) return;   /* the float kernel reads x */
    #pragma omp parallel for schedule(static) if (S >= 8)
    for (int s = 0; s < S; s++) xsx[s] = xf_act_i8(x + (size_t)s * H, H, xq + (size_t)s * H, xsum + (size_t)s * (H / XF_BLOCK));
}

/* The outputs of n pairs alone: ctb[i*H ..] = experts[i] on the row row[i] of x (of S
 * rows, their activations in act; row NULL: pair i is rank i % K of row i / K) for every
 * pair with an expert, idx[i] its id, nothing summed. ctb may be the caller's or NULL:
 * then it is carved from scratch (xf_moe_scratch_bytes). Returns ctb, or NULL when no
 * pair has an expert (nothing written). */
static inline float *xf_pairs_compute(float *ctb_out, const float *x, const void *act, int S, const int *row, size_t n, int K, int H, int F,
                                      const int *idx, const XfExpert *const *experts,
                                      int mode, void *scratch) {
#ifdef XF16_ON
    if (mode == XF_MODE_R16 || mode == XF_MODE_A32) return xf_pairs_compute_r16(ctb_out, act, S, row, n, K, H, F, idx, experts, scratch, mode == XF_MODE_A32, NULL, NULL);
#endif
    char *p = (char *)act;
#define XF_TAKE(T, count) ((T *)p); p += (((size_t)(count) * sizeof(T)) + 63) & ~(size_t)63
    const int8_t *xq  = XF_TAKE(int8_t, (size_t)S * H);   /* as xf_rows_act left them */
    const float *xsum = XF_TAKE(float, (size_t)S * (H / XF_BLOCK));
    const float *xsx  = XF_TAKE(float, S);
    p = (char *)scratch;
    float *g    = XF_TAKE(float, n * F);
    float *u    = XF_TAKE(float, n * F);
    float *h    = XF_TAKE(float, n * F);
    float *ctb  = XF_TAKE(float, ctb_out ? 0 : n * H);
    int8_t *hq  = XF_TAKE(int8_t, n * F);
    float *hsum = XF_TAKE(float, n * (F / XF_BLOCK));
    float *hsx  = XF_TAKE(float, n);
    int *uniq   = XF_TAKE(int, n);          /* distinct expert ids, in first-seen order */
    int *head   = XF_TAKE(int, n);          /* first (s,k) pair index of each distinct expert */
    int *next   = XF_TAKE(int, n);          /* chain of pairs sharing an expert */
    int *tail   = XF_TAKE(int, n);          /* the last pair of each chain */
#undef XF_TAKE
    if (ctb_out) ctb = ctb_out;

    /* group the (s,k) pairs by expert */
    int nu = 0;
    for (int i = 0; i < (int)n; i++) {
        next[i] = -1;
        if (idx[i] < 0 || !experts[i]) continue;
        int j = 0; for (; j < nu; j++) if (uniq[j] == idx[i]) break;
        if (j == nu) { uniq[nu] = idx[i]; head[nu] = i; nu++; }
        else next[tail[j]] = i;
        tail[j] = i;
    }
    if (nu == 0) return NULL;

    int T = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) T = omp_get_max_threads();   /* else the call is one thread's (expert_jobs.h) */
#endif
    /* chunking: enough items to feed every thread, rows in multiples of 8 */
    int cF = (4 * T + nu - 1) / nu; if (cF < 1) cF = 1; if (cF > F / 8) cF = F / 8 > 0 ? F / 8 : 1;
    int cH = (4 * T + nu - 1) / nu; if (cH < 1) cH = 1; if (cH > H / 8) cH = H / 8 > 0 ? H / 8 : 1;
    int rowsF = (F + cF - 1) / cF; rowsF = (rowsF + 7) & ~7; cF = (F + rowsF - 1) / rowsF;
    int rowsH = (H + cH - 1) / cH; rowsH = (rowsH + 7) & ~7; cH = (H + rowsH - 1) / rowsH;

    /* phase 1: gate+up for every (expert, chunk), all rows routed to that expert */
    #pragma omp parallel for schedule(dynamic, 1)
    for (int it = 0; it < nu * cF; it++) {
        int e = it / cF, c = it % cF;
        int r0 = c * rowsF, r1 = r0 + rowsF; if (r1 > F) r1 = F;
        for (int i = head[e]; i >= 0; i = next[i]) {
            int s = row ? row[i] : i / K;
            XfAct a = { x + (size_t)s * H, xq + (size_t)s * H, xsum + (size_t)s * (H / XF_BLOCK), mode ? xsx[s] : 0.f };
            xf_gate_up_rows(g + (size_t)i * F, u + (size_t)i * F, experts[i], &a, H, r0, r1, mode);
        }
    }
    /* hidden rows (cheap, per pair) */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)n; i++) {
        if (idx[i] < 0 || !experts[i]) continue;
        xf_swiglu(h + (size_t)i * F, g + (size_t)i * F, u + (size_t)i * F, F);
        if (mode) hsx[i] = xf_act_i8(h + (size_t)i * F, F, hq + (size_t)i * F, hsum + (size_t)i * (F / XF_BLOCK));
    }
    /* phase 2: down for every (expert, chunk) */
    #pragma omp parallel for schedule(dynamic, 1)
    for (int it = 0; it < nu * cH; it++) {
        int e = it / cH, c = it % cH;
        int r0 = c * rowsH, r1 = r0 + rowsH; if (r1 > H) r1 = H;
        for (int i = head[e]; i >= 0; i = next[i]) {
            XfAct a = { h + (size_t)i * F, hq + (size_t)i * F, hsum + (size_t)i * (F / XF_BLOCK), mode ? hsx[i] : 0.f };
            xf_down_rows(ctb + (size_t)i * H, experts[i], &a, F, r0, r1, mode);
        }
    }
    return ctb;
}

/* One layer's (s,k) outputs: xf_pairs_compute with every rank of every row a pair, so
 * ctb[(s*K+k)*H ..] = expert_k(x[s]) (an engine that adds other outputs in the same
 * rank order gives its own, vk_tier.h). */
static inline float *xf_moe_compute(float *ctb_out, const float *x, int S, int K, int H, int F,
                                    const int *idx, const XfExpert *const *experts,
                                    int mode, void *scratch) {
    xf_rows_act(scratch, x, S, H, mode);
    return xf_pairs_compute(ctb_out, x, scratch, S, NULL, (size_t)S * K, K, H, F, idx, experts, mode, (char *)scratch + xf_rows_bytes(S, H));
}

/* Rank-order sum per token: out[s] += sum_k val[s][k] * the output of (s,k), which is
 * ctb[at[s*K+k]*H ..], or ctb[(s*K+k)*H ..] with at NULL; pairs without an id, or
 * without an expert when experts is given, add nothing. */
static inline void xf_moe_sum(float *out, int S, int K, int H, const int *idx, const float *val,
                              const XfExpert *const *experts, const float *ctb, const int *at) {
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; s++) {
        float *os = out + (size_t)s * H;
        for (int k = 0; k < K; k++) {
            int i = s * K + k; if (idx[i] < 0 || (experts && !experts[i])) continue;
            float w = val[i]; const float *c = ctb + (size_t)(at ? at[i] : i) * H;
            for (int d = 0; d < H; d++) os[d] += w * c[d];
        }
    }
}

static inline void xf_moe_add(float *out, const float *x, int S, int K, int H, int F,
                              const int *idx, const float *val, const XfExpert *const *experts,
                              int mode, void *scratch) {
#if defined(COLI_SYCL) && defined(XF16_ON)
    /* Only the full row-major case can sum all ranks inside the compute region.
     * Expert jobs with an explicit row map still return their pairs unsummed. */
    if (mode == XF_MODE_R16 || mode == XF_MODE_A32) {
        xf_rows_act(scratch, x, S, H, mode);
        xf_pairs_compute_r16(NULL, scratch, S, NULL, (size_t)S * K, K, H, F, idx, experts,
                             (char *)scratch + xf_rows_bytes(S, H), mode == XF_MODE_A32, out, val);
        return;
    }
#endif
    float *ctb = xf_moe_compute(NULL, x, S, K, H, F, idx, experts, mode, scratch);
    if (ctb) xf_moe_sum(out, S, K, H, idx, val, experts, ctb, NULL);
}

static inline void xf_moe_run(float *out, const float *x, int S, int K, int H, int F,
                              const int *idx, const float *val, const XfExpert *const *experts,
                              int mode, void *scratch) {
    memset(out, 0, (size_t)S * H * sizeof(float));
    xf_moe_add(out, x, S, K, H, F, idx, val, experts, mode, scratch);
}

#endif /* COLI_EXPERT_FFN_H */
