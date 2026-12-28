/* Qwen3.6's planar A32 experts. A group of 64 weights has one scale,
 * but the activation has TWO scales, one per 32 codes. Compute both
 * signed integer dots on tiles and apply the scales in xf_dot_a32 order.
 * No layout conversion or additional copies of the expert in RAM. */
#ifndef COLI_EXPERT_FFN_AMX_H
#define COLI_EXPERT_FFN_AMX_H

#if defined(XF16_ON) && defined(COLI_HAVE_AMX_I4P) && defined(__AVX512BW__) && defined(__linux__) && defined(__x86_64__)
#include <cpuid.h>
#define XF_AMX_A32 1

/* One count for an expert's batch, independent of the output row partition
 * and the OpenMP thread count. */
static unsigned long long xf_amx_used;
static inline unsigned long long xf_amx_batches(void) {
    return __atomic_load_n(&xf_amx_used, __ATOMIC_RELAXED);
}

/* Check once per grouped call before entering the parallel region.
 * idot.h owns the OS tile permission and the process-wide AMX kill switch. */
static inline int xf_amx_min_rows(void) {
    const char *on = getenv("Q36_EXPERT_AMX");
    if (!on || strcmp(on, "1")) return 0;
    unsigned a, b, c, d;
    const unsigned needed = (1u << 24) | (1u << 25);  /* AMX-TILE, AMX-INT8 */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & needed) != needed || !coli_amx_ok()) return 0;
    return coli_amx_s_min > 1 ? coli_amx_s_min : 2;
}

/* Process up to 16 activations against 16 output rows at a time. Tile 0/1
 * are m x 16 int32 sums, 2/3 are m x 32 activation halves and 4/5 are
 * 8 x 64-byte, four-way interleaved weight halves. */
static __attribute__((noinline)) void xf_amx_a32_rows(float *const *y, const uint8_t *w, const float *sc,
                                                      const int8_t *const *xp, const float *const *dx,
                                                      int I, int m, int r0, int r1) {
    const int nb = I / XF_BLOCK, rb = I / 2;
    const __m512i lanes = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i wi = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(rb));
    const __m512i si = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(nb));
    const __m512i mask = _mm512_set1_epi8(15), bias = _mm512_set1_epi8(8);
    int8_t x[16][64] __attribute__((aligned(64)));
    __m512i lo[8], hi[8], p0[16], p1[16];
    for (int j0 = 0; j0 < m; ) {
        /* Balance the tail over the remaining tiles, e.g. 17 rows as 9+8. */
        const int tiles = (m - j0 + 15) / 16;
        const int rows = (m - j0 + tiles - 1) / tiles;
        struct coli_tilecfg cfg = {0};
        cfg.palette = 1;
        cfg.rows[0] = cfg.rows[1] = cfg.rows[2] = cfg.rows[3] = (uint8_t)rows;
        cfg.rows[4] = cfg.rows[5] = 8;
        cfg.colsb[0] = cfg.colsb[1] = cfg.colsb[4] = cfg.colsb[5] = 64;
        cfg.colsb[2] = cfg.colsb[3] = 32;
        _tile_loadconfig(&cfg);
        for (int o = r0; o < r1; o += 16) {
            __m512 acc[16];
            for (int j = 0; j < rows; j++) acc[j] = _mm512_setzero_ps();
            for (int b = 0; b < nb; b++) {
                for (int j = 0; j < rows; j++)
                    memcpy(x[j], xp[j0 + j] + (size_t)b * XF_BLOCK, XF_BLOCK);
                const uint8_t *blk = w + (size_t)o * rb + (size_t)b * XF_BLOCK_BYTES;
                /* Four consecutive bytes per output lane unpack to the
                 * corresponding four inputs in each half of this block. */
                for (int k = 0; k < 8; k++) {
                    const __m512i q = _mm512_i32gather_epi32(wi, blk + 4*k, 1);
                    lo[k] = _mm512_sub_epi8(_mm512_and_si512(q, mask), bias);
                    hi[k] = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(q, 4), mask), bias);
                }
                /* GCC tile loads take a pointer register without a memory input. */
                __asm__ volatile ("" ::: "memory");
                _tile_zero(0);
                _tile_zero(1);
                _tile_loadd(2, &x[0][0], 64);
                _tile_loadd(3, &x[0][32], 64);
                _tile_loadd(4, lo, 64);
                _tile_loadd(5, hi, 64);
                _tile_dpbssd(0, 2, 4);
                _tile_dpbssd(1, 3, 5);
                _tile_stored(0, p0, 64);
                _tile_stored(1, p1, 64);
                const __m512 scale = _mm512_i32gather_ps(si, sc + (size_t)o * nb + b, 4);
                for (int j = 0; j < rows; j++) {
                    const float *d = dx[j0 + j] + 2*b;
                    const __m512 first = _mm512_mul_ps(_mm512_cvtepi32_ps(p0[j]), _mm512_set1_ps(d[0]));
                    const __m512 dot = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1[j]), _mm512_set1_ps(d[1]), first);
                    acc[j] = _mm512_fmadd_ps(dot, scale, acc[j]);
                }
            }
            for (int j = 0; j < rows; j++) _mm512_storeu_ps(y[j0 + j] + o, acc[j]);
        }
        _tile_release();
        j0 += rows;
    }
}
#else
static inline unsigned long long xf_amx_batches(void) { return 0; }
#endif
#endif
