/* cuda_bdrp.cuh -- the GEMV of a GGUF's IQ matrices on Volta (sm_70), over a second copy of the weights.
 *
 * bd_gemv_i8_k decodes the file's rows as they are: a 32-weight step of an IQ type is 155 to 250 sm_70
 * instructions, most of them the unaligned words, the grid indices and the signs' masks, and a V100 reads the
 * weights at 230-390 GB/s of its 900. Here each matrix is written once more on the device in a form whose fields
 * are table offsets: the signs are part of the index and the table (shared memory) holds the signed bytes, so four
 * weights are a shift, a mask, a load and a dp4a.
 *
 *   type      a field                                    table            bits a weight (the file's)
 *   IQ2_XXS   16 bits, 8 weights: signs, grid row, signs 2 x 4096 words   2.25  (2.06)
 *   IQ2_XS    11 bits, 4 weights: one of 6^4 signed fours 1296 words      3.125 (2.31)
 *   IQ2_S     the same                                   1296 words       3.125 (2.56)
 *   IQ3_XXS   12 bits, 4 weights: grid row, signs        4096 words       3.25  (3.06)
 *   IQ3_S     13 bits, 4 weights: grid row, signs        8192 words       3.5   (3.44)
 *   IQ1_M     12 bits, 8 weights: grid row, delta's sign 4096 x 2 words   2.125 (1.75)
 *
 * The integers, the scales and the order of the float sums are bd_gemv_i8_k's, so the outputs are its bits, for one
 * row of x and for a verify's (up to 8, the weights read once for all of them).
 * One block an SM (1024 threads): the table and x are read once an SM, the rows dealt to the SMs in turn.
 * COLI_CUDA_BD_RP=0: never. The file's rows stay: the prompt's tiles read them. */
#ifndef CUDA_BDRP_CUH
#define CUDA_BDRP_CUH
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
#include <vector>

__host__ __device__ constexpr bool bdrp_has(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }
/* a step's words (32 weights), a 256-weight block's header words */
__host__ __device__ constexpr int bdrp_sw(int t) { return t == 16 || t == 29 ? 2 : 3; }
__host__ __device__ constexpr int bdrp_hw(int t) { return t == 21 ? 4 : t == 16 || t == 18 ? 2 : 1; }
__host__ __device__ constexpr bool bdrp_two(int t) { return t == 17 || t == 22 || t == 29; }   /* a scale per 16 weights */
/* a row of I weights: the steps' first two words, their third, the blocks' headers; whole uint4s */
__host__ __device__ constexpr int bdrp_row_words(int t, int I) { return (I / 32 * bdrp_sw(t) + I / 256 * bdrp_hw(t) + 3) & ~3; }
/* the tables, one after another in device memory */
#define BDRP_T_IQ2 0
#define BDRP_T_IQ3XXS 1296
#define BDRP_T_IQ3S (BDRP_T_IQ3XXS + 4096)
#define BDRP_T_IQ2XXS (BDRP_T_IQ3S + 8192)
#define BDRP_T_IQ1M (BDRP_T_IQ2XXS + 8192)
#define BDRP_TAB_WORDS (BDRP_T_IQ1M + 8192)
__host__ __device__ constexpr int bdrp_tab_words(int t) { return t == 17 || t == 22 ? 1296 : t == 18 ? 4096 : 8192; }
__host__ __device__ constexpr int bdrp_tab_base(int t) {
    return t == 17 || t == 22 ? BDRP_T_IQ2 : t == 18 ? BDRP_T_IQ3XXS : t == 21 ? BDRP_T_IQ3S : t == 16 ? BDRP_T_IQ2XXS : BDRP_T_IQ1M;
}

static inline uint32_t bdrp_neg4(uint32_t g, unsigned s4) {
    uint32_t r = 0;
    for (int j = 0; j < 4; j++) {
        int v = (int)(int8_t)(g >> (8 * j));
        r |= (uint32_t)(uint8_t)(int8_t)((s4 >> j) & 1u ? -v : v) << (8 * j);
    }
    return r;
}
/* the tables from cuda_bd.cuh's (bd_cu_tab_fill's words) */
static inline void bdrp_tab_fill(uint32_t *t, const uint32_t *bd) {
    static const int mag[3] = {8, 25, 43};   /* the 2-bit grids' magnitudes */
    for (int i = 0; i < 1296; i++) {
        uint32_t w = 0;
        for (int j = 0, k = i; j < 4; j++, k /= 6) { const int d = k % 6, v = d < 3 ? mag[d] : -mag[d - 3]; w |= (uint32_t)(uint8_t)(int8_t)v << (8 * j); }
        t[BDRP_T_IQ2 + i] = w;
    }
    for (int s = 0; s < 16; s++) {
        for (int g = 0; g < 256; g++) t[BDRP_T_IQ3XXS + (g | (s << 8))] = bdrp_neg4(bd[bd_grid_base(18) + g], (unsigned)s);
        for (int g = 0; g < 512; g++) t[BDRP_T_IQ3S + (g | (s << 9))] = bdrp_neg4(bd[bd_grid_base(21) + g], (unsigned)s);
        for (int g = 0; g < 256; g++) {
            t[BDRP_T_IQ2XXS + ((g << 4) | s)] = bdrp_neg4(bd[bd_grid_base(16) + 2 * g], (unsigned)s);
            t[BDRP_T_IQ2XXS + 4096 + (g | (s << 8))] = bdrp_neg4(bd[bd_grid_base(16) + 2 * g + 1], (unsigned)s);
        }
    }
    for (int i = 0; i < 4096; i++)   /* 8 x the grid's -1, 0, 1 and the delta's sign: bdi_step's integers */
        for (int h = 0; h < 2; h++) {
            uint32_t w = 0;
            for (int j = 0; j < 4; j++) w |= (uint32_t)(uint8_t)(int8_t)(8 * GGML_IQ1S_GRID[8 * (i & 2047) + 4 * h + j] + (i & 2048 ? -1 : 1)) << (8 * j);
            t[BDRP_T_IQ1M + 2 * i + h] = w;
        }
}

/* the file's bytes, any alignment */
__host__ __device__ __forceinline__ bd_u32 bdrp_rd2(const uint8_t *p) { return (bd_u32)p[0] | ((bd_u32)p[1] << 8); }
__host__ __device__ __forceinline__ bd_u32 bdrp_rd4(const uint8_t *p) { return bdrp_rd2(p) | (bdrp_rd2(p + 2) << 16); }
/* four magnitudes of the 2-bit grids and their signs: the index among the 6^4 */
__host__ __device__ __forceinline__ bd_u32 bdrp_four(bd_u32 g, bd_u32 s4) {
    bd_u32 r = 0u;
    for (int j = 3; j >= 0; j--) { const bd_u32 m = (g >> (8 * j)) & 255u; r = r * 6u + (m == 8u ? 0u : m == 25u ? 1u : 2u) + ((s4 >> j) & 1u ? 3u : 0u); }
    return r;
}
/* bits [p, p + 13] of a step's words */
__host__ __device__ __forceinline__ void bdrp_put(bd_u32 *w, int p, bd_u32 v) {
    const int i = p >> 5, s = p & 31;
    w[i] |= v << s;
    if (s > 19 && i < 3) w[i + 1] |= v >> (32 - s);
}
/* a 256-weight block of type t (b: the file's bytes; bd: cuda_bd.cuh's table) as eight steps' words w[q][0..2], its
 * scale d as an f16's bits in *d16 and its header's other words h[1..3] (h[0]: the scale as a float, the caller's) */
__host__ __device__ __forceinline__ void bdrp_block(int t, const uint8_t *b, const bd_u32 *bd, bd_u32 w[8][4], bd_u32 *h, bd_u32 *d16) {
    const bd_u32 *grid = bd + bd_grid_base(t), *ks = bd + BDT_KSIGNS;
    h[1] = h[2] = h[3] = 0u;
    *d16 = t == 29 ? ((bdrp_rd2(b + 48) >> 12) | ((bdrp_rd2(b + 50) >> 12) << 4) | ((bdrp_rd2(b + 52) >> 12) << 8) | ((bdrp_rd2(b + 54) >> 12) << 12)) : bdrp_rd2(b);
    for (int q = 0; q < 8; q++) {
        bd_u32 *o = w[q];
        o[0] = o[1] = o[2] = o[3] = 0u;
        if (t == 16) {
            const bd_u32 ix = bdrp_rd4(b + 2 + 8 * q), sg = bdrp_rd4(b + 6 + 8 * q);
            for (int l = 0; l < 4; l++) {
                const bd_u32 s8 = ks[(sg >> (7 * l)) & 127u] & 255u;
                o[l >> 1] |= ((s8 & 15u) | (((ix >> (8 * l)) & 255u) << 4) | ((s8 >> 4) << 12)) << (16 * (l & 1));
            }
            h[1] |= (sg >> 28) << (4 * q);
        } else if (t == 17 || t == 22) {
            const bd_u32 sc = b[(t == 17 ? 66 : 74) + q];
            for (int l = 0; l < 4; l++) {
                bd_u32 idx, s8;
                if (t == 17) { const bd_u32 e = bdrp_rd2(b + 2 + 8 * q + 2 * l); idx = e & 511u; s8 = ks[e >> 9]; }
                else { idx = b[2 + 4 * q + l] | (((bd_u32)(b[66 + q] >> (2 * l)) & 3u) << 8); s8 = b[34 + 4 * q + l]; }
                bdrp_put(o, 22 * l, bdrp_four(grid[2 * idx], s8 & 15u));
                bdrp_put(o, 22 * l + 11, bdrp_four(grid[2 * idx + 1], (s8 >> 4) & 15u));
            }
            o[2] |= sc << 24;
        } else if (t == 18) {
            const bd_u32 a = bdrp_rd4(b + 66 + 4 * q);
            for (int l = 0; l < 8; l++) bdrp_put(o, 12 * l, b[2 + 8 * q + l] | (((ks[(a >> (7 * (l >> 1))) & 127u] >> (4 * (l & 1))) & 15u) << 8));
            h[1] |= (a >> 28) << (4 * q);
        } else if (t == 21) {
            const bd_u32 sg = bdrp_rd4(b + 74 + 4 * q);
            for (int l = 0; l < 8; l++) bdrp_put(o, 13 * l, b[2 + 8 * q + l] | (((bd_u32)(b[66 + q] >> l) & 1u) << 8) | (((sg >> (4 * l)) & 15u) << 9));
            h[1] |= (((bd_u32)b[106 + (q >> 1)] >> (4 * (q & 1))) & 15u) << (4 * q);
            h[2 + (q >> 2)] |= o[3] << (8 * (q & 3));   /* the last field's top 8 bits */
        } else {   /* 29 */
            const bd_u32 qh = bdrp_rd2(b + 32 + 2 * q), sc = bdrp_rd2(b + 48 + 2 * (q >> 1)) >> (6 * (q & 1));
            for (int l = 0; l < 4; l++) bdrp_put(o, 12 * l, b[4 * q + l] | (((qh >> (4 * l)) & 15u) << 8));
            o[1] |= ((sc & 7u) << 16) | (((sc >> 3) & 7u) << 20);
        }
    }
}
/* the float a header holds for d: with it a step's scale is h0 * (code + 1/2), the file's exactly (an f16 times at most
 * five bits) */
__host__ __device__ constexpr float bdrp_dmul(int t) { return t == 18 ? 0.5f : t == 21 ? 2.f : 0.25f; }

/* block b's words into its row r of the copy */
__host__ __device__ __forceinline__ void bdrp_store(int t, bd_u32 *r, int steps, int b, const bd_u32 w[8][4], const bd_u32 *h) {
    const int sw = bdrp_sw(t), hw = bdrp_hw(t);
    for (int q = 0; q < 8; q++) {
        r[2 * (8 * b + q)] = w[q][0]; r[2 * (8 * b + q) + 1] = w[q][1];
        if (sw == 3) r[2 * steps + 8 * b + q] = w[q][2];
    }
    for (int k = 0; k < hw; k++) r[sw * steps + hw * b + k] = h[k];
}
/* the copy: O rows of I weights from the file's rows (rowWords apart) into bdrp_row_words(t, I) apart; a thread a block */
__global__ static void bdrp_make_k(bd_u32 *__restrict__ out, const bd_u32 *__restrict__ W, const bd_u32 *__restrict__ bd, int t, int bytes, int I, int O, int rowWords) {
    COLI_PDL_WAIT();
    const int nb = I / 256, rw = bdrp_row_words(t, I);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)O * nb; i += (size_t)gridDim.x * blockDim.x) {
        const int o = (int)(i / nb), b = (int)(i % nb);
        bd_u32 w[8][4], h[4], d16;
        bdrp_block(t, reinterpret_cast<const uint8_t *>(W + (size_t)o * rowWords) + (size_t)b * bytes, bd, w, h, &d16);
        h[0] = (bd_u32)__float_as_int(bd_h2f(d16) * bdrp_dmul(t));
        bdrp_store(t, out + (size_t)o * rw, I / 32, b, w, h);
    }
}

/* the decoding runs on the host too (tests/test_cuda_bdrp.cu) */
#ifdef __CUDA_ARCH__
/* the weights are read once a launch: evict-first (LDG.E.EF) leaves the L2 to x, the tables and the next kernel's code */
#define BDRP_LD(p) __ldcs(p)
#else
#define BDRP_LD(p) (*(p))
#endif
__host__ __device__ __forceinline__ float bdrp_f(bd_u32 u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f; memcpy(&f, &u, 4); return f;
#endif
}
/* a step's words, loaded a step ahead of their use */
struct BdrpW { bd_u32 a, b, c, h0, h1, h2; };
template <int T>
__host__ __device__ __forceinline__ BdrpW bdrp_fetch(const bd_u32 *__restrict__ row, int steps, int q) {
    BdrpW v;
    const uint2 ab = BDRP_LD(reinterpret_cast<const uint2 *>(row) + q);
    v.a = ab.x; v.b = ab.y; v.c = bdrp_sw(T) == 3 ? BDRP_LD(row + 2 * steps + q) : 0u;
    const bd_u32 *h = row + bdrp_sw(T) * steps + bdrp_hw(T) * (q >> 3);
    v.h1 = v.h2 = 0u;
    if (bdrp_hw(T) == 1) v.h0 = BDRP_LD(h);
    else if (bdrp_hw(T) == 2) { const uint2 u = BDRP_LD(reinterpret_cast<const uint2 *>(h)); v.h0 = u.x; v.h1 = u.y; }
    else { const uint4 u = BDRP_LD(reinterpret_cast<const uint4 *>(h)); v.h0 = u.x; v.h1 = u.y; v.h2 = (q & 4) ? u.w : u.z; }
    return v;
}
/* the B-bit field at bit P of (a, b, c, d) as the byte offset of an entry of 1 << L bytes */
template <int B, int P, int L>
__host__ __device__ __forceinline__ bd_u32 bdrp_off(bd_u32 a, bd_u32 b, bd_u32 c, bd_u32 d) {
    constexpr int i = P >> 5, s = P & 31;
    constexpr bd_u32 m = ((1u << B) - 1u) << L;
    const bd_u32 lo = i == 0 ? a : i == 1 ? b : i == 2 ? c : d, hi = i == 0 ? b : i == 1 ? c : d;
    if (s + B <= 32) return (s >= L ? lo >> (s >= L ? s - L : 0) : lo << (s < L ? L - s : 0)) & m;
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo, hi, (unsigned)(s - L)) & m;
#else
    return (bd_u32)((((unsigned long long)hi << 32) | lo) >> (s >= L ? s - L : 0)) & m;
#endif
}
__host__ __device__ __forceinline__ int bdrp_at(const bd_u32 *tb, bd_u32 off) { return (int)*reinterpret_cast<const bd_u32 *>(reinterpret_cast<const char *>(tb) + off); }
__host__ __device__ __forceinline__ int2 bdrp_at2(const bd_u32 *tb, bd_u32 off) { return *reinterpret_cast<const int2 *>(reinterpret_cast<const char *>(tb) + off); }
/* a 4-bit code + 1/2 as a float, exactly, and a dot's sum begun at BDRP_S0 as a float (I2F runs at a quarter rate) */
__host__ __device__ __forceinline__ float bdrp_code(bd_u32 c) { return bdrp_f(0x4B000000u | c) - 8388607.5f; }
#define BDRP_S0 0x4B400000
__device__ __forceinline__ float bdrp_sum(int s) { return __int_as_float(s) - 12582912.0f; }

/* the 32 signed weights of a step as packed bytes, and its scales */
template <int T>
__host__ __device__ __forceinline__ void bdrp_decode(const BdrpW &v, int q, const bd_u32 *tb, int *w, float &c0, float &c1) {
    const float d = bdrp_f(v.h0);
    c1 = 0.f;
    if (T == 16) {
        const bd_u32 *t1 = tb + 4096;
        w[0] = bdrp_at(tb, bdrp_off<12, 0, 2>(v.a, v.b, 0u, 0u)); w[1] = bdrp_at(t1, bdrp_off<12, 4, 2>(v.a, v.b, 0u, 0u));
        w[2] = bdrp_at(tb, bdrp_off<12, 16, 2>(v.a, v.b, 0u, 0u)); w[3] = bdrp_at(t1, bdrp_off<12, 20, 2>(v.a, v.b, 0u, 0u));
        w[4] = bdrp_at(tb, bdrp_off<12, 32, 2>(v.a, v.b, 0u, 0u)); w[5] = bdrp_at(t1, bdrp_off<12, 36, 2>(v.a, v.b, 0u, 0u));
        w[6] = bdrp_at(tb, bdrp_off<12, 48, 2>(v.a, v.b, 0u, 0u)); w[7] = bdrp_at(t1, bdrp_off<12, 52, 2>(v.a, v.b, 0u, 0u));
        c0 = d * bdrp_code((v.h1 >> (4 * (q & 7))) & 15u);
    } else if (T == 29) {
        const int2 u0 = bdrp_at2(tb, bdrp_off<12, 0, 3>(v.a, v.b, 0u, 0u)), u1 = bdrp_at2(tb, bdrp_off<12, 12, 3>(v.a, v.b, 0u, 0u));
        const int2 u2 = bdrp_at2(tb, bdrp_off<12, 24, 3>(v.a, v.b, 0u, 0u)), u3 = bdrp_at2(tb, bdrp_off<12, 36, 3>(v.a, v.b, 0u, 0u));
        w[0] = u0.x; w[1] = u0.y; w[2] = u1.x; w[3] = u1.y; w[4] = u2.x; w[5] = u2.y; w[6] = u3.x; w[7] = u3.y;
        c0 = d * bdrp_code((v.b >> 16) & 15u); c1 = d * bdrp_code((v.b >> 20) & 15u);
    } else {
        constexpr int B = T == 18 ? 12 : T == 21 ? 13 : 11;
        const bd_u32 e = T == 21 ? v.h2 >> (8 * (q & 3)) : 0u;   /* the last field's top bits; what lies above them is masked */
        w[0] = bdrp_at(tb, bdrp_off<B, 0, 2>(v.a, v.b, v.c, e)); w[1] = bdrp_at(tb, bdrp_off<B, B, 2>(v.a, v.b, v.c, e));
        w[2] = bdrp_at(tb, bdrp_off<B, 2 * B, 2>(v.a, v.b, v.c, e)); w[3] = bdrp_at(tb, bdrp_off<B, 3 * B, 2>(v.a, v.b, v.c, e));
        w[4] = bdrp_at(tb, bdrp_off<B, 4 * B, 2>(v.a, v.b, v.c, e)); w[5] = bdrp_at(tb, bdrp_off<B, 5 * B, 2>(v.a, v.b, v.c, e));
        w[6] = bdrp_at(tb, bdrp_off<B, 6 * B, 2>(v.a, v.b, v.c, e)); w[7] = bdrp_at(tb, bdrp_off<B, 7 * B, 2>(v.a, v.b, v.c, e));
        if (bdrp_two(T)) { c0 = d * bdrp_code((v.c >> 24) & 15u); c1 = d * bdrp_code(v.c >> 28); }
        else c0 = d * bdrp_code((v.h1 >> (4 * (q & 7))) & 15u);
    }
}

/* y[S, O] = x W^T for the rows s0 .. of a block's nr (NR at most). Shared memory: the table; nr rows of a segment of x,
 * segs steps (a multiple of 32) in BdX's layout, then their scales. gq: x quantized once in global memory (bdx_quant_k);
 * NULL: one row, quantized here, a single segment. A warp takes a matrix row, lane l its steps l, l + 32, ..: bd_gemv_i8_k's
 * lanes, its sums and their order. */
#define BDRP_THREADS 1024
template <int T, int NR>
__global__ static void __launch_bounds__(BDRP_THREADS) bdrp_gemv_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        const bd_u32 *__restrict__ rtab, int I, int O, int S, int nr, int segs, const uint4 *__restrict__ gq) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    extern __shared__ uint4 bdrp_sm[];
    constexpr int TW = bdrp_tab_words(T);
    const bd_u32 *tb = reinterpret_cast<const bd_u32 *>(bdrp_sm);
    const int steps = I / 32, rw = bdrp_row_words(T, I), qr = bd_xq_row(I), s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int warp = (int)threadIdx.x >> 5, ln = (int)threadIdx.x & 31, nseg = (steps + segs - 1) / segs, sq = segs / 32 * 72;
    const int passes = (O + 32 * (int)gridDim.x - 1) / (32 * (int)gridDim.x);
    for (int i = (int)threadIdx.x; i < TW / 4; i += BDRP_THREADS) bdrp_sm[i] = __ldg(reinterpret_cast<const uint4 *>(rtab + bdrp_tab_base(T)) + i);
    uint4 *xq = bdrp_sm + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + nr * sq);
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
    if (!gq) bdx_quant(x + (size_t)s0 * I, 1, I, xq, dx, reinterpret_cast<int *>(dx + steps));
    for (int p = 0; p < passes; p++) {
        const int o = (p * 32 + warp) * (int)gridDim.x + (int)blockIdx.x;
        const bool live = o < O;
        const bd_u32 *row = W + (size_t)(live ? o : 0) * rw;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        BdrpW cur = bdrp_fetch<T>(row, steps, ln < steps ? ln : 0);   /* in flight across the first barrier */
        for (int g = 0; g < nseg; g++) {
            const int q0 = g * segs, q1 = min(steps, q0 + segs);
            if (gq && (nseg > 1 || p == 0)) {
                if (p + g > 0) __syncthreads();   /* the segment before it is done with */
                const int nu = (q1 - q0) * 2 + ((q1 - q0) >> 2);   /* its uint4s, bd_x4's gaps with them */
                for (int i = (int)threadIdx.x; i < nrow * sq; i += BDRP_THREADS) {
                    const int r = i / sq, k = i - r * sq;
                    if (k < nu) xq[i] = __ldg(gq + (size_t)(s0 + r) * qr + g * sq + k);
                }
                for (int i = (int)threadIdx.x; i < nrow * segs; i += BDRP_THREADS) {
                    const int r = i / segs, k = i - r * segs;
                    if (k < q1 - q0) dx[i] = __ldg(gdx + (size_t)(s0 + r) * steps + q0 + k);
                }
            }
            if (p == 0 || nseg > 1) __syncthreads();
            for (int q = live ? q0 + ln : q1; q < q1; q += 32) {
                const BdrpW v = cur;
                if (q + 32 < steps) cur = bdrp_fetch<T>(row, steps, q + 32);
                int w[8]; float c0, c1;
                bdrp_decode<T>(v, q, tb, w, c0, c1);
                const int k = q - q0, xk = 2 * k + (k >> 2);   /* bd_x4(2 k) */
                #pragma unroll
                for (int r = 0; r < NR; r++) if (r < nrow) {
                    const uint4 *xp = xq + r * sq + xk;
                    const int4 x0 = *reinterpret_cast<const int4 *>(xp), x1 = *reinterpret_cast<const int4 *>(xp + 1);
                    const float d = dx[r * segs + k];
                    int a = bd_dp4a(w[3], x0.w, bd_dp4a(w[2], x0.z, bd_dp4a(w[1], x0.y, bd_dp4a(w[0], x0.x, BDRP_S0))));
                    if (bdrp_two(T)) {
                        const int b = bd_dp4a(w[7], x1.w, bd_dp4a(w[6], x1.z, bd_dp4a(w[5], x1.y, bd_dp4a(w[4], x1.x, BDRP_S0))));
                        acc[r] = __fmaf_rn(d, __fmaf_rn(c0, bdrp_sum(a), __fmul_rn(c1, bdrp_sum(b))), acc[r]);   /* bdi_upd_2 */
                    } else {
                        a = bd_dp4a(w[7], x1.w, bd_dp4a(w[6], x1.z, bd_dp4a(w[5], x1.y, bd_dp4a(w[4], x1.x, a))));
                        acc[r] = __fmaf_rn(__fmul_rn(d, c0), bdrp_sum(a), acc[r]);   /* bdi_upd_1 */
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (ln == 0 && live) y[(size_t)(s0 + r) * O + o] = v;
        }
    }
#else
    (void)y; (void)x; (void)W; (void)rtab; (void)I; (void)O; (void)S; (void)nr; (void)segs; (void)gq;
#endif
}

/* the shared bytes of a launch: the table, nr rows of segs steps of x; one row quantized in the block: its code sums too */
static inline size_t bdrp_smem(int t, int nr, int segs, int in_block) {
    return (size_t)bdrp_tab_words(t) * 4 + (size_t)nr * segs * 40 + (in_block ? (size_t)segs * 8 : 0);
}
/* the matrices it takes: a row over 32 lanes (bd_lpr: more than 96 steps), enough rows for a warp's worth an SM */
static inline int bdrp_takes(int fmt, int I, int O) { return fmt >= 100 && bdrp_has(fmt - 100) && I % 256 == 0 && I / 32 > 96 && O >= 1024; }
static int g_bdrp_xg = -1;   /* tests: 0 one row's x quantized in the blocks, 1 in global memory first */
template <int T>
static int bdrp_launch_t(float *y, const float *x, const bd_u32 *W, const bd_u32 *rtab, int I, int O, int S, int sms, size_t smem_max, cudaStream_t st) {
    static unsigned raised[4];
    const int steps = I / 32, whole = (steps + 31) & ~31, nr = S, in_block = S == 1 && g_bdrp_xg != 1;
    int segs = whole;
    while (segs > 32 && bdrp_smem(T, nr, segs, in_block) > smem_max) segs = segs > 128 ? (segs - 1) / 128 * 128 : segs / 2;
    const size_t sm = bdrp_smem(T, nr, segs, in_block);
    if (sm > smem_max || (in_block && segs != whole)) return 0;
    const uint4 *gq = nullptr;
    if (!in_block && !(gq = bd_xq_quant(x, S, I, st))) return 0;
    const int bx = O < 32 * sms ? (O + 31) / 32 : sms;
    const dim3 g((unsigned)bx);
#define BDRP_GO(n, slot) do { bd_smem_raise((const void *)bdrp_gemv_k<T, n>, sm, smem_max, &raised[slot]); \
        coli_launch(bdrp_gemv_k<T, n>, g, BDRP_THREADS, sm, st, y, x, W, rtab, I, O, S, nr, segs, gq); } while (0)
    if (S == 1) BDRP_GO(1, 0); else if (S == 2) BDRP_GO(2, 1); else if (S <= 4) BDRP_GO(4, 2); else BDRP_GO(8, 3);
#undef BDRP_GO
    return 1;
}
/* y[S, O] = x W^T over a matrix's copy W (bdrp_make_k's); 1 launched, 0 not taken. sms: the device's SMs */
static inline int bdrp_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *rtab, int fmt, int I, int O, int S, int sms, size_t smem_max, cudaStream_t st) {
    if (S < 1 || S > 8 || !bdrp_takes(fmt, I, O)) return 0;
    switch (fmt - 100) {
#define BDRP_CASE(t) case t: return bdrp_launch_t<t>(y, x, W, rtab, I, O, S, sms, smem_max, st);
        BDRP_CASE(16) BDRP_CASE(17) BDRP_CASE(18) BDRP_CASE(21) BDRP_CASE(22) BDRP_CASE(29)
#undef BDRP_CASE
        default: return 0;
    }
}
#endif
#endif
