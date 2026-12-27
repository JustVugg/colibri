/* cuda_bd.cuh -- a GGUF's block formats on the CUDA device (backend_cuda.cu): fmt 100 + t is
 * ggml block type t, each row as the file stores it, padded to whole words (rowWords), and
 * blockdec_host.h's table (the IQ grids, ksigns, kvalues) in device memory. The CUDA twin
 * of the Vulkan shaders' decoders, the same steps and the same table:
 *   - bdi_step: shaders/bdstep_i8.glsl, the CPU's integer form (ggml_quants.h's
 *     gq_quant_act_ref and gq_dot_i8): x quantized to int8 per 32 (the CPU's codes, scales
 *     and code sums: IEEE division, rounding to nearest even), each 32-weight step decoded
 *     to int8 once and dotted with up to NR rows of x in packed 4 x 8 products (dp4a), per
 *     group dx * (sw * sum(w8 * xq) - mw * xs). The same integers and scales as the CPU's:
 *     the two differ only in the order of the float sums. Types 6 Q5_0, 7 Q5_1, 8 Q8_0,
 *     10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS,
 *     19 IQ1_S, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 29 IQ1_M, 41 Q1_0, 42 Q2_0 (bdi_has); 40 NVFP4 for the
 *     routed experts' GEMVs only (bdi_moe_has).
 *   - bdf_decode: shaders/blockdec.glsl's general path, every block type, a 32-weight unit
 *     as int weights with a scale and a min per 16, in floats (the other types: Q4_0, Q4_1,
 *     TQ1_0, TQ2_0, MXFP4, NVFP4).
 *   - F16 (101) and BF16 (130): units of 32 values (64 bytes) read as floats by the float
 *     GEMV, bd_dec16h and bd_dec16 (blockdec_host.h's blocks of 32).
 * A row's words: W (32-bit, 16-byte aligned rows for Q4_K and Q5_K, whose 144- and 176-byte
 * blocks keep it); a field at any even byte comes from one word or two (bd_ldu). */
#ifndef CUDA_BD_CUH
#define CUDA_BD_CUH
#include <atomic>  /* lock-free bd_xq_forget */
#include <mutex>   /* bd_xq_scratch's lock, under hipcc as well */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
#include <cuda_fp16.h>   /* HIP: hip_fp16.h, through backend_gpu_compat.h */
#endif
#include "blockdec_host.h"
/* The CUDA and HIP decoders' table: blockdec_host.h's (the shaders' too), then IQ1_S's grid packed as the reference
 * engine packs it, a word an entry (2048): byte j holds weight j + 1 in its low nibble and weight j + 4 + 1 in its high
 * one, so a group of eight weights is one load instead of two (bdi_step's IQ1_S and IQ1_M; the +1 goes into the sum of
 * x, the same integers). bd_cu_tab_fill fills the BDT_CU_WORDS words every device copy uploads. */
#define BDT_IQ1S4 BDT_WORDS
#define BDT_CU_WORDS (BDT_WORDS + 2048)
static inline void bd_cu_tab_fill(uint32_t *t) {
    bdtab_fill(t, NULL);
    for (int i = 0; i < 2048; i++) {
        uint32_t w = 0;
        for (int j = 0; j < 4; j++)
            w |= (uint32_t)((GGML_IQ1S_GRID[8 * i + j] + 1) | ((GGML_IQ1S_GRID[8 * i + j + 4] + 1) << 4)) << (8 * j);
        t[BDT_IQ1S4 + i] = w;
    }
}

typedef unsigned int bd_u32;

__device__ __forceinline__ bd_u32 bd_w(const bd_u32 *__restrict__ W, bd_u32 i) { return __ldg(W + i); }
__device__ __forceinline__ uint4 bd_w4(const bd_u32 *__restrict__ W, bd_u32 i) { return __ldg(reinterpret_cast<const uint4 *>(W) + i); }
/* four bytes from an even byte offset: one word when aligned, two otherwise; the second word
 * only when the four bytes run into it, so a read never leaves the row */
__device__ __forceinline__ bd_u32 bd_ldu(const bd_u32 *__restrict__ W, bd_u32 b) {
    bd_u32 a = b >> 2;
    return (b & 2u) == 0u ? bd_w(W, a) : (bd_w(W, a) >> 16) | (bd_w(W, a + 1u) << 16);
}
/* the word at any byte b of W (MXFP4's 17-byte blocks start anywhere) */
__device__ __forceinline__ bd_u32 bd_ldb(const bd_u32 *__restrict__ W, bd_u32 b) {
    const bd_u32 a = b >> 2, sh = (b & 3u) * 8u;
    return sh == 0u ? bd_w(W, a) : (bd_w(W, a) >> sh) | (bd_w(W, a + 1u) << (32u - sh));
}
__device__ __forceinline__ float bd_h2f(bd_u32 h) { return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu))); }
__device__ __forceinline__ float bd_f16at(const bd_u32 *__restrict__ W, bd_u32 b) { return bd_h2f(bd_w(W, b >> 2) >> ((b & 2u) * 8u)); }
__device__ __forceinline__ bd_u32 bd_u8at(const bd_u32 *__restrict__ W, bd_u32 b) { return (bd_w(W, b >> 2) >> ((b & 3u) * 8u)) & 0xffu; }
__device__ __forceinline__ bd_u32 bd_u16at(const bd_u32 *__restrict__ W, bd_u32 b) { return (bd_w(W, b >> 2) >> ((b & 2u) * 8u)) & 0xffffu; }
__device__ __forceinline__ float bd_sbyte(bd_u32 w, int k) { return (float)(int)(signed char)(w >> (8 * k)); }
__device__ __forceinline__ int bd_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    return __dp4a(a, b, c);
#else
    return c + (int)(signed char)a * (int)(signed char)b + (int)(signed char)(a >> 8) * (int)(signed char)(b >> 8) +
           (int)(signed char)(a >> 16) * (int)(signed char)(b >> 16) + (int)(signed char)(a >> 24) * (int)(signed char)(b >> 24);
#endif
}

/* 1 for the types with an integer step (bdi_step) */
__host__ __device__ constexpr bool bdi_has(int t) {
    return t == 6 || t == 7 || t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 19 || t == 20 ||
           t == 21 || t == 22 || t == 23 || t == 29 || t == 41 || t == 42;
}
/* bdi_has's types and NVFP4 (40): the routed experts' GEMVs (backend_cuda.cu's moe_bd_*) take its step;
 * the dense matrices' kernels keep its float form */
__host__ __device__ constexpr bool bdi_moe_has(int t) { return bdi_has(t) || t == 40 || t == 39; }   /* and MXFP4 (39) */
/* the type's tables in shared memory, in words: its grid, ksigns, kvalues */
__host__ __device__ constexpr int bd_grid_words(int t) { return t == 22 ? 2048 : t == 17 ? 1024 : t == 21 || t == 16 ? 512 : t == 18 ? 256 : 0; }
__host__ __device__ constexpr int bd_grid_base(int t) {
    return t == 22 ? BDT_IQ2S : t == 21 ? BDT_IQ3S : t == 17 ? BDT_IQ2XS : t == 18 ? BDT_IQ3XXS : BDT_IQ2XXS;
}
__host__ __device__ constexpr int bd_ks_words(int t) { return t == 16 || t == 17 || t == 18 ? 128 : 0; }
__host__ __device__ constexpr int bd_kv_words(int) { return 0; }   /* IQ4's values in registers (bdi_kv4) */
__host__ __device__ constexpr int bd_tab_words(int t) { return (bd_grid_words(t) + bd_ks_words(t) + bd_kv_words(t) + 3) & ~3; }

/* ksm (bd_mmg_k's): ksigns' sign masks, entry i's bdi_smask of its low and high 4 bits at 2i, 2i + 1 */
struct BdTabs { const bd_u32 *grid, *ks; const int *kvt; const bd_u32 *tab; const bd_u32 *ksm; };
/* type T's tables into shared memory at sm (bd_tab_words(T) words), by the block's threads */
template <int T>
__device__ __forceinline__ BdTabs bd_tables_fill(bd_u32 *sm, const bd_u32 *__restrict__ tab) {
    constexpr int GN = bd_grid_words(T), KN = bd_ks_words(T), VN = bd_kv_words(T);
    for (int i = threadIdx.x; i < GN; i += blockDim.x) sm[i] = __ldg(tab + bd_grid_base(T) + i);
    for (int i = threadIdx.x; i < KN; i += blockDim.x) sm[GN + i] = __ldg(tab + BDT_KSIGNS + i);
    for (int i = threadIdx.x; i < VN; i += blockDim.x) sm[GN + KN + i] = __ldg(tab + BDT_IQ4NL + i);
    BdTabs tb = {sm, sm + GN, reinterpret_cast<const int *>(sm + GN + KN), tab};
    return tb;
}

/* The rows of x in the integer form, in shared memory: row r's codes at q + r * qr (uint4s,
 * one of padding after every eight: a lane's step reads two, the next lane's two further
 * on), its scale per 32 at dx + r * nb, its code sums per 16 at xs + r * 2 nb. */
struct BdX { const uint4 *q; const float *dx; const int *xs; int qr, nb; };
__host__ __device__ constexpr int bd_x4(int k) { return k + (k >> 3); }
__host__ __device__ constexpr int bd_xq_row(int I) { return I / 16 + I / 128 + 1; }
/* shared bytes of nr rows of I inputs in that form */
__host__ __device__ constexpr size_t bd_x_bytes(int I, int nr) { return (size_t)nr * ((size_t)bd_xq_row(I) * 16 + (size_t)(I / 32) * 4 + (size_t)(I / 16) * 4); }
__device__ __forceinline__ void bdx_u4(const BdX &X, int r, int k, int *w) {
    uint4 v = X.q[r * X.qr + bd_x4(k)];
    w[0] = (int)v.x; w[1] = (int)v.y; w[2] = (int)v.z; w[3] = (int)v.w;
}
/* block b (32 inputs) of a row of I inputs at xr as gq_quant_act_ref quantizes it, into BdX's
 * layout at q, dx and xs (shared or global memory) as row r */
__device__ __forceinline__ void bdx_quant_block_at(const float *__restrict__ x32, int I, int r, int b, uint4 *q, float *dx, int *xs);
__device__ __forceinline__ void bdx_quant_block(const float *__restrict__ xr, int I, int r, int b, uint4 *q, float *dx, int *xs) {
    bdx_quant_block_at(xr + 32 * b, I, r, b, q, dx, xs);
}
/* bdx_quant_block with the block's 32 inputs at x32 (16-byte aligned, shared or global memory) */
__device__ __forceinline__ void bdx_quant_block_at(const float *__restrict__ x32, int I, int r, int b, uint4 *q, float *dx, int *xs) {
    int nb = I / 32, qr = bd_xq_row(I);
    {
        const float4 *src = reinterpret_cast<const float4 *>(x32);
        float v[32], amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 f = src[j];
            v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
        }
        #pragma unroll
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
        float d = __fdiv_rn(amax, 127.f), id = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
        int s0 = 0, s1 = 0;
        bd_u32 w[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            bd_u32 pk = 0;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int qv = __float2int_rn(__fmul_rn(v[4 * j + c], id));
                qv = qv > 127 ? 127 : qv < -127 ? -127 : qv;
                if (j < 4) s0 += qv; else s1 += qv;
                pk |= ((bd_u32)qv & 255u) << (8 * c);
            }
            w[j] = pk;
        }
        q[r * qr + bd_x4(2 * b)] = make_uint4(w[0], w[1], w[2], w[3]);
        q[r * qr + bd_x4(2 * b + 1)] = make_uint4(w[4], w[5], w[6], w[7]);
        dx[r * nb + b] = d;
        xs[r * 2 * nb + 2 * b] = s0; xs[r * 2 * nb + 2 * b + 1] = s1;
    }
}
/* rows s0 .. s0 + nrow - 1 of x (I inputs each), a block of 32 a thread, into the shared memory
 * at q (BdX's layout); the block syncs after */
__device__ __forceinline__ void bdx_quant(const float *__restrict__ x, int nrow, int I, uint4 *q, float *dx, int *xs) {
    int nb = I / 32;
    for (int k = threadIdx.x; k < nrow * nb; k += blockDim.x) bdx_quant_block(x + (size_t)(k / nb) * I, I, k / nb, k % nb, q, dx, xs);
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* Q8_0-only block quantizer (omits xs sums that neither Q8_0 nor NVFP4 reads; exact bit-for-bit q and dx match to bdx_quant_block). */
__host__ __device__ inline size_t bd_xq_q8_bytes(int I, int nr) {
    return (size_t)nr * ((size_t)bd_xq_row(I) * 16 + (size_t)(I / 32) * 4);
}
/* Warp-level Q8_0 block quantizer: 32 lanes of a warp hold contiguous values [32*b .. 32*b+31] of row r.
 * 0 SMEM, 0 block barriers, bit-identical to bdx_quant_q8_block (exact IEEE __fdiv_rn, [-127, 127] clamp). */
__device__ __forceinline__ void bdx_quant_q8_warp(float v, int r, int b, int nb, int qr,
                                                  uint4 *__restrict__ q, float *__restrict__ dx) {
    const int ln = (int)threadIdx.x & 31;
    float a = fmaxf(0.f, fabsf(v));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    const float d = __fdiv_rn(a, 127.f);
    const float id = a > 0.f ? __fdiv_rn(127.f, a) : 0.f;
    int qv = __float2int_rn(__fmul_rn(v, id));
    qv = qv > 127 ? 127 : qv < -127 ? -127 : qv;
    const bd_u32 b0 = (bd_u32)qv & 255u;
    const bd_u32 b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const bd_u32 b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const bd_u32 b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const bd_u32 w  = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const bd_u32 w1 = __shfl_down_sync(0xffffffffu, w, 4);
    const bd_u32 w2 = __shfl_down_sync(0xffffffffu, w, 8);
    const bd_u32 w3 = __shfl_down_sync(0xffffffffu, w, 12);
    if (ln == 0) {
        q[(size_t)r * qr + bd_x4(2 * b)] = make_uint4(w, w1, w2, w3);
        dx[(size_t)r * nb + b] = d;
    } else if (ln == 16) {
        q[(size_t)r * qr + bd_x4(2 * b + 1)] = make_uint4(w, w1, w2, w3);
    }
}
__device__ __forceinline__ void bdx_quant_q8_block(const float *__restrict__ xr, int I, int r, int b, uint4 *q, float *dx) {
    const int nb = I / 32, qr = bd_xq_row(I);
    const float4 *src = reinterpret_cast<const float4 *>(xr + 32 * b);
    float v[32], amax = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float4 f = src[j];
        v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w;
    }
    #pragma unroll
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
    const float d = __fdiv_rn(amax, 127.f), id = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    bd_u32 w[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        bd_u32 pk = 0;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int qv = __float2int_rn(__fmul_rn(v[4 * j + c], id));
            qv = qv > 127 ? 127 : qv < -127 ? -127 : qv;
            pk |= ((bd_u32)qv & 255u) << (8 * c);
        }
        w[j] = pk;
    }
    q[r * qr + bd_x4(2 * b)] = make_uint4(w[0], w[1], w[2], w[3]);
    q[r * qr + bd_x4(2 * b + 1)] = make_uint4(w[4], w[5], w[6], w[7]);
    dx[r * nb + b] = d;
}
__device__ __forceinline__ void bdx_quant_q8(const float *__restrict__ x, int nrow, int I, uint4 *q, float *dx) {
    const int nb = I / 32;
    for (int k = (int)threadIdx.x; k < nrow * nb; k += (int)blockDim.x) {
        const int r = k / nb, b = k - r * nb;
        bdx_quant_q8_block(x + (size_t)r * I, I, r, b, q, dx);
    }
}
/* Pre-quantizers for Inkling-2 S=1 decode (separate names so blocchi.json attributes dense -> proiezioni, MoE -> esperti). */
__global__ static void __launch_bounds__(256) bd_gemv_q8_quant_s1_k(
        const float *__restrict__ x0, const float *__restrict__ x1, const float *__restrict__ x2,
        int nmat, int I, uint4 *__restrict__ q, float *__restrict__ dx) {
    COLI_PDL_WAIT();
    const int nb = I >> 5, k = (int)(blockIdx.x * 256u + threadIdx.x);
    if (k < nmat * nb) {
        const int r = k / nb, b = k - r * nb;
        const float *xr = r == 0 ? x0 : (r == 1 ? x1 : x2);
        bdx_quant_q8_block(xr, I, r, b, q, dx);
    }
}
__global__ static void __launch_bounds__(256) moe_bd_quant_s1_k(
        const float *__restrict__ x, int S, int I, int xr_stride, uint4 *__restrict__ q, float *__restrict__ dx) {
    COLI_PDL_WAIT();
    const int nb = I >> 5, k = (int)(blockIdx.x * 256u + threadIdx.x);
    if (k < S * nb) {
        const int r = k / nb, b = k - r * nb;
        bdx_quant_q8_block(x + (size_t)r * xr_stride, I, r, b, q, dx);
    }
}
#endif
/* every row of x (S rows of I inputs) quantized once, into global memory in BdX's layout, for the
 * GEMV's blocks to read (bd_gemv_i8_k with gq): each block quantized the rows itself, which for
 * a wide row cost more than its weights (an IQ4_XS 2048 x 8192 at two rows: 44 against 28 us
 * for 8192 x 2048). The same quantization, the same bits. */
__global__ static void __launch_bounds__(256) bdx_quant_k(const float *__restrict__ x, int S, int I, uint4 *q, float *dx, int *xs, int xr) {
    COLI_PDL_WAIT();   /* xr: x's row stride in floats (I: its rows packed) */
    int nb = I / 32, k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < S * nb) bdx_quant_block(x + (size_t)(k / nb) * xr, I, k / nb, k % nb, q, dx, xs);
}
/* bdx_quant_k's launch: S rows of I inputs (row stride xr) into the global form at gq (bd_x_bytes(I, S)) */
static inline void bdx_quant_launch(const float *x, int S, int I, int xr, uint4 *gq, cudaStream_t st) {
    const int nq = S * (I / 32);
    float *dx = (float *)(gq + (size_t)S * bd_xq_row(I));
    coli_launch(bdx_quant_k, dim3((unsigned)((nq + 255) / 256)), 256, 0, st, x, S, I, gq, dx, (int *)(dx + (size_t)S * (I / 32)), xr);
}

/* 0xFF in each byte whose bit (of the low four) is set: those bytes are negated */
__device__ __forceinline__ bd_u32 bdi_smask(bd_u32 b4) { return ((b4 * 0x00204081u) & 0x01010101u) * 0xFFu; }
__device__ __forceinline__ bd_u32 bdi_neg(bd_u32 g, bd_u32 b4) { bd_u32 m = bdi_smask(b4 & 15u); return (g ^ m) + (m & 0x01010101u); }
/* IQ4's sixteen values (GGML_KVALUES_IQ4NL) as int8, four a word, values 0..3 in the first */
#define BD_KV4_0 0xBFAD9881u   /* -127 -104 -83 -65 */
#define BD_KV4_1 0xF6EADDCFu   /*  -49  -35 -22 -10 */
#define BD_KV4_2 0x26190D01u   /*    1   13  25  38 */
#define BD_KV4_3 0x71594535u   /*   53   69  89 113 */
/* four kvalues (IQ4) of the nibbles at bit sh of each byte of w, as packed int8: each nibble's
 * low three bits pick its value among the lower eight and among the upper eight (__byte_perm on
 * the words above, no table in memory), its fourth bit which of the two. The kernel spent its
 * time on the four table reads a word (an IQ4_XS GEMV at 54-83 % of the SM's issue, 26-44 % of
 * the DRAM's bandwidth, an RTX PRO 4000); the values are the table's. */
template <bd_u32 K0, bd_u32 K1, bd_u32 K2, bd_u32 K3>
__device__ __forceinline__ int bdi_kv4t(bd_u32 w, int sh) {
    const bd_u32 v = (w >> sh) & 0x0F0F0F0Fu, x = v & 0x07070707u, y = x | (x >> 4);
    const bd_u32 sel = __byte_perm(y, 0u, 0x0020u);   /* nibble i: index i's low three bits */
    const bd_u32 lo = __byte_perm(K0, K1, sel), hi = __byte_perm(K2, K3, sel);
    const bd_u32 m = ((v >> 3) & 0x01010101u) * 0xFFu;   /* 0xFF in each byte whose index is 8 or more */
    return (int)((lo & ~m) | (hi & m));
}
__device__ __forceinline__ int bdi_kv4(bd_u32 w, int sh) { return bdi_kv4t<BD_KV4_0, BD_KV4_1, BD_KV4_2, BD_KV4_3>(w, sh); }
/* MXFP4's and NVFP4's sixteen values (GGML_KVALUES_MXFP4: e2m1 doubled), the same packing */
#define BD_KM4_0 0x03020100u   /*   0   1   2   3 */
#define BD_KM4_1 0x0C080604u   /*   4   6   8  12 */
#define BD_KM4_2 0xFDFEFF00u   /*   0  -1  -2  -3 */
#define BD_KM4_3 0xF4F8FAFCu   /*  -4  -6  -8 -12 */
__device__ __forceinline__ int bdi_km4(bd_u32 w, int sh) { return bdi_kv4t<BD_KM4_0, BD_KM4_1, BD_KM4_2, BD_KM4_3>(w, sh); }
/* NVFP4's scale byte: unsigned E4M3 halved, as the CPU's gq_ue4m3_half (the same bits, 0 and 0x7F
 * nothing) */
__device__ __forceinline__ float bdi_ue4m3h(bd_u32 x) {
    if (x == 0u || x == 0x7Fu) return 0.f;
    const bd_u32 e = (x >> 3) & 15u, m = x & 7u;
    if (e == 0u) return (float)m * (1.f / 1024.f);
    return __uint_as_float(((e - 8u + 127u) << 23) | (m << 20));
}
/* Q4_K / Q5_K: byte j of the block's 12 scale bytes (words 1..3), the 6-bit scale and min of group g */
__device__ __forceinline__ bd_u32 bdi_kb(uint4 hd, bd_u32 j) { bd_u32 w = j < 4u ? hd.y : j < 8u ? hd.z : hd.w; return (w >> (8u * (j & 3u))) & 255u; }
__device__ __forceinline__ uint2 bdi_k4sm(uint4 hd, bd_u32 g) {
    if (g < 4u) return make_uint2(bdi_kb(hd, g) & 63u, bdi_kb(hd, g + 4u) & 63u);
    return make_uint2((bdi_kb(hd, g + 4u) & 15u) | ((bdi_kb(hd, g - 4u) >> 6) << 4), (bdi_kb(hd, g + 4u) >> 4) | ((bdi_kb(hd, g) >> 6) << 4));
}
/* row r's codes: words 8q .. 8q + 7 (a step's 32 inputs) */
__device__ __forceinline__ void bdx_step8(const BdX &X, int r, bd_u32 q, int *xw) { bdx_u4(X, r, 2 * q, xw); bdx_u4(X, r, 2 * q + 1, xw + 4); }

/* A step's float sum into acc, rounded op by op (the intrinsics are never contracted nor
 * reordered): bdi_step and the tensor cores' steps (bd_mmg_k) call the same ones, so a step's
 * sums are the same bits on either. Q4_K / Q5_K and Q2_K: two runs of 16, each a scale and a
 * min; two scales a step (Q6_K, Q3_K, IQ2_XS, IQ2_S, IQ1_S); one scale (Q8_0, IQ4_NL, IQ4_XS,
 * IQ2_XXS, IQ3_XXS, IQ3_S). */
__device__ __forceinline__ float bdi_upd_k45f(float acc, float dxl, float dxh, float sl, float ml, float sh, float mh,
                                              int il, int ih, float xsl, float xsh) {
    const float a = __fmaf_rn(sl, (float)il, -__fmul_rn(ml, xsl)), b = __fmaf_rn(sh, (float)ih, -__fmul_rn(mh, xsh));
    return __fadd_rn(acc, __fmaf_rn(dxl, a, __fmul_rn(dxh, b)));
}
/* the code sums as the x side holds them (ints: exact as floats, the same bits as bdi_upd_k45f's) */
__device__ __forceinline__ float bdi_upd_k45(float acc, float dxl, float dxh, float sl, float ml, float sh, float mh,
                                             int il, int ih, int xsl, int xsh) {
    return bdi_upd_k45f(acc, dxl, dxh, sl, ml, sh, mh, il, ih, (float)xsl, (float)xsh);
}
__device__ __forceinline__ float bdi_upd_2(float acc, float dx, float c0, float c1, int s0, int s1) {
    return __fmaf_rn(dx, __fmaf_rn(c0, (float)s0, __fmul_rn(c1, (float)s1)), acc);
}
__device__ __forceinline__ float bdi_upd_1(float acc, float dx, float dq, int s) { return __fmaf_rn(__fmul_rn(dx, dq), (float)s, acc); }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* OOB-safe 9-word Q8_0 step (base = 34*q, a = base >> 2 -> a+8 <= row_words-1 for all q < nb).
 * Replaces 17-LDG even-q loads with 9 LDGs; bit-identical to bdi_step<8, NR>. */
template <int NR>
__device__ __forceinline__ void bdi_q8_step_9w(const bd_u32 *__restrict__ W, bd_u32 q, const BdX &X, int nrow, float *acc) {
    const bd_u32 a = (q * 34u) >> 2;
    bd_u32 v[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) v[k] = __ldg(W + (a + (bd_u32)k));
    float dq;
    int w[8];
    if ((q & 1u) == 0u) {
        dq = bd_h2f(v[0]);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)__funnelshift_r(v[k], v[k + 1], 16u);
    } else {
        dq = bd_h2f(v[0] >> 16);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)v[k + 1];
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        int xw[8]; bdx_step8(X, r, q, xw);
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++) s = bd_dp4a(w[k], xw[k], s);
        acc[r] = bdi_upd_1(acc[r], X.dx[r * X.nb + q], dq, s);
    }
}
template <int SH>
__device__ __forceinline__ int bdi_km4_fast(bd_u32 w) {
    const bd_u32 x   = (w >> SH) & 0x07070707u;
    const bd_u32 sel = __byte_perm(x | (x >> 4), 0u, 0x0020u);
    const bd_u32 lo  = __byte_perm(BD_KM4_0, BD_KM4_1, sel);
    const bd_u32 hi  = __byte_perm(BD_KM4_2, BD_KM4_3, sel);
    bd_u32 m;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(m) : "r"(SH == 4 ? w : (w << 4)));
    return (int)((lo & ~m) | (hi & m));
}
/* Branchless SWAR UE4M3 pair decode: bit-identical to {bdi_ue4m3h(b0), bdi_ue4m3h(b1)} on all 65,536 pairs
 * (0x7F -> +0.0f, 0x80 -> +0.0f, 0xFF -> 240.0f, exact subnormals under -ftz=false). */
__device__ __forceinline__ float2 bdi_ue4m3h_pair(bd_u32 sc, bd_u32 h) {
    const bd_u32 u   = __byte_perm(sc, 0u, h ? 0x4342u : 0x4140u);
    const bd_u32 nz  = ((u ^ 0x007F007Fu) + 0x00FF00FFu) & 0x01000100u;
    const bd_u32 raw = (u << 7) & ((nz >> 8) * 0x3F80u);
    return __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&raw),
                                  __halves2half2(__ushort_as_half(0x5800u), __ushort_as_half(0x5800u))));
}
/* the S = 1 NVFP4 step, bit-identical to bdi_step<40, 1> */
__device__ __forceinline__ void bdi_nvfp4_step_s1(const bd_u32 *__restrict__ W, bd_u32 q, const BdX &X, float *acc) {
    const bd_u32 b = q >> 1, h = q & 1u, base = b * 36u, qw = (base + 4u + 16u * h) >> 2;
    const bd_u32 sc = __ldg(W + (base >> 2));
    const bd_u32 w0 = __ldg(W + qw), w1 = __ldg(W + (qw + 1u)), w2 = __ldg(W + (qw + 2u)), w3 = __ldg(W + (qw + 3u));
    const int wv[8] = {bdi_km4_fast<0>(w0), bdi_km4_fast<0>(w1), bdi_km4_fast<4>(w0), bdi_km4_fast<4>(w1),
                       bdi_km4_fast<0>(w2), bdi_km4_fast<0>(w3), bdi_km4_fast<4>(w2), bdi_km4_fast<4>(w3)};
    const float2 cc = bdi_ue4m3h_pair(sc, h);
    int xw[8]; bdx_step8(X, 0, q, xw);
    int s0 = 0, s1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) { s0 = bd_dp4a(wv[k], xw[k], s0); s1 = bd_dp4a(wv[k + 4], xw[k + 4], s1); }
    *acc = bdi_upd_2(*acc, X.dx[q], cc.x, cc.y, s0, s1);
}
/* SMEM-staged S=1 steps (Wsm points to start of current iteration's local block chunk in SMEM; ql is local step 0..LPR-1). */
__device__ __forceinline__ void bdi_nvfp4_step_smem(const bd_u32 *Wsm, bd_u32 ql, bd_u32 q, const BdX &X, float *acc) {
    const bd_u32 b = ql >> 1, h = ql & 1u, bw = b * 9u, qw = bw + 1u + 4u * h;
    const bd_u32 sc = Wsm[bw];
    const bd_u32 w0 = Wsm[qw], w1 = Wsm[qw + 1u], w2 = Wsm[qw + 2u], w3 = Wsm[qw + 3u];
    const int wv[8] = {bdi_km4_fast<0>(w0), bdi_km4_fast<0>(w1), bdi_km4_fast<4>(w0), bdi_km4_fast<4>(w1),
                       bdi_km4_fast<0>(w2), bdi_km4_fast<0>(w3), bdi_km4_fast<4>(w2), bdi_km4_fast<4>(w3)};
    const float2 cc = bdi_ue4m3h_pair(sc, h);
    int xw[8]; bdx_step8(X, 0, q, xw);
    int s0 = 0, s1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) { s0 = bd_dp4a(wv[k], xw[k], s0); s1 = bd_dp4a(wv[k + 4], xw[k + 4], s1); }
    *acc = bdi_upd_2(*acc, X.dx[q], cc.x, cc.y, s0, s1);
}
__device__ __forceinline__ void bdi_q8_step_smem(const bd_u32 *Wsm, bd_u32 ql, bd_u32 q, const BdX &X, float *acc) {
    const bd_u32 a = (ql * 34u) >> 2;
    bd_u32 v[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) v[k] = Wsm[a + (bd_u32)k];
    float dq;
    int w[8];
    if ((ql & 1u) == 0u) {
        dq = bd_h2f(v[0]);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)__funnelshift_r(v[k], v[k + 1], 16u);
    } else {
        dq = bd_h2f(v[0] >> 16);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)v[k + 1];
    }
    int xw[8]; bdx_step8(X, 0, q, xw);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; k++) s = bd_dp4a(w[k], xw[k], s);
    *acc = bdi_upd_1(*acc, X.dx[q], dq, s);
}
#endif

/* Step q (weights 32q .. 32q + 31 of the row W, ggml type T) for the rows r < nrow of X,
 * each adding its sum to acc[r]: bdstep_i8.glsl's bsi_step */
template <int T, int NR>
__device__ __forceinline__ void bdi_step(const bd_u32 *__restrict__ W, bd_u32 q, const BdX &X, int nrow, const BdTabs &tb, float *acc) {
    if (T == 12 || T == 13) {   /* chunk c (64 weights), half h: weights 64c + 16h + 0..15 (low nibbles) and 64c + 32 + 16h + 0..15 (high) */
        bd_u32 b = q >> 3, c = (q >> 1) & 3u, h = q & 1u;
        bd_u32 base = b * (T == 12 ? 144u : 176u);
        uint4 hd = bd_w4(W, base >> 4);
        float dmx = bd_h2f(hd.x), dmy = bd_h2f(hd.x >> 16);
        uint2 lo = bdi_k4sm(hd, 2u * c), hi = bdi_k4sm(hd, 2u * c + 1u);
        uint4 qs = bd_w4(W, (base + (T == 12 ? 16u : 48u) + 32u * c + 16u * h) >> 4);
        uint4 qh = T == 13 ? bd_w4(W, (base + 16u + 16u * h) >> 4) : make_uint4(0u, 0u, 0u, 0u);
        bd_u32 e = b * 64u + c * 16u + h * 4u;   /* the low run's first word of codes */
        bd_u32 qa[4] = {qs.x, qs.y, qs.z, qs.w}, qb[4] = {qh.x, qh.y, qh.z, qh.w};
        int wl[4], wh[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 l = qa[k] & 0x0F0F0F0Fu, hh = (qa[k] >> 4) & 0x0F0F0F0Fu;
            if (T == 13) { bd_u32 hb = qb[k] >> (2u * c); l |= (hb & 0x01010101u) << 4; hh |= ((hb >> 1) & 0x01010101u) << 4; }
            wl[k] = (int)l; wh[k] = (int)hh;
        }
        bd_u32 gl = e >> 2, gh = gl + 2u;   /* their groups of 16 (and blocks of 32: g / 2) */
        float sl0 = dmx * (float)lo.x, ml0 = dmy * (float)lo.y, sh0 = dmx * (float)hi.x, mh0 = dmy * (float)hi.y;
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xl[4], xh[4];
            bdx_u4(X, r, (int)(e >> 2), xl); bdx_u4(X, r, (int)(e >> 2) + 2, xh);
            int sl = 0, sh = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { sl = bd_dp4a(wl[k], xl[k], sl); sh = bd_dp4a(wh[k], xh[k], sh); }
            const float *dx = X.dx + r * X.nb; const int *xs = X.xs + r * 2 * X.nb;
            acc[r] = bdi_upd_k45(acc[r], dx[gl >> 1], dx[gh >> 1], sl0, ml0, sh0, mh0, sl, sh, xs[gl], xs[gh]);
        }
        return;
    }
    if (T == 40) {   /* NVFP4 (bdi_moe_has): blocks of 64 weights, two steps; four E4M3 scale bytes, a group of 16
                      * each, then group g's 8 bytes: byte j its weights 16g + j (low nibble) and 16g + 8 + j (high) */
        bd_u32 b = q >> 1, h = q & 1u, base = b * 36u, qw = (base + 4u + 16u * h) >> 2;
        bd_u32 sc = bd_w(W, base >> 2), w0 = bd_w(W, qw), w1 = bd_w(W, qw + 1u), w2 = bd_w(W, qw + 2u), w3 = bd_w(W, qw + 3u);
        int wv[8] = {bdi_km4(w0, 0), bdi_km4(w1, 0), bdi_km4(w0, 4), bdi_km4(w1, 4),
                     bdi_km4(w2, 0), bdi_km4(w3, 0), bdi_km4(w2, 4), bdi_km4(w3, 4)};
        float c0 = bdi_ue4m3h((sc >> (16u * h)) & 255u), c1 = bdi_ue4m3h((sc >> (16u * h + 8u)) & 255u);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { s0 = bd_dp4a(wv[k], xw[k], s0); s1 = bd_dp4a(wv[k + 4], xw[k + 4], s1); }
            acc[r] = bdi_upd_2(acc[r], X.dx[r * X.nb + q], c0, c1, s0, s1);
        }
        return;
    }
    int w[8];
    float dq = 0.f;   /* the step's scale where one covers it */
    if (T == 14) {   /* Q6_K: (6-bit code) - 32, the codes' dot less 32 times the sum of x */
        bd_u32 b = q >> 3, j = q & 7u, n = j >> 2, m = j & 3u;
        bd_u32 base = b * 210u, qlo = base + 64u * n + 32u * (m & 1u), qhi = base + 128u + 32u * n;
        bd_u32 s2 = bd_ldu(W, base + 192u + 8u * n + 2u * m);
        float d = bd_f16at(W, base + 208u);
        bd_u32 sh = (m >> 1) * 4u, hs = 2u * m;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            bd_u32 lw = bd_ldu(W, qlo + 4u * k), hw = bd_ldu(W, qhi + 4u * k);
            w[k] = (int)(((lw >> sh) & 0x0F0F0F0Fu) | (((hw >> hs) & 0x03030303u) << 4));
        }
        float c0 = d * bd_sbyte(s2, 0), c1 = d * bd_sbyte(s2, 1);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { s0 = bd_dp4a(w[k], xw[k], s0); s1 = bd_dp4a(w[k + 4], xw[k + 4], s1); }
            const int *xs = X.xs + r * 2 * X.nb;
            s0 -= 32 * xs[2u * q]; s1 -= 32 * xs[2u * q + 1u];
            acc[r] = bdi_upd_2(acc[r], X.dx[r * X.nb + q], c0, c1, s0, s1);
        }
        return;
    }
    if (T == 10) {   /* Q2_K: 2-bit codes, a scale and a min per 16 */
        bd_u32 b = q >> 3, s = q & 7u, base = b * 84u, sh = 2u * (s & 3u), qa = base + 16u + 32u * (s >> 2);
        bd_u32 s0 = bd_u8at(W, base + 2u * s), s1 = bd_u8at(W, base + 2u * s + 1u);
        bd_u32 dmw = bd_ldu(W, base + 80u);
        float dmx = bd_h2f(dmw), dmy = bd_h2f(dmw >> 16);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)((bd_ldu(W, qa + 4u * k) >> sh) & 0x03030303u);
        float a0s = dmx * (float)(s0 & 15u), a0m = dmy * (float)(s0 >> 4), a1s = dmx * (float)(s1 & 15u), a1m = dmy * (float)(s1 >> 4);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { a0 = bd_dp4a(w[k], xw[k], a0); a1 = bd_dp4a(w[k + 4], xw[k + 4], a1); }
            const int *xs = X.xs + r * 2 * X.nb;
            const float dx = X.dx[r * X.nb + q];   /* bd_mmg_k's type: its update's rounding written out */
            acc[r] = bdi_upd_k45(acc[r], dx, dx, a0s, a0m, a1s, a1m, a0, a1, xs[2u * q], xs[2u * q + 1u]);
        }
        return;
    }
    if (T == 11) {   /* Q3_K: codes 0..7 (the 2 low bits, hmask's bit as 4), less 4 times the sum of x; a scale less 32 per 16 */
        bd_u32 b = q >> 3, s = q & 7u, base = b * 110u, sh = 2u * (s & 3u), qa = base + 32u + 32u * (s >> 2);
        float d = bd_f16at(W, base + 108u), sw[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            bd_u32 k = 2u * s + (bd_u32)h;
            bd_u32 l = k < 8u ? (bd_u8at(W, base + 96u + k) & 15u) : (bd_u8at(W, base + 88u + k) >> 4);
            bd_u32 hh = (bd_u8at(W, base + 104u + (k & 3u)) >> (2u * (k >> 2))) & 3u;
            sw[h] = d * (float)((int)(l | (hh << 4)) - 32);
        }
        #pragma unroll
        for (int k = 0; k < 8; k++)
            w[k] = (int)(((bd_ldu(W, qa + 4u * k) >> sh) & 0x03030303u) | (((bd_ldu(W, base + 4u * k) >> s) & 0x01010101u) << 2));
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { a0 = bd_dp4a(w[k], xw[k], a0); a1 = bd_dp4a(w[k + 4], xw[k + 4], a1); }
            const int *xs = X.xs + r * 2 * X.nb;
            a0 -= 4 * xs[2u * q]; a1 -= 4 * xs[2u * q + 1u];
            acc[r] = bdi_upd_2(acc[r], X.dx[r * X.nb + q], sw[0], sw[1], a0, a1);
        }
        return;
    }
    if (T == 22 || T == 17) {   /* IQ2_S, IQ2_XS: four chunks of 8 weights, a grid row each; a scale per 16 */
        bd_u32 b = q >> 3, ib = q & 7u;
        float d, sc0, sc1;
        if (T == 22) {
            bd_u32 base = b * 82u;
            bd_u32 ix = bd_ldu(W, base + 2u + 4u * ib), sg = bd_ldu(W, base + 34u + 4u * ib);
            bd_u32 hb = bd_u8at(W, base + 66u + ib), scb = bd_u8at(W, base + 74u + ib);
            d = bd_f16at(W, base);
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                bd_u32 idx = ((ix >> (8u * l)) & 255u) | (((hb >> (2u * l)) & 3u) << 8), s8 = sg >> (8u * l);
                w[2 * l] = (int)bdi_neg(tb.grid[2u * idx], s8); w[2 * l + 1] = (int)bdi_neg(tb.grid[2u * idx + 1u], s8 >> 4);
            }
            sc0 = (float)(scb & 15u); sc1 = (float)(scb >> 4);
        } else {
            bd_u32 base = b * 74u;
            bd_u32 i0 = bd_ldu(W, base + 2u + 8u * ib), i1 = bd_ldu(W, base + 6u + 8u * ib), scb = bd_u8at(W, base + 66u + ib);
            d = bd_f16at(W, base);
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                bd_u32 e = ((l < 2 ? i0 : i1) >> (16u * (l & 1))) & 0xFFFFu, idx = e & 511u, s8 = tb.ks[e >> 9];
                w[2 * l] = (int)bdi_neg(tb.grid[2u * idx], s8); w[2 * l + 1] = (int)bdi_neg(tb.grid[2u * idx + 1u], s8 >> 4);
            }
            sc0 = (float)(scb & 15u); sc1 = (float)(scb >> 4);
        }
        float c0 = d * (0.5f + sc0) * 0.25f, c1 = d * (0.5f + sc1) * 0.25f;
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) { s0 = bd_dp4a(w[k], xw[k], s0); s1 = bd_dp4a(w[k + 4], xw[k + 4], s1); }
            acc[r] = bdi_upd_2(acc[r], X.dx[r * X.nb + q], c0, c1, s0, s1);
        }
        return;
    }
    if (T == 19 || T == 29) {   /* IQ1_S / IQ1_M: 8 * (the grid rows' dot) + the delta's sign times the sum of x */
        bd_u32 b = q >> 3, ib = q & 7u, base = b * (T == 19 ? 50u : 56u);
        bd_u32 qs, qh; float sw0, sw1;
        if (T == 19) {
            qs = bd_ldu(W, base + 2u + 4u * ib); qh = bd_u16at(W, base + 34u + 2u * ib);
            sw0 = sw1 = bd_f16at(W, base) * (float)(2u * ((qh >> 12) & 7u) + 1u) * 0.125f;
        } else {
            qs = bd_ldu(W, base + 4u * ib); qh = bd_u16at(W, base + 32u + 2u * ib);
            bd_u32 s01 = bd_ldu(W, base + 48u), s23 = bd_ldu(W, base + 52u);
            float d = bd_h2f(((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u));
            bd_u32 scw = (ib >> 1) == 0u ? s01 : (ib >> 1) == 1u ? s01 >> 16 : (ib >> 1) == 2u ? s23 : s23 >> 16;
            sw0 = d * (float)(2u * ((scw >> (3u * ((2u * ib) & 3u))) & 7u) + 1u) * 0.125f;
            sw1 = d * (float)(2u * ((scw >> (3u * ((2u * ib + 1u) & 3u))) & 7u) + 1u) * 0.125f;
        }
        int sg[4];
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            bd_u32 idx;
            if (T == 19) { idx = ((qs >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8); sg[l] = (qh & 0x8000u) != 0u ? -1 : 1; }
            else { bd_u32 h = (qh >> (4u * l)) & 15u; idx = ((qs >> (8u * l)) & 255u) | ((h & 7u) << 8); sg[l] = (h & 8u) != 0u ? -1 : 1; }
            const bd_u32 g4 = __ldg(tb.tab + BDT_IQ1S4 + idx);   /* the weights + 1, two nibbles a byte */
            w[2 * l] = (int)(g4 & 0x0F0F0F0Fu); w[2 * l + 1] = (int)((g4 >> 4) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            int xw[8]; bdx_step8(X, r, q, xw);
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                int g = bd_dp4a(w[2 * l + 1], xw[2 * l + 1], bd_dp4a(w[2 * l], xw[2 * l], 0));
                int xs8 = bd_dp4a(0x01010101, xw[2 * l + 1], bd_dp4a(0x01010101, xw[2 * l], 0));   /* the 8 codes' sum */
                int v = 8 * g + (sg[l] - 8) * xs8;   /* 8 (g - xs8) + sg xs8: the grid's own dot, the codes held + 1 */
                if (l < 2) a0 += v; else a1 += v;
            }
            acc[r] = bdi_upd_2(acc[r], X.dx[r * X.nb + q], sw0, sw1, a0, a1);
        }
        return;
    }
    /* the types with one scale a step: the codes' dot (less a sum of x for Q2_0 and Q5_0) times
     * it, plus Q5_1's min times the sum of x */
    int sub = 0;   /* the codes' offset: Q2_0's 1, Q5_0's 16 */
    float mq = 0.f;   /* Q5_1's min */
    if (T == 6 || T == 7) {   /* Q5_0 / Q5_1 (the step is the block): codes 0..31, four bits in qs (weights j and
                               * 16 + j in byte j), the fifth in qh; Q5_0's weight is code - 16, Q5_1's d * code + m */
        bd_u32 base = q * (T == 6 ? 22u : 24u), at = T == 6 ? 2u : 4u;
        bd_u32 qh = bd_ldu(W, base + at);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 qs = bd_ldu(W, base + at + 4u + 4u * k);
            bd_u32 hl = qh >> (4u * k), hh = qh >> (16u + 4u * k);
            w[k] = (int)((qs & 0x0F0F0F0Fu) | ((hl & 1u) << 4) | ((hl & 2u) << 11) | ((hl & 4u) << 18) | ((hl & 8u) << 25));
            w[k + 4] = (int)(((qs >> 4) & 0x0F0F0F0Fu) | ((hh & 1u) << 4) | ((hh & 2u) << 11) | ((hh & 4u) << 18) | ((hh & 8u) << 25));
        }
        dq = bd_f16at(W, base);
        if (T == 6) sub = 16; else mq = bd_f16at(W, base + 2u);
    } else if (T == 8) {   /* Q8_0: the step is the block */
        bd_u32 base = q * 34u;
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)bd_ldu(W, base + 2u + 4u * k);
        dq = bd_f16at(W, base);
    } else if (T == 20 || T == 23 || T == 39) {   /* IQ4_NL (the step is the block) / IQ4_XS (8 steps a block): kvalues of the
                                                   * nibbles; MXFP4 (bdi_moe_has: the step is its 17-byte block) e2m1 doubled
                                                   * (bdi_km4) times its E8M0 scale halved, byte j weight j low and j + 16 high */
        bd_u32 qa;
        if (T == 20) { bd_u32 base = q * 18u; dq = bd_f16at(W, base); qa = base + 2u; }
        else if (T == 39) {
            bd_u32 base = q * 17u, x8 = bd_u8at(W, base);
            dq = __uint_as_float(x8 < 2u ? (0x00200000u << x8) : ((x8 - 1u) << 23)); qa = base + 1u;
        }
        else {
            bd_u32 b = q >> 3, ib = q & 7u, base = b * 136u;
            bd_u32 w0 = bd_w(W, base >> 2), w2 = bd_w(W, (base >> 2) + 1u);
            bd_u32 ls = ((w2 >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4);
            dq = bd_h2f(w0) * (float)((int)ls - 32); qa = base + 8u + 16u * ib;
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 wd = T == 20 ? bd_ldu(W, qa + 4u * k) : T == 39 ? bd_ldb(W, qa + 4u * k) : bd_w(W, (qa >> 2) + (bd_u32)k);
            if (T == 39) { w[k] = bdi_km4(wd, 0); w[k + 4] = bdi_km4(wd, 4); }
            else { w[k] = bdi_kv4(wd, 0); w[k + 4] = bdi_kv4(wd, 4); }
        }
    } else if (T == 21) {   /* IQ3_S: 8 chunks of 4 weights, a grid row each, its signs */
        bd_u32 b = q >> 3, ib = q & 7u, base = b * 110u;
        bd_u32 i0 = bd_ldu(W, base + 2u + 8u * ib), i1 = bd_ldu(W, base + 6u + 8u * ib);
        bd_u32 hb = bd_u8at(W, base + 66u + ib), sg = bd_ldu(W, base + 74u + 4u * ib);
        bd_u32 sc = (bd_u8at(W, base + 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u;
        #pragma unroll
        for (int l = 0; l < 8; l++) {
            bd_u32 idx = (((l < 4 ? i0 : i1) >> (8u * (l & 3))) & 255u) | (((hb >> l) & 1u) << 8);
            w[l] = (int)bdi_neg(tb.grid[idx], sg >> (4u * l));
        }
        dq = bd_f16at(W, base) * (float)(1u + 2u * sc);
    } else if (T == 18) {   /* IQ3_XXS: 8 grid rows of 4, their signs (ksigns) and a 4-bit scale */
        bd_u32 b = q >> 3, ib = q & 7u, base = b * 98u;
        bd_u32 g0 = bd_ldu(W, base + 2u + 8u * ib), g1 = bd_ldu(W, base + 6u + 8u * ib), a = bd_ldu(W, base + 66u + 4u * ib);
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            bd_u32 gw = l < 2 ? g0 : g1, sh = 16u * (l & 1), s8 = tb.ks[(a >> (7u * l)) & 127u];
            w[2 * l] = (int)bdi_neg(tb.grid[(gw >> sh) & 255u], s8); w[2 * l + 1] = (int)bdi_neg(tb.grid[(gw >> (sh + 8u)) & 255u], s8 >> 4);
        }
        dq = bd_f16at(W, base) * (0.5f + (float)(a >> 28)) * 0.5f;
    } else if (T == 16) {   /* IQ2_XXS: 4 grid indices, their signs (ksigns) and a 4-bit scale */
        bd_u32 b = q >> 3, ib = q & 7u, base = b * 66u;
        bd_u32 i0 = bd_ldu(W, base + 2u + 8u * ib), i1 = bd_ldu(W, base + 6u + 8u * ib);
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            bd_u32 idx = (i0 >> (8u * l)) & 255u, s8 = tb.ks[(i1 >> (7u * l)) & 127u];
            w[2 * l] = (int)bdi_neg(tb.grid[2u * idx], s8); w[2 * l + 1] = (int)bdi_neg(tb.grid[2u * idx + 1u], s8 >> 4);
        }
        dq = bd_f16at(W, base) * (0.5f + (float)(i1 >> 28)) * 0.25f;
    } else if (T == 42) {   /* Q2_0: codes 0..3, w = code - 1: the codes' dot less the sum of x */
        bd_u32 b = q >> 1, h = q & 1u, base = b * 18u;
        bd_u32 c[2] = {bd_ldu(W, base + 2u + 8u * h), bd_ldu(W, base + 6u + 8u * h)};
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                bd_u32 by = c[k] >> (8u * j);
                w[4 * k + j] = (int)((by & 3u) | ((by << 6) & 0x300u) | ((by << 12) & 0x30000u) | ((by << 18) & 0x3000000u));
            }
        }
        dq = bd_f16at(W, base); sub = 1;
    } else if (T == 41) {   /* Q1_0: 128 sign bits a block (1: +d, 0: -d), LSB first; a step is one word of them.
                             * A weight 2b - 1 for its bit b: the dot of the bytes 2b (four bits a lane, spread by one
                             * product: the four shifted copies do not overlap) less the sum of x, the same integer */
        bd_u32 b = q >> 2, ib = q & 3u, base = b * 18u, c = bd_ldu(W, base + 2u + 4u * ib);
        #pragma unroll
        for (int k = 0; k < 8; k++) w[k] = (int)((((c >> (4u * k)) & 15u) * 0x00408102u) & 0x02020202u);
        dq = bd_f16at(W, base); sub = 1;
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        int xw[8]; bdx_step8(X, r, q, xw);
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++) s = bd_dp4a(w[k], xw[k], s);
        if (sub || T == 7) {
            const int *xs = X.xs + r * 2 * X.nb; int sx = xs[2u * q] + xs[2u * q + 1u];
            s -= sub * sx;
            if (T == 7) { acc[r] += X.dx[r * X.nb + q] * (dq * (float)s + mq * (float)sx); continue; }
        }
        if (T == 8 || T == 16 || T == 18 || T == 20 || T == 21 || T == 23) acc[r] = bdi_upd_1(acc[r], X.dx[r * X.nb + q], dq, s);   /* bd_mmg_k's types */
        else acc[r] += X.dx[r * X.nb + q] * dq * (float)s;
    }
}

/* The general decoder (blockdec.glsl's unit): unit u (weights 32u .. 32u + 31 of the row W,
 * fmt 100 + t, any block type with blocks of 32 or more) as int weights wv with a scale and
 * a min for each run of 16: weight = s * wv - m. The float form, for the types without an
 * integer step. */
__device__ __forceinline__ void bdf_decode(int fmt, const bd_u32 *__restrict__ W, bd_u32 u, const bd_u32 *__restrict__ tab, int *wv,
                                           float &sA, float &mA, float &sB, float &mB) {
    sA = mA = sB = mB = 0.f;
    int t = fmt - 100;
    bd_u32 xb = u * 32u, B = __ldg(tab + BDT_BLK + t), Tb = __ldg(tab + BDT_BYTES + t);
    bd_u32 e0 = xb % B, off = (xb / B) * Tb, g0 = e0 / 16u;
    #define BD_U8(o) bd_u8at(W, (o))
    auto ld32 = [&](bd_u32 o) -> bd_u32 {   /* four bytes from any offset */
        bd_u32 a = o >> 2, sh = (o & 3u) << 3;
        bd_u32 lo = bd_w(W, a);
        return sh == 0u ? lo : (lo >> sh) | (bd_w(W, a + 1u) << (32u - sh));
    };
    /* a 16-bit field (every one at an even offset) read within its own word: ld32 took the next word too where the
     * field sat in a block's last bytes, past the tensor at its last block (a prompt's IQ1_M rows faulted on a GB10,
     * where the allocation ends at a page; Q2_K's dmin, Q3_K's and Q6_K's d, IQ1_S's qh the same) */
    auto ld16 = [&](bd_u32 o) -> bd_u32 { return bd_u16at(W, o); };
    auto f16 = [&](bd_u32 o) -> float { return bd_f16at(W, o); };
    auto g2 = [&](bd_u32 base, bd_u32 i, bd_u32 &lo, bd_u32 &hi) { lo = __ldg(tab + base + 2u * i); hi = __ldg(tab + base + 2u * i + 1u); };
    auto gbyte = [](bd_u32 lo, bd_u32 hi, bd_u32 j) -> bd_u32 { return ((j < 4u ? lo : hi) >> ((j & 3u) * 8u)) & 0xffu; };
    if (t == 2 || t == 3 || t == 6 || t == 7) {   /* Q4_0, Q4_1, Q5_0, Q5_1 */
        bool mn = t == 3 || t == 7;
        float d = f16(off), m = mn ? f16(off + 2u) : 0.f;
        bd_u32 qh = t == 6 ? ld32(off + 2u) : t == 7 ? ld32(off + 4u) : 0u;
        bd_u32 qs = off + (t == 2 ? 2u : t == 3 ? 4u : t == 6 ? 6u : 8u);
        int z = t == 2 ? 8 : t == 6 ? 16 : 0;
        for (bd_u32 j = 0u; j < 16u; j++) {
            bd_u32 by = BD_U8(qs + j);
            int lo = (int)(by & 15u), hi = (int)(by >> 4);
            if (t >= 6) { lo |= (int)((qh >> j) & 1u) << 4; hi |= (int)((qh >> (j + 16u)) & 1u) << 4; }
            wv[j] = lo - z; wv[j + 16u] = hi - z;
        }
        sA = sB = d; mA = mB = -m;
    } else if (t == 8) {   /* Q8_0 */
        float d = f16(off);
        for (bd_u32 j = 0u; j < 32u; j++) wv[j] = (int)(signed char)BD_U8(off + 2u + j);
        sA = sB = d;
    } else if (t == 20 || t == 39) {   /* IQ4_NL, MXFP4 */
        float d;
        if (t == 20) d = f16(off);
        else { bd_u32 x8 = BD_U8(off); d = __uint_as_float(x8 < 2u ? (0x00200000u << x8) : ((x8 - 1u) << 23)); }
        bd_u32 qs = off + (t == 20 ? 2u : 1u), kv = t == 20 ? BDT_IQ4NL : BDT_MXFP4;
        for (bd_u32 j = 0u; j < 16u; j++) {
            bd_u32 by = BD_U8(qs + j);
            wv[j] = (int)__ldg(tab + kv + (by & 15u)); wv[j + 16u] = (int)__ldg(tab + kv + (by >> 4));
        }
        sA = sB = d;
    } else if (t == 42) {   /* Q2_0: element 4k+r in bits 2r of byte k */
        float d = f16(off);
        for (bd_u32 j = 0u; j < 32u; j++) { bd_u32 e = e0 + j; wv[j] = (int)((BD_U8(off + 2u + (e >> 2)) >> ((e & 3u) * 2u)) & 3u) - 1; }
        sA = sB = d;
    } else if (t == 41) {   /* Q1_0 */
        float d = f16(off);
        for (bd_u32 j = 0u; j < 32u; j++) { bd_u32 e = e0 + j; wv[j] = ((BD_U8(off + 2u + (e >> 3)) >> (e & 7u)) & 1u) != 0u ? 1 : -1; }
        sA = sB = d;
    } else if (t == 40) {   /* NVFP4: 4 sub-blocks of 16 */
        bd_u32 qs = off + 4u;
        for (bd_u32 hh = 0u; hh < 2u; hh++) {
            bd_u32 sb = g0 + hh, x8 = BD_U8(off + sb);
            float s;
            if (x8 == 0u || x8 == 0x7fu) s = 0.f;
            else { bd_u32 e = (x8 >> 3) & 15u, m = x8 & 7u; s = e == 0u ? ldexpf((float)m, -10) : ldexpf((float)(8u + m), (int)e - 11); }
            if (hh == 0u) sA = s; else sB = s;
            for (bd_u32 j = 0u; j < 8u; j++) {
                bd_u32 by = BD_U8(qs + 8u * sb + j);
                wv[16u * hh + j] = (int)__ldg(tab + BDT_MXFP4 + (by & 15u)); wv[16u * hh + 8u + j] = (int)__ldg(tab + BDT_MXFP4 + (by >> 4));
            }
        }
    } else if (t == 10) {   /* Q2_K */
        float d = f16(off + 80u), dmin = f16(off + 82u);
        bd_u32 c = e0 >> 7, sh = (e0 >> 5) & 3u, qq = off + 16u + c * 32u;
        for (bd_u32 j = 0u; j < 32u; j++) wv[j] = (int)((BD_U8(qq + j) >> (2u * sh)) & 3u);
        bd_u32 a = BD_U8(off + g0), b = BD_U8(off + g0 + 1u);
        sA = d * (float)(a & 15u); mA = dmin * (float)(a >> 4); sB = d * (float)(b & 15u); mB = dmin * (float)(b >> 4);
    } else if (t == 11) {   /* Q3_K */
        float d = f16(off + 108u);
        for (bd_u32 hh = 0u; hh < 2u; hh++) {
            bd_u32 k = g0 + hh;
            bd_u32 l = k < 8u ? (BD_U8(off + 96u + k) & 15u) : (BD_U8(off + 96u + k - 8u) >> 4);
            bd_u32 h = (BD_U8(off + 96u + 8u + (k & 3u)) >> (2u * (k >> 2))) & 3u;
            float s = d * (float)((int)(l | (h << 4)) - 32);
            if (hh == 0u) sA = s; else sB = s;
        }
        for (bd_u32 j = 0u; j < 32u; j++) {
            bd_u32 i = e0 + j, c = i >> 7, sh = (i >> 5) & 3u, jj = i & 31u;
            int ql = (int)((BD_U8(off + 32u + c * 32u + jj) >> (2u * sh)) & 3u);
            int hb = (int)((BD_U8(off + (i & 31u)) >> (i >> 5)) & 1u);
            wv[j] = ql - ((hb ^ 1) << 2);
        }
    } else if (t == 12 || t == 13) {   /* Q4_K, Q5_K */
        float d = f16(off), dmin = f16(off + 2u);
        bd_u32 g = e0 >> 5, sc = off + 4u, qs = off + (t == 12 ? 16u : 48u), s, m;
        if (g < 4u) { s = BD_U8(sc + g) & 63u; m = BD_U8(sc + g + 4u) & 63u; }
        else {
            s = (BD_U8(sc + g + 4u) & 15u) | ((BD_U8(sc + g - 4u) >> 2) & 48u);
            m = (BD_U8(sc + g + 4u) >> 4) | ((BD_U8(sc + g) >> 2) & 48u);
        }
        sA = sB = d * (float)s; mA = mB = dmin * (float)m;
        bd_u32 qq = qs + (g >> 1) * 32u, sh = (g & 1u) * 4u;
        for (bd_u32 j = 0u; j < 32u; j++) {
            int v = (int)((BD_U8(qq + j) >> sh) & 15u);
            if (t == 13) v |= (int)((BD_U8(off + 16u + j) >> g) & 1u) << 4;
            wv[j] = v;
        }
    } else if (t == 14) {   /* Q6_K */
        float d = f16(off + 208u);
        bd_u32 c = e0 >> 7, r0 = e0 & 127u, nib = r0 >> 6, sh = r0 >> 5;
        bd_u32 ql = off + c * 64u + (r0 & 63u), qh = off + 128u + c * 32u;
        for (bd_u32 j = 0u; j < 32u; j++) {
            int lo = (int)((BD_U8(ql + j) >> (4u * nib)) & 15u), hi = (int)((BD_U8(qh + j) >> (2u * sh)) & 3u);
            wv[j] = (lo | (hi << 4)) - 32;
        }
        sA = d * (float)(signed char)BD_U8(off + 192u + g0); sB = d * (float)(signed char)BD_U8(off + 192u + g0 + 1u);
    } else if (t == 16) {   /* IQ2_XXS */
        float d = f16(off);
        bd_u32 ib = e0 >> 5, qs = off + 2u + 8u * ib, a0 = ld32(qs), a1 = ld32(qs + 4u);
        sA = sB = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        for (bd_u32 l = 0u; l < 4u; l++) {
            bd_u32 lo, hi; g2(BDT_IQ2XXS, (a0 >> (8u * l)) & 255u, lo, hi);
            bd_u32 sg = __ldg(tab + BDT_KSIGNS + ((a1 >> (7u * l)) & 127u));
            for (bd_u32 j = 0u; j < 8u; j++) { int v = (int)gbyte(lo, hi, j); wv[l * 8u + j] = ((sg >> j) & 1u) != 0u ? -v : v; }
        }
    } else if (t == 17 || t == 22) {   /* IQ2_XS, IQ2_S */
        float d = f16(off);
        bd_u32 sc = off + (t == 17 ? 66u : 74u);
        for (bd_u32 hh = 0u; hh < 2u; hh++) {
            bd_u32 si = g0 + hh;
            float s = d * (0.5f + (float)((BD_U8(sc + (si >> 1)) >> (4u * (si & 1u))) & 15u)) * 0.25f;
            if (hh == 0u) sA = s; else sB = s;
        }
        for (bd_u32 l = 0u; l < 4u; l++) {
            bd_u32 k = (e0 >> 3) + l, lo, hi, sg;
            if (t == 17) { bd_u32 qv = ld32(off + 2u + 2u * k) & 0xffffu; g2(BDT_IQ2XS, qv & 511u, lo, hi); sg = __ldg(tab + BDT_KSIGNS + (qv >> 9)); }
            else {
                bd_u32 idx = BD_U8(off + 2u + k) | (((BD_U8(off + 66u + (k >> 2)) >> (2u * (k & 3u))) & 3u) << 8);
                g2(BDT_IQ2S, idx, lo, hi); sg = BD_U8(off + 34u + k);
            }
            for (bd_u32 j = 0u; j < 8u; j++) { int v = (int)gbyte(lo, hi, j); wv[l * 8u + j] = ((sg >> j) & 1u) != 0u ? -v : v; }
        }
    } else if (t == 18) {   /* IQ3_XXS */
        float d = f16(off);
        bd_u32 ib = e0 >> 5, qs = off + 2u, a = ld32(off + 66u + 4u * ib);
        sA = sB = d * (0.5f + (float)(a >> 28)) * 0.5f;
        for (bd_u32 l = 0u; l < 4u; l++) {
            bd_u32 sg = __ldg(tab + BDT_KSIGNS + ((a >> (7u * l)) & 127u));
            bd_u32 gg1 = __ldg(tab + BDT_IQ3XXS + BD_U8(qs + 8u * ib + 2u * l)), gg2 = __ldg(tab + BDT_IQ3XXS + BD_U8(qs + 8u * ib + 2u * l + 1u));
            for (bd_u32 j = 0u; j < 4u; j++) {
                int v1 = (int)((gg1 >> (8u * j)) & 255u), v2 = (int)((gg2 >> (8u * j)) & 255u);
                wv[l * 8u + j] = ((sg >> j) & 1u) != 0u ? -v1 : v1;
                wv[l * 8u + j + 4u] = ((sg >> (j + 4u)) & 1u) != 0u ? -v2 : v2;
            }
        }
    } else if (t == 21) {   /* IQ3_S */
        float d = f16(off);
        bd_u32 ib = e0 >> 5;
        sA = sB = d * (float)(1u + 2u * ((BD_U8(off + 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u));
        for (bd_u32 l = 0u; l < 8u; l++) {
            bd_u32 k = (e0 >> 2) + l;
            bd_u32 idx = BD_U8(off + 2u + k) | (((BD_U8(off + 66u + (k >> 3)) >> (k & 7u)) & 1u) << 8);
            bd_u32 gr = __ldg(tab + BDT_IQ3S + idx);
            for (bd_u32 j = 0u; j < 4u; j++) {
                bd_u32 e = k * 4u + j; int v = (int)((gr >> (8u * j)) & 255u);
                wv[l * 4u + j] = ((BD_U8(off + 74u + (e >> 3)) >> (e & 7u)) & 1u) != 0u ? -v : v;
            }
        }
    } else if (t == 19) {   /* IQ1_S */
        float d = f16(off);
        bd_u32 ib = e0 >> 5, qh = ld16(off + 34u + 2u * ib);
        float dl = d * (float)(2u * ((qh >> 12) & 7u) + 1u);
        int dsign = (qh & 0x8000u) != 0u ? -1 : 1;
        sA = sB = dl * 0.125f;
        for (bd_u32 l = 0u; l < 4u; l++) {
            bd_u32 lo, hi; g2(BDT_IQ1S, BD_U8(off + 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8), lo, hi);
            for (bd_u32 j = 0u; j < 8u; j++) wv[l * 8u + j] = 8 * (int)(signed char)gbyte(lo, hi, j) + dsign;
        }
    } else if (t == 29) {   /* IQ1_M */
        bd_u32 s0 = ld16(off + 48u), s1 = ld16(off + 50u), s2 = ld16(off + 52u), s3 = ld16(off + 54u);
        float d = bd_h2f((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        for (bd_u32 hh = 0u; hh < 2u; hh++) {
            bd_u32 s16 = g0 + hh, qq = s16 >> 2, sw = qq == 0u ? s0 : qq == 1u ? s1 : qq == 2u ? s2 : s3;
            float s = d * (float)(2u * ((sw >> (3u * (s16 & 3u))) & 7u) + 1u) * 0.125f;
            if (hh == 0u) sA = s; else sB = s;
        }
        for (bd_u32 l = 0u; l < 4u; l++) {
            bd_u32 k = (e0 >> 3) + l;
            bd_u32 h = (BD_U8(off + 32u + (k >> 1)) >> (4u * (k & 1u))) & 15u;
            bd_u32 lo, hi; g2(BDT_IQ1S, BD_U8(off + k) | ((h & 7u) << 8), lo, hi);
            int dsign = (h & 8u) != 0u ? -1 : 1;
            for (bd_u32 j = 0u; j < 8u; j++) wv[l * 8u + j] = 8 * (int)(signed char)gbyte(lo, hi, j) + dsign;
        }
    } else if (t == 23) {   /* IQ4_XS */
        float d = f16(off);
        bd_u32 sh = ld32(off + 2u) & 0xffffu, ib = e0 >> 5;
        bd_u32 ls = ((BD_U8(off + 4u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4);
        sA = sB = d * (float)((int)ls - 32);
        bd_u32 qq = off + 8u + 16u * ib;
        for (bd_u32 j = 0u; j < 16u; j++) {
            bd_u32 by = BD_U8(qq + j);
            wv[j] = (int)__ldg(tab + BDT_IQ4NL + (by & 15u)); wv[j + 16u] = (int)__ldg(tab + BDT_IQ4NL + (by >> 4));
        }
    } else if (t == 35) {   /* TQ2_0 */
        float d = f16(off + 64u);
        for (bd_u32 j = 0u; j < 32u; j++) {
            bd_u32 i = e0 + j, c = i >> 7, s = (i >> 5) & 3u, jj = i & 31u;
            wv[j] = (int)((BD_U8(off + c * 32u + jj) >> (2u * s)) & 3u) - 1;
        }
        sA = sB = d;
    } else if (t == 34) {   /* TQ1_0: base-3 digits */
        float d = f16(off + 52u);
        const bd_u32 pw[5] = {1u, 3u, 9u, 27u, 81u};
        for (bd_u32 j = 0u; j < 32u; j++) {
            bd_u32 e = e0 + j, by, n;
            if (e < 160u) { n = e >> 5; by = BD_U8(off + (e & 31u)); }
            else if (e < 240u) { bd_u32 f = e - 160u; n = f >> 4; by = BD_U8(off + 32u + (f & 15u)); }
            else { bd_u32 f = e - 240u; n = f >> 2; by = BD_U8(off + 48u + (f & 3u)); }
            bd_u32 v = (by * pw[n]) & 255u;
            wv[j] = (int)((v * 3u) >> 8) - 1;
        }
        sA = sB = d;
    } else {
        for (int j = 0; j < 32; j++) wv[j] = 0;
    }
    #undef BD_U8
}
/* 16 consecutive weights e0 .. e0 + 15 (e0 a multiple of 16) of the row W, ggml type t, as
 * floats with their scales (weight = s * code - m): the f16 tiles' fill (backend_cuda.cu,
 * hcg_fetch_w<100>), word loads, only the 16. 0 for a type without one here (then
 * bdf_decode's general path). The same weights as bdf_decode's. */
__device__ __forceinline__ void bd_bytes16(const bd_u32 *__restrict__ W, bd_u32 off, bd_u32 *b) {   /* off even */
    b[0] = bd_ldu(W, off); b[1] = bd_ldu(W, off + 4u); b[2] = bd_ldu(W, off + 8u); b[3] = bd_ldu(W, off + 12u);
}
__device__ __forceinline__ bd_u32 bd_byte_of(const bd_u32 *b, int j) { return (b[j >> 2] >> (8 * (j & 3))) & 0xffu; }
/* bd_dec16's 16 weights for the types whose codes come to f16 exactly by their bits (Q8_0,
 * Q4_K, Q5_K, Q6_K), as eight half2: four codes of a word, each a byte, go to two half2 of
 * 1024 + code (0x64 above the byte: f16's integers from 1024 are exact), 1024 (and a code's
 * offset) less, then times the scale less the min in half2: about two instructions a weight
 * where bd_dec16 and the f16 rounding after it took six (Qwen3.6 UD-Q4_K_M, a 1K-token
 * prompt on an RTX PRO 4000: the experts' gate and up 133 ms, 24 with no decode at all). The
 * same codes; the scale and the min rounded to f16 before the product, not after it. */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ bd_u32 bd_h2u(__half2 h) { return *reinterpret_cast<bd_u32 *>(&h); }
__device__ __forceinline__ __half2 bd_u2h(bd_u32 u) { return *reinterpret_cast<__half2 *>(&u); }
__device__ __forceinline__ void bd_codes_h(bd_u32 c4, __half2 off, __half2 s, __half2 m, bd_u32 *o) {
    /* four byte codes: bytes 0, 1 and 2, 3 with 0x64 above each, then (1024 + c - off) * s - m */
    __half2 a = __hsub2(bd_u2h(__byte_perm(c4, 0x64646464u, 0x5140u)), off);
    __half2 b = __hsub2(bd_u2h(__byte_perm(c4, 0x64646464u, 0x5342u)), off);
    o[0] = bd_h2u(__hfma2(a, s, m)); o[1] = bd_h2u(__hfma2(b, s, m));
}
/* two BF16 values as a half2, held to +-65504 as the f16 GEMMs hold their inputs (a NaN stays one) */
__device__ __forceinline__ float bd_hold(float f) { return f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f); }
__device__ __forceinline__ bd_u32 bd_bf2h2(bd_u32 v) {
    return bd_h2u(__floats2half2_rn(bd_hold(__uint_as_float(v << 16)), bd_hold(__uint_as_float(v & 0xffff0000u))));
}
/* NVFP4 (t=40): unsigned E4M3 scale byte -> half2, bit-exact to bdf_decode/bdi_ue4m3h across all
 * 256 byte values (0x00, 0x7F, 0x80 -> +0.0h; 0xFF -> 240.0h; subnormals exact via * 128.0h). */
__device__ __forceinline__ __half2 bd_ue4m3h_h2(bd_u32 x8) {
    const bd_u32 raw = (x8 == 0x7Fu) ? 0u : ((x8 & 0x7Fu) << 7);
    return __hmul2(bd_u2h(__byte_perm(raw, 0u, 0x1010u)), bd_u2h(0x58005800u));
}
/* Two E2M1 nibbles packed in bits 15..12 and 31..28 of u -> half2:
 * raw places sign at bit 15 and e2m1 at bits 9..11 (= kvalue * 2^-15 in FP16 for all 16 nibbles);
 * __hfma2(..., 32768.0h, +0.0h) scales to kvalue AND canonicalizes nib==8 (-0.0h -> +0.0h);
 * final __hmul2(..., s2) preserves -0.0h on (s==+0.0, kvalue<0), matching hcg_fetch_w<100> bit-for-bit. */
__device__ __forceinline__ bd_u32 bd_nvfp4_h2(bd_u32 u, __half2 s2) {
    const bd_u32 raw = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
    const __half2 v = __hfma2(bd_u2h(raw), bd_u2h(0x78007800u), bd_u2h(0u));
    return bd_h2u(__hmul2(v, s2));
}
__device__ __forceinline__ void bd_nvfp4_dec16h(bd_u32 x8, bd_u32 w0, bd_u32 w1, bd_u32 *out) {
    const __half2 s2 = bd_ue4m3h_h2(x8);
    const bd_u32 q01 = __byte_perm(w0, 0u, 0x1404u), q23 = __byte_perm(w0, 0u, 0x3424u);
    const bd_u32 q45 = __byte_perm(w1, 0u, 0x1404u), q67 = __byte_perm(w1, 0u, 0x3424u);
    out[0] = bd_nvfp4_h2(q01 << 4, s2); out[1] = bd_nvfp4_h2(q23 << 4, s2);
    out[2] = bd_nvfp4_h2(q45 << 4, s2); out[3] = bd_nvfp4_h2(q67 << 4, s2);
    out[4] = bd_nvfp4_h2(q01,      s2); out[5] = bd_nvfp4_h2(q23,      s2);
    out[6] = bd_nvfp4_h2(q45,      s2); out[7] = bd_nvfp4_h2(q67,      s2);
}
/* Only the private prompt path opts in. The block-format tests compare both
 * implementations through the same public launchers. */
static int g_bd_nvfp4_fast = -1;
static inline int bd_nvfp4_fast_on(bool ink2) {
    if (g_bd_nvfp4_fast >= 0) return g_bd_nvfp4_fast;
    if (!ink2) return 0;
    static const int on = []() { const char *e = getenv("COLI_CUDA_NVFP4_FAST"); return !(e && *e == '0'); }();
    return on;
}
__device__ __forceinline__ bool bd_dec16h(int t, const bd_u32 *__restrict__ W, bd_u32 e0, bd_u32 *out) {
    if (t == 1 || t == 30) {   /* F16, BF16: the 16 values are bytes 2 e0 .. 2 e0 + 31 (16-byte aligned) */
        uint4 a = bd_w4(W, e0 >> 3), b = bd_w4(W, (e0 >> 3) + 1u);
        bd_u32 v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int k = 0; k < 8; k++)
            out[k] = t == 1 ? v[k] : bd_bf2h2(v[k]);
        return true;
    }
    if (t == 12 || t == 13) {   /* Q4_K, Q5_K: groups of 32, a 6-bit scale and min each */
        bd_u32 b = e0 >> 8, e = e0 & 255u, c = e >> 6, pos = e & 63u, hi = pos >= 32u, g = 2u * c + hi, p = pos & 31u;
        bd_u32 base = b * (t == 12 ? 144u : 176u);
        uint4 hd = bd_w4(W, base >> 4);
        uint2 sm = bdi_k4sm(hd, g);
        float d = bd_h2f(hd.x) * (float)sm.x, m = bd_h2f(hd.x >> 16) * (float)sm.y;
        uint4 q = bd_w4(W, (base + (t == 12 ? 16u : 48u) + 32u * c + p) >> 4);
        uint4 h = t == 13 ? bd_w4(W, (base + 16u + p) >> 4) : make_uint4(0u, 0u, 0u, 0u);
        bd_u32 qw[4] = {q.x, q.y, q.z, q.w}, hw[4] = {h.x, h.y, h.z, h.w}, sh = hi ? 4u : 0u;
        __half2 off = __float2half2_rn(1024.f), s2 = __float2half2_rn(d), m2 = __float2half2_rn(-m);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            bd_u32 v = (qw[k] >> sh) & 0x0F0F0F0Fu;
            if (t == 13) v |= ((hw[k] >> g) & 0x01010101u) << 4;
            bd_codes_h(v, off, s2, m2, out + 2 * k);
        }
        return true;
    }
    if (t == 14) {   /* Q6_K: (6-bit code - 32), a signed scale per 16 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, n = e >> 7, r = e & 127u, base = b * 210u;
        bd_u32 ql[4], qh[4];
        bd_bytes16(W, base + 64u * n + (r & 63u), ql); bd_bytes16(W, base + 128u + 32u * n + (r & 31u), qh);
        bd_u32 ns = 4u * (r >> 6), hs = 2u * (r >> 5);
        float d = bd_f16at(W, base + 208u) * (float)(int)(signed char)bd_u8at(W, base + 192u + (e >> 4));
        __half2 off = __float2half2_rn(1056.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) bd_codes_h(((ql[k] >> ns) & 0x0F0F0F0Fu) | (((qh[k] >> hs) & 0x03030303u) << 4), off, s2, z2, out + 2 * k);
        return true;
    }
    if (t == 8) {   /* Q8_0: blocks of 32, signed codes (their top bit flipped: code + 128) */
        bd_u32 b = e0 >> 5, base = b * 34u, w[4];
        bd_bytes16(W, base + 2u + 16u * ((e0 >> 4) & 1u), w);
        __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(bd_f16at(W, base)), z2 = __float2half2_rn(0.f);
        #pragma unroll
        for (int k = 0; k < 4; k++) bd_codes_h(w[k] ^ 0x80808080u, off, s2, z2, out + 2 * k);
        return true;
    }
    return false;
}
#endif
__device__ __forceinline__ bool bd_dec16(int t, const bd_u32 *__restrict__ W, bd_u32 e0, const bd_u32 *__restrict__ tab, float *out) {
    if (t == 1 || t == 30) {   /* F16, BF16: the values themselves */
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            bd_u32 v = bd_w(W, (e0 + (bd_u32)j) >> 1);
            out[j] = t == 1 ? bd_h2f(v) : __uint_as_float(v << 16);
            out[j + 1] = t == 1 ? bd_h2f(v >> 16) : __uint_as_float(v & 0xffff0000u);
        }
        return true;
    }
    if (t == 12 || t == 13) {   /* Q4_K, Q5_K: groups of 32, a 6-bit scale and min each */
        bd_u32 b = e0 >> 8, e = e0 & 255u, c = e >> 6, pos = e & 63u, hi = pos >= 32u, g = 2u * c + hi, p = pos & 31u;
        bd_u32 base = b * (t == 12 ? 144u : 176u);
        uint4 hd = bd_w4(W, base >> 4);
        uint2 sm = bdi_k4sm(hd, g);
        float d = bd_h2f(hd.x) * (float)sm.x, m = bd_h2f(hd.x >> 16) * (float)sm.y;
        uint4 q = bd_w4(W, (base + (t == 12 ? 16u : 48u) + 32u * c + p) >> 4);
        uint4 h = t == 13 ? bd_w4(W, (base + 16u + p) >> 4) : make_uint4(0u, 0u, 0u, 0u);
        bd_u32 qw[4] = {q.x, q.y, q.z, q.w}, hw[4] = {h.x, h.y, h.z, h.w}, sh = hi ? 4u : 0u;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            bd_u32 v = (qw[j >> 2] >> (8 * (j & 3) + sh)) & 15u;
            if (t == 13) v |= ((hw[j >> 2] >> (8 * (j & 3) + g)) & 1u) << 4;
            out[j] = d * (float)v - m;
        }
        return true;
    }
    if (t == 14) {   /* Q6_K: (6-bit code - 32), a signed scale per 16 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, n = e >> 7, r = e & 127u, base = b * 210u;
        bd_u32 ql[4], qh[4];
        bd_bytes16(W, base + 64u * n + (r & 63u), ql); bd_bytes16(W, base + 128u + 32u * n + (r & 31u), qh);
        bd_u32 ns = 4u * (r >> 6), hs = 2u * (r >> 5);
        float d = bd_f16at(W, base + 208u) * (float)(int)(signed char)bd_u8at(W, base + 192u + (e >> 4));
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int v = (int)(((ql[j >> 2] >> (8 * (j & 3) + ns)) & 15u) | (((qh[j >> 2] >> (8 * (j & 3) + hs)) & 3u) << 4)) - 32;
            out[j] = d * (float)v;
        }
        return true;
    }
    if (t == 8) {   /* Q8_0: blocks of 32 */
        bd_u32 b = e0 >> 5, base = b * 34u, w[4];
        bd_bytes16(W, base + 2u + 16u * ((e0 >> 4) & 1u), w);
        float d = bd_f16at(W, base);
        #pragma unroll
        for (int j = 0; j < 16; j++) out[j] = d * (float)(int)(signed char)bd_byte_of(w, j);
        return true;
    }
    if (t == 20 || t == 23) {   /* IQ4_NL (blocks of 32), IQ4_XS (256): kvalues of the nibbles, low for 0..15, high for 16..31 */
        bd_u32 w[4], hs = 4u * ((e0 >> 4) & 1u);
        float d;
        if (t == 20) { bd_u32 base = (e0 >> 5) * 18u; d = bd_f16at(W, base); bd_bytes16(W, base + 2u, w); }
        else {
            bd_u32 b = e0 >> 8, ib = (e0 & 255u) >> 5, base = b * 136u;
            bd_u32 w0 = bd_w(W, base >> 2), w2 = bd_w(W, (base >> 2) + 1u);
            bd_u32 ls = ((w2 >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4);
            d = bd_h2f(w0) * (float)((int)ls - 32);
            bd_u32 qa = (base + 8u + 16u * ib) >> 2;
            w[0] = bd_w(W, qa); w[1] = bd_w(W, qa + 1u); w[2] = bd_w(W, qa + 2u); w[3] = bd_w(W, qa + 3u);
        }
        #pragma unroll
        for (int j = 0; j < 16; j++) out[j] = d * (float)(int)__ldg(tab + BDT_IQ4NL + ((bd_byte_of(w, j) >> hs) & 15u));
        return true;
    }
    if (t == 16 || t == 18) {   /* IQ2_XXS, IQ3_XXS: a sub-block of 32, its grid indices, ksigns and a 4-bit scale */
        bd_u32 b = e0 >> 8, e = e0 & 255u, ib = e >> 5, l0 = ((e & 31u) >> 3), base = b * (t == 16 ? 66u : 98u);
        float d = bd_f16at(W, base);
        if (t == 16) {
            bd_u32 a0 = bd_ldu(W, base + 2u + 8u * ib), a1 = bd_ldu(W, base + 6u + 8u * ib);
            float s = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            #pragma unroll
            for (int ll = 0; ll < 2; ll++) {
                bd_u32 l = l0 + (bd_u32)ll, idx = (a0 >> (8u * l)) & 255u, sg = __ldg(tab + BDT_KSIGNS + ((a1 >> (7u * l)) & 127u));
                bd_u32 g0 = __ldg(tab + BDT_IQ2XXS + 2u * idx), g1 = __ldg(tab + BDT_IQ2XXS + 2u * idx + 1u);
                #pragma unroll
                for (int j = 0; j < 8; j++) { float v = (float)(((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 255u); out[8 * ll + j] = (sg >> j) & 1u ? -s * v : s * v; }
            }
        } else {
            bd_u32 a = bd_ldu(W, base + 66u + 4u * ib), qw = bd_ldu(W, base + 2u + 8u * ib + 2u * l0);
            float s = d * (0.5f + (float)(a >> 28)) * 0.5f;
            #pragma unroll
            for (int ll = 0; ll < 2; ll++) {
                bd_u32 l = l0 + (bd_u32)ll, sg = __ldg(tab + BDT_KSIGNS + ((a >> (7u * l)) & 127u));
                bd_u32 g0 = __ldg(tab + BDT_IQ3XXS + ((qw >> (16 * ll)) & 255u)), g1 = __ldg(tab + BDT_IQ3XXS + ((qw >> (16 * ll + 8)) & 255u));
                #pragma unroll
                for (int j = 0; j < 8; j++) { float v = (float)(((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 255u); out[8 * ll + j] = (sg >> j) & 1u ? -s * v : s * v; }
            }
        }
        return true;
    }
    if (t == 17 || t == 22) {   /* IQ2_XS, IQ2_S: two chunks of 8, a grid row each, a 4-bit scale per 16 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, k0 = e >> 3, base = b * (t == 17 ? 74u : 82u);
        float d = bd_f16at(W, base);
        bd_u32 si = e >> 4, scb = bd_u8at(W, base + (t == 17 ? 66u : 74u) + (si >> 1));
        float s = d * (0.5f + (float)((scb >> (4u * (si & 1u))) & 15u)) * 0.25f;
        #pragma unroll
        for (int ll = 0; ll < 2; ll++) {
            bd_u32 k = k0 + (bd_u32)ll, g0, g1, sg;
            if (t == 17) {
                bd_u32 qv = bd_u16at(W, base + 2u + 2u * k);
                g0 = __ldg(tab + BDT_IQ2XS + 2u * (qv & 511u)); g1 = __ldg(tab + BDT_IQ2XS + 2u * (qv & 511u) + 1u);
                sg = __ldg(tab + BDT_KSIGNS + (qv >> 9));
            } else {
                bd_u32 idx = bd_u8at(W, base + 2u + k) | (((bd_u8at(W, base + 66u + (k >> 2)) >> (2u * (k & 3u))) & 3u) << 8);
                g0 = __ldg(tab + BDT_IQ2S + 2u * idx); g1 = __ldg(tab + BDT_IQ2S + 2u * idx + 1u);
                sg = bd_u8at(W, base + 34u + k);
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) { float v = (float)(((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 255u); out[8 * ll + j] = (sg >> j) & 1u ? -s * v : s * v; }
        }
        return true;
    }
    if (t == 21) {   /* IQ3_S: four chunks of 4, a 9-bit grid index each, sign bits, a scale per 32 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, ib = e >> 5, base = b * 110u, k0 = e >> 2;
        float s = bd_f16at(W, base) * (float)(1u + 2u * ((bd_u8at(W, base + 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u));
        bd_u32 sgw = bd_u16at(W, base + 74u + (e >> 3));   /* the 16 weights' sign bits */
        bd_u32 i4 = bd_ldu(W, base + 2u + k0);   /* k0 a multiple of 4: even */
        bd_u32 hb = (bd_u8at(W, base + 66u + (k0 >> 3)) >> (k0 & 7u)) & 15u;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            bd_u32 idx = ((i4 >> (8 * l)) & 255u) | (((hb >> l) & 1u) << 8), gr = __ldg(tab + BDT_IQ3S + idx);
            #pragma unroll
            for (int j = 0; j < 4; j++) { float v = (float)((gr >> (8 * j)) & 255u); out[4 * l + j] = (sgw >> (4 * l + j)) & 1u ? -s * v : s * v; }
        }
        return true;
    }
    if (t == 10 || t == 11) {   /* Q2_K, Q3_K: 2-bit codes (Q3_K: the hmask bit), a scale per 16 */
        bd_u32 b = e0 >> 8, e = e0 & 255u, c = e >> 7, sh = 2u * ((e >> 5) & 3u), p = e & 31u, k = e >> 4;
        bd_u32 base = b * (t == 10 ? 84u : 110u), q[4];
        bd_bytes16(W, base + (t == 10 ? 16u : 32u) + 32u * c + p, q);
        float s, m = 0.f;
        bd_u32 hm[4] = {0u, 0u, 0u, 0u};
        if (t == 10) {
            bd_u32 sc = bd_u8at(W, base + k), dm = bd_ldu(W, base + 80u);
            s = bd_h2f(dm) * (float)(sc & 15u); m = bd_h2f(dm >> 16) * (float)(sc >> 4);
        } else {
            bd_u32 l = k < 8u ? (bd_u8at(W, base + 96u + k) & 15u) : (bd_u8at(W, base + 88u + k) >> 4);
            bd_u32 h = (bd_u8at(W, base + 104u + (k & 3u)) >> (2u * (k >> 2))) & 3u;
            s = bd_f16at(W, base + 108u) * (float)((int)(l | (h << 4)) - 32);
            bd_bytes16(W, base + p, hm);
        }
        bd_u32 hs = e >> 5;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int v = (int)((q[j >> 2] >> (8 * (j & 3) + sh)) & 3u);
            if (t == 11) v -= ((hm[j >> 2] >> (8 * (j & 3) + hs)) & 1u) ? 0 : 4;
            out[j] = s * (float)v - m;
        }
        return true;
    }
    return false;
}

#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#define bd_shfl_xor(v, o) __shfl_xor((v), (o), 32)
#define bd_shfl(v, l) __shfl((v), (l), 32)
#else
#define bd_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#define bd_shfl(v, l) __shfl_sync(0xffffffffu, (v), (l), 32)
#endif

/* ---- the GEMVs: y[s, o] = sum_i x[s, i] * w[o, i] for a few rows of x ----------------------
 * A row of the matrix over lpr lanes (a power of two up to the warp, a few steps a lane:
 * bd_lpr), so a warp works on 32 / lpr rows at once; a block of 256 threads takes nr rows of
 * x (up to NR: a speculative verify's), each lane's steps against all of them, so the weights
 * are read once for the nr; at most BD_GEMV_BLOCKS blocks, the rest by a grid-stride (each
 * block prepares x once for more rows). chain_gemv_bd.comp's arrangement. */
/* a lane's step loop unrolled (COLI_BD_UNROLL at build time, default 4; 1 none): a step's loads do not wait for the
 * steps before it, whose sums still go in one at a time, in order (the same bits) */
#ifndef COLI_BD_UNROLL
#define COLI_BD_UNROLL 4
#endif
#define BD_PRAGMA_(x) _Pragma(#x)
#define BD_PRAGMA(x) BD_PRAGMA_(x)
#define BD_STEP_UNROLL BD_PRAGMA(unroll COLI_BD_UNROLL)
#define BD_GEMV_NR 4
#define BD_GEMV_BLOCKS 256

/* lanes a row: about six 32-weight steps each (an RTX PRO 4000, Q4_K 10240 x 2560 against
 * four and eight lanes: 53 -> 46 us for one row, chain_gemv_bd's measure) */
__host__ __device__ inline int bd_lpr(int I) { int steps = I / 32, l = 1; while (l < 32 && l * 6 < steps) l *= 2; return l; }
/* the integer form's shared bytes for type T and nr rows of I inputs */
__host__ __device__ inline size_t bd_gemv_i8_smem(int T, int I, int nr) { return (size_t)bd_tab_words(T) * 4 + bd_x_bytes(I, nr); }

/* GQ: x quantized once in global memory at gq (bdx_quant_k); XS: the block's rows of it copied into shared
 * memory first, so the steps read x there and not beside the weights (bd_gemv_xs).
 * GLU: a SwiGLU's gate and up in one pass, y = silu(x W^T) * (x Wu^T) for Wu of W's type and shape:
 * each sum the bits of its own GEMV, the product CC_EW_SWIGLU's (a decode step's shared expert) */
template <int T, int NR, bool GQ = false, bool XS = false, bool GLU = false>
__global__ static void __launch_bounds__(256) bd_gemv_i8_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        const bd_u32 *__restrict__ tab, int I, int O, int rowWords, int S, int nr, int lpr, const uint4 *__restrict__ gq,
        const bd_u32 *__restrict__ Wu) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    constexpr int TW = bd_tab_words(T);
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    int nb = I / 32, qr = bd_xq_row(I);
    BdX X;
    if (GQ && XS) {
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
        const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)S * nb);
        uint4 *xq = bd_sm4 + TW / 4;   /* bdx_quant's layout for nr rows (bd_gemv_i8_smem) */
        float *dx = reinterpret_cast<float *>(xq + nr * qr);
        int *xs = reinterpret_cast<int *>(dx + nr * nb);
        for (int i = (int)threadIdx.x; i < nrow * qr; i += 256) xq[i] = gq[(size_t)s0 * qr + i];
        for (int i = (int)threadIdx.x; i < nrow * nb; i += 256) dx[i] = gdx[(size_t)s0 * nb + i];
        for (int i = (int)threadIdx.x; i < nrow * 2 * nb; i += 256) xs[i] = gxs[(size_t)s0 * 2 * nb + i];
        __syncthreads();
        X = {xq, dx, xs, qr, nb};
    } else if (GQ) {   /* x quantized once for every block (bdx_quant_k): S rows, then their scales, then their sums */
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
        const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)S * nb);
        X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, gxs + (size_t)s0 * 2 * nb, qr, nb};
        __syncthreads();   /* the tables */
    } else {
        uint4 *xq = bd_sm4 + TW / 4;   /* nr rows: what the launch sized (bd_gemv_i8_smem) */
        float *dx = reinterpret_cast<float *>(xq + nr * qr);
        int *xs = reinterpret_cast<int *>(dx + nr * nb);
        bdx_quant(x + (size_t)s0 * I, nrow, I, xq, dx, xs);
        __syncthreads();
        X = {xq, dx, xs, qr, nb};
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    int stride = (int)gridDim.x * 8 * rps;
    int steps = I / 32;
    for (int o0 = ((int)blockIdx.x * 8 + warp) * rps; o0 < O; o0 += stride) {
        int o = o0 + sub;
        bool live = o < O;
        const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
        float acc[NR], au[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) { acc[r] = 0.f; au[r] = 0.f; }
        BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
        for (int q = live ? ln : steps; q < steps; q += lpr)   /* none when the row is past O */ {
                bdi_step<T, NR>(W + ro, (bd_u32)q, X, nrow, tb, acc);
                if (GLU) bdi_step<T, NR>(Wu + ro, (bd_u32)q, X, nrow, tb, au);
            }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r], u = au[r];
            for (int off = lpr / 2; off > 0; off >>= 1) { v += bd_shfl_xor(v, off); if (GLU) u += bd_shfl_xor(u, off); }
            if (ln == 0 && live) y[(size_t)(s0 + r) * O + o] = GLU ? (v / (1.f + expf(-v))) * u : v;
        }
    }
}

/* A hyper-connection read's up projection and mix for a decode step's or a verify's rows: y (S rows of H) = sum
 * over the 4 streams k of sigmoid((x W^T)[k H + d]) times hn's row at k H + d, over fc. Each product the bits
 * bd_gemv_i8_k gives its row (the same lanes and steps, x quantized in the block: the GQ forms' bits too), the mix
 * CC_EW_HC_MIX's (hcm_mix_k's: the streams in order, then the division), so the bits of the GEMV and the ew; the n
 * rows of W never written. A warp takes rps / 4 outputs d, sub-group k * (rps / 4) + dd their row k H + d. */
template <int T, int NR>
__global__ static void __launch_bounds__(256) bd_gemv_hcmix_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        const bd_u32 *__restrict__ tab, int I, int H, int rowWords, int S, int nr, int lpr, const float *__restrict__ hn, float fc) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    constexpr int TW = bd_tab_words(T);
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int nb = I / 32, qr = bd_xq_row(I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + nr * qr);
    int *xs = reinterpret_cast<int *>(dx + nr * nb);
    bdx_quant(x + (size_t)s0 * I, nrow, I, xq, dx, xs);
    __syncthreads();
    const BdX X = {xq, dx, xs, qr, nb};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr, dpw = rps / 4, k = sub / dpw, dd = sub % dpw;
    const int steps = I / 32, stride = (int)gridDim.x * 8 * dpw;
    for (int d0 = ((int)blockIdx.x * 8 + warp) * dpw; d0 < H; d0 += stride) {
        const int d = d0 + dd;
        const bool live = d < H;
        const size_t ro = (size_t)(k * H + (live ? d : H - 1)) * rowWords;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
        for (int q = live ? ln : steps; q < steps; q += lpr)   /* none when the row is past O */ bdi_step<T, NR>(W + ro, (bd_u32)q, X, nrow, tb, acc);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            float u[4];
            #pragma unroll
            for (int kk = 0; kk < 4; kk++) u[kk] = bd_shfl(v, (kk * dpw + dd) * lpr);   /* stream kk's row of this d */
            if (k == 0 && ln == 0 && live) {
                const float *hr = hn + (size_t)(s0 + r) * 4 * H + d;
                float m = 0.f;
                #pragma unroll
                for (int kk = 0; kk < 4; kk++) m += (1.f / (1.f + expf(-u[kk]))) * hr[(size_t)kk * H];
                y[(size_t)(s0 + r) * H + d] = m / fc;
            }
        }
    }
}
/* Q8_0's step q of a row from the nine words that hold its block (wv: the row's words 34 q / 4 .. + 8): bd_ldu's codes and
 * bd_f16at's scale, the same values bdi_step<8> reads word by word */
__device__ __forceinline__ void bdq8_from9(const bd_u32 *wv, bd_u32 q, int *w, float &dq) {
    const bd_u32 r2 = (q * 34u) & 2u;
    #pragma unroll
    for (int k = 0; k < 8; k++) w[k] = (int)(r2 ? wv[1 + k] : (wv[k] >> 16) | (wv[k + 1] << 16));
    dq = bd_h2f(wv[0] >> (r2 * 8u));
}
/* COLI_BD_Q8_EARLY (on): a decode step's or a verify's Q8_0 rows of the hyper-connections' GEMVs with each lane's loads
 * issued before its sums (bd_gemv_q8_hcmix_k, bd_gemv_q8_mk): bdi_step's loop left the card waiting on a few loads a
 * warp at a time (Qwen4's HC down at one warp a scheduler, 40 registers). The same steps in the same order, the same
 * bits. On an RTX PRO 4000 SFF, HC up and mix 8192 x 256: 8.6 -> 8.0 us at one row, 9.8 -> 8.6 at two, 11.0 -> 9.2 at
 * three, 12.2 -> 9.7 at four; HC down and inject 260 x 8192: 8.07 -> 7.65, 11.3 -> 8.0, 13.7 -> 10.7, 15.5 -> 11.8 */
static inline int bd_q8_early_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = std::getenv("COLI_BD_Q8_EARLY"); on = !(e && *e == '0'); }
    return on;
}
/* bd_gemv_hcmix_k<8> with each lane's steps (MS at most) loaded first, before x's quantization and its barrier, and hn's
 * four values of its output too; NW warps a block, the grid covering H in one pass */
template <int NR, int NW, int MS>
__global__ static void __launch_bounds__(NW * 32) bd_gemv_q8_hcmix_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        int I, int H, int rowWords, int S, int nr, int lpr, const float *__restrict__ hn, float fc) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int nb = I / 32, qr = bd_xq_row(I);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr, dpw = rps / 4, k = sub / dpw, dd = sub % dpw;
    const int steps = I / 32;
    const int d = ((int)blockIdx.x * NW + warp) * dpw + dd;
    const bool live = d < H;
    const bd_u32 *Wr = W + (size_t)(k * H + (live ? d : H - 1)) * rowWords;
    bd_u32 wv[MS][9];
    #pragma unroll
    for (int j = 0; j < MS; j++) {
        const int q = ln + j * lpr;
        if (live && q < steps) {
            const bd_u32 a0 = ((bd_u32)q * 34u) >> 2;
            #pragma unroll
            for (int t = 0; t < 9; t++) wv[j][t] = bd_w(Wr, a0 + (bd_u32)t);
        }
    }
    float hv[NR][4];
    #pragma unroll
    for (int r = 0; r < NR; r++)
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) hv[r][kk] = (k == 0 && ln == 0 && live && r < nrow) ? hn[(size_t)(s0 + r) * 4 * H + d + (size_t)kk * H] : 0.f;
    uint4 *xq = bd_sm4;
    float *dx = reinterpret_cast<float *>(xq + nr * qr);
    int *xs = reinterpret_cast<int *>(dx + nr * nb);
    bdx_quant(x + (size_t)s0 * I, nrow, I, xq, dx, xs);
    __syncthreads();
    const BdX X = {xq, dx, xs, qr, nb};
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    #pragma unroll
    for (int j = 0; j < MS; j++) {
        const int q = ln + j * lpr;
        if (live && q < steps) {
            int w[8]; float dq;
            bdq8_from9(wv[j], (bd_u32)q, w, dq);
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                int xw[8]; bdx_step8(X, r, (bd_u32)q, xw);
                int sa = 0;
                #pragma unroll
                for (int kq = 0; kq < 8; kq++) sa = bd_dp4a(w[kq], xw[kq], sa);
                acc[r] = bdi_upd_1(acc[r], X.dx[r * X.nb + q], dq, sa);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float v = acc[r];
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        float u[4];
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) u[kk] = bd_shfl(v, (kk * dpw + dd) * lpr);   /* stream kk's row of this d */
        if (k == 0 && ln == 0 && live) {
            float m = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 4; kk++) m += (1.f / (1.f + expf(-u[kk]))) * hv[r][kk];
            y[(size_t)(s0 + r) * H + d] = m / fc;
        }
    }
}
static inline void bd_smem_raise(const void *k, size_t sm, size_t smem_max, unsigned *raised);
/* bd_gemv_hcmix_k for S rows (up to BD_GEMV_NR a block): 1 launched, -1 not taken (lpr past 8, shared memory) */
template <int T>
static int bd_gemv_hcmix_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, int I, int H, int rowWords, int S,
                                const float *hn, float fc, size_t smem_max, cudaStream_t st) {
    int nr = S < BD_GEMV_NR ? S : BD_GEMV_NR;
    while (nr > 1 && bd_gemv_i8_smem(T, I, nr) > smem_max) nr--;
    const size_t sm = bd_gemv_i8_smem(T, I, nr);
    const int lpr = bd_lpr(I);
    if (sm > smem_max || lpr > 8) return -1;
    const int dpw = 32 / lpr / 4;
    if (T == 8 && bd_q8_early_on() && (I / 32 + lpr - 1) / lpr <= 4) {   /* one row: eight warps a block; a verify's rows: four
                                                                           * warps, every row in the block (a block a row: 3 rows 12.1 us) */
        const int nw = nr > 1 ? 4 : 8, bq = (H + nw * dpw - 1) / (nw * dpw);
        const dim3 gq((unsigned)bq, (unsigned)((S + nr - 1) / nr));
#define BD_HQ(NR_, NW_) do { static unsigned raised; bd_smem_raise((const void *)bd_gemv_q8_hcmix_k<NR_, NW_, 4>, sm, smem_max, &raised); \
        coli_launch(bd_gemv_q8_hcmix_k<NR_, NW_, 4>, gq, NW_ * 32, sm, st, y, x, W, I, H, rowWords, S, nr, lpr, hn, fc); } while (0)
        if (nr > 1) BD_HQ(BD_GEMV_NR, 4); else BD_HQ(1, 8);
#undef BD_HQ
        return 1;
    }
    int bx = (H + 8 * dpw - 1) / (8 * dpw);
    if (bx > BD_GEMV_BLOCKS) bx = BD_GEMV_BLOCKS;
    const dim3 g((unsigned)bx, (unsigned)((S + nr - 1) / nr));
    if (nr > 1) {
        static unsigned raised;
        bd_smem_raise((const void *)bd_gemv_hcmix_k<T, BD_GEMV_NR>, sm, smem_max, &raised);
        coli_launch(bd_gemv_hcmix_k<T, BD_GEMV_NR>, g, 256, sm, st, y, x, W, tab, I, H, rowWords, S, nr, lpr, hn, fc);
    } else {
        static unsigned raised;
        bd_smem_raise((const void *)bd_gemv_hcmix_k<T, 1>, sm, smem_max, &raised);
        coli_launch(bd_gemv_hcmix_k<T, 1>, g, 256, sm, st, y, x, W, tab, I, H, rowWords, S, 1, lpr, hn, fc);
    }
    return 1;
}

/* ---- the integer steps on the tensor cores: bd_mmg_k --------------------------------------
 * y = x W^T for a verify's rows or several conversations' decode rows (4 to 8 of them) with the
 * weights read once for all of them, and each row the bits the GEMV gives it alone (bd_gemv_i8_k).
 * A step (bdi_step's: 32 weights of a row) is a mma.sync of 16 outputs by 8 rows of x, int8, so its
 * integer dots are exact, and its float sum goes in with bdi_step's helpers (bdi_upd_*). The GEMV's
 * lane l of a row adds the steps l, l + lpr, l + 2 lpr ... (bd_lpr) and its lanes' sums add by the
 * butterfly; here the steps of class l (q mod lpr) go to accumulator l in the same order, and the
 * classes' sums add by the same tree. sm_80 and later; the types of bd_mmq_has. */
__host__ __device__ constexpr bool bd_mmq_has(int t) {
    return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 19 || t == 20 ||
           t == 21 || t == 22 || t == 23;
}
/* the types whose step bd_mmq_a decodes with its own scales (a grid's, or two runs' of 16): no staged
 * scales handed round the quad; two sums of 16 a step (bd_mma16 twice) for the two-scale ones */
__host__ __device__ constexpr bool bd_mq_own(int t) { return t == 10 || t == 11 || (t >= 16 && t <= 19) || t == 21 || t == 22; }
/* the one-scale grid types whose grid entry spans 8 weights (IQ2_XXS, IQ3_XXS): in bd_mmg_k thread t
 * of a quad takes the step's weights 8t .. 8t + 7 (A0 the first 4, A1 the rest) and x's words 2t and
 * 2t + 1 for them, one entry and one ksigns read where the k order of the fragments took two halves
 * of two. The step's integer dot is a sum of the same products, exact in any order. */
__host__ __device__ constexpr bool bd_mq_perm(int t) { return t == 16 || t == 18; }
__host__ __device__ constexpr bool bd_mq_two(int t) { return t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 17 || t == 19 || t == 22; }
__device__ __forceinline__ void bd_mma16(int *c, bd_u32 a0, bd_u32 a1, bd_u32 b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c; (void)a0; (void)a1; (void)b0;
#endif
}
__device__ __forceinline__ void bd_mma32(int *c, bd_u32 a0, bd_u32 a1, bd_u32 a2, bd_u32 a3, bd_u32 b0, bd_u32 b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
/* One step's A fragments for the output rows Wa (fragment row g) and Wb (g + 8): word t of its two
 * runs of 16 codes (A0: the first 16 of the step's dot, A1: the rest) and the rows' scales (pa,
 * pb: Q4/5_K sl ml sh mh, Q6_K c0 c1, one scale dq); the x side: the code chunks kx0 kx1, the
 * groups of 16 gx0 gx1, the blocks of 32 dx0 dx1 */
struct BdMqStep { bd_u32 A0a, A0b, A1a, A1b; float pa[4], pb[4]; };
/* the words of a row the decode reads: from global memory (__ldg), or (SM) from the stage bd_mmg_k
 * copied into shared memory, addressed as the row's (the copy's offsets are the row's) */
template <bool SM> __device__ __forceinline__ bd_u32 bdm_w(const bd_u32 *W, bd_u32 i) { if (SM) return W[i]; return __ldg(W + i); }
template <bool SM> __device__ __forceinline__ uint4 bdm_w4(const bd_u32 *W, bd_u32 i) {
    if (SM) return reinterpret_cast<const uint4 *>(W)[i];
    return __ldg(reinterpret_cast<const uint4 *>(W) + i);
}
template <bool SM> __device__ __forceinline__ bd_u32 bdm_ldu(const bd_u32 *W, bd_u32 b) {
    bd_u32 a = b >> 2;
    return (b & 2u) == 0u ? bdm_w<SM>(W, a) : (bdm_w<SM>(W, a) >> 16) | (bdm_w<SM>(W, a + 1u) << 16);
}
template <bool SM> __device__ __forceinline__ float bdm_f16at(const bd_u32 *W, bd_u32 b) { return bd_h2f(bdm_w<SM>(W, b >> 2) >> ((b & 2u) * 8u)); }
template <bool SM> __device__ __forceinline__ bd_u32 bdm_u8at(const bd_u32 *W, bd_u32 b) { return (bdm_w<SM>(W, b >> 2) >> ((b & 3u) * 8u)) & 0xffu; }
template <bool SM> __device__ __forceinline__ bd_u32 bdm_u16at(const bd_u32 *W, bd_u32 b) { return (bdm_w<SM>(W, b >> 2) >> ((b & 2u) * 8u)) & 0xffffu; }
/* IQ1_S's weights as bd_mmg_k dots them: 8 times the grid's value plus the delta's sign, so the integer
 * dot is bdi_step's 8 (grid . x) + sign (sum of x) */
/* four bytes added byte by byte, no carry between them (written out: HIP has no byte-wise add) */
__device__ __forceinline__ bd_u32 bd_add4(bd_u32 a, bd_u32 b) { return ((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u); }
__device__ __forceinline__ bd_u32 bdm_iq1(bd_u32 g, int sg) {
    /* the grid's bytes are -1, 0 or 1: each times 8 in its byte (no carry past it), then the sign added byte by byte */
    return bd_add4((g & 0x1F1F1F1Fu) << 3, sg > 0 ? 0x01010101u : 0xFFFFFFFFu);
}
/* the A words (weights 4t .. 4t + 3 and 16 + 4t ..) and scales of one row for the grid and K types
 * (bd_mq_own): the decode of bdi_step for those 8 weights, the scales its expressions. base: the
 * super-block's first byte in W, jj: the step in it (bd_mmg_k's are known when it compiles) */
template <int T, bool SM>
__device__ __forceinline__ void bd_mmq_own(const bd_u32 *__restrict__ W, bd_u32 base, int jj, int t, const BdTabs &tb, bd_u32 &A0, bd_u32 &A1, float *p) {
    const bd_u32 ib = (bd_u32)jj, l0 = (bd_u32)t >> 1, h = (bd_u32)t & 1u;
    if (T == 16) {   /* IQ2_XXS: the grid entry t, weights 8t .. 8t + 7 (bd_mq_perm) */
        const bd_u32 i0 = bdm_ldu<SM>(W, base + 2u + 8u * ib), i1 = bdm_ldu<SM>(W, base + 6u + 8u * ib), u = (bd_u32)t;
        const bd_u32 idx = __byte_perm(i0, 0u, 0x4440u | u);
        const uint2 gw = *reinterpret_cast<const uint2 *>(tb.grid + 2u * idx), m = *reinterpret_cast<const uint2 *>(tb.ksm + 2u * ((i1 >> (7u * u)) & 127u));
        A0 = (gw.x ^ m.x) + (m.x & 0x01010101u); A1 = (gw.y ^ m.y) + (m.y & 0x01010101u);   /* bdi_neg's */
        (void)l0; (void)h;
        p[0] = bdm_f16at<SM>(W, base) * (0.5f + (float)(i1 >> 28)) * 0.25f;
    } else if (T == 17) {   /* IQ2_XS */
        const bd_u32 i0 = bdm_ldu<SM>(W, base + 2u + 8u * ib), i1 = bdm_ldu<SM>(W, base + 6u + 8u * ib);
        const bd_u32 scb = bdm_u8at<SM>(W, base + 66u + ib), *gr = tb.grid;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const bd_u32 l = l0 + 2u * (bd_u32)r, e = ((l < 2u ? i0 : i1) >> (16u * (l & 1u))) & 0xFFFFu, m = tb.ksm[2u * (e >> 9) + h];
            const bd_u32 v = (gr[2u * (e & 511u) + h] ^ m) + (m & 0x01010101u);   /* bdi_neg's */
            if (r) A1 = v; else A0 = v;
        }
        const float d = bdm_f16at<SM>(W, base), sc0 = (float)(scb & 15u), sc1 = (float)(scb >> 4);
        p[0] = d * (0.5f + sc0) * 0.25f; p[1] = d * (0.5f + sc1) * 0.25f;
    } else if (T == 22) {   /* IQ2_S */
        const bd_u32 ix = bdm_ldu<SM>(W, base + 2u + 4u * ib), sg = bdm_ldu<SM>(W, base + 34u + 4u * ib);
        const bd_u32 hb = bdm_u8at<SM>(W, base + 66u + ib), scb = bdm_u8at<SM>(W, base + 74u + ib), *gr = tb.grid;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const bd_u32 l = l0 + 2u * (bd_u32)r, idx = ((ix >> (8u * l)) & 255u) | (((hb >> (2u * l)) & 3u) << 8), s8 = sg >> (8u * l);
            const bd_u32 v = bdi_neg(gr[2u * idx + h], s8 >> (4u * h));
            if (r) A1 = v; else A0 = v;
        }
        const float d = bdm_f16at<SM>(W, base), sc0 = (float)(scb & 15u), sc1 = (float)(scb >> 4);
        p[0] = d * (0.5f + sc0) * 0.25f; p[1] = d * (0.5f + sc1) * 0.25f;
    } else if (T == 18) {   /* IQ3_XXS: a grid row of 4 a word; the sign group t, weights 8t .. 8t + 7 (bd_mq_perm) */
        const bd_u32 g0 = bdm_ldu<SM>(W, base + 2u + 8u * ib), g1 = bdm_ldu<SM>(W, base + 6u + 8u * ib);
        const bd_u32 a = bdm_ldu<SM>(W, base + 66u + 4u * ib), *gr = tb.grid, u = (bd_u32)t;
        const bd_u32 gw = u < 2u ? g0 : g1, sh = 16u * (u & 1u);
        const uint2 m = *reinterpret_cast<const uint2 *>(tb.ksm + 2u * ((a >> (7u * u)) & 127u));
        const bd_u32 v0 = gr[(gw >> sh) & 255u], v1 = gr[(gw >> (sh + 8u)) & 255u];
        A0 = (v0 ^ m.x) + (m.x & 0x01010101u); A1 = (v1 ^ m.y) + (m.y & 0x01010101u);   /* bdi_neg's */
        p[0] = bdm_f16at<SM>(W, base) * (0.5f + (float)(a >> 28)) * 0.5f;
    } else if (T == 21) {   /* IQ3_S: weights 4l .. 4l + 3 a grid row */
        const bd_u32 i0 = bdm_ldu<SM>(W, base + 2u + 8u * ib), i1 = bdm_ldu<SM>(W, base + 6u + 8u * ib);
        const bd_u32 hb = bdm_u8at<SM>(W, base + 66u + ib), sg = bdm_ldu<SM>(W, base + 74u + 4u * ib), *gr = tb.grid;
        const bd_u32 sc = (bdm_u8at<SM>(W, base + 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const bd_u32 l = (bd_u32)t + 4u * (bd_u32)r, idx = (((l < 4u ? i0 : i1) >> (8u * (l & 3u))) & 255u) | (((hb >> l) & 1u) << 8);
            const bd_u32 v = bdi_neg(gr[idx], sg >> (4u * l));
            if (r) A1 = v; else A0 = v;
        }
        p[0] = bdm_f16at<SM>(W, base) * (float)(1u + 2u * sc);
    } else if (T == 19) {   /* IQ1_S: 8 grid + the delta's sign (bdm_iq1) */
        const bd_u32 qs = bdm_ldu<SM>(W, base + 2u + 4u * ib), qh = bdm_u16at<SM>(W, base + 34u + 2u * ib);
        const int sg = (qh & 0x8000u) != 0u ? -1 : 1;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const bd_u32 l = l0 + 2u * (bd_u32)r, idx = ((qs >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8);
            const bd_u32 v = bdm_iq1(tb.grid[2u * idx + h], sg);
            if (r) A1 = v; else A0 = v;
        }
        p[0] = p[1] = bdm_f16at<SM>(W, base) * (float)(2u * ((qh >> 12) & 7u) + 1u) * 0.125f;
    } else if (T == 11) {   /* Q3_K: codes 0..7 less 4 (bdi_step's dot less 4 times the sum of x) */
        const bd_u32 s = ib, sh = 2u * (s & 3u), qa = base + 32u + 32u * (s >> 2);
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const bd_u32 k = (bd_u32)t + 4u * (bd_u32)r;
            const bd_u32 v = ((bdm_ldu<SM>(W, qa + 4u * k) >> sh) & 0x03030303u) | (((bdm_ldu<SM>(W, base + 4u * k) >> s) & 0x01010101u) << 2);
            if (r) A1 = bd_add4(v, 0xFCFCFCFCu); else A0 = bd_add4(v, 0xFCFCFCFCu);
        }
        const float d = bdm_f16at<SM>(W, base + 108u);
        #pragma unroll
        for (int hh2 = 0; hh2 < 2; hh2++) {
            const bd_u32 k = 2u * s + (bd_u32)hh2;
            const bd_u32 l = k < 8u ? (bdm_u8at<SM>(W, base + 96u + k) & 15u) : (bdm_u8at<SM>(W, base + 88u + k) >> 4);
            const bd_u32 hh = (bdm_u8at<SM>(W, base + 104u + (k & 3u)) >> (2u * (k >> 2))) & 3u;
            p[hh2] = d * (float)((int)(l | (hh << 4)) - 32);
        }
    } else if (T == 10) {   /* Q2_K: codes 0..3, a scale and a min per 16 */
        const bd_u32 s = ib, sh = 2u * (s & 3u), qa = base + 16u + 32u * (s >> 2);
        A0 = (bdm_ldu<SM>(W, qa + 4u * (bd_u32)t) >> sh) & 0x03030303u;
        A1 = (bdm_ldu<SM>(W, qa + 4u * ((bd_u32)t + 4u)) >> sh) & 0x03030303u;
        const bd_u32 s0 = bdm_u8at<SM>(W, base + 2u * s), s1 = bdm_u8at<SM>(W, base + 2u * s + 1u), dmw = bdm_ldu<SM>(W, base + 80u);
        const float dmx = bd_h2f(dmw), dmy = bd_h2f(dmw >> 16);
        p[0] = dmx * (float)(s0 & 15u); p[1] = dmy * (float)(s0 >> 4); p[2] = dmx * (float)(s1 & 15u); p[3] = dmy * (float)(s1 >> 4);
    }
}
template <int T, bool SM = false, bool SC = true>
__device__ __forceinline__ void bd_mmq_a(const bd_u32 *__restrict__ Wa, const bd_u32 *__restrict__ Wb, bd_u32 base, int jj, int t, BdMqStep &st) {
    if (T == 12 || T == 13) {
        const bd_u32 c = ((bd_u32)jj >> 1) & 3u, h = (bd_u32)jj & 1u;
        if (SC) {
            const uint4 ha = bdm_w4<SM>(Wa, base >> 4), hb = bdm_w4<SM>(Wb, base >> 4);
            {
                const float dmx = bd_h2f(ha.x), dmy = bd_h2f(ha.x >> 16);
                const uint2 lo = bdi_k4sm(ha, 2u * c), hi = bdi_k4sm(ha, 2u * c + 1u);
                st.pa[0] = dmx * (float)lo.x; st.pa[1] = dmy * (float)lo.y; st.pa[2] = dmx * (float)hi.x; st.pa[3] = dmy * (float)hi.y;
            }
            {
                const float dmx = bd_h2f(hb.x), dmy = bd_h2f(hb.x >> 16);
                const uint2 lo = bdi_k4sm(hb, 2u * c), hi = bdi_k4sm(hb, 2u * c + 1u);
                st.pb[0] = dmx * (float)lo.x; st.pb[1] = dmy * (float)lo.y; st.pb[2] = dmx * (float)hi.x; st.pb[3] = dmy * (float)hi.y;
            }
        }
        const bd_u32 qo = ((base + (T == 12 ? 16u : 48u) + 32u * c + 16u * h) >> 2) + (bd_u32)t;
        const bd_u32 wa = bdm_w<SM>(Wa, qo), wb = bdm_w<SM>(Wb, qo);
        st.A0a = wa & 0x0F0F0F0Fu; st.A1a = (wa >> 4) & 0x0F0F0F0Fu; st.A0b = wb & 0x0F0F0F0Fu; st.A1b = (wb >> 4) & 0x0F0F0F0Fu;
        if (T == 13) {
            const bd_u32 ho = ((base + 16u + 16u * h) >> 2) + (bd_u32)t, xa = bdm_w<SM>(Wa, ho) >> (2u * c), xb = bdm_w<SM>(Wb, ho) >> (2u * c);
            st.A0a |= (xa & 0x01010101u) << 4; st.A1a |= ((xa >> 1) & 0x01010101u) << 4;
            st.A0b |= (xb & 0x01010101u) << 4; st.A1b |= ((xb >> 1) & 0x01010101u) << 4;
        }
    } else if (T == 14) {
        const bd_u32 j = (bd_u32)jj, n = j >> 2, m = j & 3u;
        const bd_u32 qlo = base + 64u * n + 32u * (m & 1u), qhi = base + 128u + 32u * n, sh = (m >> 1) * 4u, hs = 2u * m;
        if (SC) {
            const bd_u32 sa = bdm_ldu<SM>(Wa, base + 192u + 8u * n + 2u * m), sb = bdm_ldu<SM>(Wb, base + 192u + 8u * n + 2u * m);
            const float da = bdm_f16at<SM>(Wa, base + 208u), db = bdm_f16at<SM>(Wb, base + 208u);
            st.pa[0] = da * bd_sbyte(sa, 0); st.pa[1] = da * bd_sbyte(sa, 1); st.pb[0] = db * bd_sbyte(sb, 0); st.pb[1] = db * bd_sbyte(sb, 1);
        }
        const bd_u32 k0 = 4u * (bd_u32)t, k1 = 4u * ((bd_u32)t + 4u);
        st.A0a = ((bdm_ldu<SM>(Wa, qlo + k0) >> sh) & 0x0F0F0F0Fu) | (((bdm_ldu<SM>(Wa, qhi + k0) >> hs) & 0x03030303u) << 4);
        st.A1a = ((bdm_ldu<SM>(Wa, qlo + k1) >> sh) & 0x0F0F0F0Fu) | (((bdm_ldu<SM>(Wa, qhi + k1) >> hs) & 0x03030303u) << 4);
        st.A0b = ((bdm_ldu<SM>(Wb, qlo + k0) >> sh) & 0x0F0F0F0Fu) | (((bdm_ldu<SM>(Wb, qhi + k0) >> hs) & 0x03030303u) << 4);
        st.A1b = ((bdm_ldu<SM>(Wb, qlo + k1) >> sh) & 0x0F0F0F0Fu) | (((bdm_ldu<SM>(Wb, qhi + k1) >> hs) & 0x03030303u) << 4);
    } else if (T == 8) {
        base += (bd_u32)jj * 34u;
        if (SC) { st.pa[0] = bdm_f16at<SM>(Wa, base); st.pb[0] = bdm_f16at<SM>(Wb, base); }
        st.A0a = bdm_ldu<SM>(Wa, base + 2u + 4u * (bd_u32)t); st.A1a = bdm_ldu<SM>(Wa, base + 18u + 4u * (bd_u32)t);
        st.A0b = bdm_ldu<SM>(Wb, base + 2u + 4u * (bd_u32)t); st.A1b = bdm_ldu<SM>(Wb, base + 18u + 4u * (bd_u32)t);
    } else {   /* 20 IQ4_NL, 23 IQ4_XS: kvalues of the nibbles, A0 the low ones (weights 0..15), A1 the high */
        bd_u32 wa, wb;
        if (T == 20) {
            base += (bd_u32)jj * 18u;
            if (SC) { st.pa[0] = bdm_f16at<SM>(Wa, base); st.pb[0] = bdm_f16at<SM>(Wb, base); }
            wa = bdm_ldu<SM>(Wa, base + 2u + 4u * (bd_u32)t); wb = bdm_ldu<SM>(Wb, base + 2u + 4u * (bd_u32)t);
        } else {
            const bd_u32 ib = (bd_u32)jj;
            if (SC) {
                const bd_u32 w0a = bdm_w<SM>(Wa, base >> 2), w2a = bdm_w<SM>(Wa, (base >> 2) + 1u), w0b = bdm_w<SM>(Wb, base >> 2), w2b = bdm_w<SM>(Wb, (base >> 2) + 1u);
                const bd_u32 lsa = ((w2a >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((w0a >> (16u + 2u * ib)) & 3u) << 4);
                const bd_u32 lsb = ((w2b >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((w0b >> (16u + 2u * ib)) & 3u) << 4);
                st.pa[0] = bd_h2f(w0a) * (float)((int)lsa - 32); st.pb[0] = bd_h2f(w0b) * (float)((int)lsb - 32);
            }
            const bd_u32 qa = ((base + 8u + 16u * ib) >> 2) + (bd_u32)t;
            wa = bdm_w<SM>(Wa, qa); wb = bdm_w<SM>(Wb, qa);
        }
        st.A0a = (bd_u32)bdi_kv4(wa, 0); st.A1a = (bd_u32)bdi_kv4(wa, 4); st.A0b = (bd_u32)bdi_kv4(wb, 0); st.A1b = (bd_u32)bdi_kv4(wb, 4);
    }
}
/* A stage: 256 weights of a row (a super-block, or eight blocks of 32), copied to shared memory by
 * cp.async in granules of G bytes (16 where the rows and the stages keep 16-byte alignment, else 4)
 * from the stage's first byte rounded down to G; a staged row's words (bd_mq_rw: a multiple of 8
 * plus 4, so the 8 rows a fragment reads fall in 8 distinct groups of 4 banks) */
__host__ __device__ constexpr int bd_mq_sb(int T) {
    return T == 12 ? 144 : T == 13 ? 176 : T == 14 ? 210 : T == 8 ? 272 : T == 23 ? 136 : T == 10 ? 84 : T == 11 ? 110 : T == 16 ? 66 :
           T == 17 ? 74 : T == 18 ? 98 : T == 19 ? 50 : T == 21 ? 110 : T == 22 ? 82 : 144;
}
__host__ __device__ constexpr int bd_mq_rw4(int w) { return w % 8 == 4 ? w : (w + 3) / 8 * 8 + 4; }   /* w words, up to 8 k + 4 */
/* granules a staged row: a stage of whole granules starts on one (SB a multiple of G), else (Q6_K's 210
 * bytes in granules of 4) it starts at most 2 bytes past one */
__host__ __device__ constexpr int bd_mq_ch(int T, int G) { return bd_mq_sb(T) % G == 0 ? bd_mq_sb(T) / G : (bd_mq_sb(T) + 2 + G - 1) / G; }
__host__ __device__ constexpr int bd_mq_rw(int T, int G) { return bd_mq_rw4(bd_mq_ch(T, G) * G / 4); }
__device__ __forceinline__ void bd_cp_async(void *dst, const void *src, int G) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    if (G == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    else if (G == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(src));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
#else
    (void)dst; (void)src; (void)G;
#endif
}
__device__ __forceinline__ void bd_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void bd_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
/* A staged row's scales for its stage, as bd_mmq_a computes them (the same operations, the same
 * bits), into sc[16]: Q4/5_K group j's d sc and dmin m at 2j, 2j + 1 (j of the super-block's 8);
 * Q6_K the 16 d sc; IQ4_XS the 8 d (ls - 32); Q8_0 and IQ4_NL the 8 blocks' d. i: the item
 * (0 .. 15) this thread computes */
template <int T>
__device__ __forceinline__ float bd_mq_scale(const bd_u32 *__restrict__ Wr, bd_u32 base, int i) {
    if (T == 12 || T == 13) {
        const uint4 hd = bdm_w4<true>(Wr, base >> 4);
        const uint2 v = bdi_k4sm(hd, (bd_u32)(i >> 1));
        return (i & 1) ? bd_h2f(hd.x >> 16) * (float)v.y : bd_h2f(hd.x) * (float)v.x;
    } else if (T == 14) {
        const float d = bdm_f16at<true>(Wr, base + 208u);
        return d * bd_sbyte(bdm_ldu<true>(Wr, base + 192u + (bd_u32)(i & ~1)), i & 1);
    } else if (T == 23) {
        if (i >= 8) return 0.f;
        const bd_u32 ib = (bd_u32)i, w0 = bdm_w<true>(Wr, base >> 2), w2 = bdm_w<true>(Wr, (base >> 2) + 1u);
        const bd_u32 ls = ((w2 >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4);
        return bd_h2f(w0) * (float)((int)ls - 32);
    } else {
        if (i >= 8) return 0.f;
        return bdm_f16at<true>(Wr, base + (bd_u32)i * (T == 8 ? 34u : 18u));
    }
}
/* One super-block of a warp's in bd_mmg_k: its x side first (each step's B words, the C rows' block
 * scales and group sums in vector loads, so the loads overlap and the steps find them), the K types'
 * scales into the warp's table sct (thread t: groups 2t and 2t + 1 of rows g and g + 8; the steps read
 * them back, the shuffles they took were 8 a step), then its 8 steps. MIS: the bytes of the stage
 * before the super-block's first (0, or 2 for a super-block of a size the stage's granule does not
 * divide), so that the decode's offsets are known when it compiles. A column past the rows of x reads
 * the last row's and is never stored: the steps have no branch. */
template <int T, int NT, int MIS>
__device__ __forceinline__ void bd_mmg_sb(const bd_u32 *__restrict__ Wa, const bd_u32 *__restrict__ Wb, const BdTabs &tb, int t, int sb,
                                          const bd_u32 *(&xb)[NT], const float *(&xd)[NT][2], const int *(&xsum)[NT][2],
                                          float *__restrict__ sct, float (&acc)[8][NT][4]) {
    constexpr bool K45 = T == 12 || T == 13, XS = T == 10 || T == 12 || T == 13 || T == 14, XF = T == 10 || K45;
    const int lane = (int)threadIdx.x & 31, g = lane >> 2, quad = lane & ~3;
    float sv[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const bd_u32 *Wr = r ? Wb : Wa;
        if (bd_mq_own(T)) { (void)Wr; }   /* bd_mmq_own's, a step at a time */
        else if (K45) {
            const uint4 hd = bdm_w4<true>(Wr, (bd_u32)MIS >> 4);
            const float d = bd_h2f(hd.x), dm = bd_h2f(hd.x >> 16);
            const uint2 v0 = bdi_k4sm(hd, 2u * (bd_u32)t), v1 = bdi_k4sm(hd, 2u * (bd_u32)t + 1u);
            *reinterpret_cast<float4 *>(sct + (g + 8 * r) * 16 + 4 * t) = make_float4(d * (float)v0.x, dm * (float)v0.y, d * (float)v1.x, dm * (float)v1.y);
        } else if (T == 14) {
            #pragma unroll
            for (int i = 0; i < 4; i++) sv[r][i] = bd_mq_scale<T>(Wr, (bd_u32)MIS, 4 * t + i);
        } else {
            sv[r][0] = bd_mq_scale<T>(Wr, (bd_u32)MIS, 2 * t); sv[r][1] = bd_mq_scale<T>(Wr, (bd_u32)MIS, 2 * t + 1);
        }
    }
    if (K45) __syncwarp();
    /* the x side: step jj's B words (the 16-code chunks i0 and i1 of the super-block: bd_x4 puts them at
     * 18 sb + bd_x4(i)), the rows' 8 block scales and (XS) 16 group sums */
    bd_u32 pb0[8][NT], pb1[8][NT];
    float xdv[NT][2][8], xsf[XF ? NT : 1][2][XF ? 16 : 1];
    int xsi[XS && !XF ? NT : 1][2][XS && !XF ? 16 : 1];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        const bd_u32 *xbs = xb[n] + 72 * sb;
        #pragma unroll
        for (int jj = 0; jj < 8; jj++) {
            if (bd_mq_perm(T)) {   /* words 2t and 2t + 1 of the step (xb: the row's + 4 (t / 2) + 2 (t % 2)) */
                const uint2 v = __ldg(reinterpret_cast<const uint2 *>(xbs + 4 * bd_x4(2 * jj)));
                pb0[jj][n] = v.x; pb1[jj][n] = v.y;
                continue;
            }
            const int i0 = K45 ? ((jj >> 1) & 3) * 4 + (jj & 1) : 2 * jj, i1 = K45 ? i0 + 2 : i0 + 1;
            pb0[jj][n] = __ldg(xbs + 4 * bd_x4(i0)); pb1[jj][n] = __ldg(xbs + 4 * bd_x4(i1));
        }
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const float4 *dp = reinterpret_cast<const float4 *>(xd[n][j] + 8 * sb);
            const float4 d0 = __ldg(dp), d1 = __ldg(dp + 1);
            xdv[n][j][0] = d0.x; xdv[n][j][1] = d0.y; xdv[n][j][2] = d0.z; xdv[n][j][3] = d0.w;
            xdv[n][j][4] = d1.x; xdv[n][j][5] = d1.y; xdv[n][j][6] = d1.z; xdv[n][j][7] = d1.w;
            if (XS) {
                const int4 *sp = reinterpret_cast<const int4 *>(xsum[n][j] + 16 * sb);
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    const int4 q4 = __ldg(sp + v);
                    if (XF) {   /* exact: a sum of 16 codes */
                        xsf[XF ? n : 0][j][XF ? 4 * v : 0] = (float)q4.x; xsf[XF ? n : 0][j][XF ? 4 * v + 1 : 0] = (float)q4.y;
                        xsf[XF ? n : 0][j][XF ? 4 * v + 2 : 0] = (float)q4.z; xsf[XF ? n : 0][j][XF ? 4 * v + 3 : 0] = (float)q4.w;
                    } else {
                        xsi[XF ? 0 : n][j][XF ? 0 : 4 * v] = q4.x; xsi[XF ? 0 : n][j][XF ? 0 : 4 * v + 1] = q4.y;
                        xsi[XF ? 0 : n][j][XF ? 0 : 4 * v + 2] = q4.z; xsi[XF ? 0 : n][j][XF ? 0 : 4 * v + 3] = q4.w;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int jj = 0; jj < 8; jj++) {
        BdMqStep st;
        if (bd_mq_own(T)) {
            bd_mmq_own<T, true>(Wa, (bd_u32)MIS, jj, t, tb, st.A0a, st.A1a, st.pa); bd_mmq_own<T, true>(Wb, (bd_u32)MIS, jj, t, tb, st.A0b, st.A1b, st.pb);
        } else bd_mmq_a<T, true, false>(Wa, Wb, (bd_u32)MIS, jj, t, st);
        const int c = (jj >> 1) & 3;
        if (bd_mq_own(T)) {}
        else if (K45) {   /* groups 2c and 2c + 1 */
            const float4 a = *reinterpret_cast<const float4 *>(sct + g * 16 + 4 * c), b = *reinterpret_cast<const float4 *>(sct + (g + 8) * 16 + 4 * c);
            st.pa[0] = a.x; st.pa[1] = a.y; st.pa[2] = a.z; st.pa[3] = a.w; st.pb[0] = b.x; st.pb[1] = b.y; st.pb[2] = b.z; st.pb[3] = b.w;
        } else if (T == 14) {   /* items i and i + 1, i = 8 (jj / 4) + 2 (jj % 4): thread i / 4's, at i % 4 */
            const int i = 8 * (jj >> 2) + 2 * (jj & 3), src = quad | (i >> 2), kk = i & 3;
            st.pa[0] = bd_shfl(sv[0][kk], src); st.pa[1] = bd_shfl(sv[0][kk + 1], src);
            st.pb[0] = bd_shfl(sv[1][kk], src); st.pb[1] = bd_shfl(sv[1][kk + 1], src);
        } else {   /* item jj: thread jj / 2's, at jj % 2 */
            const int src = quad | (jj >> 1), kk = jj & 1;
            st.pa[0] = bd_shfl(sv[0][kk], src); st.pb[0] = bd_shfl(sv[1][kk], src);
        }
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const bd_u32 b0 = pb0[jj][n], b1 = pb1[jj][n];
            int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            if (bd_mq_two(T)) { bd_mma16(c0, st.A0a, st.A0b, b0); bd_mma16(c1, st.A1a, st.A1b, b1); }
            else bd_mma32(c0, st.A0a, st.A0b, st.A1a, st.A1b, b0, b1);
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                if (K45) {   /* blocks 2c and 2c + 1, groups 4c + h and 4c + h + 2 */
                    const float dl = xdv[n][j][2 * c], dh = xdv[n][j][2 * c + 1];
                    const float xl = xsf[XF ? n : 0][j][XF ? 4 * c + (jj & 1) : 0], xh = xsf[XF ? n : 0][j][XF ? 4 * c + (jj & 1) + 2 : 0];
                    acc[jj][n][j] = bdi_upd_k45f(acc[jj][n][j], dl, dh, st.pa[0], st.pa[1], st.pa[2], st.pa[3], c0[j], c1[j], xl, xh);
                    acc[jj][n][2 + j] = bdi_upd_k45f(acc[jj][n][2 + j], dl, dh, st.pb[0], st.pb[1], st.pb[2], st.pb[3], c0[2 + j], c1[2 + j], xl, xh);
                } else if (T == 14) {
                    const float dl = xdv[n][j][jj];
                    const int xl = 32 * xsi[XF ? 0 : n][j][XF ? 0 : 2 * jj], xh = 32 * xsi[XF ? 0 : n][j][XF ? 0 : 2 * jj + 1];
                    acc[jj][n][j] = bdi_upd_2(acc[jj][n][j], dl, st.pa[0], st.pa[1], c0[j] - xl, c1[j] - xh);
                    acc[jj][n][2 + j] = bdi_upd_2(acc[jj][n][2 + j], dl, st.pb[0], st.pb[1], c0[2 + j] - xl, c1[2 + j] - xh);
                } else if (T == 10) {   /* Q2_K: bdi_step's, the scale and min of each 16 */
                    const float dl = xdv[n][j][jj];
                    const float xl = xsf[XF ? n : 0][j][XF ? 2 * jj : 0], xh = xsf[XF ? n : 0][j][XF ? 2 * jj + 1 : 0];
                    acc[jj][n][j] = bdi_upd_k45f(acc[jj][n][j], dl, dl, st.pa[0], st.pa[1], st.pa[2], st.pa[3], c0[j], c1[j], xl, xh);
                    acc[jj][n][2 + j] = bdi_upd_k45f(acc[jj][n][2 + j], dl, dl, st.pb[0], st.pb[1], st.pb[2], st.pb[3], c0[2 + j], c1[2 + j], xl, xh);
                } else if (bd_mq_two(T)) {   /* Q3_K, IQ2_XS, IQ2_S, IQ1_S: a scale each 16 */
                    const float dl = xdv[n][j][jj];
                    acc[jj][n][j] = bdi_upd_2(acc[jj][n][j], dl, st.pa[0], st.pa[1], c0[j], c1[j]);
                    acc[jj][n][2 + j] = bdi_upd_2(acc[jj][n][2 + j], dl, st.pb[0], st.pb[1], c0[2 + j], c1[2 + j]);
                } else {
                    const float dl = xdv[n][j][jj];
                    acc[jj][n][j] = bdi_upd_1(acc[jj][n][j], dl, st.pa[0], c0[j]);
                    acc[jj][n][2 + j] = bdi_upd_1(acc[jj][n][2 + j], dl, st.pb[0], c0[2 + j]);
                }
            }
        }
    }
}
/* A block: 16 outputs, NG = lpr / 8 warps. A super-block holds 8 consecutive steps, so classes
 * 8 (sb mod NG) .. + 7 of lpr = 8 NG: warp w takes the super-blocks w, w + NG, ... in order, its 8
 * classes' sums in acc[j], each class's steps in the GEMV's order. Its stages go through its own
 * shared memory twice buffered (cp.async by its lanes, a warp's barrier). Then the classes' sums
 * meet in shared memory and each (row, output) adds them as the GEMV's butterfly does at lane 0:
 * v[l] + v[l + off] for off = lpr / 2 .. 1. x in bdx_quant_k's global form at gq (S rows, up to 8 NT).
 * Fragments: lane = 4 g + t; A rows g and g + 8, word t of their codes; B column g (x row g), word t
 * of its codes; C (g, 2t + j) and (g + 8, 2t + j). */
template <int T, int NT, int G, int NG>
__global__ static void __launch_bounds__(32 * NG) bd_mmg_k(float *__restrict__ y, const bd_u32 *__restrict__ W, const uint4 *__restrict__ gq,
                                                           int I, int O, int rowWords, int S, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
    constexpr int SB = bd_mq_sb(T), RW = bd_mq_rw(T, G), CH = bd_mq_ch(T, G), LPR = 8 * NG, R = 8 * NT;
    constexpr int STW = 2 * 16 * RW, PW = LPR * R * 16, SMW = NG * STW > PW ? NG * STW : PW;
    constexpr bool K45 = T == 12 || T == 13;
    __shared__ __align__(16) bd_u32 sm[SMW];   /* the warps' stages, then the classes' sums */
    __shared__ __align__(16) float sct[K45 ? NG * 256 : 4];   /* the K types' scales, a table a warp (bd_mmg_sb) */
    /* the grid types' tables (bd_tables_fill; IQ1_S's grid of 2048 rows here only, the GEMV reads it from the table) */
    constexpr int TW = T == 19 ? 4096 : bd_tab_words(T), MW = bd_ks_words(T) ? 256 : 0;
    __shared__ __align__(16) bd_u32 tsm[TW + MW > 0 ? TW + MW : 4];
    BdTabs tb = {nullptr, nullptr, nullptr, tab, nullptr};
    if (T == 19) {
        for (int i = (int)threadIdx.x; i < TW; i += (int)blockDim.x) tsm[i] = __ldg(tab + BDT_IQ1S + i);
        tb.grid = tsm;
        __syncthreads();
    } else if (TW > 0) {
        tb = bd_tables_fill<T>(tsm, tab);
        if (MW) {   /* the ksigns' masks (BdTabs.ksm), each the bits bdi_neg's bdi_smask gives */
            for (int i = (int)threadIdx.x; i < 128; i += (int)blockDim.x) {
                const bd_u32 s8 = __ldg(tab + BDT_KSIGNS + i);
                tsm[TW + 2 * i] = bdi_smask(s8 & 15u); tsm[TW + 2 * i + 1] = bdi_smask((s8 >> 4) & 15u);
            }
            tb.ksm = tsm + TW;
        }
        __syncthreads();
    }
    const int lane = (int)threadIdx.x & 31, w = (int)threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = I / 32, qr = bd_xq_row(I), nsb = I / 256, o0 = (int)blockIdx.x * 16;
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
    const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)S * nb);
    /* x: each n tile's B row (column g) and this thread's two C rows (2t, 2t + 1), the last row's past S */
    const bd_u32 *xb[NT]; const float *xd[NT][2]; const int *xsum[NT][2]; bool live[NT][2];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        const int sx = 8 * n + g;
        xb[n] = reinterpret_cast<const bd_u32 *>(gq + (size_t)min(sx, S - 1) * qr) + (bd_mq_perm(T) ? 4 * (t >> 1) + 2 * (t & 1) : t);
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            const int sr = 8 * n + 2 * t + j;
            live[n][j] = sr < S;
            xd[n][j] = gdx + (size_t)min(sr, S - 1) * nb; xsum[n][j] = gxs + (size_t)min(sr, S - 1) * 2 * nb;
        }
    }
    bd_u32 *stw = sm + w * STW;   /* this warp's two stages of its 16 rows */
    auto stage = [&](int sb, int bf) {
        const int lo = (sb * SB) & ~(G - 1);
        #pragma unroll 1
        for (int i = lane; i < 16 * CH; i += 32) {
            const int r = i / CH, c = i - r * CH;
            const char *src = reinterpret_cast<const char *>(W + (size_t)min(o0 + r, O - 1) * rowWords) + lo + c * G;
            bd_cp_async(reinterpret_cast<char *>(stw + bf * 16 * RW + r * RW) + c * G, src, G);
        }
        bd_cp_commit();
    };
    float acc[8][NT][4];
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[j][n][0] = acc[j][n][1] = acc[j][n][2] = acc[j][n][3] = 0.f;
    if (w < nsb) stage(w, 0);
    int k = 0;
    for (int sb = w; sb < nsb; sb += NG, k++) {
        bd_cp_wait<0>();
        __syncwarp();   /* stage k in for every lane; every lane done with stage k - 1 (and the scales' table), whose buffer stage k + 1 takes */
        if (sb + NG < nsb) stage(sb + NG, (k + 1) & 1);
        const bd_u32 *rows = stw + (k & 1) * 16 * RW;   /* row r's stage at r RW, from its byte (sb SB) & ~(G - 1) */
        const bd_u32 *Wa = rows + g * RW, *Wb = rows + (g + 8) * RW;
        if (SB % G != 0 && ((sb * SB) & (G - 1)) != 0) bd_mmg_sb<T, NT, 2>(Wa, Wb, tb, t, sb, xb, xd, xsum, sct + w * 256 * K45, acc);
        else bd_mmg_sb<T, NT, 0>(Wa, Wb, tb, t, sb, xb, xd, xsum, sct + w * 256 * K45, acc);
    }
    __syncthreads();   /* every warp done with its stages: the room takes the classes' sums */
    float *ps = reinterpret_cast<float *>(sm);   /* class l, row s, output o at (l R + s) 16 + o */
    #pragma unroll
    for (int jj = 0; jj < 8; jj++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                if (!live[n][j]) continue;
                float *pc = ps + ((size_t)(8 * w + jj) * R + 8 * n + 2 * t + j) * 16;
                pc[g] = acc[jj][n][j]; pc[g + 8] = acc[jj][n][2 + j];
            }
    __syncthreads();
    const int rows_live = S < R ? S : R;
    for (int i = (int)threadIdx.x; i < rows_live * 16; i += 32 * NG) {
        const int sr = i >> 4, o = i & 15;
        if (o0 + o >= O) continue;
        float v[LPR];
        #pragma unroll
        for (int l = 0; l < LPR; l++) v[l] = ps[((size_t)l * R + sr) * 16 + o];
        #pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1)
            #pragma unroll
            for (int l = 0; l < off; l++) v[l] = __fadd_rn(v[l], v[l + off]);
        y[(size_t)sr * O + o0 + o] = v[0];
    }
}

/* bd_gemv_i8_k's arithmetic for one row of x over a list of the matrix's rows (a draft's
 * vocabulary): y[j] = row ids[j] . x, each sum the bits the whole GEMV gives that row (the same
 * quantized x, lanes a row and steps); -inf for an id out of range */
template <int T>
__global__ static void __launch_bounds__(256) bd_gemv_rows_i8_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        const bd_u32 *__restrict__ tab, const int *__restrict__ ids, int I, int O, int rowWords, int n, int lpr) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    constexpr int TW = bd_tab_words(T);
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    int nb = I / 32, qr = bd_xq_row(I);
    uint4 *xq = bd_sm4 + TW / 4;
    float *dx = reinterpret_cast<float *>(xq + qr);
    int *xs = reinterpret_cast<int *>(dx + nb);
    bdx_quant(x, 1, I, xq, dx, xs);
    __syncthreads();
    BdX X = {xq, dx, xs, qr, nb};
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    int stride = (int)gridDim.x * 8 * rps, steps = I / 32;
    for (int j0 = ((int)blockIdx.x * 8 + warp) * rps; j0 < n; j0 += stride) {   /* uniform in the warp */
        int j = j0 + sub, o = j < n ? ids[j] : -1;
        bool live = o >= 0 && o < O;
        const bd_u32 *Wr = W + (size_t)(live ? o : 0) * rowWords;
        float acc[1] = {0.f};
        if (live) for (int q = ln; q < steps; q += lpr) bdi_step<T, 1>(Wr, (bd_u32)q, X, 1, tb, acc);
        float v = acc[0];
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (ln == 0 && j < n) y[j] = live ? v : -__int_as_float(0x7f800000);  /* not -INFINITY: the Windows SDK UCRT spells it (float)1e+300, nvcc warning #221 */
    }
}

/* The float form for every block type (bdf_decode): x as floats in shared memory (float4s
 * with gx4's padding), a warp a row, a 32-weight unit a lane, decoded once for the nr rows. */
__host__ __device__ inline size_t bd_gemv_f_smem(int I, int nr) { return (size_t)nr * (size_t)(bd_x4(I / 4) + 1) * 16; }
template <int NR>
__global__ static void __launch_bounds__(256) bd_gemv_f_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        const bd_u32 *__restrict__ tab, int fmt, int I, int O, int rowWords, int S, int nr) {
    COLI_PDL_WAIT();
    extern __shared__ float4 bd_smf[];
    int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    int I4 = I / 4, XR = bd_x4(I4) + 1;
    const float4 *x4 = reinterpret_cast<const float4 *>(x + (size_t)s0 * I);
    for (int k = threadIdx.x; k < nrow * I4; k += blockDim.x) { int r = k / I4, kk = k - r * I4; bd_smf[r * XR + bd_x4(kk)] = x4[(size_t)r * I4 + kk]; }
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = I / 32;
    for (int o = (int)blockIdx.x * 8 + warp; o < O; o += (int)gridDim.x * 8) {
        const bd_u32 *Wr = W + (size_t)o * rowWords;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        for (int u = lane; u < units; u += 32) {
            if (fmt == 101 || fmt == 130) {   /* F16, BF16: the unit's 32 values (64 bytes), no scale */
                float wf[32];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint4 v = bd_w4(Wr, 4u * (bd_u32)u + (bd_u32)k);
                    bd_u32 ww[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int h = 0; h < 4; h++) {
                        wf[8 * k + 2 * h] = fmt == 101 ? bd_h2f(ww[h]) : __uint_as_float(ww[h] << 16);
                        wf[8 * k + 2 * h + 1] = fmt == 101 ? bd_h2f(ww[h] >> 16) : __uint_as_float(ww[h] & 0xffff0000u);
                    }
                }
                #pragma unroll
                for (int r = 0; r < NR; r++) if (r < nrow) {
                    const float4 *xr = bd_smf + r * XR;
                    float a = 0.f;
                    #pragma unroll
                    for (int j4 = 0; j4 < 8; j4++) {
                        float4 p = xr[bd_x4(8 * u + j4)];
                        a += wf[4 * j4] * p.x + wf[4 * j4 + 1] * p.y + wf[4 * j4 + 2] * p.z + wf[4 * j4 + 3] * p.w;
                    }
                    acc[r] += a;
                }
                continue;
            }
            int wv[32]; float sA, mA, sB, mB;
            bdf_decode(fmt, Wr, (bd_u32)u, tab, wv, sA, mA, sB, mB);
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                const float4 *xr = bd_smf + r * XR;
                float a = 0.f, b = 0.f, xa = 0.f, xb = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float4 p = xr[bd_x4(8 * u + j4)], q = xr[bd_x4(8 * u + 4 + j4)];
                    a += (float)wv[4 * j4] * p.x + (float)wv[4 * j4 + 1] * p.y + (float)wv[4 * j4 + 2] * p.z + (float)wv[4 * j4 + 3] * p.w;
                    b += (float)wv[16 + 4 * j4] * q.x + (float)wv[16 + 4 * j4 + 1] * q.y + (float)wv[16 + 4 * j4 + 2] * q.z + (float)wv[16 + 4 * j4 + 3] * q.w;
                    xa += p.x + p.y + p.z + p.w; xb += q.x + q.y + q.z + q.w;
                }
                acc[r] += sA * a - mA * xa + sB * b - mB * xb;
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (lane == 0) y[(size_t)(s0 + r) * O + o] = v;
        }
    }
}

/* BF16 rows (fmt 130) for a decode step's or a verify's rows: a warp a row, each lane eight weights
 * (16 bytes) a step, so a warp's loads cover 512 contiguous bytes; x read through the cache as two
 * float4s a step, each weight exact as a float (a BF16 is a float's top half), the NR rows of x
 * sharing every weight load. bd_gemv_f_k's form for BF16 (a 64-byte unit a lane, x from shared
 * memory) ran a 10240 x 2560 matrix at about a third of the bus's rate on an RTX PRO 4000. */
template<int NR>
__global__ static void __launch_bounds__(256) bd_gemv_bf16_k(float *__restrict__ y, const float *__restrict__ x, const bd_u32 *__restrict__ W,
        int I, int O, int rowWords, int S, int nr) {
    COLI_PDL_WAIT();
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, C = I / 8;
    for (int o = (int)blockIdx.x * 8 + warp; o < O; o += (int)gridDim.x * 8) {
        const uint4 *Wr = reinterpret_cast<const uint4 *>(W + (size_t)o * rowWords);
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        for (int c = lane; c < C; c += 32) {
            const uint4 v = __ldg(Wr + c);
            const float w0 = __uint_as_float(v.x << 16), w1 = __uint_as_float(v.x & 0xffff0000u), w2 = __uint_as_float(v.y << 16),
                        w3 = __uint_as_float(v.y & 0xffff0000u), w4 = __uint_as_float(v.z << 16), w5 = __uint_as_float(v.z & 0xffff0000u),
                        w6 = __uint_as_float(v.w << 16), w7 = __uint_as_float(v.w & 0xffff0000u);
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)(s0 + r) * I) + 2 * c;
                const float4 a = __ldg(xr), b = __ldg(xr + 1);
                acc[r] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w + w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (lane == 0) y[(size_t)(s0 + r) * O + o] = v;
        }
    }
}
static int bd_gemv_bf16_launch(float *y, const float *x, const bd_u32 *W, int I, int O, int rowWords, int S, cudaStream_t st) {
    if (I % 8 || (rowWords & 3) || ((uintptr_t)x & 15) || ((uintptr_t)W & 15)) return 0;
    const int nr = S < BD_GEMV_NR ? S : BD_GEMV_NR;
    int bx = (O + 7) / 8;
    if (bx > 4 * BD_GEMV_BLOCKS) bx = 4 * BD_GEMV_BLOCKS;
    dim3 g((unsigned)bx, (unsigned)((S + nr - 1) / nr));
    if (nr > 1) coli_launch(bd_gemv_bf16_k<BD_GEMV_NR>, g, 256, 0, st, y, x, W, I, O, rowWords, S, nr);
    else coli_launch(bd_gemv_bf16_k<1>, g, 256, 0, st, y, x, W, I, O, rowWords, S, 1);
    return 1;
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* Decode one 16-weight NVFP4 sub-block (w0, w1) into exact __half2 kvalues wh[0..7] (8 registers instead
 * of 16; __half22float2(wh[k]) is bit-identical to bd_nvfp4_dec16f). */
__device__ __forceinline__ void bd_nvfp4_dec16_kvh2(bd_u32 w0, bd_u32 w1, __half2 *wh) {
    const __half2 k32k = bd_u2h(0x78007800u), z0 = bd_u2h(0u);
    auto d2 = [&](bd_u32 u) -> __half2 {
        const bd_u32 raw = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
        return __hfma2(bd_u2h(raw), k32k, z0);
    };
    const bd_u32 q01 = __byte_perm(w0, 0u, 0x1404u), q23 = __byte_perm(w0, 0u, 0x3424u);
    const bd_u32 q45 = __byte_perm(w1, 0u, 0x1404u), q67 = __byte_perm(w1, 0u, 0x3424u);
    wh[0] = d2(q01 << 4); wh[1] = d2(q23 << 4); wh[2] = d2(q45 << 4); wh[3] = d2(q67 << 4);
    wh[4] = d2(q01);      wh[5] = d2(q23);      wh[6] = d2(q45);      wh[7] = d2(q67);
}
/* Decode one 16-weight NVFP4 sub-block (w0, w1) into exact float kvalues wf[0..15] (matching
 * (float)GGML_KVALUES_MXFP4[nib], including +0.0f for nib==8) using FP16 bit-placement + HFMA2. */
__device__ __forceinline__ void bd_nvfp4_dec16f(bd_u32 w0, bd_u32 w1, float *wf) {
    const __half2 k32k = bd_u2h(0x78007800u), z0 = bd_u2h(0u);
    auto d2 = [&](bd_u32 u, int idx) {
        const bd_u32 raw = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
        const float2 f = __half22float2(__hfma2(bd_u2h(raw), k32k, z0));
        wf[idx] = f.x; wf[idx + 1] = f.y;
    };
    const bd_u32 q01 = __byte_perm(w0, 0u, 0x1404u), q23 = __byte_perm(w0, 0u, 0x3424u);
    const bd_u32 q45 = __byte_perm(w1, 0u, 0x1404u), q67 = __byte_perm(w1, 0u, 0x3424u);
    d2(q01 << 4, 0); d2(q23 << 4, 2); d2(q45 << 4, 4); d2(q67 << 4, 6);
    d2(q01,      8); d2(q23,     10); d2(q45,     12); d2(q67,     14);
}
/* NVFP4 (fmt 140) bit-exact float GEMV matching bd_gemv_f_k:
 *   - S == 1 (bd_gemv_f_nvfp4_s1_k): 4 warps a block (128 threads: the blocks spread evenly over the L4's 58 SMs),
 *     0 B SMEM (__ldg on single x row), two 16-weight passes reusing wf[16].
 *   - S >= 2 (bd_gemv_f_nvfp4_sm_k<NR>): 8 warps/block (256 threads), bank-conflict-free padded SMEM
 *     (bd_x4 avoids 32-way strided L1 cache-line replays across lanes), NR in {4, 8} so S=5..15
 *     cuts weight reads & decode in half vs BD_GEMV_NR=4.
 * Preserves exact u = lane + 32*k order, 4-term inner dot expression,
 * __fadd_rn(acc, __fmaf_rn(sB, b, __fmul_rn(sA, a))), and xor butterfly. */
__global__ static void __launch_bounds__(128) bd_gemv_f_nvfp4_s1_k(float *__restrict__ y, const float *__restrict__ x,
        const bd_u32 *__restrict__ W, int I, int O, int rowWords) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = I >> 5;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int o = (int)blockIdx.x * 4 + warp; o < O; o += (int)gridDim.x * 4) {
        const bd_u32 *Wr = W + (size_t)o * rowWords;
        float acc = 0.f;
        for (int u = lane; u < units; u += 32) {
            const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u;
            const bd_u32 sc = bd_w(Wr, bw), qw = bw + 1u + 4u * hh;
            const float sA = bdi_ue4m3h((sc >> (16u * hh)) & 255u);
            const float sB = bdi_ue4m3h((sc >> (16u * hh + 8u)) & 255u);
            float wf[16];
            bd_nvfp4_dec16f(bd_w(Wr, qw), bd_w(Wr, qw + 1u), wf);
            const float4 *xr = x4 + 8 * u;
            float a = 0.f;
            #pragma unroll
            for (int j4 = 0; j4 < 4; j4++) {
                const float4 p = __ldg(xr + j4);
                a += wf[4 * j4] * p.x + wf[4 * j4 + 1] * p.y + wf[4 * j4 + 2] * p.z + wf[4 * j4 + 3] * p.w;
            }
            const float aA = __fmul_rn(sA, a);
            bd_nvfp4_dec16f(bd_w(Wr, qw + 2u), bd_w(Wr, qw + 3u), wf);
            float bt = 0.f;
            #pragma unroll
            for (int j4 = 0; j4 < 4; j4++) {
                const float4 q = __ldg(xr + 4 + j4);
                bt += wf[4 * j4] * q.x + wf[4 * j4 + 1] * q.y + wf[4 * j4 + 2] * q.z + wf[4 * j4 + 3] * q.w;
            }
            acc = __fadd_rn(acc, __fmaf_rn(sB, bt, aA));
        }
        for (int off = 16; off > 0; off >>= 1) acc += bd_shfl_xor(acc, off);
        if (lane == 0) y[o] = acc;
    }
}
template<int NR>
__global__ static void __launch_bounds__(256) bd_gemv_f_nvfp4_sm_k(float *__restrict__ y, const float *__restrict__ x,
        const bd_u32 *__restrict__ W, int I, int O, int rowWords, int S, int nr) {
    COLI_PDL_WAIT();
    extern __shared__ float4 bd_smf[];
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int I4 = I >> 2, XR = bd_x4(I4) + 1;
    const float4 *x4 = reinterpret_cast<const float4 *>(x + (size_t)s0 * I);
    for (int k = threadIdx.x; k < nrow * I4; k += 256) {
        const int r = k / I4, kk = k - r * I4;
        bd_smf[r * XR + bd_x4(kk)] = x4[(size_t)r * I4 + kk];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = I >> 5;
    for (int o = (int)blockIdx.x * 8 + warp; o < O; o += (int)gridDim.x * 8) {
        const bd_u32 *Wr = W + (size_t)o * rowWords;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        for (int u = lane; u < units; u += 32) {
            const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u;
            const bd_u32 sc = bd_w(Wr, bw), qw = bw + 1u + 4u * hh;
            const float sA = bdi_ue4m3h((sc >> (16u * hh)) & 255u);
            const float sB = bdi_ue4m3h((sc >> (16u * hh + 8u)) & 255u);
            float wf[16], aA[NR];
            bd_nvfp4_dec16f(bd_w(Wr, qw), bd_w(Wr, qw + 1u), wf);
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                const float4 *xr = bd_smf + r * XR;
                float a = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    const float4 p = xr[bd_x4(8 * u + j4)];
                    a += wf[4 * j4] * p.x + wf[4 * j4 + 1] * p.y + wf[4 * j4 + 2] * p.z + wf[4 * j4 + 3] * p.w;
                }
                aA[r] = __fmul_rn(sA, a);
            }
            bd_nvfp4_dec16f(bd_w(Wr, qw + 2u), bd_w(Wr, qw + 3u), wf);
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                const float4 *xr = bd_smf + r * XR;
                float bt = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    const float4 q = xr[bd_x4(8 * u + 4 + j4)];
                    bt += wf[4 * j4] * q.x + wf[4 * j4 + 1] * q.y + wf[4 * j4 + 2] * q.z + wf[4 * j4 + 3] * q.w;
                }
                acc[r] = __fadd_rn(acc[r], __fmaf_rn(sB, bt, aA[r]));
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (lane == 0) y[(size_t)(s0 + r) * O + o] = v;
        }
    }
}
static inline void bd_smem_raise(const void *k, size_t sm, size_t smem_max, unsigned *raised);
static int bd_gemv_nvfp4_launch(float *y, const float *x, const bd_u32 *W, int I, int O, int rowWords, int S, size_t smem_max, cudaStream_t st) {
    if ((I & 63) || ((uintptr_t)x & 15)) return 0;
    if (S == 1) {
        int bx = (O + 3) / 4;
        if (bx > 8 * BD_GEMV_BLOCKS) bx = 8 * BD_GEMV_BLOCKS;
        coli_launch(bd_gemv_f_nvfp4_s1_k, dim3((unsigned)bx, 1u), 128, 0, st, y, x, W, I, O, rowWords);
        return 1;
    }
    const int ny = (S + 7) / 8;
    int nr = (S + ny - 1) / ny;
    if (nr > 8) nr = 8;
    while (nr > 1 && bd_gemv_f_smem(I, nr) > smem_max) nr--;
    const size_t sm = bd_gemv_f_smem(I, nr);
    if (sm > smem_max) return 0;
    int bx = (O + 7) / 8;
    if (bx > 4 * BD_GEMV_BLOCKS) bx = 4 * BD_GEMV_BLOCKS;
    dim3 g((unsigned)bx, (unsigned)((S + nr - 1) / nr));
    if (nr > 4) {
        static unsigned raised8;
        bd_smem_raise((const void *)bd_gemv_f_nvfp4_sm_k<8>, sm, smem_max, &raised8);
        coli_launch(bd_gemv_f_nvfp4_sm_k<8>, g, 256, sm, st, y, x, W, I, O, rowWords, S, nr);
    } else {
        static unsigned raised4;
        bd_smem_raise((const void *)bd_gemv_f_nvfp4_sm_k<4>, sm, smem_max, &raised4);
        coli_launch(bd_gemv_f_nvfp4_sm_k<4>, g, 256, sm, st, y, x, W, I, O, rowWords, S, nr);
    }
    return 1;
}
#endif
/* The launch for a block-format matrix (fmt 100 + t, rows of rowWords words at W, I a
 * multiple of 32 and of the type's block) on S rows of x: the integer form where the type
 * has one (each verify's rows a block, up to BD_GEMV_NR), else the float form. smem_max:
 * the shared bytes a block may take (the device's opt-in limit). 0 when it cannot run. */
/* a kernel's dynamic shared memory past the 48 KiB default: asked for once a device (bit
 * `device` of *raised) */
static inline void bd_smem_raise(const void *k, size_t sm, size_t smem_max, unsigned *raised) {
    int dev = 0;
    if (sm <= 48 * 1024 || cudaGetDevice(&dev) != cudaSuccess || dev > 31 || (*raised >> dev & 1u)) return;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_max);
    *raised |= 1u << dev;
}
/* The global scratch x is quantized into once (bdx_quant_k), a buffer a stream and device: a
 * stream's kernels run in order and the next quantization waits for the GEMV before it (its PDL
 * wait), so one buffer serves every GEMV of the stream. NULL: none (the blocks quantize x). */
/* what the scratch holds: x (S rows of I) at quantization, NULL when unknown */
struct BdXqHeld { std::atomic<const float *> x; int S, I; };
static std::mutex g_bd_xq_mu;
static struct { cudaStream_t st; int dev; void *p; size_t cap; BdXqHeld h; } g_bd_xq[16];
static std::atomic<int> g_bd_xq_n{0};
static void *bd_xq_scratch(cudaStream_t st, size_t bytes, BdXqHeld **held = nullptr) {
    auto &c = g_bd_xq;
    int dev = -1;
    if (!bytes) return nullptr;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lk(g_bd_xq_mu);
    int n = g_bd_xq_n.load(std::memory_order_relaxed);
    int i = 0;
    while (i < n && !(c[i].st == st && c[i].dev == dev)) i++;
    if (i == n) {
        if (n == 16) return nullptr;
        c[n].st = st; c[n].dev = dev; c[n].p = nullptr; c[n].cap = 0;
        c[n].h.x.store(nullptr, std::memory_order_relaxed); c[n].h.S = 0; c[n].h.I = 0;
        g_bd_xq_n.store(n + 1, std::memory_order_release);
    }
    if (c[i].cap < bytes) {
        size_t cap = bytes < ((size_t)1 << 20) ? ((size_t)1 << 20) : bytes;   /* grown seldom: freeing waits for the device */
        if (c[i].p && cudaStreamSynchronize(st) == cudaSuccess) cudaFree(c[i].p);
        c[i].p = nullptr; c[i].cap = 0;
        c[i].h.x.store(nullptr, std::memory_order_relaxed); c[i].h.S = 0; c[i].h.I = 0;
        if (cudaMalloc(&c[i].p, cap) != cudaSuccess) { (void)cudaGetLastError(); c[i].p = nullptr; return nullptr; }
        c[i].cap = cap;
    }
    if (held) *held = &c[i].h;
    return c[i].p;
}
/* the caller's word that x is as it was at the stream's last matmul (the chain: no op of its own
 * between two matmuls of one input, q k v or gate and up), a thread's for its next launch. A matmul
 * without it forgets what the scratch holds (bd_xq_forget): a quantization is kept only through
 * matmuls each vouched for since it, whether or not they quantized */
static thread_local int g_bd_x_same = 0;
/* the stream's records forgotten on whatever device: a stream is one device's, and a record forgotten
 * costs no more than its x quantized again. Lock-free read avoids mutex contention on every F32 matmul. */
static inline void bd_xq_forget(cudaStream_t st) {
    const int n = g_bd_xq_n.load(std::memory_order_acquire);
    for (int i = 0; i < n; i++)
        if (g_bd_xq[i].st == st && g_bd_xq[i].h.x.load(std::memory_order_relaxed) != nullptr)
            g_bd_xq[i].h.x.store(nullptr, std::memory_order_relaxed);
}
/* x (S rows of I, packed) in the stream's scratch quantized: once, and again only when the scratch
 * held another x, or the caller did not vouch that x is unchanged since (g_bd_x_same). NULL: none */
static const uint4 *bd_xq_quant(const float *x, int S, int I, cudaStream_t st) {
    BdXqHeld *h = nullptr;
    uint4 *gq = (uint4 *)bd_xq_scratch(st, bd_x_bytes(I, S), &h);
    if (!gq) return nullptr;
    if (!(g_bd_x_same && h->x.load(std::memory_order_acquire) == x && h->S == S && h->I == I)) {
        h->x.store(nullptr, std::memory_order_relaxed);
        bdx_quant_launch(x, S, I, I, gq, st);
        h->S = S; h->I = I;
        h->x.store(x, std::memory_order_release);
    }
    return gq;
}

/* y[S, O] = x W^T on the tensor cores (bd_mmg_k) for a type of bd_mmq_has, S of 1 to 8, each row the
 * GEMV's bits: x quantized once into the stream's scratch; 16 outputs a block. tab: the device's
 * block table (the grids and ksigns the grid types read). 0 where it does not take
 * it (another type, no scratch, a width whose GEMV classes are fewer than 8) and the caller's GEMV does */
static inline int bd_mmg_launch(float *y, const float *x, const bd_u32 *W, int fmt, int I, int O, int rowWords, int S, cudaStream_t st,
                                const bd_u32 *tab) {
    const int T = fmt - 100, lpr = bd_lpr(I);
    if (!bd_mmq_has(T) || S < 1 || S > 8 || I % 256 || lpr < 8 || O < 1 || (bd_mq_own(T) && !tab)) return 0;
    const uint4 *gq = bd_xq_quant(x, S, I, st);
    if (!gq) return 0;
    const int ng = lpr / 8;
    const int SBy = bd_mq_sb(T), gr = rowWords % 4 == 0 && SBy % 16 == 0 ? 16 : rowWords % 2 == 0 && SBy % 8 == 0 ? 8 : 4;
    const dim3 g((unsigned)((O + 15) / 16));
#define BD_MG_K(T_, N_, G_, NG_) coli_launch(bd_mmg_k<T_, N_, G_, NG_>, g, 32 * NG_, 0, st, y, W, gq, I, O, rowWords, S, tab)
#define BD_MG_W(T_, N_, G_) do { if (ng == 1) BD_MG_K(T_, N_, G_, 1); else if (ng == 2) BD_MG_K(T_, N_, G_, 2); else BD_MG_K(T_, N_, G_, 4); } while (0)
#define BD_MG_N(T_, G_) BD_MG_W(T_, 1, G_)
#define BD_MG_GO(T_) do { if (gr == 16) BD_MG_N(T_, 16); else if (gr == 8) BD_MG_N(T_, 8); else BD_MG_N(T_, 4); } while (0)
    switch (T) {
        case 8: BD_MG_GO(8); break;   case 12: BD_MG_GO(12); break; case 13: BD_MG_GO(13); break;
        case 14: BD_MG_GO(14); break; case 20: BD_MG_GO(20); break; case 23: BD_MG_GO(23); break;
        case 10: BD_MG_GO(10); break; case 11: BD_MG_GO(11); break; case 16: BD_MG_GO(16); break;
        case 17: BD_MG_GO(17); break; case 18: BD_MG_GO(18); break; case 19: BD_MG_GO(19); break;
        case 21: BD_MG_GO(21); break; case 22: BD_MG_GO(22); break;
        default: return 0;
    }
#undef BD_MG_GO
#undef BD_MG_N
#undef BD_MG_W
#undef BD_MG_K
    return 1;
}
/* x quantized once for the GEMV's blocks (bdx_quant_k) where the rows' floats a block reads are
 * at least half its weights and 64 blocks or more would each quantize them: an RTX PRO 4000,
 * tests/test_cuda_bd.cu with BENCH=1, Q4_K 2048 x 8192 at 1 / 2 / 4 rows 32.4 / 42.6 / 58.9 ->
 * 28.3 / 28.7 / 32.4 us, 8192 x 2048 at 4 rows 37.3 -> 32.7; below that the launch costs more
 * than it saves (512 x 2048: 4.9 -> 6.5 us at 2 rows), and a matrix of many rows a block reads
 * x from global memory as often as from shared memory (an lm_head: 727 -> 760 us at 2 rows).
 * COLI_CUDA_BD_PREQ=1 always, 0 never. */
static int g_bd_preq_force = -1;   /* tests: 0 or 1 over the environment */
static int bd_gemv_preq(int I, int nr, int bx, size_t block_bytes) {
    static int mode = -2;
    if (mode == -2) { const char *e = getenv("COLI_CUDA_BD_PREQ"); mode = e && *e ? atoi(e) : -1; }
    if (g_bd_preq_force >= 0) return g_bd_preq_force;
    if (mode >= 0) return mode;
    return bx >= 64 && (size_t)nr * I * 4 * 2 >= block_bytes;
}
/* a verify's rows of x quantized once (bd_gemv_preq) and copied into each block's shared memory: three
 * rows or more, of at most 16 KiB. The steps read x from global memory beside the weights otherwise, and
 * a lane waited for both (an RTX PRO 4000, tests/test_cuda_bd.cu with BENCH=1, four rows: IQ4_XS
 * 10240 x 2560 306 -> 323 GB/s, IQ3_S 245 -> 278, Q6_K 2560 x 2560 215 -> 245; two rows as before;
 * IQ4_XS 2560 x 6144, 34 KiB of x, 249 -> 239, so not there; Q4_K and Q5_K, whose steps read x their
 * own way, 1-2 % slower, so not them). The bits are the same. COLI_CUDA_BD_XSM=0 never. */
static int g_bd_xs_force = -1;   /* tests: 0 never, 1 wherever x fits, over the environment */
static int bd_gemv_xs(int I, int nr) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_BD_XSM"); on = !(e && *e == '0'); }
    if (g_bd_xs_force >= 0) return g_bd_xs_force && nr > 1;
    return on && nr >= 3 && bd_x_bytes(I, nr) <= 16384;
}
/* bd_gemv_i8_mk's matrices (up to BD_MULTI_MAX against the same x): matrix m's weights W, outputs y, O rows, its blocks
 * [b0[m], b0[m+1]) */
#define BD_MULTI_MAX 6
/* ep[k]: an elementwise op on matrix k's outputs as they are written, cuda_chain.cu's cc_ew_k in place with the same
 * float operations (so the same bits as the GEMV then the op): 0 none, 1 CC_EW_HC_LOW t = v / fc, t * sigmoid(t),
 * 2 CC_EW_HC_INJ 2 * sigmoid(v / fc) */
/* xm[k]: matrix k's own row of x (NULL: the launch's x), one row, the blocks quantizing it themselves (the reference
 * engine's multi-projection GEMV takes an input a projection): each output the bits of its own launch on that x */
struct BdMulti { const bd_u32 *W[BD_MULTI_MAX]; float *y[BD_MULTI_MAX]; int O[BD_MULTI_MAX], b0[BD_MULTI_MAX + 1], n;
                 int ep[BD_MULTI_MAX]; float fc[BD_MULTI_MAX]; const float *xm[BD_MULTI_MAX]; };
/* Q8_0 rows of one row of x, NW warps a block (bd_gemv_i8_k's and bd_gemv_i8_mk's form for S 1, P.n matrices, ep as there):
 * each lane's steps (MS at most) of its row loaded first, before x's quantization in the block (or gq's, x quantized once),
 * and through the grid-stride the next pass's loads in flight while this pass sums (COLI_BD_Q8_EARLY). bdi_step<8>'s
 * steps in their order, the same lane sums: the same bits as those kernels */
template <int NW, int MS, bool GQ>
__global__ static void __launch_bounds__(NW * 32) bd_gemv_q8e_mk(BdMulti P, int I, int rowWords, const uint4 *__restrict__ gq, const float *__restrict__ x) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    int m = 0;
    while (m + 1 < P.n && (int)blockIdx.x >= P.b0[m + 1]) m++;
    const bd_u32 *__restrict__ W = P.W[m];
    float *__restrict__ y = P.y[m];
    const int O = P.O[m], bx = (int)blockIdx.x - P.b0[m], nbx = P.b0[m + 1] - P.b0[m];
    const int nb = I / 32, qr = bd_xq_row(I);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lpr = bd_lpr(I), rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int stride = nbx * NW * rps, steps = I / 32;
    int o0 = (bx * NW + warp) * rps;
    bd_u32 wa[MS][9];
    {
        const int o = o0 + sub;
        const bd_u32 *Wr = W + (size_t)(o < O ? o : O - 1) * rowWords;
        #pragma unroll
        for (int j = 0; j < MS; j++) {
            const int q = ln + j * lpr;
            if (o < O && q < steps) {
                const bd_u32 a0 = ((bd_u32)q * 34u) >> 2;
                #pragma unroll
                for (int t = 0; t < 9; t++) wa[j][t] = bd_w(Wr, a0 + (bd_u32)t);
            }
        }
    }
    BdX X;
    if (GQ) {
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)qr);
        X = {gq, gdx, reinterpret_cast<const int *>(gdx + nb), qr, nb};
    } else {
        uint4 *xq = bd_sm4;
        float *dx = reinterpret_cast<float *>(xq + qr);
        int *xs = reinterpret_cast<int *>(dx + nb);
        bdx_quant(P.xm[m] ? P.xm[m] : x, 1, I, xq, dx, xs);
        X = {xq, dx, xs, qr, nb};
    }
    __syncthreads();
    for (; o0 < O; o0 += stride) {
        const int o = o0 + sub, on = o + stride;
        const bool live = o < O;
        bd_u32 wb[MS][9];
        {   /* the next pass's words */
            const bd_u32 *Wn = W + (size_t)(on < O ? on : O - 1) * rowWords;
            #pragma unroll
            for (int j = 0; j < MS; j++) {
                const int q = ln + j * lpr;
                if (on < O && q < steps) {
                    const bd_u32 a0 = ((bd_u32)q * 34u) >> 2;
                    #pragma unroll
                    for (int t = 0; t < 9; t++) wb[j][t] = bd_w(Wn, a0 + (bd_u32)t);
                }
            }
        }
        float acc = 0.f;
        #pragma unroll
        for (int j = 0; j < MS; j++) {
            const int q = ln + j * lpr;
            if (live && q < steps) {
                int w[8]; float dq;
                bdq8_from9(wa[j], (bd_u32)q, w, dq);
                int xw[8]; bdx_step8(X, 0, (bd_u32)q, xw);
                int sa = 0;
                #pragma unroll
                for (int kq = 0; kq < 8; kq++) sa = bd_dp4a(w[kq], xw[kq], sa);
                acc = bdi_upd_1(acc, X.dx[q], dq, sa);
            }
        }
        float v = acc;
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (P.ep[m] == 1) { const float t = v / P.fc[m]; v = t * (1.f / (1.f + expf(-t))); }
        else if (P.ep[m] == 2) v = 2.f * (1.f / (1.f + expf(-(v / P.fc[m]))));
        if (ln == 0 && live) y[o] = v;
        #pragma unroll
        for (int j = 0; j < MS; j++)
            #pragma unroll
            for (int t = 0; t < 9; t++) wa[j][t] = wb[j][t];
    }
}
/* one launch of bd_gemv_i8_k's form <T, NR, GQ, XS>, the GLU form where there is an up matrix (Wu) */
template <int T, int NR, bool GQ, bool XS>
static void bd_gemv_i8_go(dim3 g, size_t sm, size_t smem_max, cudaStream_t st, float *y, const float *x, const bd_u32 *W,
                          const bd_u32 *tab, int I, int O, int rowWords, int S, int nr, int lpr, const uint4 *gq, const bd_u32 *Wu) {
    if (Wu) {
        static unsigned raised;   /* past 48 KiB a kernel asks for it, once a device */
        bd_smem_raise((const void *)bd_gemv_i8_k<T, NR, GQ, XS, true>, sm, smem_max, &raised);
        coli_launch(bd_gemv_i8_k<T, NR, GQ, XS, true>, g, 256, sm, st, y, x, W, tab, I, O, rowWords, S, nr, lpr, gq, Wu);
    } else {
        static unsigned raised;
        bd_smem_raise((const void *)bd_gemv_i8_k<T, NR, GQ, XS>, sm, smem_max, &raised);
        coli_launch(bd_gemv_i8_k<T, NR, GQ, XS>, g, 256, sm, st, y, x, W, tab, I, O, rowWords, S, nr, lpr, gq, (const bd_u32 *)nullptr);
    }
}
template <int T>
static int bd_gemv_i8_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, int I, int O, int rowWords, int S,
                             size_t smem_max, cudaStream_t st, const bd_u32 *Wu = nullptr) {
    int nr = S < BD_GEMV_NR ? S : BD_GEMV_NR;
    while (nr > 1 && bd_gemv_i8_smem(T, I, nr) > smem_max) nr--;
    size_t sm = bd_gemv_i8_smem(T, I, nr);
    if (sm > smem_max) return 0;
    int lpr = bd_lpr(I), rows_b = 256 / lpr, bx = (O + rows_b - 1) / rows_b;
    if (bx > BD_GEMV_BLOCKS) bx = BD_GEMV_BLOCKS;
    dim3 g((unsigned)bx, (unsigned)((S + nr - 1) / nr));
    const uint4 *gq = nullptr;
    const size_t block_bytes = (size_t)((O + bx - 1) / bx) * rowWords * 4;
    if (bd_gemv_preq(I, nr, bx, block_bytes)) {
        gq = bd_xq_quant(x, S, I, st);
        if (gq) sm = (size_t)bd_tab_words(T) * 4;   /* the tables alone */
    }
    if (T == 8 && S == 1 && !Wu && bd_q8_early_on() && (I / 32 + lpr - 1) / lpr <= 4 && rows_b == 8 * (32 / lpr)) {   /* Q8_0, one row */
        BdMulti P = {};
        P.n = 1; P.W[0] = W; P.y[0] = y; P.O[0] = O; P.b0[0] = 0; P.b0[1] = bx;
        const size_t se = gq ? 0 : bd_x_bytes(I, 1);
        static unsigned raised_g, raised_x;
        if (gq) { bd_smem_raise((const void *)bd_gemv_q8e_mk<8, 4, true>, se, smem_max, &raised_g);
                  coli_launch(bd_gemv_q8e_mk<8, 4, true>, g, 256, se, st, P, I, rowWords, gq, x); }
        else { bd_smem_raise((const void *)bd_gemv_q8e_mk<8, 4, false>, se, smem_max, &raised_x);
               coli_launch(bd_gemv_q8e_mk<8, 4, false>, g, 256, se, st, P, I, rowWords, gq, x); }
        return 1;
    }
    if (gq && nr > 1 && T != 12 && T != 13 && bd_gemv_xs(I, nr) && bd_gemv_i8_smem(T, I, nr) <= smem_max)   /* Q4_K, Q5_K: no gain */
        bd_gemv_i8_go<T, BD_GEMV_NR, true, true>(g, bd_gemv_i8_smem(T, I, nr), smem_max, st, y, x, W, tab, I, O, rowWords, S, nr, lpr, gq, Wu);
    else if (gq && nr > 1) bd_gemv_i8_go<T, BD_GEMV_NR, true, false>(g, sm, smem_max, st, y, x, W, tab, I, O, rowWords, S, nr, lpr, gq, Wu);
    else if (gq) bd_gemv_i8_go<T, 1, true, false>(g, sm, smem_max, st, y, x, W, tab, I, O, rowWords, S, 1, lpr, gq, Wu);
    else if (nr > 1) bd_gemv_i8_go<T, BD_GEMV_NR, false, false>(g, sm, smem_max, st, y, x, W, tab, I, O, rowWords, S, nr, lpr, gq, Wu);
    else {
        bd_gemv_i8_go<T, 1, false, false>(g, sm, smem_max, st, y, x, W, tab, I, O, rowWords, S, 1, lpr, gq, Wu);
    }
    return 1;
}
template <int T>
static int bd_gemv_rows_i8_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, const int *ids, int I, int O, int rowWords,
                                  int n, size_t smem_max, cudaStream_t st) {
    size_t sm = bd_gemv_i8_smem(T, I, 1);
    if (sm > smem_max) return 0;
    int lpr = bd_lpr(I), rows_b = 256 / lpr, bx = (n + rows_b - 1) / rows_b;
    if (bx > BD_GEMV_BLOCKS) bx = BD_GEMV_BLOCKS;
    static unsigned raised;
    bd_smem_raise((const void *)bd_gemv_rows_i8_k<T>, sm, smem_max, &raised);
    coli_launch(bd_gemv_rows_i8_k<T>, dim3((unsigned)bx), 256, sm, st, y, x, W, tab, ids, I, O, rowWords, n, lpr);
    return 1;
}
static int bd_gemv_f_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, int fmt, int I, int O, int rowWords, int S,
                            size_t smem_max, cudaStream_t st) {
    int nr = S < BD_GEMV_NR ? S : BD_GEMV_NR;
    while (nr > 1 && bd_gemv_f_smem(I, nr) > smem_max) nr--;
    size_t sm = bd_gemv_f_smem(I, nr);
    if (sm > smem_max) return 0;
    int bx = (O + 7) / 8;
    if (bx > 4 * BD_GEMV_BLOCKS) bx = 4 * BD_GEMV_BLOCKS;
    dim3 g((unsigned)bx, (unsigned)((S + nr - 1) / nr));
    if (nr > 1) {
        static unsigned raised;   /* past 48 KiB a kernel asks for it, once a device */
        bd_smem_raise((const void *)bd_gemv_f_k<BD_GEMV_NR>, sm, smem_max, &raised);
        coli_launch(bd_gemv_f_k<BD_GEMV_NR>, g, 256, sm, st, y, x, W, tab, fmt, I, O, rowWords, S, nr);
    } else {
        static unsigned raised;
        bd_smem_raise((const void *)bd_gemv_f_k<1>, sm, smem_max, &raised);
        coli_launch(bd_gemv_f_k<1>, g, 256, sm, st, y, x, W, tab, fmt, I, O, rowWords, S, 1);
    }
    return 1;
}
/* 1 = fmt is a block format this file decodes (I a multiple of its block, checked by the caller) */
static inline int bd_fmt_ok(int fmt) {
    if (fmt < 101 || fmt >= 143) return 0;
    int t = fmt - 100;
    return BD_BLK[t] >= 32;
}
/* the rows ids[0..n) of a block-format matrix against one row of x (bd_gemv_rows_i8_k): the types
 * with the integer form; 0 for the others */
static inline int bd_gemv_rows_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, const int *ids, int fmt, int I, int O,
                                      int rowWords, int n, size_t smem_max, cudaStream_t st) {
    if (!bd_fmt_ok(fmt) || I % 32 || I % BD_BLK[fmt - 100]) return 0;
    switch (fmt - 100) {
#define BD_R8_CASE(t) case t: return bd_gemv_rows_i8_launch<t>(y, x, W, tab, ids, I, O, rowWords, n, smem_max, st);
        BD_R8_CASE(6) BD_R8_CASE(7) BD_R8_CASE(8) BD_R8_CASE(10) BD_R8_CASE(11) BD_R8_CASE(12) BD_R8_CASE(13) BD_R8_CASE(14) BD_R8_CASE(16) BD_R8_CASE(17)
        BD_R8_CASE(18) BD_R8_CASE(19) BD_R8_CASE(20) BD_R8_CASE(21) BD_R8_CASE(22) BD_R8_CASE(23) BD_R8_CASE(29) BD_R8_CASE(41) BD_R8_CASE(42)
#undef BD_R8_CASE
        default: return 0;
    }
}
/* y = silu(x Wg^T) * (x Wu^T) for up to BD_GEMV_MAX_S rows, Wg and Wu of one type and shape (bd_gemv_i8_k's
 * GLU): the types with the integer form; 0 for the others (the caller's two GEMVs and its SwiGLU then) */
static inline int bd_glu_launch(float *y, const float *x, const bd_u32 *Wg, const bd_u32 *Wu, const bd_u32 *tab, int fmt, int I, int O,
                                int rowWords, int S, size_t smem_max, cudaStream_t st) {
    if (!bd_fmt_ok(fmt) || I % 32 || I % BD_BLK[fmt - 100] || !Wu) return 0;
    switch (fmt - 100) {
#define BD_G8_CASE(t) case t: return bd_gemv_i8_launch<t>(y, x, Wg, tab, I, O, rowWords, S, smem_max, st, Wu);
        BD_G8_CASE(6) BD_G8_CASE(7) BD_G8_CASE(8) BD_G8_CASE(10) BD_G8_CASE(11) BD_G8_CASE(12) BD_G8_CASE(13) BD_G8_CASE(14) BD_G8_CASE(16) BD_G8_CASE(17)
        BD_G8_CASE(18) BD_G8_CASE(19) BD_G8_CASE(20) BD_G8_CASE(21) BD_G8_CASE(22) BD_G8_CASE(23) BD_G8_CASE(29) BD_G8_CASE(41) BD_G8_CASE(42)
#undef BD_G8_CASE
        default: return 0;
    }
}
static int bd_gemv_launch(float *y, const float *x, const bd_u32 *W, const bd_u32 *tab, int fmt, int I, int O, int rowWords, int S,
                          size_t smem_max, int force_float, cudaStream_t st, bool ink2 = false) {
    if (!bd_fmt_ok(fmt) || I % 32 || I % BD_BLK[fmt - 100]) return 0;
    if (!force_float) switch (fmt - 100) {
#define BD_I8_CASE(t) case t: return bd_gemv_i8_launch<t>(y, x, W, tab, I, O, rowWords, S, smem_max, st);
        BD_I8_CASE(6) BD_I8_CASE(7) BD_I8_CASE(8) BD_I8_CASE(10) BD_I8_CASE(11) BD_I8_CASE(12) BD_I8_CASE(13) BD_I8_CASE(14) BD_I8_CASE(16) BD_I8_CASE(17)
        BD_I8_CASE(18) BD_I8_CASE(19) BD_I8_CASE(20) BD_I8_CASE(21) BD_I8_CASE(22) BD_I8_CASE(23) BD_I8_CASE(29) BD_I8_CASE(41) BD_I8_CASE(42)
#undef BD_I8_CASE
        default: break;
    }
    if (!force_float && fmt == 130 && bd_gemv_bf16_launch(y, x, W, I, O, rowWords, S, st)) return 1;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (!force_float && fmt == 140 && bd_nvfp4_fast_on(ink2) && bd_gemv_nvfp4_launch(y, x, W, I, O, rowWords, S, smem_max, st)) return 1;
#endif
    return bd_gemv_f_launch(y, x, W, tab, fmt, I, O, rowWords, S, smem_max, st);
}

/* ---- one launch for a decode step's experts: bd_gemv_i8_k<T, 1, GQ> for each, a block's z its expert ----
 * Up to BD_BATCH_MAX matrices of one type and shape, each against one row of x quantized once for all of
 * them (rows r[z] of gq's Stot): each block's steps and sums are bd_gemv_i8_k<T, 1, true, false>'s, the same
 * bits as the form without GQ, so each output the bits of its own launch. A routed expert's gate, up or down for every expert of a layer step,
 * one launch instead of one each (and x quantized once instead of once a matrix). */
#define BD_BATCH_MAX 16
struct BdBatch { const bd_u32 *W[BD_BATCH_MAX]; float *y[BD_BATCH_MAX]; int r[BD_BATCH_MAX]; };
template <int T>
__global__ static void __launch_bounds__(256) bd_gemv_i8_bk(BdBatch P, const bd_u32 *__restrict__ tab, int I, int O, int rowWords, int lpr,
                                                            const uint4 *__restrict__ gq, int Stot) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    const int z = (int)blockIdx.z, s0 = P.r[z];
    const bd_u32 *__restrict__ W = P.W[z];
    float *__restrict__ y = P.y[z];
    int nb = I / 32, qr = bd_xq_row(I);
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)Stot * qr);
    const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)Stot * nb);
    BdX X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, gxs + (size_t)s0 * 2 * nb, qr, nb};
    __syncthreads();   /* the tables */
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    int stride = (int)gridDim.x * 8 * rps;
    int steps = I / 32;
    for (int o0 = ((int)blockIdx.x * 8 + warp) * rps; o0 < O; o0 += stride) {
        int o = o0 + sub;
        bool live = o < O;
        const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
        float acc[1] = {0.f};
        BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
        for (int q = live ? ln : steps; q < steps; q += lpr)   /* none when the row is past O */ bdi_step<T, 1>(W + ro, (bd_u32)q, X, 1, tb, acc);
        float v = acc[0];
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (ln == 0 && live) y[o] = v;
    }
}
/* the n matrices' launch for rows r[] of gq (Stot rows of I, bdx_quant's form): 0 where the shared memory
 * does not hold the tables (the caller launches each), 1 done */
template <int T>
static int bd_gemv_batch_t(const BdBatch &P, int n, const bd_u32 *tab, int I, int O, int rowWords, const uint4 *gq, int Stot,
                           size_t smem_max, cudaStream_t st) {
    const int lpr = bd_lpr(I), rows_b = 256 / lpr;
    int bx = (O + rows_b - 1) / rows_b;
    if (bx > BD_GEMV_BLOCKS) bx = BD_GEMV_BLOCKS;
    /* the GQ form whether or not the single launch would take it: the same bits either way (bd_gemv_preq) */
    const size_t sm = (size_t)bd_tab_words(T) * 4;
    if (bd_gemv_i8_smem(T, I, 1) > smem_max || sm > smem_max) return 0;
    static unsigned raised;
    bd_smem_raise((const void *)bd_gemv_i8_bk<T>, sm, smem_max, &raised);
    coli_launch(bd_gemv_i8_bk<T>, dim3((unsigned)bx, 1u, (unsigned)n), 256, sm, st, P, tab, I, O, rowWords, lpr, gq, Stot);
    return 1;
}
static int bd_gemv_batch_launch(const BdBatch &P, int n, int fmt, const bd_u32 *tab, int I, int O, int rowWords, const uint4 *gq, int Stot,
                                size_t smem_max, cudaStream_t st) {
    if (n < 1 || n > BD_BATCH_MAX || !bd_fmt_ok(fmt) || I % 32 || I % BD_BLK[fmt - 100]) return 0;
    switch (fmt - 100) {
#define BD_BK_CASE(t) case t: return bd_gemv_batch_t<t>(P, n, tab, I, O, rowWords, gq, Stot, smem_max, st);
        BD_BK_CASE(6) BD_BK_CASE(7) BD_BK_CASE(8) BD_BK_CASE(10) BD_BK_CASE(11) BD_BK_CASE(12) BD_BK_CASE(13) BD_BK_CASE(14) BD_BK_CASE(16) BD_BK_CASE(17)
        BD_BK_CASE(18) BD_BK_CASE(19) BD_BK_CASE(20) BD_BK_CASE(21) BD_BK_CASE(22) BD_BK_CASE(23) BD_BK_CASE(29) BD_BK_CASE(41) BD_BK_CASE(42)
#undef BD_BK_CASE
        default: return 0;
    }
}

/* ---- one launch for the matrices of one type and width that read the same rows of x ---------------------------
 * A decode step's projections of one input (DeltaNet's qkv, z, b and a; an attention's q, k and v; a hyper-
 * connection's down and inject): up to BD_MULTI_MAX matrices against the same S rows of x (BD_GEMV_NR at most),
 * x quantized once for all of them (bd_xq_quant, bdx_quant's form). Block b works on matrix m for b in
 * [b0[m], b0[m+1]), its rows grid-strided over those blocks; a row's lanes, steps and sums are bd_gemv_i8_k's (lpr
 * from I alone) and the quantized x the same as each block's own, so every output has the bits its matrix's own
 * launch gives it. NW warps a block: 8, or 2 when the matrices have few rows (so they spread over the
 * multiprocessors: 256 rows of 8192 inputs were 33 blocks of eight warps). */
/* (BD_MULTI_MAX and BdMulti: above, before bd_gemv_q8e_mk) */
template <int T, int NR, int NW, bool GQ = true>
__global__ static void __launch_bounds__(NW * 32) bd_gemv_i8_mk(BdMulti P, const bd_u32 *__restrict__ tab, int I, int rowWords, int S,
                                                                int nr, int lpr, const uint4 *__restrict__ gq, const float *__restrict__ x) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    int m = 0;
    while (m + 1 < P.n && (int)blockIdx.x >= P.b0[m + 1]) m++;
    const bd_u32 *__restrict__ W = P.W[m];
    float *__restrict__ y = P.y[m];
    const int O = P.O[m], bx = (int)blockIdx.x - P.b0[m], nbx = P.b0[m + 1] - P.b0[m];
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int nb = I / 32, qr = bd_xq_row(I);
    BdX X;
    if (GQ) {   /* x quantized once for every block (bdx_quant_k) */
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
        const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)S * nb);
        X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, gxs + (size_t)s0 * 2 * nb, qr, nb};
    } else {    /* each block's rows of x quantized in its shared memory, as bd_gemv_i8_k's blocks do: the same bits */
        constexpr int TW = bd_tab_words(T);
        uint4 *xq = bd_sm4 + TW / 4;
        float *dx = reinterpret_cast<float *>(xq + nr * qr);
        int *xs = reinterpret_cast<int *>(dx + nr * nb);
        bdx_quant((P.xm[m] ? P.xm[m] : x) + (size_t)s0 * I, nrow, I, xq, dx, xs);
        X = {xq, dx, xs, qr, nb};
    }
    __syncthreads();   /* the tables, and the quantized rows */
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int stride = nbx * NW * rps, steps = I / 32;
    for (int o0 = (bx * NW + warp) * rps; o0 < O; o0 += stride) {
        const int o = o0 + sub;
        const bool live = o < O;
        const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
        for (int q = live ? ln : steps; q < steps; q += lpr)   /* none when the row is past O */ bdi_step<T, NR>(W + ro, (bd_u32)q, X, nrow, tb, acc);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (P.ep[m] == 1) { const float t = v / P.fc[m]; v = t * (1.f / (1.f + expf(-t))); }
            else if (P.ep[m] == 2) v = 2.f * (1.f / (1.f + expf(-(v / P.fc[m]))));
            if (ln == 0 && live) y[(size_t)(s0 + r) * O + o] = v;
        }
    }
}
/* bd_gemv_i8_mk for a few wide rows (a hyper-connection read's down and inject: 260 rows of 8192, one warp each left
 * 3.7 warps a multiprocessor and ran at half the card's bandwidth): KS warps a row, part p the steps ln + lpr (p + KS j)
 * of its lanes, each part's lanes added as the GEMV's, then the parts in order. Its own bits, the same for every S
 * (a decode step's rows and a verify's alike); x quantized once (bdx_quant_k) */
template <int T, int NR, int KS, bool GQ = true>
__global__ static void __launch_bounds__(256) bd_gemv_i8_mks(BdMulti P, const bd_u32 *__restrict__ tab, int I, int rowWords, int S,
                                                             int nr, int lpr, const uint4 *__restrict__ gq, const float *__restrict__ x) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    __shared__ float red[8][NR][32];
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    int m = 0;
    while (m + 1 < P.n && (int)blockIdx.x >= P.b0[m + 1]) m++;
    const bd_u32 *__restrict__ W = P.W[m];
    float *__restrict__ y = P.y[m];
    const int O = P.O[m], bx = (int)blockIdx.x - P.b0[m], nbx = P.b0[m + 1] - P.b0[m];
    const int s0 = (int)blockIdx.y * nr, nrow = min(nr, S - s0);
    const int nb = I / 32, qr = bd_xq_row(I);
    BdX X;
    if (GQ) {   /* x quantized once for every block (bdx_quant_k) */
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
        const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)S * nb);
        X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, gxs + (size_t)s0 * 2 * nb, qr, nb};
    } else {    /* the block's rows of x quantized in its shared memory (bd_gemv_i8_k's: the same bits), no launch of its own */
        constexpr int TW = bd_tab_words(T);
        uint4 *xq = bd_sm4 + TW / 4;
        float *dx = reinterpret_cast<float *>(xq + nr * qr);
        int *xs = reinterpret_cast<int *>(dx + nr * nb);
        bdx_quant(x + (size_t)s0 * I, nrow, I, xq, dx, xs);
        X = {xq, dx, xs, qr, nb};
    }
    __syncthreads();   /* the tables, and the quantized rows */
    constexpr int NWR = 8 / KS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, part = warp % KS, wr = warp / KS;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int stride = nbx * NWR * rps, steps = I / 32;
    for (int ob = bx * NWR * rps; ob < O; ob += stride) {   /* the block's rows: the same trip count in every warp */
        const int o = ob + wr * rps + sub;
        const bool live = o < O;
        const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.f;
        BD_STEP_UNROLL   /* the next steps' loads in flight: the same sums in the same order */
        for (int q = live ? ln + lpr * part : steps; q < steps; q += lpr * KS) bdi_step<T, NR>(W + ro, (bd_u32)q, X, nrow, tb, acc);
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float v = acc[r];
            for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (ln == 0) red[warp][r][sub] = v;
        }
        __syncthreads();
        if (part == 0 && ln == 0 && live) {
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                float v = red[warp][r][sub];
                #pragma unroll
                for (int pp = 1; pp < KS; pp++) v += red[warp + pp][r][sub];
                if (P.ep[m] == 1) { const float t = v / P.fc[m]; v = t * (1.f / (1.f + expf(-t))); }
                else if (P.ep[m] == 2) v = 2.f * (1.f / (1.f + expf(-(v / P.fc[m]))));
                y[(size_t)(s0 + r) * O + o] = v;
            }
        }
        __syncthreads();
    }
}
/* bd_gemv_i8_mk<8> (x quantized once, gq) for one row: each lane's steps (MS at most) and their x loaded first, then the
 * sums in bdi_step's order (COLI_BD_Q8_EARLY) */
template <int NW, int MS>
__global__ static void __launch_bounds__(NW * 32) bd_gemv_q8_mk(BdMulti P, int I, int rowWords, int S, int lpr, const uint4 *__restrict__ gq) {
    COLI_PDL_WAIT();
    int m = 0;
    while (m + 1 < P.n && (int)blockIdx.x >= P.b0[m + 1]) m++;
    const bd_u32 *__restrict__ W = P.W[m];
    float *__restrict__ y = P.y[m];
    const int O = P.O[m], bx = (int)blockIdx.x - P.b0[m], nbx = P.b0[m + 1] - P.b0[m];
    const int s0 = (int)blockIdx.y;
    const int nb = I / 32, qr = bd_xq_row(I);
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * qr);
    const BdX X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, nullptr, qr, nb};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int stride = nbx * NW * rps, steps = I / 32;
    for (int o0 = (bx * NW + warp) * rps; o0 < O; o0 += stride) {
        const int o = o0 + sub;
        const bool live = o < O;
        const bd_u32 *Wr = W + (size_t)(live ? o : O - 1) * rowWords;
        bd_u32 wv[MS][9];
        uint4 xa[MS], xb[MS];
        float xd[MS];
        #pragma unroll
        for (int j = 0; j < MS; j++) {
            const int q = ln + j * lpr;
            if (live && q < steps) {
                const bd_u32 a0 = ((bd_u32)q * 34u) >> 2;
                #pragma unroll
                for (int t = 0; t < 9; t++) wv[j][t] = bd_w(Wr, a0 + (bd_u32)t);
                xa[j] = X.q[bd_x4(2 * q)]; xb[j] = X.q[bd_x4(2 * q + 1)]; xd[j] = X.dx[q];
            }
        }
        float acc = 0.f;
        #pragma unroll
        for (int j = 0; j < MS; j++) {
            const int q = ln + j * lpr;
            if (live && q < steps) {
                int w[8]; float dq;
                bdq8_from9(wv[j], (bd_u32)q, w, dq);
                const int xw[8] = {(int)xa[j].x, (int)xa[j].y, (int)xa[j].z, (int)xa[j].w, (int)xb[j].x, (int)xb[j].y, (int)xb[j].z, (int)xb[j].w};
                int sa = 0;
                #pragma unroll
                for (int kq = 0; kq < 8; kq++) sa = bd_dp4a(w[kq], xw[kq], sa);
                acc = bdi_upd_1(acc, xd[j], dq, sa);
            }
        }
        float v = acc;
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (P.ep[m] == 1) { const float t = v / P.fc[m]; v = t * (1.f / (1.f + expf(-t))); }
        else if (P.ep[m] == 2) v = 2.f * (1.f / (1.f + expf(-(v / P.fc[m]))));
        if (ln == 0 && live) y[(size_t)s0 * O + o] = v;
    }
}
template <int T>
static int bd_gemv_multi_t(BdMulti P, const bd_u32 *tab, const float *x, int I, int rowWords, int S, size_t smem_max, cudaStream_t st) {
    const int nr = S < BD_GEMV_NR ? S : BD_GEMV_NR, lpr = bd_lpr(I);
    const size_t sm = (size_t)bd_tab_words(T) * 4;
    if (sm > smem_max) return 0;
    int most = 0;
    for (int k = 0; k < P.n; k++) most = P.O[k] > most ? P.O[k] : most;
    /* COLI_CUDA_MULTI_SPLIT=1: rows few and wide enough that a warp each leaves the card waiting (a row's warps 512 or
     * fewer, eight steps a lane or more), four warps a row (bd_gemv_i8_mks: their own bits, every S alike). Off: Qwen4's
     * HC down on an RTX PRO 4000 SFF came out even (T(1) 11.2 ms either way, a verify's 2 rows 1.21 against 1.23) */
    static int split = -1;
    if (split < 0) { const char *e = getenv("COLI_CUDA_MULTI_SPLIT"); split = e && *e == '1'; }
    const int split_on = split && most * lpr / 32 <= 8 * 64 && I / 32 / lpr >= 8;
    /* past BD_GEMV_NR rows (a lookup's verify, up to 8) only the split form: its bits for every S, as the GEMV's are the
     * multi launch's elsewhere */
    if (S > BD_GEMV_NR && !split_on) return 0;
    bool xm = false;
    for (int k = 0; k < P.n; k++) xm |= P.xm[k] != nullptr;
    if (xm && (S != 1 || split_on)) return 0;   /* inputs a matrix: one row, its blocks quantizing it (below) */
    if (split_on) {
        /* x quantized in each block where its rows fit in shared memory (no bdx_quant_k launch), else once */
        /* the blocks' sums (red, static: 8 warps x NR rows x 32) count against the block's shared memory too: past 48 KiB
         * in all the launch needs the opt-in, else it fails (a verify of 4 rows went back to the GEMV, other bits) */
        const size_t smx = bd_gemv_i8_smem(T, I, nr), red_b = (size_t)8 * BD_GEMV_NR * 32 * sizeof(float);
        /* one row (a decode step's): its blocks quantize it, no bdx_quant_k launch; a verify's rows once for every block
         * (130 blocks quantizing 2 x 8192 each cost its 2-row step 4 %): the same codes either way */
        const int inb = nr == 1 && smx + red_b <= smem_max;
        const uint4 *gq = inb ? nullptr : bd_xq_quant(x, S, I, st);
        if (!inb && !gq) return 0;
        const int rows_b = 2 * (32 / lpr);   /* 8 warps, 4 a row */
        int tot = 0;
        for (int k = 0; k < P.n; k++) {
            int bx = (P.O[k] + rows_b - 1) / rows_b;
            if (bx > 4 * BD_GEMV_BLOCKS) bx = 4 * BD_GEMV_BLOCKS;
            P.b0[k] = tot; tot += bx;
        }
        P.b0[P.n] = tot;
        const dim3 g((unsigned)tot, (unsigned)((S + nr - 1) / nr));
#define BD_MS(NR_, GQ_, SM_) do { static unsigned raised; bd_smem_raise((const void *)bd_gemv_i8_mks<T, NR_, 4, GQ_>, (SM_) + red_b, smem_max - red_b, &raised); \
        coli_launch(bd_gemv_i8_mks<T, NR_, 4, GQ_>, g, 256, SM_, st, P, tab, I, rowWords, S, nr, lpr, gq, x); } while (0)
        if (inb) { if (nr > 1) BD_MS(BD_GEMV_NR, false, smx); else BD_MS(1, false, smx); }
        else { if (nr > 1) BD_MS(BD_GEMV_NR, true, sm); else BD_MS(1, true, sm); }
#undef BD_MS
        return 1;
    }
    /* two warps a block when 8-warp blocks would leave most multiprocessors idle */
    const int nw = most * lpr / 32 <= 8 * 64 ? 2 : 8, rows_b = nw * 32 / lpr;
    int tot = 0;
    for (int k = 0; k < P.n; k++) {
        int bx = (P.O[k] + rows_b - 1) / rows_b;
        if (bx > BD_GEMV_BLOCKS * (8 / nw)) bx = BD_GEMV_BLOCKS * (8 / nw);
        P.b0[k] = tot; tot += bx;
    }
    P.b0[P.n] = tot;
    const dim3 g((unsigned)tot, (unsigned)((S + nr - 1) / nr));
    /* eight-warp blocks over rows of 4096 inputs or fewer quantize x themselves (no bdx_quant_k launch: DeltaNet's qkv,
     * z, b and a, an attention's q, k and v, as their single GEMVs did); two-warp blocks and wider rows read it
     * quantized once */
    const size_t smx = bd_gemv_i8_smem(T, I, nr);
    if (nw == 8 && I <= 4096 && smx <= smem_max && T == 8 && S == 1 && bd_q8_early_on() && (I / 32 + lpr - 1) / lpr <= 4) {
        static unsigned raised;   /* Q8_0, one row: the loads first (bd_gemv_q8e_mk) */
        const size_t se = bd_x_bytes(I, 1);
        bd_smem_raise((const void *)bd_gemv_q8e_mk<8, 4, false>, se, smem_max, &raised);
        coli_launch(bd_gemv_q8e_mk<8, 4, false>, g, 256, se, st, P, I, rowWords, (const uint4 *)nullptr, x);
        return 1;
    }
    if (nw == 8 && I <= 4096 && smx <= smem_max) {
#define BD_MKS(NR_) do { static unsigned raised; bd_smem_raise((const void *)bd_gemv_i8_mk<T, NR_, 8, false>, smx, smem_max, &raised); \
        coli_launch(bd_gemv_i8_mk<T, NR_, 8, false>, g, 256, smx, st, P, tab, I, rowWords, S, nr, lpr, (const uint4 *)nullptr, x); } while (0)
        if (nr > 1) BD_MKS(BD_GEMV_NR); else BD_MKS(1);
#undef BD_MKS
        return 1;
    }
    if (xm) return 0;
    const uint4 *gq = bd_xq_quant(x, S, I, st);
    if (!gq) return 0;
    if (T == 8 && nw == 2 && bd_q8_early_on() && (I / 32 + lpr - 1) / lpr <= 8) {
        /* Q8_0's wide rows (COLI_BD_Q8_EARLY): the loads first, in registers, a block's rows one of x's (a verify's rows
         * read the weights from the L2 after the first: Qwen4's HC down 2 rows 11.3 -> 8.0 us, 4 rows 15.5 -> 11.8) */
        coli_launch(bd_gemv_q8_mk<2, 8>, dim3(g.x, (unsigned)S), 64, 0, st, P, I, rowWords, S, lpr, gq);
        return 1;
    }
#define BD_MK(NR_, NW_) do { static unsigned raised; bd_smem_raise((const void *)bd_gemv_i8_mk<T, NR_, NW_>, sm, smem_max, &raised); \
        coli_launch(bd_gemv_i8_mk<T, NR_, NW_>, g, NW_ * 32, sm, st, P, tab, I, rowWords, S, nr, lpr, gq, x); } while (0)
    if (nr > 1) { if (nw == 2) BD_MK(BD_GEMV_NR, 2); else BD_MK(BD_GEMV_NR, 8); }
    else { if (nw == 2) BD_MK(1, 2); else BD_MK(1, 8); }
#undef BD_MK
    return 1;
}
/* P.n matrices of type fmt, width I, row words rowWords, against the same S rows of x: 1 launched, 0 not taken (a type
 * without the integer form, I not a multiple of its block, more rows than BD_GEMV_NR, no scratch) */
static int bd_gemv_multi_launch(const BdMulti &P, int fmt, const bd_u32 *tab, const float *x, int I, int rowWords, int S,
                                size_t smem_max, cudaStream_t st) {
    if (P.n < 1 || P.n > BD_MULTI_MAX || S < 1 || S > 2 * BD_GEMV_NR || !bd_fmt_ok(fmt) || I % 32 || I % BD_BLK[fmt - 100]) return 0;
    switch (fmt - 100) {
#define BD_MK_CASE(t) case t: return bd_gemv_multi_t<t>(P, tab, x, I, rowWords, S, smem_max, st);
        BD_MK_CASE(6) BD_MK_CASE(7) BD_MK_CASE(8) BD_MK_CASE(10) BD_MK_CASE(11) BD_MK_CASE(12) BD_MK_CASE(13) BD_MK_CASE(14) BD_MK_CASE(16) BD_MK_CASE(17)
        BD_MK_CASE(18) BD_MK_CASE(19) BD_MK_CASE(20) BD_MK_CASE(21) BD_MK_CASE(22) BD_MK_CASE(23) BD_MK_CASE(29) BD_MK_CASE(41) BD_MK_CASE(42)
#undef BD_MK_CASE
        default: return 0;
    }
}
/* S rows of I (packed) quantized into the stream's scratch as bdx_quant's form, the scratch's record
 * set to them; NULL: no scratch */
static const uint4 *bd_xq_quant_rows(const float *x, int S, int I, cudaStream_t st, int xr = 0) {   /* xr: row stride (0: I) */
    BdXqHeld *h = nullptr;
    uint4 *gq = (uint4 *)bd_xq_scratch(st, bd_x_bytes(I, S), &h);
    if (!gq) return nullptr;
    h->x.store(nullptr, std::memory_order_relaxed);
    bdx_quant_launch(x, S, I, xr > 0 ? xr : I, gq, st);
    h->S = S; h->I = I;
    /* Publish the shape with the pointer, as in bd_xq_quant. A packed call cannot reuse strided rows. */
    h->x.store(xr > 0 && xr != I ? nullptr : x, std::memory_order_release);
    return gq;
}
#endif
