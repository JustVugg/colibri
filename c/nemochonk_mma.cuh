/* nemochonk_mma.cuh: the warp-level tensor-core instructions nemochonk_cuda.cu uses (f16 m16n8k16, e4m3 and s8
 * m16n8k32, ldmatrix x4 transposed), and the same done with shuffles where there are none (NC_EMU_MMA; AMD).
 * tests/nc_mma_check.cu checks both against a CPU product. */
#pragma once
#include <stdint.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif
/* dp4a, the four signed byte products of two words summed, came with sm_61: a Pascal sm_60 card (P100) takes the
 * same sum in scalar code, in the device pass only, wherever nemochonk_cuda.cu and nc_dot_s8 below call it (#3666) */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610 && !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
__device__ __forceinline__ int nc_dp4a_sw(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i) * (int)(int8_t)(b >> i);
    return c;
}
#define __dp4a(a, b, c) nc_dp4a_sw((int)(a), (int)(b), (int)(c))
#endif
/* ---- the tensor-core instructions without tensor cores (AMD's RDNA2 has none; NC_EMU_MMA=1 builds them on a
 * CUDA card too, to check them against the real ones). A warp's fragments are where the PTX ISA puts them:
 * lane = 4 g + t; an m16n8 tile's C rows g and g + 8, columns 2t and 2t + 1; A's rows g and g + 8, B's column g.
 * Each lane gathers the A row pieces and the B column pieces it needs from the lanes holding them, by shuffles,
 * and sums in f32 (int32 for s8): the same products, the f32 sums in another order ---- */
#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && !defined(NC_EMU_MMA)
#define NC_EMU_MMA 1
#endif
/* CUDA cards older than an instruction take its shuffle version, chosen per instruction in the device pass:
 * ldmatrix needs sm_75, the f16 m16n8k16 and s8 m16n8k32 sm_80, the e4m3 m16n8k32 sm_89. On sm_70 (V100)
 * all four are shuffles; sm_80 and newer keep every instruction they have. */
#if defined(NC_EMU_MMA)
#define NC_SW_LDSM 1
#define NC_SW_MMA 1
#define NC_SW_E4M3 1
#elif defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ < 750
#define NC_SW_LDSM 1
#endif
#if __CUDA_ARCH__ < 800
#define NC_SW_MMA 1
#endif
#if __CUDA_ARCH__ < 890
#define NC_SW_E4M3 1
#endif
#endif
#if defined(NC_SW_LDSM) || defined(NC_SW_MMA) || defined(NC_SW_E4M3)
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define NC_SHFL(v, l) __shfl((v), (l), 32)
#else
#define NC_SHFL(v, l) __shfl_sync(0xffffffffu, (v), (l))
#endif
__device__ __forceinline__ float2 nc_h2(uint32_t u) { __half2 h = *reinterpret_cast<__half2 *>(&u); return __half22float2(h); }
__device__ __forceinline__ float nc_e4m3(uint32_t b) {   /* an e4m3 (fn) byte: sign, 4 exponent bits (bias 7), 3 mantissa */
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : (float)m * 0.001953125f;   /* 2^-9 */
    if (e == 15 && m == 7) v = __uint_as_float(0x7fc00000u);
    return b & 128 ? -v : v;
}
__device__ __forceinline__ float nc_dot_e4m3(uint32_t a, uint32_t b) {
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i += 8) r += nc_e4m3((a >> i) & 255) * nc_e4m3((b >> i) & 255);
    return r;
}
__device__ __forceinline__ int nc_dot_s8(uint32_t a, uint32_t b, int c) {
#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && defined(__dp4a)
    return __dp4a(a, b, c);   /* nemochonk_cuda.cu's: the AMD dot instruction */
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i) * (int)(int8_t)(b >> i);
    return c;
#else
    return __dp4a((int)a, (int)b, c);
#endif
}
#endif

__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#ifdef NC_SW_MMA
    /* A [16 x 16] f16 by rows: a0 row g k 2t..2t+1, a1 row g+8, a2 row g k 2t+8.., a3 row g+8; B [16 x 8]: b0 k 2t.., b1 k
     * 2t+8.., column g */
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int la = g * 4 + u, l0 = 2 * t * 4 + u, l1 = (2 * t + 1) * 4 + u;
        const float2 A0 = nc_h2(NC_SHFL(a[0], la)), A1 = nc_h2(NC_SHFL(a[1], la)), A2 = nc_h2(NC_SHFL(a[2], la)), A3 = nc_h2(NC_SHFL(a[3], la));
        const float2 B00 = nc_h2(NC_SHFL(b0, l0)), B01 = nc_h2(NC_SHFL(b1, l0)), B10 = nc_h2(NC_SHFL(b0, l1)), B11 = nc_h2(NC_SHFL(b1, l1));
        c[0] += A0.x * B00.x + A0.y * B00.y + A2.x * B01.x + A2.y * B01.y;
        c[1] += A0.x * B10.x + A0.y * B10.y + A2.x * B11.x + A2.y * B11.y;
        c[2] += A1.x * B00.x + A1.y * B00.y + A3.x * B01.x + A3.y * B01.y;
        c[3] += A1.x * B10.x + A1.y * B10.y + A3.x * B11.x + A3.y * B11.y;
    }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(NC_SW_E4M3) && !defined(NC_SW_MMA)
/* four e4m3 bytes as two pairs of halves, exactly: the sign to bit 15, exponent and mantissa 3 bits down (bias 7 against
 * 15: the value times 2^8 after, subnormals included) */
__device__ __forceinline__ void nc_e4m3x4_h(uint32_t x, uint32_t &lo, uint32_t &hi) {
    const __half2 k = __halves2half2(__float2half(256.f), __float2half(256.f));
    const uint32_t l = ((x & 0x80u) << 8) | ((x & 0x7fu) << 7) | ((x & 0x8000u) << 16) | ((x & 0x7f00u) << 15);
    const uint32_t y = x >> 16;
    const uint32_t h = ((y & 0x80u) << 8) | ((y & 0x7fu) << 7) | ((y & 0x8000u) << 16) | ((y & 0x7f00u) << 15);
    __half2 a = __hmul2(*reinterpret_cast<const __half2 *>(&l), k), b = __hmul2(*reinterpret_cast<const __half2 *>(&h), k);
    lo = *reinterpret_cast<uint32_t *>(&a); hi = *reinterpret_cast<uint32_t *>(&b);
}
__device__ __forceinline__ void nc_mma_f16k16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ void mma_e4m3(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
#if defined(NC_SW_E4M3) && !defined(NC_SW_MMA)
    /* (sm_80 - sm_88) two f16 products of k16: a lane's 4 bytes k 4t..4t+3 as the f16 fragment's k 2t, 2t+1 (the first
     * pair) and 2t+8, 2t+9 (the second), in A and B alike: the same sums as the e4m3 product's, the halves exact */
    uint32_t al[4], ah[4], bl0, bh0, bl1, bh1;
#pragma unroll
    for (int i = 0; i < 4; i++) nc_e4m3x4_h(a[i], al[i], ah[i]);
    nc_e4m3x4_h(b0, bl0, bh0); nc_e4m3x4_h(b1, bl1, bh1);
    nc_mma_f16k16(c, al[0], al[1], ah[0], ah[1], bl0, bh0);
    nc_mma_f16k16(c, al[2], al[3], ah[2], ah[3], bl1, bh1);
#elif defined(NC_SW_E4M3)
    /* A [16 x 32] bytes: a0 row g k 4t..4t+3, a1 row g+8, a2 row g k 4t+16.., a3 row g+8; B: b0 k 4t.., b1 k 4t+16.., column g */
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int la = g * 4 + u, l0 = 2 * t * 4 + u, l1 = (2 * t + 1) * 4 + u;
        const uint32_t A0 = NC_SHFL(a[0], la), A1 = NC_SHFL(a[1], la), A2 = NC_SHFL(a[2], la), A3 = NC_SHFL(a[3], la);
        const uint32_t B00 = NC_SHFL(b0, l0), B01 = NC_SHFL(b1, l0), B10 = NC_SHFL(b0, l1), B11 = NC_SHFL(b1, l1);
        c[0] += nc_dot_e4m3(A0, B00) + nc_dot_e4m3(A2, B01);
        c[1] += nc_dot_e4m3(A0, B10) + nc_dot_e4m3(A2, B11);
        c[2] += nc_dot_e4m3(A1, B00) + nc_dot_e4m3(A3, B01);
        c[3] += nc_dot_e4m3(A1, B10) + nc_dot_e4m3(A3, B11);
    }
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
#ifdef NC_SW_LDSM
    /* four 8 x 8 matrices of halves, lane 8i + j giving row j of matrix i; transposed: a lane takes column g of rows
     * 2t and 2t + 1 (the first in the low half) */
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const unsigned long long me = (unsigned long long)p;
    uint32_t r[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half *lo = (const __half *)NC_SHFL(me, 8 * i + 2 * t), *hi = (const __half *)NC_SHFL(me, 8 * i + 2 * t + 1);
        const uint16_t a = __half_as_ushort(lo[g]), b = __half_as_ushort(hi[g]);
        r[i] = (uint32_t)a | (uint32_t)b << 16;
    }
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
#else
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}
__device__ __forceinline__ void mma_s8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#ifdef NC_SW_MMA
    /* as mma_e4m3's fragments, int8 bytes and int32 sums: exact */
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int la = g * 4 + u, l0 = 2 * t * 4 + u, l1 = (2 * t + 1) * 4 + u;
        const uint32_t A0 = NC_SHFL(a[0], la), A1 = NC_SHFL(a[1], la), A2 = NC_SHFL(a[2], la), A3 = NC_SHFL(a[3], la);
        const uint32_t B00 = NC_SHFL(b0, l0), B01 = NC_SHFL(b1, l0), B10 = NC_SHFL(b0, l1), B11 = NC_SHFL(b1, l1);
        c[0] = nc_dot_s8(A2, B01, nc_dot_s8(A0, B00, c[0]));
        c[1] = nc_dot_s8(A2, B11, nc_dot_s8(A0, B10, c[1]));
        c[2] = nc_dot_s8(A3, B01, nc_dot_s8(A1, B00, c[2]));
        c[3] = nc_dot_s8(A3, B11, nc_dot_s8(A1, B10, c[3]));
    }
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
