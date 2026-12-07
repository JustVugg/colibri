/* backend_cuda_ink2_common.cuh -- what the other backend_cuda_ink2_*.cuh files share, included first by
 * backend_cuda.cu after the backend's own kernels, whose helpers and context (DeviceContext, bd_*) it uses:
 *   switches         the kernels' attributes, set once (the variables are inkling2_switches.h's);
 *   device helpers   cp.async, the FP4 decode, BF16 to TF32 fragments;
 *   memory           the prompt's scratch, the part of L2 kept for the experts, the L2 discards. */

/* ---- switches: the kernels' attributes ------------------------------------------------------------ */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
static inline int ink2_gq_exact_on(void) {
    const char *ef = std::getenv("COLI_CUDA_BD_FLOAT"), *eq = std::getenv("GQ_EXACT");
    return (ef && *ef == '1') || (eq && *eq == '1');
}

static unsigned g_ink2_q8_5mat_64 = 0, g_ink2_q8_5mat_128 = 0, g_ink2_q8_5mat_256 = 0;
static unsigned g_ink2_q8_5mat_p16_64 = 0, g_ink2_q8_5mat_p16_128 = 0, g_ink2_q8_5mat_p16_256 = 0;
static unsigned g_ink2_f32t_carve = 0;

/* ---- device helpers ------------------------------------------------------------------------------ */

#if HCM_BODY
__device__ __forceinline__ void hcm_cp8(unsigned dst, const void *src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void hcm_cp4(unsigned dst, const void *src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
#endif

__device__ __forceinline__ void bd_nvfp4_dec4f(bd_u32 w0, bd_u32 w1, int j4, float &f0, float &f1, float &f2, float &f3) {
    const __half2 k32k = bd_u2h(0x78007800u), z0 = bd_u2h(0u);
    auto d2 = [&](bd_u32 u) -> float2 {
        const bd_u32 raw = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
        return __half22float2(__hfma2(bd_u2h(raw), k32k, z0));
    };
    bd_u32 p0, p1;
    if (j4 == 0)      { p0 = __byte_perm(w0, 0u, 0x1404u) << 4; p1 = __byte_perm(w0, 0u, 0x3424u) << 4; }
    else if (j4 == 1) { p0 = __byte_perm(w1, 0u, 0x1404u) << 4; p1 = __byte_perm(w1, 0u, 0x3424u) << 4; }
    else if (j4 == 2) { p0 = __byte_perm(w0, 0u, 0x1404u);      p1 = __byte_perm(w0, 0u, 0x3424u); }
    else              { p0 = __byte_perm(w1, 0u, 0x1404u);      p1 = __byte_perm(w1, 0u, 0x3424u); }
    const float2 a = d2(p0), b = d2(p1);
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

/* the most windows a visit-major super-batch takes */
#define INK2_VM_MAX_WINS 32


/* Inkling-2 FP32 GEMV (1-barrier exact binary tree + compile-time 9-load / 9+9-load unroll for I=2304/4608).
 * Strictly bit-identical to ::f32_gemv_k (same stride-256 fmaf order and exact 256-leaf binary tree). */
__device__ __forceinline__ float ink2_f32_weight(float v) { return v; }
__device__ __forceinline__ float ink2_f32_weight(uint16_t v) { return __uint_as_float((unsigned)v << 16); }

#if F32T_BODY
/* the byte offset of 16-byte chunk c in 32-byte row r, the two chunks swapped in every other group of four rows */
__device__ __forceinline__ unsigned ink2_swz32(int r, int c) {
    return (unsigned)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}
__device__ __forceinline__ void bf16_ldm_to_tf32(bd_u32 r_pack, int lane, bd_u32 &b0, bd_u32 &b1) {
    const int base = lane & ~3, tig = lane & 3;
    const bd_u32 p0 = __shfl_sync(0xffffffffu, r_pack, base + (tig >> 1));
    const bd_u32 p1 = __shfl_sync(0xffffffffu, r_pack, base + 2 + (tig >> 1));
    b0 = (tig & 1) ? (p0 & 0xffff0000u) : (p0 << 16);
    b1 = (tig & 1) ? (p1 & 0xffff0000u) : (p1 << 16);
}

__device__ __forceinline__ void bf16_mt_to_tf32(bd_u32 r_pack, bd_u32 &b0, bd_u32 &b1) {
    b0 = r_pack << 16;
    b1 = r_pack & 0xffff0000u;
}
#endif

/* ---- memory: the prompt's scratch, L2 ------------------------------------------------------------ */

static inline void ink2_set_smem_carve(const void *fn, int smem, unsigned *mask, int dev) {
    if (dev < 32 && !(*mask & (1u << dev))) {
        if (smem > 46 * 1024)
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        *mask |= 1u << dev;
    }
}

#endif
