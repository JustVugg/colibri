/* backend_cuda_ink2_common.cuh -- what the other backend_cuda_ink2_*.cuh files share, included first by
 * backend_cuda.cu after the backend's own kernels, whose helpers and context (DeviceContext, bd_*) it uses:
 *   switches         the kernels' attributes, set once (the variables are inkling2_switches.h's);
 *   device helpers   cp.async, the FP4 decode, BF16 to TF32 fragments;
 *   memory           the prompt's scratch, the part of L2 kept for the experts, the L2 discards. */

/* ---- switches: the kernels' attributes ------------------------------------------------------------ */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* one mask per kernel instance: the devices (one bit each) where ink2_set_smem_carve() has set its shared memory.
 * The names say the family (nv, q8, imma, hcm), the matrix (gu, dn) and the template variant (vN, rows, 5m, sk) */
static unsigned g_ink2_nv8, g_ink2_nv15;
static unsigned g_ink2_nvz8_gu, g_ink2_nvz15_gu;
static unsigned g_ink2_gu15_situ;
static unsigned g_ink2_q8_8, g_ink2_q8_15, g_ink2_q8_8_u, g_ink2_q8_15_u;
static unsigned g_ink2_hcm64_ns, g_ink2_hcm64, g_ink2_hcm128, g_ink2_hcm256;
static unsigned g_ink2_nvhcm64_ns, g_ink2_nvhcm64, g_ink2_nvhcm128;
static unsigned g_ink2_mixed_gu, g_ink2_mixed_dn;
static unsigned g_ink2_nv_gu_xs, g_ink2_nv_gu_nx, g_ink2_nv_dn, g_ink2_q8_gu, g_ink2_q8_dn;
static unsigned g_ink2_nv_gu_v0, g_ink2_nv_dn_v0, g_ink2_q8_gu_rows, g_ink2_q8_dn_rows;
static unsigned g_ink2_nv_gu_v1, g_ink2_nv_dn_v1, g_ink2_q8_gu_rows_v1, g_ink2_q8_dn_rows_v1;
static unsigned g_ink2_nv_gu_v3, g_ink2_nv_dn_v3, g_ink2_imma_gu_v1, g_ink2_imma_dn_v1;
static unsigned g_ink2_nv_gu_v4, g_ink2_nv_dn_v4, g_ink2_imma_gu_v2, g_ink2_imma_dn_v2;
static unsigned g_ink2_imma_5m128, g_ink2_imma_sk128;
static unsigned g_ink2_imma_sk_128, g_ink2_imma_5m_128;
static inline int ink2_gq_exact_on(void) {
    const char *ef = std::getenv("COLI_CUDA_BD_FLOAT"), *eq = std::getenv("GQ_EXACT");
    return (ef && *ef == '1') || (eq && *eq == '1');
}
static unsigned g_ink2_nvc64_g, g_ink2_nvc64_d, g_ink2_nvc128_64_g, g_ink2_nvc128_64_d, g_ink2_nvc128_ns1_g, g_ink2_nvc128_ns1_d;
static unsigned g_ink2_q8ns64_g, g_ink2_q8ns64_d, g_ink2_q8ns128_g, g_ink2_q8ns128_d, g_ink2_q8ns1_128, g_ink2_q8ns1_256;

static unsigned g_ink2_moe_cp_carve = 0;

/* COLI_CUDA_INK2_MOE_CP=0: the one-row decode's experts without their cp.async kernels; g_ink2_moe_cp, which
 * test_cuda_bd.cu sets, overrides it */
static int g_ink2_moe_cp = -1;
static inline int ink2_moe_cp_on(void) {
    if (g_ink2_moe_cp >= 0) return g_ink2_moe_cp;
    static int env = -1;
    if (env < 0) { const char *e = std::getenv("COLI_CUDA_INK2_MOE_CP"); env = !(e && *e == '0'); }
    return env;
}

static unsigned g_ink2_q8_5mat_64 = 0, g_ink2_q8_5mat_128 = 0, g_ink2_q8_5mat_256 = 0;
static unsigned g_ink2_q8_5mat_p16_64 = 0, g_ink2_q8_5mat_p16_128 = 0, g_ink2_q8_5mat_p16_256 = 0;
static unsigned g_ink2_f32t_carve = 0;

/* the NVFP4 expert tiles' flags. Bit 2: in the rows path's 128-row tiles, an expert's weights are loaded with
 * ld.global.cg, and kept in L2, instead of __ldcs, when at least as many row tiles as bits 4-7 hold read them */
static inline uint32_t ink2_moe_tile_flags(void) {
    return (ink2_prefill_gemm_tiles_on() ? 4u : 0u) | (2u << 4);
}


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

__global__ static void __launch_bounds__(256) ink2_discard_l2_lines_k(void *ptr_128b_aligned, size_t num_lines_128b) {
    COLI_PDL_WAIT();
    char *p = static_cast<char *>(ptr_128b_aligned);
    for (size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x; idx < num_lines_128b; idx += (size_t)gridDim.x * 256u) {
        ink2_discard_128b(p + (idx << 7));
    }
}

static int ink2_pf_reserve_droute(DeviceContext *ctx, size_t need, cudaStream_t st) {
    if (ctx->ink2_pf_droute_cap >= need) return 1;
    if (ctx->ink2_pf_droute) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        cudaFree(ctx->ink2_pf_droute);
        ctx->ink2_pf_droute = nullptr; ctx->ink2_pf_droute_cap = 0;
    }
    size_t want = (need + 4095u) & ~(size_t)4095u;
    if (want < (256u << 10)) want = 256u << 10;
    if (cudaMalloc(&ctx->ink2_pf_droute, want) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cudaMemsetAsync(ctx->ink2_pf_droute, 0, 256u * sizeof(int), st) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(ctx->ink2_pf_droute);
        ctx->ink2_pf_droute = nullptr;
        return 0;
    }
    ctx->ink2_pf_droute_cap = want;
    return 1;
}

static int ink2_pf_reserve_dev(float **p, size_t *cap, size_t need, cudaStream_t st) {
    if (*cap >= need) return 1;
    if (*p) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        cudaFree(*p);
        *p = nullptr; *cap = 0;
    }
    if (cudaMalloc(p, need) != cudaSuccess) { (void)cudaGetLastError(); *p = nullptr; *cap = 0; return 0; }
    *cap = need;
    return 1;
}
static int ink2_pf_reserve_meta_slot(void **dmeta, void **hmeta, size_t *cap, size_t need, cudaStream_t st) {
    if (*cap >= need) return 1;
    if (*dmeta || *hmeta) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        if (*dmeta) cudaFree(*dmeta);
        if (*hmeta) cudaFreeHost(*hmeta);
        *dmeta = *hmeta = nullptr;
        *cap = 0;
    }
    size_t want = (need + 4095u) & ~(size_t)4095u;
    if (want < (256u << 10)) want = 256u << 10;
    if (cudaMalloc(dmeta, want) != cudaSuccess ||
        cudaHostAlloc(hmeta, want, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        if (*dmeta) cudaFree(*dmeta);
        if (*hmeta) cudaFreeHost(*hmeta);
        *dmeta = *hmeta = nullptr;
        return 0;
    }
    *cap = want;
    return 1;
}
static int ink2_pf_reserve_meta(DeviceContext *ctx, size_t need, cudaStream_t st) {
    return ink2_pf_reserve_meta_slot(&ctx->ink2_pf_dmeta, &ctx->ink2_pf_hmeta, &ctx->ink2_pf_meta_cap, need, st);
}

static inline void ink2_set_smem_carve(const void *fn, int smem, unsigned *mask, int dev) {
    if (dev < 32 && !(*mask & (1u << dev))) {
        if (smem > 46 * 1024)
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        *mask |= 1u << dev;
    }
}

static void ink2_pf_l2_unbind(DeviceContext *ctx, cudaStream_t st) {
    if (!ctx || !ctx->ink2_l2_win_st || ctx->ink2_l2_win_bytes == 0) return;
    cudaStreamAttrValue z = {};
    (void)cudaStreamSetAttribute(st ? st : ctx->ink2_l2_win_st, cudaStreamAttributeAccessPolicyWindow, &z);
    (void)cudaGetLastError();
    ctx->ink2_l2_win_ptr = nullptr;
    ctx->ink2_l2_win_bytes = 0;
    ctx->ink2_l2_win_st = nullptr;
    ctx->ink2_l2_win_miss = -1;
}

static int ink2_pf_l2_reserve(DeviceContext *ctx, cudaStream_t st, size_t arena_bytes) {
    if (!ctx) return 0;
    if (arena_bytes == 0) {
        ink2_pf_l2_unbind(ctx, st);
        if (ctx->ink2_pf_l2_arena) {
            if (cudaStreamSynchronize(st) == cudaSuccess) {
                cudaFree(ctx->ink2_pf_l2_arena);
                ctx->ink2_pf_l2_arena = nullptr;
                ctx->ink2_pf_l2_cap = 0;
            }
            (void)cudaGetLastError();
        }
        return 1;
    }
    if (ctx->ink2_pf_l2_cap < arena_bytes) {
        if (ctx->ink2_pf_l2_arena) {
            ink2_pf_l2_unbind(ctx, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
            cudaFree(ctx->ink2_pf_l2_arena);
            ctx->ink2_pf_l2_arena = nullptr;
            ctx->ink2_pf_l2_cap = 0;
        }
        size_t want = (arena_bytes + 65535u) & ~(size_t)65535u;
        if (want < (4u << 20)) want = 4u << 20;
        if (cudaMalloc(&ctx->ink2_pf_l2_arena, want) != cudaSuccess) {
            (void)cudaGetLastError();
            ctx->ink2_pf_l2_arena = nullptr;
            ctx->ink2_pf_l2_cap = 0;
            return 0;
        }
        ctx->ink2_pf_l2_cap = want;
    }
    return 1;
}

static int ink2_pf_l2_reserve_and_bind(DeviceContext *ctx, cudaStream_t st, size_t arena_bytes, bool force_normal_miss = false) {
    if (!ink2_pf_l2_reserve(ctx, st, arena_bytes)) return 0;
    if (ctx->ink2_l2_persist_max > 0 && ctx->ink2_l2_win_max > 0) {
        if (!ctx->ink2_l2_limit_set) {
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ctx->ink2_l2_persist_max);
            (void)cudaGetLastError();
            ctx->ink2_l2_limit_set = 1;
        }
        size_t win = ctx->ink2_pf_l2_cap;
        if (win > ctx->ink2_l2_persist_max) win = ctx->ink2_l2_persist_max;
        if (win > ctx->ink2_l2_win_max)     win = ctx->ink2_l2_win_max;
        win &= ~(size_t)127u;
        const int want_norm = force_normal_miss ? 1 : 0;
        if (win > 0 && (ctx->ink2_l2_win_st != st || ctx->ink2_l2_win_ptr != ctx->ink2_pf_l2_arena ||
                        ctx->ink2_l2_win_bytes != win || ctx->ink2_l2_win_miss != want_norm)) {
            cudaStreamAttrValue attr = {};
            attr.accessPolicyWindow.base_ptr  = ctx->ink2_pf_l2_arena;
            attr.accessPolicyWindow.num_bytes = win;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = want_norm ? cudaAccessPropertyNormal : cudaAccessPropertyStreaming;
            (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
            (void)cudaGetLastError();
            ctx->ink2_l2_win_st = st;
            ctx->ink2_l2_win_ptr = ctx->ink2_pf_l2_arena;
            ctx->ink2_l2_win_bytes = win;
            ctx->ink2_l2_win_miss = want_norm;
        }
    }
    return 1;
}

extern "C" int coli_cuda_ink2_discard_l2_async(int device, void *ptr, size_t bytes, void *stream) {
    if (fault_injected()) return 0;
    if (!ptr || bytes < 128u || !ink2_prefill_moe_tiles_on()) return 1;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return 1;
    const uintptr_t p0 = ((uintptr_t)ptr + 127u) & ~(uintptr_t)127u;
    const uintptr_t p1 = ((uintptr_t)ptr + bytes) & ~(uintptr_t)127u;
    if (p1 > p0) {
        const size_t n_lines = (size_t)((p1 - p0) >> 7);
        unsigned gx = (unsigned)((n_lines + 255u) >> 8);
        if (gx > 1024u) gx = 1024u;
        coli_launch(ink2_discard_l2_lines_k, gx, 256, 0, (cudaStream_t)stream, reinterpret_cast<void *>(p0), n_lines);
        return cuda_ok(cudaGetLastError(), "ink2 discard l2 launch") ? 1 : 0;
    }
    return 1;
}
#else
extern "C" int coli_cuda_ink2_discard_l2_async(int, void *, size_t, void *) { return 1; }
#endif
