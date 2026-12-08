/* cuda_ink2c_common.cuh -- what the other cuda_ink2c_*.cuh files share, included first by cuda_inkc.cuh after
 * Inkling's kernels (it uses cuda_chain.cu's CcCtx, live(), fp(), fpw() and launched()):
 *   entry points     the backend's functions that Inkling-2's ops call (backend_cuda_ink2_*.cuh);
 *   switches         the prompt's, from inkling2_switches.h;
 *   device helpers   cp.async, K/V loads, Q8 quantization, sums in a fixed order, tensor-core fragments,
 *                    warp shuffles for CUDA and HIP;
 *   host helpers     the card's probe, the L2 discards, FP32 to FP16, a buffer's view;
 *   the decode graph a decode step captured once and replayed as a CUDA graph. */

#include "cuda_ink2_device.cuh"    /* shared-memory copies, L2 discard and signed-byte packing */

/* ---- the backend's entry points ------------------------------------------------------------------ */

extern "C" int coli_cuda_ink2_prefill_moe_async(int device, const float *x, float *y,
                                                const CcInk2PrefillMoe *p, void *stream);
extern "C" int coli_cuda_ink2_pf_route_dev_async(int device, const float *lg, const float *rbias, int *cnt_out,
                                                 const CcInk2PfRouteDev *p, void *stream);

extern "C" int coli_cuda_ink2_qkrvag_s1_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                              ColiCudaTensor *tr, ColiCudaTensor *tag,
                                              const float *xq, const float *xk, const float *xv,
                                              float *yq, float *yk, float *yv, float *yr, float *ygt, void *stream);
extern "C" int coli_cuda_ink2_q8_s1_preq_async(ColiCudaTensor *t, const void *xq8, float *y, void *stream);
extern "C" int coli_cuda_ink2_qkrvag_s1_preq_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                                   ColiCudaTensor *tr, ColiCudaTensor *tag,
                                                   const void *xq8, int nmat,
                                                   float *yq, float *yk, float *yv, float *yr, float *ygt, void *stream);
extern "C" int coli_cuda_ink2_moe_s1_preq_async(int device, const CcExpert *tab, const void *xq8, const int *ids,
                                                const float *w, float *hid, float *y, const CcMoe *p, void *stream);
extern "C" int coli_cuda_ink2_qkrvag_pf_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                              ColiCudaTensor *tr, ColiCudaTensor *tag,
                                              const float *xq, const float *xk, const float *xv,
                                              float *yq, float *yk, float *yv, float *yr, float *ygt, int S, void *stream);
extern "C" int coli_cuda_ink2_qkrvag_f16x_ok(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                             ColiCudaTensor *tr, ColiCudaTensor *tag, int S);
extern "C" int coli_cuda_ink2_qkrvag_f16x_pf_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                                   ColiCudaTensor *tr, ColiCudaTensor *tag,
                                                   const void *xhq, const void *xhk, const void *xhv,
                                                   float *yq, float *yk, float *yv, float *yr, float *ygt, int S, void *stream);
extern "C" int coli_cuda_ink2_q8_f16x_ok(ColiCudaTensor *t, int S);
extern "C" int coli_cuda_ink2_q8_gemm_f16x_pf_async(ColiCudaTensor *t, const void *xh_in, float *y, int S, void *stream);
extern "C" int coli_cuda_ink2_loopgate_pf_async(ColiCudaTensor *tdown, ColiCudaTensor *tf, ColiCudaTensor *tg,
                                                const float *h, const float *msg, float *lz, float *y,
                                                int S, float eps, void *stream);
extern "C" int coli_cuda_ink2_f32_gemm_pf_async(ColiCudaTensor *t, const float *x, float *y, int S, void *stream);
extern "C" int coli_cuda_ink2_f32_gemm_norm_pf_async(ColiCudaTensor *t, const float *x,
                                                     const float *w_norm, const float *r_norm,
                                                     float *y, int S, void *stream);
extern "C" int coli_cuda_ink2_f32_gemm_norm3_pf_async(ColiCudaTensor *const t[3], const float *const x[3],
                                                      const float *const w_norm[3], const float *const r_norm[3],
                                                      float *const y[3], int S, void *stream);
extern "C" int coli_cuda_ink2_pf_router_fused_async(ColiCudaTensor *t_rt, const float *x,
                                                    const float *w_norm, const float *r_norm,
                                                    const float *rbias, int *cnt_out,
                                                    const CcInk2PfRouteWin *p, int disc_x, void *stream);
extern "C" int coli_cuda_ink2_f32_bf16_prep(ColiCudaTensor *t, const float *host_w);
extern "C" const uint16_t *coli_cuda_ink2_exact_bf16(const ColiCudaTensor *t);
extern "C" int coli_cuda_ink2_loopgate_prep_pf_async(ColiCudaTensor *const *t_lg, int n_gates, int n_layers, int l_idx, int gate0,
                                                     const float *h0, const float *h1, const float *h2,
                                                     const float *vr_buf, const float *meta_buf, int r_h_off,
                                                     float *lz_buf, float *y0, float *y1, float *y2, int S, void *stream);
extern "C" int coli_cuda_ink2_expert_repack_async(int device, CcExpert *tabh, const int *fmts, const int *fmtds,
                                                  const char *dm_on, int n_layers, int E, int D, int I,
                                                  int target_planar, void *stream);
extern "C" int coli_cuda_ink2_dense_q8_repack_async(int device, ColiCudaTensor *const *ts, int n_tensors,
                                                    int target_planar, void *stream);
extern "C" int coli_cuda_ink2_discard_l2_async(int device, void *ptr, size_t bytes, void *stream);
extern "C" int coli_cuda_ink2_pf_route_win_async(int device, const float *lg, const float *rbias, int *cnt_out,
                                                 const CcInk2PfRouteWin *p, void *stream);
extern "C" int coli_cuda_ink2_prefill_moe_vm_prep_async(int device, const float *x_sb,
                                                        const CcInk2PrefillMoeVm *p, void *stream);
extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_async(int device, float **mo_ptr_out,
                                                           int win_idx, int n_w, int row_ofs_w,
                                                           int K, int D, int host_fma, int is_last_win, void *stream);

extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_sconv_async(
        int device, float *vw_x, const float *w_cw, const float *ring_in, float *ring_out,
        int win_idx, int n_w, int row_ofs_w, float fc, int host_fma, void *stream);

/* ---- switches: the prompt's, one reader each in inkling2_switches.h ------------------------------ */

#include "inkling2_switches.h"

/* COLI_CUDA_INK2_MIX_FAST=0: a mix of 2304-wide rows without its one-launch kernel (cc_ink2_mix_2304_go), in
 * cc_ink2_mix and cc_ink2_mix_pair */
static inline int cc_ink2_mix_fast_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_MIX_FAST"));
    return v;
}

/* ---- device helpers ------------------------------------------------------------------------------ */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* sm_89 bit-exact relative-position GQA-3 (H = 3 * KVH, hd = 128, d_rel = 16) attention:
 *   - Prefill (ccg_relattn_pf_k<MT>): 1 warp = 1 token x 3 GQA heads, MT tokens/block,
 *     reverse Q-tile grid (qt in X, kvh in Y) for causal balance and L2 KV reuse across SMs.
 *     Coalesced float4 K staging into conflict-free transposed sK[2][16][K_PAD], shared SMEM
 *     sRelp[16][144] (skipped when d_min >= ext), register-only exact 128-element binary tree
 *     softmax (off = 64, 32, 16, 8, 4, 2, 1), and double-buffered cp.async.cg sV[2][16][128].
 *   - Decode split-K (ccg_relattn_dec_gqa3_k): 1 block of 128 threads per (kvh, s, z), sharing
 *     coalesced K, V and relp loads across all 3 GQA heads while preserving exact sequential
 *     d = 0..127 (QK), j = 0..15 (relp), off = 64..1 (softmax) and j = 0..cnt-1 (PV) FP32 ops. */
__device__ __forceinline__ float4 ccg_ld_kv4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ __forceinline__ float4 ccg_ld_kv4(const __half *p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <typename KT>
__device__ __forceinline__ void ccg_stage_kv4(float4 *dst_sm, const KT *src_ring, const float *src_new,
                                              bool from_ring, bool ok) {
    if constexpr (sizeof(KT) == 4) {
        const float *src = from_ring ? reinterpret_cast<const float *>(src_ring) : src_new;
        ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst_sm), src, ok);
    } else {
        if (!ok) {
            *dst_sm = make_float4(0.f, 0.f, 0.f, 0.f);
        } else if (from_ring) {
            *dst_sm = ccg_ld_kv4(src_ring);
        } else {
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst_sm), src_new, true);
        }
    }
}
__host__ __device__ static constexpr int ccg_bd_x4(int k) { return k + (k >> 3); }
__host__ __device__ static constexpr int ccg_bd_xq_row(int I) { return I / 16 + I / 128 + 1; }
/* Warp-level Q8_0 block quantizer (0 SMEM, 0 block barriers, bit-identical to bdx_quant_q8_block). */
__device__ __forceinline__ void ccg_quant_q8_warp(float v, int r, int b, int nb, int qr,
                                                  uint4 *__restrict__ q, float *__restrict__ dx) {
    const int ln = (int)threadIdx.x & 31;
    float a = fmaxf(0.f, fabsf(v));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    const float d = __fdiv_rn(a, 127.f);
    const float id = a > 0.f ? __fdiv_rn(127.f, a) : 0.f;
    int qv = __float2int_rn(__fmul_rn(v, id));
    qv = qv > 127 ? 127 : qv < -127 ? -127 : qv;
    const unsigned b0 = (unsigned)qv & 255u;
    const unsigned b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const unsigned b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const unsigned b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const unsigned w  = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const unsigned w1 = __shfl_down_sync(0xffffffffu, w, 4);
    const unsigned w2 = __shfl_down_sync(0xffffffffu, w, 8);
    const unsigned w3 = __shfl_down_sync(0xffffffffu, w, 12);
    if (ln == 0) {
        q[(size_t)r * qr + ccg_bd_x4(2 * b)] = make_uint4(w, w1, w2, w3);
        dx[(size_t)r * nb + b] = d;
    } else if (ln == 16) {
        q[(size_t)r * qr + ccg_bd_x4(2 * b + 1)] = make_uint4(w, w1, w2, w3);
    }
}
/* a thread per Q8 block, two scalar passes over shared memory: no bank conflicts on the stride-33 rows, no float4
 * alignment hazard, no float[32] in registers; IEEE __fdiv_rn and [-127, 127], bit-identical to bdx_quant_q8_block */
__device__ __forceinline__ void ccg_quant_q8_smem32(const float *row, int r, int b, int nb, int qr,
                                                    uint4 *__restrict__ q, float *__restrict__ dx) {
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < 32; c++) amax = fmaxf(amax, fabsf(row[c]));
    const float d  = __fdiv_rn(amax, 127.f);
    const float id = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    unsigned w[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned pk = 0u;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int qv = __float2int_rn(__fmul_rn(row[4 * j + c], id));
            qv = qv > 127 ? 127 : qv < -127 ? -127 : qv;
            pk |= ((unsigned)qv & 255u) << (8 * c);
        }
        w[j] = pk;
    }
    q[(size_t)r * qr + ccg_bd_x4(2 * b)]     = make_uint4(w[0], w[1], w[2], w[3]);
    q[(size_t)r * qr + ccg_bd_x4(2 * b + 1)] = make_uint4(w[4], w[5], w[6], w[7]);
    dx[(size_t)r * nb + b] = d;
}

/* Ordered-int warp max via sm_80+ redux.sync.max.s32 (exact IEEE-754 order for all finite floats incl. -0/+0). */
static __device__ __forceinline__ float ccg_warp_max_ord(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int i = __float_as_int(v);
    int ord = (i >= 0) ? i : (i ^ 0x7fffffff);
    int mx;
    asm("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(mx) : "r"(ord));
    int out = (mx >= 0) ? mx : (mx ^ 0x7fffffff);
    return __int_as_float(out);
#else
    float mx = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    return __shfl_sync(0xffffffffu, mx, 0);
#endif
}
#endif

/* Single-pass compile-time D == 2304 (9 x 256) residual mix (NB in {1..4}, optional fused RMSNorm).
 * Loads all q[0..8] & vv[0..NB][0..8] up front in 1 DRAM RTT, uses 1 single __syncthreads() (every thread
 * computes exact rr/sc -> eliminates 2 barriers & tid==0 stall), writes Pass 2 from registers (0 Pass-2
 * reads), and supports grid = (S, NQ) for S<=8 multi-query (spreading queries across SMs).
 * Bit-identical to ccg_ink2_mix_k (+ ccg_ink2_norm_multi_k<false> when DO_NORM). */
__device__ __forceinline__ __half ccg_hcg_h(float f) {
    return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f));
}

__device__ __forceinline__ void ccg_quant_row2304_i8_smem(const float *sm2304, void *dst_row, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const int grp = tid >> 3, lane8 = tid & 7;
    char *rptr = static_cast<char *>(dst_row);
    uint32_t *xq4 = reinterpret_cast<uint32_t *>(rptr);
    float *xs = reinterpret_cast<float *>(rptr + 2304);
    const float4 *sm4 = reinterpret_cast<const float4 *>(sm2304);
    #pragma unroll
    for (int p = 0; p < 3; p++) {
        const int b32 = p * 32 + grp;
        if (b32 < 72) {
            const float4 fv = sm4[b32 * 8 + lane8];
            float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
            const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
            xq4[b32 * 8 + lane8] = ink2_f4_s8x4(fv, inv);
        }
    }
#else
    (void)sm2304; (void)dst_row; (void)tid;
#endif
}

/* binary tree sums with one barrier (the sum in warp 0) or two (in every thread), free of races and bit-identical
 * to cc_norm_reduce: the same pairs in the same order (128, 64, 32, 16, 8, 4, 2, 1) */
__device__ __forceinline__ float cc_norm_reduce_w0(float *red, float acc, int tid) {
    if (tid >= 32) red[tid] = acc;
    __syncthreads();
    float v = 0.f;
    if (tid < 32) {
        const float a0 = acc           + red[tid + 128];
        const float a1 = red[tid + 64] + red[tid + 192];
        const float a2 = red[tid + 32] + red[tid + 160];
        const float a3 = red[tid + 96] + red[tid + 224];
        v = (a0 + a1) + (a2 + a3);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += cc_shfl_xor(v, off);
    }
    return v;
}
__device__ __forceinline__ float cc_norm_reduce_2b(float *red, float acc, int tid) {
    const float v = cc_norm_reduce_w0(red, acc, tid);
    if (tid == 0) red[0] = v;
    __syncthreads();
    return red[0];
}

/* a warp quantizes 32 elements to Q8_1 in registers: no sm_i8[2304] (9.2 KiB) in shared memory, no barriers;
 * bit-identical */
__device__ __forceinline__ void ccg_quant_warp32_i8(float out, int b32, int ln, void *dst_row, float *s_xs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    float amax = fabsf(out);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, cc_shfl_xor(amax, off));
    if (ln == 0) s_xs[b32] = amax * (1.f / 127.f);
    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
    uint32_t qb;
    const float x_sc = out * inv;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(qb) : "f"(x_sc));
    const uint32_t b1  = __shfl_xor_sync(0xffffffffu, qb, 1);
    const uint32_t p01 = __byte_perm(qb, b1, 0x1040u);
    const uint32_t p23 = __shfl_xor_sync(0xffffffffu, p01, 2);
    if ((ln & 3) == 0)
        reinterpret_cast<uint32_t *>(dst_row)[b32 * 8 + (ln >> 2)] = __byte_perm(p01, p23, 0x5410u);
#else
    (void)out; (void)b32; (void)ln; (void)dst_row; (void)s_xs;
#endif
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float4 ccg_h2_to_f4(unsigned u0, unsigned u1) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u0));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u1));
    return make_float4(a.x, a.y, b.x, b.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t ccg_bf16x2(float a, float b) {
    uint32_t u;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(u) : "f"(a), "f"(b));
    return u;
}
__device__ __forceinline__ uint32_t ccg_f16x2_to_bf16x2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    return ccg_bf16x2(f.x, f.y);
}
__device__ __forceinline__ uint4 ccg_ld8_bf16(const float *p) {
    const float4 v0 = *reinterpret_cast<const float4 *>(p);
    const float4 v1 = *reinterpret_cast<const float4 *>(p + 4);
    return make_uint4(ccg_bf16x2(v0.x, v0.y), ccg_bf16x2(v0.z, v0.w),
                      ccg_bf16x2(v1.x, v1.y), ccg_bf16x2(v1.z, v1.w));
}
__device__ __forceinline__ uint4 ccg_ld8_bf16(const __half *p) {
    const uint2 u0 = *reinterpret_cast<const uint2 *>(p);
    const uint2 u1 = *reinterpret_cast<const uint2 *>(p + 4);
    return make_uint4(ccg_f16x2_to_bf16x2(u0.x), ccg_f16x2_to_bf16x2(u0.y),
                      ccg_f16x2_to_bf16x2(u1.x), ccg_f16x2_to_bf16x2(u1.y));
}
__device__ __forceinline__ void ccg_tc_ldm(uint32_t *r, const uint16_t *p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ccg_tc_ldmt(uint32_t *r, const uint16_t *p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ccg_bf16_mma(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ccg_f16x2(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t *>(&h2);
}
__device__ __forceinline__ uint4 ccg_ld8_f16(const float *p) {
    const float4 v0 = *reinterpret_cast<const float4 *>(p);
    const float4 v1 = *reinterpret_cast<const float4 *>(p + 4);
    return make_uint4(ccg_f16x2(v0.x, v0.y), ccg_f16x2(v0.z, v0.w),
                      ccg_f16x2(v1.x, v1.y), ccg_f16x2(v1.z, v1.w));
}
__device__ __forceinline__ void ccg_f16_mma(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ int ccg_tc_swz128(int r, int c) { return (r << 7) + (c ^ ((r & 7) << 3)); }
#else
/* the warp shuffles of the fused ops, for HIP and for CUDA */
#define ccg_shfl_down(v, o) __shfl_down((v), (o), 32)
#define ccg_shfl_down16(v, o) __shfl_down((v), (o), 16)
#define ccg_shfl_src16(v, s) __shfl((v), (s), 16)
#define ccg_shfl_src(v, s) __shfl((v), (s), 32)
#endif

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define ccg_shfl_down(v, o) __shfl_down_sync(0xffffffffu, (v), (o), 32)
#define ccg_shfl_down16(v, o) __shfl_down_sync(0xffffffffu, (v), (o), 16)
#define ccg_shfl_src16(v, s) __shfl_sync(0xffffffffu, (v), (s), 16)
#define ccg_shfl_src(v, s) __shfl_sync(0xffffffffu, (v), (s), 32)
#endif

/* The optional mirror contains only weights whose FP32 low 16 bits were verified zero. */
__device__ __forceinline__ float ink2_gate_weight(float v) { return v; }
__device__ __forceinline__ float ink2_gate_weight(uint16_t v) { return __uint_as_float((unsigned)v << 16); }

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* an FP16's bits as a float, exactly, subnormals included */
__device__ __forceinline__ float ccg_f16_exact(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            int e = -1;
            do { e++; mant <<= 1; } while (!(mant & 0x400u));
            mant &= 0x3ffu;
            f = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) f = sign | 0x7f800000u | (mant << 13);
    else f = sign | ((exp + 112u) << 23) | (mant << 13);
    return __uint_as_float(f);
}

__device__ __forceinline__ double ccg_shfl_xor_f64(double v, int mask) {
    return __hiloint2double(
        __shfl_xor_sync(0xffffffffu, __double2hiint(v), mask),
        __shfl_xor_sync(0xffffffffu, __double2loint(v), mask));
}
#endif

/* ---- host helpers -------------------------------------------------------------------------------- */

/* The card's Q36_GPU_* from the driver alone, for an engine that asks before cc_init: cc_probe_qwen36_profile_
 * answers for the chain's current context, which the engine brings up after it has planned the memory. */
static int cc_ink2_device_profile_(int device) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { (void)cudaGetLastError(); return Q36_GPU_NONE; }
    return q36_cuda_device_profile(prop.major, prop.minor, prop.name, prop.totalGlobalMem);
}

static int cc_ink2_l4_s1(void);

/* The Qwen execution profile is usually disabled during Inkling. Probe the physical card
 * once per device selection without enabling any of Qwen's optimizations. */
static int cc_ink2_l4_s1(void) {
    if (g_cur < 0 || !g_cc[g_cur].up || g_cc[g_cur].lost) return 0;
    static thread_local int device = -1, l4 = 0;
    if (device != g_cc[g_cur].device) {
        device = g_cc[g_cur].device;
        l4 = cc_probe_qwen36_profile_() == Q36_GPU_L4;
    }
    return l4;
}

__global__ static void __launch_bounds__(256)
ccg_ink2_discard_l2_4_k(char *p0, size_t n0, char *p1, size_t n1, char *p2, size_t n2, char *p3, size_t n3) {
    COLI_PDL_WAIT();
    const size_t n01 = n0 + n1, n012 = n01 + n2, tot = n012 + n3;
    for (size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * 256u) {
        char *ln = (idx < n0)   ? (p0 + (idx << 7))
                 : (idx < n01)  ? (p1 + ((idx - n0) << 7))
                 : (idx < n012) ? (p2 + ((idx - n01) << 7))
                                : (p3 + ((idx - n012) << 7));
        ink2_discard_128b(ln);
    }
}

__global__ static void __launch_bounds__(256)
ccg_ink2_f32_to_f16_k(const float4 *__restrict__ src, uint2 *__restrict__ dst, size_t n4) {
    COLI_PDL_WAIT();
    for (size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x; idx < n4; idx += (size_t)gridDim.x * 256u) {
        const float4 f = src[idx];
        const __half2 h0 = __float22half2_rn(make_float2(f.x, f.y));
        const __half2 h1 = __float22half2_rn(make_float2(f.z, f.w));
        dst[idx] = make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
    }
}

static int cc_ink2_f32_to_f16_(CcBuf *src_f32, CcBuf *dst_f16, size_t dst_h_off, size_t count) {
    CcCtx *c = live();
    if (!c || !src_f32 || !dst_f16 || (count & 3u) || (dst_h_off & 3u) ||
        count * sizeof(float) > src_f32->bytes || (dst_h_off + count) * sizeof(__half) > dst_f16->bytes)
        return 0;
    if (count == 0) return 1;
    const size_t n4 = count >> 2;
    unsigned gx = (unsigned)((n4 + 255u) >> 8);
    if (gx > 1024u) gx = 1024u;
    coli_launch(ccg_ink2_f32_to_f16_k, gx, 256, 0, c->stream,
                reinterpret_cast<const float4 *>(fp(src_f32)),
                reinterpret_cast<uint2 *>((__half *)fpw(dst_f16) + dst_h_off), n4);
    return launched(c, "ink2 f32 to f16");
}

static int cc_ink2_discard_l2_3_(CcBuf *b0, CcBuf *b1, CcBuf *b2, size_t bytes) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c) return 0;
    if (!ink2_prefill_moe_tiles_on() || c->major < 8 || bytes < 128u) return 1;
    auto align_b = [bytes](CcBuf *b, char **po, size_t *no) {
        *po = nullptr; *no = 0;
        if (!b || b->kind != CC_DEV || !b->d || b->bytes < 128u) return;
        const size_t nb = bytes < b->bytes ? bytes : b->bytes;
        const uintptr_t a0 = ((uintptr_t)b->d + 127u) & ~(uintptr_t)127u;
        const uintptr_t a1 = ((uintptr_t)b->d + nb) & ~(uintptr_t)127u;
        if (a1 > a0) { *po = reinterpret_cast<char *>(a0); *no = (size_t)((a1 - a0) >> 7); }
    };
    char *p0 = nullptr, *p1 = nullptr, *p2 = nullptr;
    size_t n0 = 0, n1 = 0, n2 = 0;
    align_b(b0, &p0, &n0);
    align_b(b1, &p1, &n1);
    align_b(b2, &p2, &n2);
    const size_t tot = n0 + n1 + n2;
    if (tot == 0) return 1;
    unsigned gx = (unsigned)((tot + 255u) >> 8);
    if (gx > 1024u) gx = 1024u;
    coli_launch(ccg_ink2_discard_l2_4_k, gx, 256, 0, c->stream, p0, n0, p1, n1, p2, n2, (char *)nullptr, (size_t)0);
    return launched(c, "ink2 discard l2 3");
#else
    (void)b0; (void)b1; (void)b2; (void)bytes; return 1;
#endif
}

static int cc_ink2_discard_l2_(CcBuf *buf, size_t byte_off, size_t bytes) {
    CcCtx *c = live();
    if (!c || !buf || buf->kind != CC_DEV) return 0;
    if (byte_off >= buf->bytes || bytes == 0) return 1;
    if (bytes > buf->bytes - byte_off) bytes = buf->bytes - byte_off;
    g_st.ops++;
    if (!coli_cuda_ink2_discard_l2_async(c->device, (char *)buf->d + byte_off, bytes, (void *)c->stream)) {
        c->lost = 1;
        return 0;
    }
    return 1;
}
static CcBuf *cc_buf_view_(CcBuf *view, CcBuf *base, size_t byte_off, size_t bytes) {
    if (!base || !base->d || byte_off > base->bytes || bytes > base->bytes - byte_off || (byte_off & 3u)) return nullptr;
    if (!view) {
        view = (CcBuf *)std::calloc(1, sizeof *view);
        if (!view) return nullptr;
        view->is_view = 1;
    } else if (!view->is_view) {
        return nullptr;
    }
    view->kind = base->kind;
    view->dev = base->dev;
    view->bytes = bytes;
    view->d = (float *)((char *)base->d + byte_off);
    view->h = base->h ? (void *)((char *)base->h + byte_off) : nullptr;
    view->down_seq = 0;
    return view;
}

/* ---- the decode's CUDA graph --------------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
static int cc_ink2_graph_begin_(CcBuf *position) {
    CcCtx *c = live();
    if (!c || !c->in_frame || c->capturing || c->ink2_graph_pos || !position || position->dev != c->device ||
        position->kind != CC_DEV || position->bytes < sizeof(int)) return 0;
    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    c->cap_broke = 0;
    c->ink2_graph_pos = (const int *)fp(position);
    return 1;
}
static void *cc_ink2_graph_end_(int keep) {
    CcCtx *c = cur();
    if (!c || !c->ink2_graph_pos) return nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t e = cudaStreamEndCapture(c->stream, &graph);
    c->ink2_graph_pos = nullptr;
    if (graph) {
        if (e == cudaSuccess && keep && !c->cap_broke) {
#if CUDART_VERSION >= 12000
            e = cudaGraphInstantiate(&exec, graph, 0);
#else
            e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
        }
        cudaGraphDestroy(graph);
    }
    if (e != cudaSuccess) (void)cudaGetLastError();
    return exec;
}
static int cc_ink2_graph_launch_(void *graph) {
    CcCtx *c = live();
    return c && !c->capturing && !c->ink2_graph_pos && graph && cc_ok(c, cudaGraphLaunch((cudaGraphExec_t)graph, c->stream), "ink2 decode graph");
}
static void cc_ink2_graph_free_(void *graph) {
    cudaGraphExecDestroy((cudaGraphExec_t)graph);
}
#endif
