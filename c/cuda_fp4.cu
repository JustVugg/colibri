/* The routed experts of a prompt chunk on Blackwell's FP4 tensor cores (cuda_fp4.h): the reference engine's
 * prompt expert GEMMs (k_moe_sf4_tc_tr128_q and k_quant_act_fp4_row) on a GGUF's NVFP4 blocks as they are.
 *
 * A GGUF NVFP4 block (ggml type 40) is 64 weights: four UE4M3 scales (group g's, weights 16 g .. 16 g + 15),
 * then four groups of 8 bytes, byte j of group g weight 16 g + j (low nibble) and 16 g + 8 + j (high). That
 * is one m16n8k64 step of the block-scaled MMA, its 64 values in another order inside each group of 16: the
 * MMA's value k of byte b is 2 b (low) and 2 b + 1 (high), and group g's bytes 8 g .. 8 g + 7 are its values
 * 16 g .. 16 g + 15, the ones its scale g covers. A dot product is the same in any order both operands share,
 * so the activations are quantized in the blocks' order (byte 8 g + j: value 16 g + j low, 16 g + 8 + j high)
 * and the weights go to the MMA unchanged.
 *
 * Every tile is 128 rows of one expert (the sorted slots, moe_sort_of) by 128 weight rows (64 gate and up
 * pairs, or 128 of down), 16 warps, a persistent grid (one block an SM) walking the (tile, weight block)
 * items with one ring of two K256 stages: a stage is four blocks, 144 contiguous bytes of each weight row
 * (aligned to 16 when a row is), copied raw, and 192 bytes of each activation row (four 48-byte slots: 32
 * bytes of values, four scales, the row's scale). The weights' fragments are read with 32-bit loads from the
 * raw rows (a row 36 words apart: no bank conflict), the activations' with ldmatrix as the reference engine
 * does. Gate and up: SiTU-GLU of the two (times their scale outside the matrix and the row's), then FP4 again
 * in the same order with a fixed row scale (act_a * act_b / (6 * 448): SiTU's bound), the down GEMM's input.
 * Down: the rows times down's scale outside the matrix, to the slots' places for moe_rows_sum_k. */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif
#include <cstdint>
#include <cstdlib>
#include "cuda_fp4.h"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define FP4_DEV 1
#endif

namespace {

constexpr int kAB = 48;                     /* an activation slot: 64 values */
constexpr int kTR = 128;                    /* a tile's rows */
constexpr int kWR = 128;                    /* a block's weight rows */
constexpr int kWS = 144;                    /* a weight row's bytes in a stage: four blocks of 36 */
constexpr int kAS = 208;                    /* an activation row's bytes in a stage: 192 and 16 of pad */
constexpr int kWB = kWR * kWS, kABy = kTR * kAS, kSTG = kWB + kABy;
constexpr size_t kSmem = (size_t)2 * kSTG + (size_t)kTR * 4;

#if defined(FP4_DEV)
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void *d, const void *s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(d)), "l"(s));
}
__device__ __forceinline__ void cp8(void *d, const void *s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(d)), "l"(s));
}
__device__ __forceinline__ void pf_l2(const void *s, uint32_t n) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(s), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(s)));
}
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
/* a positive scale to UE4M3 (to nearest, at most 448) and its value */
__device__ __forceinline__ uint8_t enc_ue4m3(float x, float &dec) {
    if (!(x > 0.f)) { dec = 0.f; return 0; }
    const __nv_fp8_e4m3 f(fminf(x, 448.f));
    dec = (float)f;
    return f.__x;
}
__device__ __forceinline__ uint8_t pack_e2m1x2(float lo, float hi) {
    const __nv_fp4x2_e2m1 q(make_float2(lo, hi));
    return q.__x;
}
#endif

/* x's S rows (x_row floats apart) to FP4 slots in the blocks' order (the reference engine's
 * k_quant_act_fp4_row): the row's scale g = amax / (6 * 448) in slot 0's bytes 36..39, a group's UE4M3
 * scale amax / (6 g) to nearest, its values / (g * scale) to e2m1 */
__global__ void __launch_bounds__(256) fp4_quant_rows_k(const float *__restrict__ x, int x_row, int D, uint8_t *__restrict__ xa) {
#if defined(FP4_DEV)
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float *xr = x + (size_t)row * x_row;
    float am = 0.f;
    const float4 *x4 = reinterpret_cast<const float4 *>(xr);
    for (int i = tid; i < D / 4; i += 256) {
        const float4 v = x4[i];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    __shared__ float wm[8];
    if (lane == 0) wm[warp] = am;
    __syncthreads();
    const float amr = fmaxf(fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3])), fmaxf(fmaxf(wm[4], wm[5]), fmaxf(wm[6], wm[7])));
    const float g = amr * (1.f / (6.f * 448.f)), inv6g = g > 0.f ? 1.f / (g * 6.f) : 0.f;
    const int nblk = D / 64, sub = lane >> 3, j = lane & 7;
    uint8_t *ro = xa + (size_t)row * nblk * kAB;
    for (int b = warp; b < nblk; b += 8) {
        const float *xb = xr + b * 64;
        const float v0 = xb[16 * sub + j], v1 = xb[16 * sub + 8 + j];
        float as = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) as = fmaxf(as, __shfl_xor_sync(0xFFFFFFFFu, as, o));
        float s = 0.f;
        const uint8_t dc = enc_ue4m3(as * inv6g, s);
        const float den = g * s, inv = den > 0.f ? 1.f / den : 0.f;
        uint8_t *o = ro + (size_t)b * kAB;
        o[lane] = pack_e2m1x2(v0 * inv, v1 * inv);
        if (j == 0) o[32 + sub] = dc;
        if (b == 0 && lane == 0) *reinterpret_cast<float *>(o + 36) = g;
    }
#else
    (void)x; (void)x_row; (void)D; (void)xa;
#endif
}

struct Fp4Item {
    bool ok;
    int row0, nrows, fb;
    float wo;                  /* the expert's scale outside the matrix */
    const uint8_t *pa, *pb;    /* gate and up (GU) or down */
    int sr[3];                 /* this thread's three activation rows (-1 none) */
    float mf;                  /* tid < 128, GU: its row's scale */
};

template<bool GU>
__global__ void __launch_bounds__(512) fp4_moe_k(const CcExpert *__restrict__ tab, CcFp4Sort srt, CcMoe p,
        const uint8_t *__restrict__ act, uint8_t *__restrict__ ha, float *__restrict__ yd, float kgha) {
#if defined(FP4_DEV)
    const int K = GU ? p.D : p.I;                     /* the GEMM's depth */
    const int NS = K / 64, NSTG = (NS + 3) / 4;       /* blocks a row, K256 stages */
    const int NFB = GU ? 2 * p.I / kWR : p.D / kWR;   /* weight blocks of 128 rows */
    const size_t RB = (size_t)NS * 36, ACTB = (size_t)NS * kAB, HROWB = (size_t)(p.I / 64) * kAB;
    extern __shared__ __align__(128) uint8_t sm[];
    float *const s_mf = reinterpret_cast<float *>(sm + 2 * kSTG);
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, wf = warp >> 2, wn = warp & 3, nb0 = 32 * wn;
    const int g = lane >> 2, tig = lane & 3, lm = lane >> 3, l8 = lane & 7, tidx_a = g + (tig & 1) * 8;
    const int b_row0 = nb0 + 8 * (lm >> 1) + l8, b_row1 = b_row0 + 16, b_col = lm & 1;
    const int nwork = *srt.ntile * NFB;
    int nw = (int)blockIdx.x;

    auto wrow = [&](const Fp4Item &it, int r) -> const uint8_t * {   /* block row r's weight row */
        if (GU) return (((r >> 3) & 1) ? it.pb : it.pa) + (size_t)(it.fb * 64 + 8 * (r >> 4) + (r & 7)) * RB;
        return it.pa + (size_t)(it.fb * kWR + r) * RB;
    };
    auto fetch = [&]() -> Fp4Item {
        Fp4Item it;
        it.ok = false; it.row0 = it.nrows = it.fb = 0; it.wo = 0.f; it.pa = it.pb = nullptr;
        it.sr[0] = it.sr[1] = it.sr[2] = -1; it.mf = 0.f;
        while (nw < nwork) {
            const int w = nw;
            nw += (int)gridDim.x;
            const int t = w / NFB, fb = w - t * NFB, e = srt.te[t], r0 = srt.tr[t];
            const int nrows = min(kTR, srt.cnt[e] - r0);
            if (nrows <= 0) continue;
            const CcExpert ex = tab[p.t_off + e];
            if (!ex.g) continue;
            const float2 es = p.esc_off > 0 ? reinterpret_cast<const float2 *>(reinterpret_cast<const char *>(tab) + p.esc_off)[p.t_off + e]
                                            : make_float2(1.f, 1.f);
            it.row0 = srt.base[e] + r0; it.nrows = nrows; it.fb = fb;
            it.wo = GU ? es.x : es.y;
            it.pa = (const uint8_t *)(GU ? ex.g : ex.d); it.pb = (const uint8_t *)ex.u;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int row = (tid + 512 * k) / 12;
                if (row < nrows) it.sr[k] = GU ? srt.order[it.row0 + row] / p.K : it.row0 + row;
            }
            if (GU && tid < nrows) it.mf = *reinterpret_cast<const float *>(act + (size_t)(srt.order[it.row0 + tid] / p.K) * ACTB + 36);
            it.ok = true;
            return it;
        }
        return it;
    };
    auto issue = [&](const Fp4Item &it, int s, int b) {   /* stage s of item it into buffer b (one commit group, the caller's) */
        uint8_t *base = sm + (size_t)b * kSTG;
        const int nsub = min(4, NS - 4 * s), nb = 36 * nsub;
        if (GU) {   /* rows of whole 16-byte steps (CcMoe.D % 256 == 0) */
            const int nch = nb / 16;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int idx = tid + 512 * k, row = idx / 9, ch = idx - row * 9;
                if (row < kWR && ch < nch) cp16(base + row * kWS + ch * 16, wrow(it, row) + (size_t)s * kWS + ch * 16);
            }
            if (tid < kWR) {   /* the row's next stages into L2 (the reference engine's pf_l2: 256 bytes ahead, then a stage a time) */
                const uint8_t *r = wrow(it, tid);
                const size_t a = (size_t)(s + (s == 0 ? 1 : 2)) * kWS, n = s == 0 ? 2 * kWS : kWS;
                if (a < RB) pf_l2(r + a, (uint32_t)(a + n <= RB ? n : RB - a));
            }
        } else {    /* down's rows: 8-byte steps (a row of NS * 36 bytes, NS even) */
            const int nch = nb / 8;
#pragma unroll
            for (int k = 0; k < 5; k++) {
                const int idx = tid + 512 * k, row = idx / 18, ch = idx - row * 18;
                if (row < kWR && ch < nch) cp8(base + row * kWS + ch * 8, wrow(it, row) + (size_t)s * kWS + ch * 8);
            }
        }
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int idx = tid + 512 * k, row = idx / 12, ch = idx - row * 12;
            if (it.sr[k] >= 0 && ch < 3 * nsub)
                cp16(base + kWB + row * kAS + ch * 16, act + (size_t)it.sr[k] * ACTB + (size_t)s * 192 + ch * 16);
        }
    };

    Fp4Item cur = fetch();
    if (!cur.ok) return;
    issue(cur, 0, 0);
    cp_commit();
    int gs = 0;
    while (cur.ok) {
        Fp4Item nxt = fetch();
        float acc[2][4][4] = {};
        const int nrows = cur.nrows;
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows, on2 = nb0 + 16 < nrows, on3 = nb0 + 24 < nrows;
        for (int s = 0; s < NSTG; s++, gs++) {
            cp_wait0();
            __syncthreads();
            if (s == 0 && GU && tid < kTR) s_mf[tid] = cur.mf;
            if (s + 1 < NSTG) issue(cur, s + 1, (gs + 1) & 1);
            else if (nxt.ok) issue(nxt, 0, (gs + 1) & 1);
            cp_commit();
            const uint8_t *wq = sm + (size_t)(gs & 1) * kSTG, *aq = wq + kWB;
            const int nsub = min(4, NS - 4 * s);
            if (on0) {
#pragma unroll
                for (int sub = 0; sub < 4; sub++) {
                    if (sub < nsub) {
                        uint32_t bq0[4], bq1[4];
                        ldsm4(bq0, aq + b_row0 * kAS + sub * 48 + 16 * b_col);
                        if (on2) ldsm4(bq1, aq + b_row1 * kAS + sub * 48 + 16 * b_col);
                        const uint32_t sfb0 = *reinterpret_cast<const uint32_t *>(aq + (nb0 + g) * kAS + sub * 48 + 32);
                        const uint32_t sfb1 = on1 ? *reinterpret_cast<const uint32_t *>(aq + (nb0 + 8 + g) * kAS + sub * 48 + 32) : 0u;
                        const uint32_t sfb2 = on2 ? *reinterpret_cast<const uint32_t *>(aq + (nb0 + 16 + g) * kAS + sub * 48 + 32) : 0u;
                        const uint32_t sfb3 = on3 ? *reinterpret_cast<const uint32_t *>(aq + (nb0 + 24 + g) * kAS + sub * 48 + 32) : 0u;
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            const uint8_t *ra = wq + (32 * wf + 16 * i + g) * kWS + 36 * sub + 4 + 4 * tig;
                            uint32_t a[4];
                            a[0] = *reinterpret_cast<const uint32_t *>(ra);
                            a[1] = *reinterpret_cast<const uint32_t *>(ra + 8 * kWS);
                            a[2] = *reinterpret_cast<const uint32_t *>(ra + 16);
                            a[3] = *reinterpret_cast<const uint32_t *>(ra + 8 * kWS + 16);
                            const uint32_t sfa = *reinterpret_cast<const uint32_t *>(wq + (32 * wf + 16 * i + tidx_a) * kWS + 36 * sub);
                            mma_fp4(acc[i][0], a, bq0[0], bq0[1], sfa, sfb0);
                            if (on1) mma_fp4(acc[i][1], a, bq0[2], bq0[3], sfa, sfb1);
                            if (on2) mma_fp4(acc[i][2], a, bq1[0], bq1[1], sfa, sfb2);
                            if (on3) mma_fp4(acc[i][3], a, bq1[2], bq1[3], sfa, sfb3);
                        }
                    }
                }
            }
        }
        if (GU) {
            if (on0) {
                const float inv6g = 1.f / (kgha * 6.f);
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    if ((n == 1 && !on1) || (n == 2 && !on2) || (n == 3 && !on3)) break;
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        const bool valid = r < nrows;
                        const float sc = valid ? cur.wo * s_mf[r] : 0.f;
                        float h[2];
#pragma unroll
                        for (int i = 0; i < 2; i++) {   /* SiTU-GLU (CcMoe.act 1, moe_glu's) */
                            const float gg = acc[i][n][c] * sc, uu = acc[i][n][2 + c] * sc;
                            h[i] = p.act_a * tanhf(gg / p.act_a) * (1.f / (1.f + expf(-gg))) * p.act_b * tanhf(uu / p.act_b);
                        }
                        float a0 = fmaxf(fabsf(h[0]), fabsf(h[1]));
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, o));
                        float s0 = 0.f;
                        const uint8_t d0 = enc_ue4m3(a0 * inv6g, s0);
                        const float inv0 = kgha * s0 > 0.f ? 1.f / (kgha * s0) : 0.f;
                        if (valid) {   /* features 16 wf + g and 16 wf + 8 + g: byte 8 wf + g of the block's group wf */
                            uint8_t *dst = ha + (size_t)(cur.row0 + r) * HROWB + (size_t)cur.fb * kAB;
                            dst[8 * wf + g] = pack_e2m1x2(h[0] * inv0, h[1] * inv0);
                            if (g == 0) dst[32 + wf] = d0;
                        }
                    }
                }
            }
        } else if (on0) {
            const int rb = cur.fb * kWR + 32 * wf;
            const float wg = cur.wo * kgha;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                if ((n == 1 && !on1) || (n == 2 && !on2) || (n == 3 && !on3)) break;
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        float *dst = yd + (size_t)(cur.row0 + r) * p.D + rb;
#pragma unroll
                        for (int i = 0; i < 2; i++) { dst[16 * i + g] = acc[i][n][c] * wg; dst[16 * i + g + 8] = acc[i][n][2 + c] * wg; }
                    }
                }
            }
        }
        cur = nxt;
    }
    cp_wait0();
#else
    (void)tab; (void)srt; (void)p; (void)act; (void)ha; (void)yd; (void)kgha;
#endif
}

int g_nsm = -1, g_on = -1;
int fp4_dev_ok() {   /* the kernels built for this card (sm_120a / sm_121a) and COLI_CUDA_MOE_FP4 not 0 */
    if (g_on < 0) {
        const char *e = getenv("COLI_CUDA_MOE_FP4");
        int dev = 0, ma = 0, mi = 0, sm = 0;
        g_on = 0;
        if (!(e && *e == '0') && cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cudaFuncAttributes fa;
            /* the binary holds the kernels for this card: their SASS's version is the card's (12.0 or 12.1) */
            g_on = ma == 12 && (mi == 0 || mi == 1) && cudaFuncGetAttributes(&fa, fp4_moe_k<true>) == cudaSuccess && fa.binaryVersion == 10 * ma + mi &&
                   cudaFuncSetAttribute(fp4_moe_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem) == cudaSuccess &&
                   cudaFuncSetAttribute(fp4_moe_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem) == cudaSuccess;
            g_nsm = sm;
        }
        cudaGetLastError();
    }
    return g_on;
}
int fp4_able(const CcMoe *p) {
#if defined(COLI_FP4_SM120A)
    return p && fp4_dev_ok() && p->fmt == 140 && (p->fmt_d ? p->fmt_d : p->fmt) == 140 && p->act == 1 && p->act_a > 0.f && p->act_b > 0.f &&
           !p->planar && p->D % 256 == 0 && p->I % 128 == 0 && p->D % kWR == 0 && p->S > 0 && p->K > 0;
#else
    (void)p;
    return 0;
#endif
}
int fp4_moe_rows(const CcExpert *tab, const float *x, float *hid, CcFp4Sort s, const CcMoe *p, void *stream) {
    if (!fp4_able(p) || !x || ((uintptr_t)(x + p->x_off) & 15) || p->x_row % 4) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t A = (size_t)p->S * p->K, hab = A * (size_t)(p->I / 64) * kAB, xab = (size_t)p->S * (p->D / 64) * kAB;
    uint8_t *ha = reinterpret_cast<uint8_t *>(hid), *xa = ha + (hab + 255) / 256 * 256;
    if ((hab + 255) / 256 * 256 + xab > A * (size_t)p->I * sizeof(float)) return 0;   /* both in hid's gate and up part */
    const float kgha = p->act_a * p->act_b / (6.f * 448.f);   /* SiTU's bound: the hidden rows' FP4 scale */
    fp4_quant_rows_k<<<(unsigned)p->S, 256, 0, st>>>(x + p->x_off, p->x_row, p->D, xa);
    const int T = s.T, ng = T * (2 * p->I / kWR), nd = T * (p->D / kWR);
    fp4_moe_k<true><<<(unsigned)(ng < g_nsm ? ng : g_nsm), 512, kSmem, st>>>(tab, s, *p, xa, ha, nullptr, kgha);
    fp4_moe_k<false><<<(unsigned)(nd < g_nsm ? nd : g_nsm), 512, kSmem, st>>>(tab, s, *p, ha, nullptr, hid + A * (size_t)p->I, kgha);
    return cudaGetLastError() == cudaSuccess;
}
const ColiCudaFp4 g_tab = {(int)sizeof(ColiCudaFp4), fp4_able, fp4_moe_rows};
struct Reg { Reg() { coli_cuda_fp4_register(&g_tab); } } g_reg;

}  // namespace
