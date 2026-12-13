/* cuda_route.cuh -- a decode step's routes over 256 experts, a warp a row (cuda_chain.cu's cc_route_256w_k and
 * backend_cuda.cu's router_route_k, the router and its routes in one launch): lane l holds the 256 logits'
 * values l, 32 + l, .. 224 + l (g = 0..7, cc_route_256_k's block's warp g at lane l), so each warp's max and sum are
 * the same butterflies over the same lanes, taken in warp order as that block's shared memory took them, and a pick is
 * the largest value above NEG with the lowest expert on a tie, as there: the same ids and weights, bit for bit, without
 * a barrier. CcRoute from cuda_chain.h. */
#ifndef CUDA_ROUTE_CUH
#define CUDA_ROUTE_CUH
#include "cuda_chain.h"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define cr_shfl_xor(v, o) __shfl_xor((v), (o), 32)   /* 32-lane groups on a wave64 device too */
#define cr_ldcg(p) (*(const volatile float *)(p))
#else
#define cr_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#define cr_ldcg(p) __ldcg(p)   /* through the L2: router_route_k's last block reads what the other blocks wrote */
#endif
__device__ __forceinline__ float cr_wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, cr_shfl_xor(v, o)); return v; }
__device__ __forceinline__ float cr_wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += cr_shfl_xor(v, o); return v; }

/* row s's picks by the calling warp (s < p.S; a warp of another s does none), into ids and w and, with ids2, into ids2
 * and w2 too; then with xd the S rows of nx floats of x into xd (the host's) by every thread of the block, and, every
 * row in, with flag the word v at it (cc_signal_k's fences). Every thread of the block calls it (its barrier) */
/* RX (sm_80 on): a pick by two warp reductions, the largest value as an ordered key (__reduce_max_sync) then the lowest
 * expert holding it (__reduce_min_sync), where five rounds of three shuffles took ~340 ns a pick (2.7 of a route's
 * ~7 us on an RTX PRO 4000 SFF). The same picks: values above NEG only, -0 taken as +0 (equal values, equal keys), the
 * lowest expert on a tie */
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define CR_RX_OK 1
#else
#define CR_RX_OK 0
#endif
__device__ __forceinline__ unsigned cr_key(float f) {   /* order-preserving: a > b <=> key(a) > key(b), f not NaN */
    const unsigned u = __float_as_uint(f == 0.f ? 0.f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <bool RX = (CR_RX_OK != 0)>
__device__ __forceinline__ void cr_route_256w(const float *l, const float *__restrict__ bias, int *__restrict__ ids,
                                              float *__restrict__ w, const CcRoute &p, int *__restrict__ ids2, float *__restrict__ w2,
                                              const float *__restrict__ x, float *xd, int nx, volatile unsigned *flag, unsigned v, int s) {
    const float NEG = -3.402823466e38f;
    const int lane = threadIdx.x & 31;
    if (s < p.S) {
    float sc[8], pk[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        const int t = g * 32 + lane;
        float v0 = cr_ldcg(l + p.l_off + s * p.l_row + t);
        if (p.has_bias == 2) v0 += bias[p.b_off + t];
        sc[g] = v0 / p.temp;   /* lv */
    }
    if (p.kind == 0) {
        float mx = NEG;
        #pragma unroll
        for (int g = 0; g < 8; g++) mx = fmaxf(mx, cr_wmax(sc[g]));
        float sum = 0.f;
        #pragma unroll
        for (int g = 0; g < 8; g++) { sc[g] = expf(sc[g] - mx); sum += cr_wsum(sc[g]); }
        #pragma unroll
        for (int g = 0; g < 8; g++) sc[g] = sc[g] / sum;
    } else {
        #pragma unroll
        for (int g = 0; g < 8; g++) sc[g] = 1.f / (1.f + expf(-sc[g]));
    }
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        const float pkv = p.has_bias == 1 ? sc[g] + bias[p.b_off + g * 32 + lane] : sc[g];
        pk[g] = isnan(pkv) ? NEG : pkv;
    }
    int my_id = -1;
    float my_w = 0.f, wsum = 0.f;
#if CR_RX_OK
    if (RX) {
        const unsigned kneg = cr_key(NEG);
        unsigned key[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) key[g] = pk[g] > NEG ? cr_key(pk[g]) : 0u;   /* 0: below every value's key past NEG's */
        for (int k = 0; k < p.K; k++) {
            unsigned lb = 0u;
            #pragma unroll
            for (int g = 0; g < 8; g++) lb = key[g] > lb ? key[g] : lb;
            const unsigned kb = __reduce_max_sync(0xffffffffu, lb);
            unsigned lc = 0xffffffffu;
            #pragma unroll
            for (int g = 7; g >= 0; g--) if (kb > kneg && key[g] == kb) lc = (unsigned)(g * 32 + lane);
            const unsigned cu = __reduce_min_sync(0xffffffffu, lc);
            const int c = cu == 0xffffffffu ? -1 : (int)cu;
            float b = 0.f, bs = 0.f;
            if (c >= 0) {
                const int cg = c >> 5;
                float mb = 0.f, ms = 0.f;
                #pragma unroll
                for (int g = 0; g < 8; g++) if (g == cg) { mb = pk[g]; ms = sc[g]; }
                b = __shfl_sync(0xffffffffu, mb, c & 31); bs = __shfl_sync(0xffffffffu, ms, c & 31);
            }
            const float wk = c >= 0 ? (p.has_bias == 1 ? bs : b) : 0.f;
            wsum += wk;
            if (lane == k) { my_id = c; my_w = wk; }
            #pragma unroll
            for (int g = 0; g < 8; g++) if (c >= 0 && c == g * 32 + lane) { pk[g] = NEG; key[g] = 0u; }
        }
    } else
#endif
    for (int k = 0; k < p.K; k++) {
        /* this lane's largest left (the lowest of its experts on a tie: g ascending), then the warp's */
        float b = NEG; int c = 0x7fffffff; float bs = 0.f;
        #pragma unroll
        for (int g = 0; g < 8; g++) if (pk[g] > NEG && (pk[g] > b || c == 0x7fffffff)) { b = pk[g]; c = g * 32 + lane; bs = sc[g]; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = cr_shfl_xor(b, o), os = cr_shfl_xor(bs, o); const int oc = cr_shfl_xor(c, o);
            if (oc != 0x7fffffff && (c == 0x7fffffff || ob > b || (ob == b && oc < c))) { b = ob; c = oc; bs = os; }
        }
        if (c == 0x7fffffff) c = -1;
        const float wk = c >= 0 ? (p.has_bias == 1 ? bs : b) : 0.f;
        wsum += wk;
        if (lane == k) { my_id = c; my_w = wk; }
        /* the pick out of its lane's values: unrolled, so pk stays in registers (pk[c >> 5] put it in local memory, the
         * picks ~6 of a route's 8.4 us on an RTX PRO 4000 SFF) */
        #pragma unroll
        for (int g = 0; g < 8; g++) if (c >= 0 && c == g * 32 + lane) pk[g] = NEG;
    }
    if (lane < p.K) {
        float div = wsum + p.norm_eps;
        bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.f;
        float xw = norm ? my_w / div : my_w;
        ids[p.i_off + s * p.i_row + lane] = my_id;
        w[p.w_off + s * p.w_row + lane] = xw * p.scale;
        if (ids2) { ids2[p.i_off + s * p.i_row + lane] = my_id; w2[p.w_off + s * p.w_row + lane] = xw * p.scale; }   /* route_dup's */
    }
    }   /* s < p.S */
    if (xd) {   /* rows 0..S-1, by the whole block */
        const int tot = p.S * nx, nt = (int)blockDim.x;
        if (!(tot & 3) && !((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(xd)) & 15)) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x);
            float4 *d4 = reinterpret_cast<float4 *>(xd);
            for (int k = (int)threadIdx.x; k < tot / 4; k += nt) d4[k] = x4[k];
        } else
            for (int k = (int)threadIdx.x; k < tot; k += nt) xd[k] = x[k];
    }
    if (flag) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) { *flag = v; __threadfence_system(); }
    }
}
#endif
