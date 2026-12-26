/* backend_cuda_ink2_moe.cuh -- Inkling-2's experts, included by backend_cuda.cu after the routing:
 *   kernels          grouped GEMVs for small groups, grouped GEMMs on the tensor cores, the repack into
 *                    micro-tiles, the scatter-sum back to the rows, the activation;
 *   the plan         the split-K's parameters, and waves sized to L2;
 *   a decode row     the experts of one row, by cp.async in stages;
 *   the prompt       the super-batch over several windows (visit-major), and coli_cuda_ink2_prefill_moe_async,
 *                    the prompt's MoE on the device, bit-identical to the host's. */

/* ---- small groups: grouped GEMVs ----------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template<bool XSCALED, bool MIXED_FP16>
__global__ static void __launch_bounds__(256) ink2_pf_gather_k(
        float *__restrict__ dX, const float *__restrict__ x,
        const int *__restrict__ tok_of_pos, const int *__restrict__ exp_of_pos,
        const float *__restrict__ xgsc, const uint8_t *__restrict__ big_e, int tot, int D) {
    COLI_PDL_WAIT();
    const int pos = (int)blockIdx.x;
    if (pos >= tot) return;
    const int tok = tok_of_pos[pos];
    const int ex = exp_of_pos[pos];
    const float sc = XSCALED ? xgsc[ex] : 1.f;
    const bool to_h = MIXED_FP16 && (big_e[ex] != 0);
    const int D4 = D >> 2;
    const float4 *src = reinterpret_cast<const float4 *>(x + (size_t)tok * D);
    float4 *dst_f = reinterpret_cast<float4 *>(dX + (size_t)pos * D);
    uint2 *dst_h = reinterpret_cast<uint2 *>(dX + (size_t)pos * D);
    for (int j = (int)threadIdx.x; j < D4; j += 256) {
        float4 v = src[j];
        if (XSCALED) { v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc; }
#if HCM_BODY
        if (to_h) {
            dst_h[j] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))),
                                  bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
        } else {
            dst_f[j] = v;
        }
#else
        (void)to_h; (void)dst_h;
        dst_f[j] = v;
#endif
    }
}
/* ne == 1 NVFP4: four outputs a warp, sixteen a CTA, so each load of X serves four outputs (80 registers, no spills) */
__global__ static void __launch_bounds__(128, 6) bd_gemv_nvfp4_grp_s1_k(
        const Ink2S1Task *__restrict__ tasks, int I, int O, int rowWords) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = I >> 5;
    const int o0 = ((int)blockIdx.x * 4 + warp) * 4;
    if (o0 >= O) return;
    const Ink2S1Task t = tasks[blockIdx.y];
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x);
    const bd_u32 *Wr[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) Wr[k] = (o0 + k < O) ? (t.W + (size_t)(o0 + k) * rowWords) : nullptr;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int u = lane; u < units; u += 32) {
        const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u, qw = bw + 1u + 4u * hh;
        const float4 *xr = x4 + 8 * u;
        const float4 p0 = __ldg(xr + 0), p1 = __ldg(xr + 1), p2 = __ldg(xr + 2), p3 = __ldg(xr + 3);
        const float4 q0 = __ldg(xr + 4), q1 = __ldg(xr + 5), q2 = __ldg(xr + 6), q3 = __ldg(xr + 7);
        #pragma unroll
        for (int k = 0; k < 4; k++) if (Wr[k]) {
            const float2 sp = bdi_ue4m3h_pair(bd_w(Wr[k], bw), hh);
            const bd_u32 w0 = bd_w(Wr[k], qw), w1 = bd_w(Wr[k], qw + 1u);
            float f0, f1, f2, f3, a = 0.f;
            bd_nvfp4_dec4f(w0, w1, 0, f0, f1, f2, f3); a += f0 * p0.x + f1 * p0.y + f2 * p0.z + f3 * p0.w;
            bd_nvfp4_dec4f(w0, w1, 1, f0, f1, f2, f3); a += f0 * p1.x + f1 * p1.y + f2 * p1.z + f3 * p1.w;
            bd_nvfp4_dec4f(w0, w1, 2, f0, f1, f2, f3); a += f0 * p2.x + f1 * p2.y + f2 * p2.z + f3 * p2.w;
            bd_nvfp4_dec4f(w0, w1, 3, f0, f1, f2, f3); a += f0 * p3.x + f1 * p3.y + f2 * p3.z + f3 * p3.w;
            const float aA = __fmul_rn(sp.x, a);
            const bd_u32 w2 = bd_w(Wr[k], qw + 2u), w3 = bd_w(Wr[k], qw + 3u);
            float bt = 0.f;
            bd_nvfp4_dec4f(w2, w3, 0, f0, f1, f2, f3); bt += f0 * q0.x + f1 * q0.y + f2 * q0.z + f3 * q0.w;
            bd_nvfp4_dec4f(w2, w3, 1, f0, f1, f2, f3); bt += f0 * q1.x + f1 * q1.y + f2 * q1.z + f3 * q1.w;
            bd_nvfp4_dec4f(w2, w3, 2, f0, f1, f2, f3); bt += f0 * q2.x + f1 * q2.y + f2 * q2.z + f3 * q2.w;
            bd_nvfp4_dec4f(w2, w3, 3, f0, f1, f2, f3); bt += f0 * q3.x + f1 * q3.y + f2 * q3.z + f3 * q3.w;
            acc[k] = __fadd_rn(acc[k], __fmaf_rn(sp.y, bt, aA));
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[k] += bd_shfl_xor(acc[k], off);
        if (lane == 0 && o0 + k < O) t.y[o0 + k] = acc[k];
    }
}
/* ne == 1 NVFP4 with gate, up and SiTU-GLU fused: two outputs a warp, eight a CTA (80 registers, no spills) */
__global__ static void __launch_bounds__(128, 6) bd_gemv_nvfp4_grp_gu_s1_k(
        const Ink2S1GuTask *__restrict__ tasks, int I, int O, int rowWords, float act_a, float act_b) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = I >> 5;
    const int o0 = ((int)blockIdx.x * 4 + warp) * 2;
    if (o0 >= O) return;
    const Ink2S1GuTask t = tasks[blockIdx.y];
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x);
    const bd_u32 *Wg0 = t.Wg + (size_t)o0 * rowWords, *Wu0 = t.Wu + (size_t)o0 * rowWords;
    const bool has1 = (o0 + 1 < O);
    const bd_u32 *Wg1 = has1 ? (t.Wg + (size_t)(o0 + 1) * rowWords) : nullptr;
    const bd_u32 *Wu1 = has1 ? (t.Wu + (size_t)(o0 + 1) * rowWords) : nullptr;
    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    for (int u = lane; u < units; u += 32) {
        const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u, qw = bw + 1u + 4u * hh;
        const float4 *xr = x4 + 8 * u;
        const float4 p0 = __ldg(xr + 0), p1 = __ldg(xr + 1), p2 = __ldg(xr + 2), p3 = __ldg(xr + 3);
        const float4 q0 = __ldg(xr + 4), q1 = __ldg(xr + 5), q2 = __ldg(xr + 6), q3 = __ldg(xr + 7);
        auto step_row = [&](const bd_u32 *Wr, float &acc) {
            const float2 sp = bdi_ue4m3h_pair(bd_w(Wr, bw), hh);
            const bd_u32 w0 = bd_w(Wr, qw), w1 = bd_w(Wr, qw + 1u);
            float f0, f1, f2, f3, a = 0.f;
            bd_nvfp4_dec4f(w0, w1, 0, f0, f1, f2, f3); a += f0 * p0.x + f1 * p0.y + f2 * p0.z + f3 * p0.w;
            bd_nvfp4_dec4f(w0, w1, 1, f0, f1, f2, f3); a += f0 * p1.x + f1 * p1.y + f2 * p1.z + f3 * p1.w;
            bd_nvfp4_dec4f(w0, w1, 2, f0, f1, f2, f3); a += f0 * p2.x + f1 * p2.y + f2 * p2.z + f3 * p2.w;
            bd_nvfp4_dec4f(w0, w1, 3, f0, f1, f2, f3); a += f0 * p3.x + f1 * p3.y + f2 * p3.z + f3 * p3.w;
            const float aA = __fmul_rn(sp.x, a);
            const bd_u32 w2 = bd_w(Wr, qw + 2u), w3 = bd_w(Wr, qw + 3u);
            float bt = 0.f;
            bd_nvfp4_dec4f(w2, w3, 0, f0, f1, f2, f3); bt += f0 * q0.x + f1 * q0.y + f2 * q0.z + f3 * q0.w;
            bd_nvfp4_dec4f(w2, w3, 1, f0, f1, f2, f3); bt += f0 * q1.x + f1 * q1.y + f2 * q1.z + f3 * q1.w;
            bd_nvfp4_dec4f(w2, w3, 2, f0, f1, f2, f3); bt += f0 * q2.x + f1 * q2.y + f2 * q2.z + f3 * q2.w;
            bd_nvfp4_dec4f(w2, w3, 3, f0, f1, f2, f3); bt += f0 * q3.x + f1 * q3.y + f2 * q3.z + f3 * q3.w;
            acc = __fadd_rn(acc, __fmaf_rn(sp.y, bt, aA));
        };
        step_row(Wg0, ag0); step_row(Wu0, au0);
        if (has1) { step_row(Wg1, ag1); step_row(Wu1, au1); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag0 += bd_shfl_xor(ag0, off); au0 += bd_shfl_xor(au0, off);
        ag1 += bd_shfl_xor(ag1, off); au1 += bd_shfl_xor(au1, off);
    }
    if (lane == 0) {
        t.y[o0] = ink2_pf_situ_val(ag0, au0, act_a, act_b);
        if (has1) t.y[o0 + 1] = ink2_pf_situ_val(ag1, au1, act_a, act_b);
    }
}
/* the grouped NVFP4 GEMV for ne = 2..15 (NR in {2, 4, 8, 15}) at high occupancy, bit-identical. With UP_ACT the
 * SiTU-GLU goes in place into dG (gate read back from t.y, still in L2): no dU and no act launch, at no cost in
 * occupancy or registers for NR in {2, 8, 15} */
template<int NR, bool UP_ACT = false>
__global__ static void __launch_bounds__(256, (NR <= 2 ? 5 : NR <= 8 ? 4 : 3)) bd_gemv_nvfp4_grp_sm_k(
        const Ink2SmTask *__restrict__ tasks, int I, int O, int rowWords, float act_a = 0.f, float act_b = 0.f) {
    COLI_PDL_WAIT();
    extern __shared__ float4 sm_x[];
    const Ink2SmTask t = tasks[blockIdx.y];
    const int nrow = t.nrow, I4 = I >> 2, units = I >> 5;
    const int tid = (int)threadIdx.x, h = tid & 15, h7 = h & 7, hw = tid >> 4;
    const int o = (int)blockIdx.x * 16 + hw;
    const bool live_o = o < O;
    const bd_u32 *Wr = live_o ? (t.W + (size_t)o * rowWords) : nullptr;
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x);
    float acc0[NR], acc1[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { acc0[r] = 0.f; acc1[r] = 0.f; }
    for (int u0 = 0; u0 < units; u0 += 32) {
        const int tf4_e = (I4 - 8 * u0) < 128 ? (I4 - 8 * u0) : 128;
        const int tot_e = nrow * tf4_e;
        if (tf4_e == 128) {
            for (int k = tid; k < tot_e; k += 256) {
                const int r = k >> 7, kk = k & 127;
                sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u0 + kk];
            }
        } else {
            for (int k = tid; k < tot_e; k += 256) {
                const int r = k / tf4_e, kk = k - r * tf4_e;
                sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u0 + kk];
            }
        }
        __syncthreads();
        {
            const int u = u0 + h;
            if (live_o && u < units) {
                const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u;
                const bd_u32 sc = bd_w(Wr, bw), qw = bw + 1u + 4u * hh;
                const float2 sp = bdi_ue4m3h_pair(sc, hh);
                __half2 whA[8], whB[8];
                bd_nvfp4_dec16_kvh2(bd_w(Wr, qw),      bd_w(Wr, qw + 1u), whA);
                bd_nvfp4_dec16_kvh2(bd_w(Wr, qw + 2u), bd_w(Wr, qw + 3u), whB);
                const int bidx = 8 * h;
                #pragma unroll
                for (int r = 0; r < NR; r++) if (r < nrow) {
                    const float4 *xr = sm_x + r * 128;
                    float a = 0.f;
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        const float4 p = xr[(bidx + j4) ^ h7];
                        const float2 f0 = __half22float2(whA[2 * j4]);
                        const float2 f1 = __half22float2(whA[2 * j4 + 1]);
                        a += f0.x * p.x + f0.y * p.y + f1.x * p.z + f1.y * p.w;
                    }
                    const float aA = __fmul_rn(sp.x, a);
                    float bt = 0.f;
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        const float4 q = xr[(bidx + 4 + j4) ^ h7];
                        const float2 f0 = __half22float2(whB[2 * j4]);
                        const float2 f1 = __half22float2(whB[2 * j4 + 1]);
                        bt += f0.x * q.x + f0.y * q.y + f1.x * q.z + f1.y * q.w;
                    }
                    acc0[r] = __fadd_rn(acc0[r], __fmaf_rn(sp.y, bt, aA));
                }
            }
        }
        if (u0 + 16 < units) {
            __syncthreads();
            const int u1 = u0 + 16;
            const int tf4_o = (I4 - 8 * u1) < 128 ? (I4 - 8 * u1) : 128;
            const int tot_o = nrow * tf4_o;
            if (tf4_o == 128) {
                for (int k = tid; k < tot_o; k += 256) {
                    const int r = k >> 7, kk = k & 127;
                    sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u1 + kk];
                }
            } else {
                for (int k = tid; k < tot_o; k += 256) {
                    const int r = k / tf4_o, kk = k - r * tf4_o;
                    sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u1 + kk];
                }
            }
            __syncthreads();
            const int u = u1 + h;
            if (live_o && u < units) {
                const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u;
                const bd_u32 sc = bd_w(Wr, bw), qw = bw + 1u + 4u * hh;
                const float2 sp = bdi_ue4m3h_pair(sc, hh);
                __half2 whA[8], whB[8];
                bd_nvfp4_dec16_kvh2(bd_w(Wr, qw),      bd_w(Wr, qw + 1u), whA);
                bd_nvfp4_dec16_kvh2(bd_w(Wr, qw + 2u), bd_w(Wr, qw + 3u), whB);
                const int bidx = 8 * h;
                #pragma unroll
                for (int r = 0; r < NR; r++) if (r < nrow) {
                    const float4 *xr = sm_x + r * 128;
                    float a = 0.f;
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        const float4 p = xr[(bidx + j4) ^ h7];
                        const float2 f0 = __half22float2(whA[2 * j4]);
                        const float2 f1 = __half22float2(whA[2 * j4 + 1]);
                        a += f0.x * p.x + f0.y * p.y + f1.x * p.z + f1.y * p.w;
                    }
                    const float aA = __fmul_rn(sp.x, a);
                    float bt = 0.f;
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; j4++) {
                        const float4 q = xr[(bidx + 4 + j4) ^ h7];
                        const float2 f0 = __half22float2(whB[2 * j4]);
                        const float2 f1 = __half22float2(whB[2 * j4 + 1]);
                        bt += f0.x * q.x + f0.y * q.y + f1.x * q.z + f1.y * q.w;
                    }
                    acc1[r] = __fadd_rn(acc1[r], __fmaf_rn(sp.y, bt, aA));
                }
            }
            if (u0 + 32 < units) __syncthreads();
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float v = __fadd_rn(acc0[r], acc1[r]);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (live_o && h == 0) {
            float *yp = t.y + (size_t)r * O + o;
            if constexpr (UP_ACT) *yp = ink2_pf_situ_val(*yp, v, act_a, act_b);
            else                  *yp = v;
        }
    }
}

/* gate, up and SiTU-GLU fused for NR in {4, 8, 15}, j4 outside and r inside: no F2F conversion repeated for each row,
 * one launch where UP_ACT took two (a read-modify-write) for NR in {8, 15}, and w2, w3 loaded once w0, w1 are done,
 * to keep the registers down (no spills for NR = 4 and 8, at most 8 B for NR = 15) */
template<int NR, int PR, bool ROW_SITU>
__device__ __forceinline__ void ink2_gu_z_body(
        const Ink2SmGuTask *__restrict__ tasks, int I, int O, int rowWords, float act_a, float act_b) {
    COLI_PDL_WAIT();
    extern __shared__ float4 sm_x[];
    const Ink2SmGuTask t = tasks[blockIdx.y];
    const int nrow = t.nrow, I4 = I >> 2, units = I >> 5;
    const int tid = (int)threadIdx.x, h = tid & 15, h7 = h & 7, hw = tid >> 4;
    const int o = (int)blockIdx.x * 16 + hw;
    const bool live_o = o < O;
    const bd_u32 *Wg = live_o ? (t.Wg + (size_t)o * rowWords) : nullptr;
    const bd_u32 *Wu = live_o ? (t.Wu + (size_t)o * rowWords) : nullptr;
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x);
    float g0[NR], g1[NR], u0a[NR], u1a[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { g0[r] = 0.f; g1[r] = 0.f; u0a[r] = 0.f; u1a[r] = 0.f; }
    auto run_mat = [&](const bd_u32 *Wr, int ubase, float (&acc)[NR]) {
        const int u = ubase + h;
        if (!live_o || u >= units) return;
        const bd_u32 b = (bd_u32)u >> 1, hh = (bd_u32)u & 1u, bw = b * 9u, qw = bw + 1u + 4u * hh;
        const float2 sp = bdi_ue4m3h_pair(bd_w(Wr, bw), hh);
        const bd_u32 w0 = bd_w(Wr, qw), w1 = bd_w(Wr, qw + 1u);
        const bd_u32 w2 = bd_w(Wr, qw + 2u), w3 = bd_w(Wr, qw + 3u);
        const int bidx = 8 * h;
        #pragma unroll
        for (int r0 = 0; r0 < NR; r0 += PR) {
            if (r0 < nrow) {
                float a[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) a[rr] = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float f0, f1, f2, f3; bd_nvfp4_dec4f(w0, w1, j4, f0, f1, f2, f3);
                    const int sx = (bidx + j4) ^ h7;
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < NR && r0 + rr < nrow) {
                        const float4 p = sm_x[(r0 + rr) * 128 + sx];
                        a[rr] += f0 * p.x + f1 * p.y + f2 * p.z + f3 * p.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) a[rr] = __fmul_rn(sp.x, a[rr]);
                float bt[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) bt[rr] = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float f0, f1, f2, f3; bd_nvfp4_dec4f(w2, w3, j4, f0, f1, f2, f3);
                    const int sx = (bidx + 4 + j4) ^ h7;
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < NR && r0 + rr < nrow) {
                        const float4 q = sm_x[(r0 + rr) * 128 + sx];
                        bt[rr] += f0 * q.x + f1 * q.y + f2 * q.z + f3 * q.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) if (r0 + rr < NR && r0 + rr < nrow)
                    acc[r0 + rr] = __fadd_rn(acc[r0 + rr], __fmaf_rn(sp.y, bt[rr], a[rr]));
            }
        }
    };
    for (int u0 = 0; u0 < units; u0 += 32) {
        const int tf4_e = (I4 - 8 * u0) < 128 ? (I4 - 8 * u0) : 128, tot_e = nrow * tf4_e;
        if (tf4_e == 128) { for (int k = tid; k < tot_e; k += 256) { int r = k >> 7, kk = k & 127; sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u0 + kk]; } }
        else              { for (int k = tid; k < tot_e; k += 256) { int r = k / tf4_e, kk = k - r * tf4_e; sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u0 + kk]; } }
        __syncthreads();
        run_mat(Wg, u0, g0);
        run_mat(Wu, u0, u0a);
        if (u0 + 16 < units) {
            __syncthreads();
            const int u1 = u0 + 16, tf4_o = (I4 - 8 * u1) < 128 ? (I4 - 8 * u1) : 128, tot_o = nrow * tf4_o;
            if (tf4_o == 128) { for (int k = tid; k < tot_o; k += 256) { int r = k >> 7, kk = k & 127; sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u1 + kk]; } }
            else              { for (int k = tid; k < tot_o; k += 256) { int r = k / tf4_o, kk = k - r * tf4_o; sm_x[r * 128 + (kk ^ ((kk >> 3) & 7))] = x4[(size_t)r * I4 + 8 * u1 + kk]; } }
            __syncthreads();
            run_mat(Wg, u1, g1);
            run_mat(Wu, u1, u1a);
            if (u0 + 32 < units) __syncthreads();
        }
    }
    if constexpr (ROW_SITU) {
        ink2_gu_situ_rows(g0, g1, u0a, u1a, t.y, nrow, O, o, act_a, act_b);
    } else {
        #pragma unroll
        for (int r = 0; r < NR; r++) if (r < nrow) {
            float vg = __fadd_rn(g0[r], g1[r]);
            float vu = __fadd_rn(u0a[r], u1a[r]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) { vg += bd_shfl_xor(vg, off); vu += bd_shfl_xor(vu, off); }
            if (live_o && h == 0) t.y[(size_t)r * O + o] = ink2_pf_situ_val(vg, vu, act_a, act_b);
        }
    }
}
template<int NR, int PR, int MINB>
__global__ static void __launch_bounds__(256, MINB) bd_gemv_nvfp4_grp_gu_z_k(
        const Ink2SmGuTask *__restrict__ tasks, int I, int O, int rowWords, float act_a, float act_b) {
    ink2_gu_z_body<NR, PR, false>(tasks, I, O, rowWords, act_a, act_b);
}
__global__ static void __launch_bounds__(256, 2) ink2_pf_gu15_situ_k(
        const Ink2SmGuTask *__restrict__ tasks, int I, int O, int rowWords, float act_a, float act_b) {
    ink2_gu_z_body<15, 3, true>(tasks, I, O, rowWords, act_a, act_b);
}
/* Grouped Q8_0 (fmt 108) GEMV for ne=1..15 (NR in {1,4,8,15}): UP_ACT=true fuses SiTU-GLU into dG. */
template<int NR, bool UP_ACT = false>
__global__ static void __launch_bounds__(256) bd_gemv_i8_grp_q8_k(
        const Ink2SmTask *__restrict__ tasks, int I, int O, int rowWords, int lpr, float act_a = 0.f, float act_b = 0.f) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    const Ink2SmTask t = tasks[blockIdx.y];
    const int nrow = t.nrow, nb = I / 32, qr = bd_xq_row(I);
    uint4 *xq = bd_sm4;
    float *dx = reinterpret_cast<float *>(xq + nrow * qr);
    bdx_quant_q8(t.x, nrow, I, xq, dx);
    __syncthreads();
    const BdX X = {xq, dx, nullptr, qr, nb};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int o = ((int)blockIdx.x * 8 + warp) * rps + sub;
    const bool live = o < O;
    const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    if (live) {
        for (int q = ln; q < nb; q += lpr) bdi_q8_step_9w<NR>(t.W + ro, (bd_u32)q, X, nrow, acc);
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) if (r < nrow) {
        float v = acc[r];
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (ln == 0 && live) {
            float *yp = t.y + (size_t)r * O + o;
            if constexpr (UP_ACT) *yp = ink2_pf_situ_val(*yp, v, act_a, act_b);
            else                  *yp = v;
        }
    }
}
/* ---- larger groups: grouped GEMMs on the tensor cores -------------------------------------------- */

/* In-CTA register-tot exact-split-K NVFP4 tiles (eliminates dPart, wave churn & hcm_sum_grp_k).
 * z==0 assigns tot=acc (preserves -0.0f); z>=1 adds __fadd_rn(tot, acc). */
template<int WF>
__device__ __forceinline__ void hcg_tile_noscr(
        float *__restrict__ Y, int yld, const int *yr, const void *__restrict__ X, int xld, const int *xr,
        int M, const uint8_t *W, const float *sc, int gs, int N, int K, int n0, int ns, int kc) {
#if HCG_BODY
    using namespace nvcuda;
    constexpr int STG = 2 * TCG_BM * HCG_LDH * 2, EPI = TCG_BM * (TCG_BN + 4) * 4;
    __shared__ __align__(32) unsigned char sm[STG > EPI ? STG : EPI];
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm + TCG_BM * HCG_LDH * 2);
    const int warp = threadIdx.x >> 5, rt = warp & 3, ch = warp >> 2;
    const int ng = WF == 4 ? (K + gs - 1) / gs : 1, n = n0 + (threadIdx.x >> 2);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> tot[2];
    HcgW<WF> rw;
    float4 rx[4];
    for (int z = 0; z < ns; z++) {
        const int kb = z * kc, ke = K - kb < kc ? K : kb + kc;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.f); wmma::fill_fragment(acc[1], 0.f);
        hcg_fetch_x(rx, X, xld, xr, M, kb);
        hcg_fetch_w<WF>(rw, W, sc, gs, ng, n, N, kb, K, 0);
        hcg_store_x(Xs, rx);
        hcg_store_w<WF>(Ws, rw, 0);
        __syncthreads();
        for (int k0 = kb; k0 < ke; k0 += HCG_BK) {
            bool next = k0 + HCG_BK < ke;
            if (next) {
                hcg_fetch_x(rx, X, xld, xr, M, k0 + HCG_BK);
                hcg_fetch_w<WF>(rw, W, sc, gs, ng, n, N, k0 + HCG_BK, K, 0);
            }
            #pragma unroll
            for (int kk = 0; kk < HCG_BK / 16; kk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, &Xs[rt * 16][kk * 16], HCG_LDH);
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                    wmma::load_matrix_sync(b, &Ws[ch * 32 + j * 16][kk * 16], HCG_LDH);
                    wmma::mma_sync(acc[j], a, b, acc[j]);
                }
            }
            __syncthreads();
            if (next) {
                hcg_store_x(Xs, rx);
                hcg_store_w<WF>(Ws, rw, 0);
                __syncthreads();
            }
        }
        if (z == 0) {
            #pragma unroll
            for (int j = 0; j < 2; j++)
                #pragma unroll
                for (int e = 0; e < acc[j].num_elements; e++) tot[j].x[e] = acc[j].x[e];
        } else {
            #pragma unroll
            for (int j = 0; j < 2; j++)
                #pragma unroll
                for (int e = 0; e < acc[j].num_elements; e++) tot[j].x[e] = __fadd_rn(tot[j].x[e], acc[j].x[e]);
        }
    }
    float *Cs = reinterpret_cast<float *>(sm);
    const int CL = TCG_BN + 4;
    #pragma unroll
    for (int j = 0; j < 2; j++)
        wmma::store_matrix_sync(Cs + (rt * 16) * CL + ch * 32 + j * 16, tot[j], CL, wmma::mem_row_major);
    __syncthreads();
    for (int e = threadIdx.x; e < TCG_BM * TCG_BN; e += 256) {
        int r = e / TCG_BN, c = e - r * TCG_BN, nn = n0 + c;
        if (r >= M || nn >= N) continue;
        float g = Cs[r * CL + c];
        if (WF != 4 && WF < 100) g *= sc[nn];
        Y[(size_t)yr[r] * yld + nn] = g;
    }
#else
    (void)Y; (void)yld; (void)yr; (void)X; (void)xld; (void)xr; (void)M; (void)W; (void)sc; (void)gs; (void)N; (void)K; (void)n0; (void)ns; (void)kc;
#endif
}
template<int WF>
__device__ __forceinline__ void hcg2_tile_noscr(
        float *__restrict__ y, const float *__restrict__ x, const uint8_t *__restrict__ w,
        const float *__restrict__ sc, int gs, int S, int I, int O, int m0, int n0, int ns, int kc) {
#if HCG_BODY
    using namespace nvcuda;
    __shared__ __align__(32) unsigned char sm[2 * HCG2_BM * HCG_LDH * 2];
    __shared__ int rows[HCG2_BM];
    __half (*Xs)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm);
    __half (*Ws)[HCG_LDH] = reinterpret_cast<__half (*)[HCG_LDH]>(sm + HCG2_BM * HCG_LDH * 2);
    const int M = S - m0 < HCG2_BM ? S - m0 : HCG2_BM;
    if (threadIdx.x < HCG2_BM) rows[threadIdx.x] = m0 + ((int)threadIdx.x < M ? (int)threadIdx.x : 0);
    __syncthreads();
    const int warp = threadIdx.x >> 5, wr = warp & 1, wc = warp >> 1, nt = n0 + (threadIdx.x >> 2);
    const int M1 = M - 64;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> tot[4][2];
    HcgW<WF> rw0, rw1; float4 rx0[4], rx1[4];
    for (int z = 0; z < ns; z++) {
        const int kb = z * kc, ke = I - kb < kc ? I : kb + kc;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);
        hcg_fetch_x(rx0, x, I, rows, M, kb); hcg_fetch_x(rx1, x, I, rows + 64, M1, kb);
        hcg_fetch_w<WF>(rw0, w, sc, gs, 1, nt, O, kb, I, 0); hcg_fetch_w<WF>(rw1, w, sc, gs, 1, nt + 64, O, kb, I, 0);
        hcg_store_x(Xs, rx0); hcg_store_x(Xs + 64, rx1);
        hcg_store_w<WF>(Ws, rw0, 0); hcg_store_w<WF>(Ws + 64, rw1, 0);
        __syncthreads();
        for (int k0 = kb; k0 < ke; k0 += HCG_BK) {
            bool next = k0 + HCG_BK < ke;
            if (next) {
                hcg_fetch_x(rx0, x, I, rows, M, k0 + HCG_BK); hcg_fetch_x(rx1, x, I, rows + 64, M1, k0 + HCG_BK);
                hcg_fetch_w<WF>(rw0, w, sc, gs, 1, nt, O, k0 + HCG_BK, I, 0); hcg_fetch_w<WF>(rw1, w, sc, gs, 1, nt + 64, O, k0 + HCG_BK, I, 0);
            }
            #pragma unroll
            for (int kk = 0; kk < HCG_BK / 16; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Ws[wc * 32 + j * 16][kk * 16], HCG_LDH);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, &Xs[wr * 64 + i * 16][kk * 16], HCG_LDH);
                    #pragma unroll
                    for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
                }
            }
            __syncthreads();
            if (next) {
                hcg_store_x(Xs, rx0); hcg_store_x(Xs + 64, rx1);
                hcg_store_w<WF>(Ws, rw0, 0); hcg_store_w<WF>(Ws + 64, rw1, 0);
                __syncthreads();
            }
        }
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++)
                #pragma unroll
                for (int e = 0; e < acc[i][j].num_elements; e++) tot[i][j].x[e] = acc[i][j].x[e];
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++)
                #pragma unroll
                for (int e = 0; e < acc[i][j].num_elements; e++) tot[i][j].x[e] = __fadd_rn(tot[i][j].x[e], acc[i][j].x[e]);
        }
    }
    float *P = reinterpret_cast<float *>(sm) + warp * 16 * 20;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(P, tot[i][j], 20, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int r = wr * 64 + i * 16 + (e >> 4), c = n0 + wc * 32 + j * 16 + (e & 15);
                if (r < M && c < O) y[(size_t)(m0 + r) * O + c] = P[(e >> 4) * 20 + (e & 15)];
            }
            __syncwarp();
        }
#else
    (void)y; (void)x; (void)w; (void)sc; (void)gs; (void)S; (void)I; (void)O; (void)m0; (void)n0; (void)ns; (void)kc;
#endif
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_grp_noscr_k(
        const Ink2HcgTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M,
        const float *__restrict__ sc, int gs, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ Ink2HcgTask s_t;
    __shared__ int s_rem, rows[TCG_BM];
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * TCG_BM, Mm = s_t.S - m0 < TCG_BM ? s_t.S - m0 : TCG_BM;
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + ((int)threadIdx.x < Mm ? (int)threadIdx.x : 0);
    __syncthreads();
    hcg_tile_noscr<WF>(s_t.y, O, rows, s_t.x, I, rows, Mm, s_t.w, sc, gs, O, I, bx * TCG_BN, s_t.ns, s_t.kc);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg2_grp_noscr_k(
        const Ink2HcgTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M,
        const float *__restrict__ sc, int gs, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ Ink2HcgTask s_t;
    __shared__ int s_rem;
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    hcg2_tile_noscr<WF>(s_t.y, s_t.x, s_t.w, sc, gs, s_t.S, I, O, by * HCG2_BM, bx * HCG2_BN, s_t.ns, s_t.kc);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg_grp_k(
        const Ink2HcgTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M,
        const float *__restrict__ sc, int gs, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ Ink2HcgTask s_t;
    __shared__ int s_rem, rows[TCG_BM];
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const int gxy = s_t.gx * s_t.gy;
    const int bz = s_rem / gxy, rxy = s_rem - bz * gxy;
    const int by = rxy / s_t.gx, bx = rxy - by * s_t.gx;
    const int m0 = by * TCG_BM, Mm = s_t.S - m0 < TCG_BM ? s_t.S - m0 : TCG_BM;
    if (threadIdx.x < TCG_BM) rows[threadIdx.x] = m0 + ((int)threadIdx.x < Mm ? (int)threadIdx.x : 0);
    __syncthreads();
    const uint8_t *W[1] = {s_t.w}; const float *Sc[1] = {sc};
    const int kb = bz * s_t.kc;
    hcg_tile<WF, 1>(s_t.yp + (size_t)bz * s_t.S * O, O, rows, s_t.x, I, rows, Mm, W, Sc, gs, O, I,
                    bx * TCG_BN, 0, kb, I - kb < s_t.kc ? I : kb + s_t.kc);
}
template<int WF>
__global__ static void __launch_bounds__(256) hcg2_grp_k(
        const Ink2HcgTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M,
        const float *__restrict__ sc, int gs, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ Ink2HcgTask s_t;
    __shared__ int s_rem;
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const int gxy = s_t.gx * s_t.gy;
    const int bz = s_rem / gxy, rxy = s_rem - bz * gxy;
    const int by = rxy / s_t.gx, bx = rxy - by * s_t.gx;
    const int kb = bz * s_t.kc, ke = I - kb < s_t.kc ? I : kb + s_t.kc;
    hcg2_tile<WF>(s_t.yp + (size_t)bz * s_t.S * O, s_t.x, s_t.w, sc, gs, s_t.S, I, O,
                  by * HCG2_BM, bx * HCG2_BN, kb, ke);
}
/* Grouped Q8_0 (T=8) & NVFP4 (T=40) tensor-core MoE kernels:
 * - hcm_grp_noscr_k<T, 64, 128>: an exact split-K inside the CTA (tot[4][2][4]: about 112-128 registers, two blocks an SM,
 *   drains cp.async.wait_all + __syncthreads() between splits z). Supports arbitrary ldx in halves.
 * - hcm_grp_k<T, BM, 128> (BM in {64, 128, 256}): grouped wave kernel delegating to hcm_body. */
template<int T, int BM, int BN>
__global__ static void __launch_bounds__(256, (HcmTile<BM, BN>::MINB)) hcm_grp_noscr_k(
        const Ink2HcmTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
#if HCM_BODY
    using TL = HcmTile<BM, BN>;
    constexpr int XS = TL::XS, XB = TL::XB, WB = TL::WB, NJ = TL::NJ, NW = TL::NW, NX = TL::NX, WN = TL::WN, WR = TL::WR;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    __shared__ Ink2HcmTask s_t;
    __shared__ int s_rem;
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    unsigned char *Wsm = hcm_sm + XS * XB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm), ws0 = xs0 + XS * XB;
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * BM, M = s_t.S - m0 < BM ? s_t.S - m0 : BM, n0 = bx * BN;
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp % WR, wc = warp / WR;
    const int lr = t >> 1, lh = t & 1;
    bool live_w[NW]; const bd_u32 *Wr[NW];
    #pragma unroll
    for (int q = 0; q < NW; q++) {
        const int c = lr + 128 * q;
        live_w[q] = n0 + c < O;
        Wr[q] = s_t.w + (size_t)(live_w[q] ? n0 + c : 0) * rw;
    }
    const int xr = t >> 2, xc = t & 3;
    const __half *Xp_base[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = xr + 64 * q < M;
        const int rr = xl[q] ? xr + 64 * q : 0;
        Xp_base[q] = s_t.xh + (size_t)(m0 + rr) * ldx + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    float tot[4][NJ][4];
    for (int z = 0; z < s_t.ns; z++) {
        const int kb0 = z * s_t.kc, nk = (I - kb0 < s_t.kc ? I - kb0 : s_t.kc) / HCM_BK;
        float acc[4][NJ][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
        #define HCMN_LDX(st_, kb_) do { \
            _Pragma("unroll") for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (st_) * XB + xd[q], Xp_base[q] + kb0 + (size_t)(kb_) * HCM_BK, xl[q]); \
        } while (0)
        #pragma unroll
        for (int s = 0; s < XS - 1; s++) {
            if (s < nk) HCMN_LDX(s, s);
            asm volatile("cp.async.commit_group;\n");
        }
        HcmRaw raw[NW];
        #pragma unroll
        for (int q = 0; q < NW; q++) for (int k = 0; k < (T == 40 ? 3 : 12); k++) raw[q].r[k] = 0u;
        #define HCMN_FETCH(kb_) do { \
            _Pragma("unroll") for (int q = 0; q < NW; q++) \
                if (live_w[q]) hcm_fetch<T>(raw[q], Wr[q], (bd_u32)(kb0 + (kb_) * HCM_BK + lh * 16)); \
        } while (0)
        #define HCMN_STW(st_, kb_) do { \
            _Pragma("unroll") for (int q = 0; q < NW; q++) { \
                bd_u32 h_[8]; hcm_dec<T>(raw[q], (bd_u32)(kb0 + (kb_) * HCM_BK + lh * 16), h_, tab); \
                unsigned char *d_ = Wsm + (st_) * WB; \
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr + 128 * q, 2 * lh)) = make_uint4(h_[0], h_[1], h_[2], h_[3]); \
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr + 128 * q, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]); \
            } \
        } while (0)
        HCMN_FETCH(0);
        HCMN_STW(0, 0);
        if (nk > 1) HCMN_FETCH(1);
        for (int kb = 0; kb < nk; kb++) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
            __syncthreads();
            {
                int nx = kb + XS - 1;
                if (nx < nk) HCMN_LDX(nx % XS, nx);
                asm volatile("cp.async.commit_group;\n");
            }
            const unsigned xb = xs0 + (kb % XS) * XB, wb = ws0 + (kb & 1) * WB;
            bd_u32 a[2][4], b[2][NJ / 2][4];
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
            hcm_ldm4(a[0], xb + hcm_swz(wr * 64 + ar, ac));
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const int kk = q >> 2, i = q & 3;
                if (q < 7) hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
                if (q == 0) {
                    #pragma unroll
                    for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
                }
                #pragma unroll
                for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
                if (q == 2) {
                    HCMN_STW((kb + 1) & 1, kb + 1);
                    if (kb + 2 < nk) HCMN_FETCH(kb + 2);
                }
            }
        }
        #undef HCMN_LDX
        #undef HCMN_STW
        #undef HCMN_FETCH
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = __fadd_rn(tot[i][j][e], acc[i][j][e]);
        }
        if (z + 1 < s_t.ns) {
            asm volatile("cp.async.wait_all;\n");
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < NJ; j++)
            #pragma unroll
            for (int e = 0; e < 4; e += 2) {
                int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * WN + j * 8 + tig * 2;
                if (r >= M) continue;
                float *yr = s_t.y + (size_t)(m0 + r) * O + c;
                if (c + 1 < O && !(O & 1)) *reinterpret_cast<float2 *>(yr) = make_float2(tot[i][j][e], tot[i][j][e + 1]);
                else { if (c < O) yr[0] = tot[i][j][e]; if (c + 1 < O) yr[1] = tot[i][j][e + 1]; }
            }
#else
    (void)tasks; (void)cum_blk; (void)M_tasks; (void)rw; (void)I; (void)O; (void)ldx; (void)tab;
#endif
}
template<int T, int BM, int BN>
__global__ static void __launch_bounds__(256, (HcmTile<BM, BN>::MINB)) hcm_grp_k(
        const Ink2HcmTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
    __shared__ Ink2HcmTask s_t;
    __shared__ int s_rem;
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const int gxy = s_t.gx * s_t.gy;
    const int bz = s_rem / gxy, rxy = s_rem - bz * gxy;
    const int by = rxy / s_t.gx, bx = rxy - by * s_t.gx;
    const int m0 = by * BM, kb0 = bz * s_t.kc;
    HcmArgs A = {s_t.yp + (size_t)bz * s_t.S * O, O, nullptr, s_t.xh, ldx, nullptr, m0, s_t.S - m0 < BM ? s_t.S - m0 : BM,
                 bx * BN, kb0, (I - kb0 < s_t.kc ? I - kb0 : s_t.kc) / HCM_BK, s_t.w, nullptr, rw, O, tab};
    hcm_body<T, BM, BN, false, false>(A);
}
__global__ static void __launch_bounds__(256) hcm_sum_grp_k(
        const Ink2SumTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M) {
    COLI_PDL_WAIT();
    __shared__ int s_tid, s_rem;
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1;
        }
        s_tid = lo; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    const Ink2SumTask t = tasks[s_tid];
    const int i = s_rem * 256 + (int)threadIdx.x;
    if (i >= t.ny) return;
    float v = t.yp[i];
    for (int z = 1; z < t.ns; z++) v += t.yp[(size_t)z * t.ny + i];
    t.y[i] = v;
}
/* ---- the repack into [O/16, I/128] micro-tiles --------------------------------------------------- */

/* Inkling-2-Mini tile traits (leaves Qwen3.6's HcmTile untouched). */
template<int BM, int BN> struct Ink2HcmTile {
    static constexpr int WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8, NX = BM / 64;
    static constexpr int XS = (BM == 128 && BN == 128) || (BM == 128 && BN == 64) ? 3 : 4;
    static constexpr int XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2, SMEM = XS * XB + 2 * WB;
    static constexpr int MINB = (BM == 256) ? 1 : 2;
};

__global__ static void __launch_bounds__(64) ink2_repack_nvfp4_16x128_k(void *dst, const void *src, int n_k128, int dir) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, r16 = tid & 15, s32 = tid >> 4;
    const int mt_idx = (int)blockIdx.x;
    const int o16 = mt_idx / n_k128, mt_k = mt_idx - o16 * n_k128;
    const int o = o16 * 16 + r16, rw = n_k128 * 18;
    const int b64 = mt_k * 2 + (s32 >> 1), sub = s32 & 1;
    if (dir > 0) {
        const bd_u32 *Wr = static_cast<const bd_u32 *>(src) + (size_t)o * rw + b64 * 9;
        Ink2Nvfp4MicroTile16x128 *mt = static_cast<Ink2Nvfp4MicroTile16x128 *>(dst) + mt_idx;
        if (sub == 0) mt->scales[s32 >> 1][r16] = Wr[0];
        mt->quants[s32][r16][0] = make_uint2(Wr[1 + 4 * sub], Wr[2 + 4 * sub]);
        mt->quants[s32][r16][1] = make_uint2(Wr[3 + 4 * sub], Wr[4 + 4 * sub]);
    } else {
        const Ink2Nvfp4MicroTile16x128 *mt = static_cast<const Ink2Nvfp4MicroTile16x128 *>(src) + mt_idx;
        bd_u32 *Wr = static_cast<bd_u32 *>(dst) + (size_t)o * rw + b64 * 9;
        if (sub == 0) Wr[0] = mt->scales[s32 >> 1][r16];
        const uint2 q0 = mt->quants[s32][r16][0], q1 = mt->quants[s32][r16][1];
        Wr[1 + 4 * sub] = q0.x; Wr[2 + 4 * sub] = q0.y;
        Wr[3 + 4 * sub] = q1.x; Wr[4 + 4 * sub] = q1.y;
    }
}

__global__ static void __launch_bounds__(64) ink2_repack_q8_16x128_k(void *dst, const void *src, int n_k128, int dir) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, r16 = tid & 15, b4 = tid >> 4;
    const int mt_idx = (int)blockIdx.x;
    const int o16 = mt_idx / n_k128, mt_k = mt_idx - o16 * n_k128;
    const int o = o16 * 16 + r16;
    const size_t row_bytes = (size_t)n_k128 * 136u;
    auto ld_u4_2b = [](const uint8_t *p) -> uint4 {
        const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
        return make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16),
                          (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                          (uint32_t)h[4] | ((uint32_t)h[5] << 16),
                          (uint32_t)h[6] | ((uint32_t)h[7] << 16));
    };
    auto st_u4_2b = [](uint8_t *p, uint4 v) {
        uint16_t *h = reinterpret_cast<uint16_t *>(p);
        h[0] = (uint16_t)v.x; h[1] = (uint16_t)(v.x >> 16);
        h[2] = (uint16_t)v.y; h[3] = (uint16_t)(v.y >> 16);
        h[4] = (uint16_t)v.z; h[5] = (uint16_t)(v.z >> 16);
        h[6] = (uint16_t)v.w; h[7] = (uint16_t)(v.w >> 16);
    };
    if (dir > 0) {
        const uint8_t *rb = static_cast<const uint8_t *>(src) + (size_t)o * row_bytes + (size_t)mt_k * 136u;
        Ink2Q8MicroTile16x128 *mt = static_cast<Ink2Q8MicroTile16x128 *>(dst) + mt_idx;
        if (b4 == 0) {
            const uint16_t d0 = *reinterpret_cast<const uint16_t *>(rb + 0 * 34);
            const uint16_t d1 = *reinterpret_cast<const uint16_t *>(rb + 1 * 34);
            const uint16_t d2 = *reinterpret_cast<const uint16_t *>(rb + 2 * 34);
            const uint16_t d3 = *reinterpret_cast<const uint16_t *>(rb + 3 * 34);
            mt->scales[r16] = make_uint2((uint32_t)d0 | ((uint32_t)d1 << 16), (uint32_t)d2 | ((uint32_t)d3 << 16));
        }
        const uint8_t *blk = rb + b4 * 34;
        mt->quants[2 * b4 + 0][r16] = ld_u4_2b(blk + 2);
        mt->quants[2 * b4 + 1][r16] = ld_u4_2b(blk + 18);
    } else {
        const Ink2Q8MicroTile16x128 *mt = static_cast<const Ink2Q8MicroTile16x128 *>(src) + mt_idx;
        uint8_t *rb = static_cast<uint8_t *>(dst) + (size_t)o * row_bytes + (size_t)mt_k * 136u;
        if (b4 == 0) {
            const uint2 sc2 = mt->scales[r16];
            *reinterpret_cast<uint16_t *>(rb + 0 * 34) = (uint16_t)sc2.x;
            *reinterpret_cast<uint16_t *>(rb + 1 * 34) = (uint16_t)(sc2.x >> 16);
            *reinterpret_cast<uint16_t *>(rb + 2 * 34) = (uint16_t)sc2.y;
            *reinterpret_cast<uint16_t *>(rb + 3 * 34) = (uint16_t)(sc2.y >> 16);
        }
        uint8_t *blk = rb + b4 * 34;
        st_u4_2b(blk + 2,  mt->quants[2 * b4 + 0][r16]);
        st_u4_2b(blk + 18, mt->quants[2 * b4 + 1][r16]);
    }
}

/* ---- the scatter-sum back to the rows ------------------------------------------------------------ */

/* the scatter-sum over kk = 0..K-1 in column slices, dY_slice discarded from L2 right after (coalesced): dY never reaches DRAM */
template<bool FMA, int D_SLICE>
__global__ static void __launch_bounds__(256) ink2_pf_scatter_sum_slice_k(
        float *__restrict__ y, float *__restrict__ dY_slice,
        const int *__restrict__ pos_of_rk, const float *__restrict__ w_eff,
        int S, int K, int D, int col0) {
    COLI_PDL_WAIT();
    static_assert((D_SLICE & 31) == 0, "D_SLICE must be a multiple of 32 floats (128B cacheline)");
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (s >= S) return;
    __shared__ int sp[CC_ROUTE_KMAX];
    __shared__ float sw[CC_ROUTE_KMAX];
    if (tid < K) {
        sp[tid] = pos_of_rk[(size_t)s * K + tid];
        sw[tid] = w_eff[(size_t)s * K + tid];
    }
    __syncthreads();
    constexpr int DS4 = D_SLICE >> 2;
    float4 *out4 = reinterpret_cast<float4 *>(y + (size_t)s * D + col0);
    if (K == 8) {
        for (int j = tid; j < DS4; j += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const int pos = sp[kk];
                if (pos < 0) continue;
                const float wk = sw[kk];
                const float4 v = reinterpret_cast<const float4 *>(dY_slice + (size_t)pos * D_SLICE)[j];
                if constexpr (FMA) {
                    a0 = __fmaf_rn(wk, v.x, a0); a1 = __fmaf_rn(wk, v.y, a1);
                    a2 = __fmaf_rn(wk, v.z, a2); a3 = __fmaf_rn(wk, v.w, a3);
                } else {
                    a0 = __fadd_rn(a0, __fmul_rn(wk, v.x)); a1 = __fadd_rn(a1, __fmul_rn(wk, v.y));
                    a2 = __fadd_rn(a2, __fmul_rn(wk, v.z)); a3 = __fadd_rn(a3, __fmul_rn(wk, v.w));
                }
            }
            out4[j] = make_float4(a0, a1, a2, a3);
        }
    } else {
        for (int j = tid; j < DS4; j += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int kk = 0; kk < K; kk++) {
                const int pos = sp[kk];
                if (pos < 0) continue;
                const float wk = sw[kk];
                const float4 v = reinterpret_cast<const float4 *>(dY_slice + (size_t)pos * D_SLICE)[j];
                if constexpr (FMA) {
                    a0 = __fmaf_rn(wk, v.x, a0); a1 = __fmaf_rn(wk, v.y, a1);
                    a2 = __fmaf_rn(wk, v.z, a2); a3 = __fmaf_rn(wk, v.w, a3);
                } else {
                    a0 = __fadd_rn(a0, __fmul_rn(wk, v.x)); a1 = __fadd_rn(a1, __fmul_rn(wk, v.y));
                    a2 = __fadd_rn(a2, __fmul_rn(wk, v.z)); a3 = __fadd_rn(a3, __fmul_rn(wk, v.w));
                }
            }
            out4[j] = make_float4(a0, a1, a2, a3);
        }
    }
    __syncthreads();
    constexpr int CL_PER_ROW = D_SLICE >> 5;
    const int tot_cl = K * CL_PER_ROW;
    for (int idx = tid; idx < tot_cl; idx += 256) {
        const int kk = idx / CL_PER_ROW, cl = idx - kk * CL_PER_ROW;
        const int pos = sp[kk];
        if (pos >= 0) {
            ink2_discard_128b(dY_slice + (size_t)pos * D_SLICE + (size_t)(cl << 5));
        }
    }
}
/* ---- NVFP4 and Q8_0 with the split-K inside the CTA ---------------------------------------------- */

/* the grouped NVFP4 kernel with the split-K inside the CTA and Wraw by coalesced 8-byte cp.async.ca,
 * for (64,128) (47,104 B of shared memory, two blocks an SM, 121 registers, no spills) and (128,64) (41,984 B, two
 * blocks an SM, 120 registers, no spills).
 * GLU=true interleaves 8-Gate / 8-Up rows, fuses exact SiTU-GLU + hcg_h, and stages coalesced uint4 FP16
 * stores through hcm_sm into dG (ldy_h = 2*I), eliminating dU and ink2_pf_act launches. */
template<int BM, int BN, bool GLU>
__global__ static void __launch_bounds__(256, 2) hcm_nvfp4_grp_coal_k(
        const Ink2HcmGluTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2HcmGluTask s_t;
    __shared__ int s_rem;
    const int t = (int)threadIdx.x;
    if (t == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1; }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    hcm_nvfp4_grp_coal_tile<BM, BN, GLU>(s_t, s_rem, rw, I, O, ldx, ldy_h, act_a, act_b);
#else
    (void)tasks; (void)cum_blk; (void)M_tasks; (void)rw; (void)I; (void)O; (void)ldx; (void)ldy_h; (void)act_a; (void)act_b;
#endif
}
/* the grouped NVFP4 kernel for ns == 1, BM = 128, BN = 128, coalesced (41,984 B of shared memory, two blocks an SM,
 * at most 128 registers, no spills): Wraw in two stages of coalesced 4-byte loads, a decoupled
 * wait_group 1, every thread decoding weights, q = 0..7 branchless in one basic block, and half the CTAs and half
 * the X loads of <128,64> */
template<bool GLU>
__global__ static void __launch_bounds__(256, 2) hcm_nvfp4_grp_coal_ns1_128_k(
        const Ink2HcmGluTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2HcmGluTask s_t;
    __shared__ int s_rem;
    const int t = (int)threadIdx.x;
    if (t == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1; }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    hcm_nvfp4_grp_coal_ns1_128_tile<GLU>(s_t, s_rem, rw, I, O, ldx, ldy_h, act_a, act_b);
#else
    (void)tasks; (void)cum_blk; (void)M_tasks; (void)rw; (void)I; (void)O; (void)ldx; (void)ldy_h; (void)act_a; (void)act_b;
#endif
}
/* gate, up, SiTU-GLU and FP16 fused for the large experts with ns == 1 (BM = 128/256, BN = 128; T in {8, 40}):
 * 40,960 B of shared memory for BM = 128, so two blocks fit an L4 SM (101,376 B opt-in), and the FP16 stored as
 * uint4 through shared memory */
template<int T, int BM>
__global__ static void __launch_bounds__(256, (Ink2HcmTile<BM, 128>::MINB)) hcm_grp_ns1_glu_k(
        const Ink2HcmGluTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
#if HCM_BODY
    using TL = Ink2HcmTile<BM, 128>;
    constexpr int XS = TL::XS, XB = TL::XB, WB = TL::WB, NJ = TL::NJ, NX = TL::NX, WN = TL::WN, WC = TL::WC;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    __shared__ Ink2HcmGluTask s_t;
    __shared__ int s_rem;
    const int t = (int)threadIdx.x;
    if (t == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1; }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    unsigned char *Wsm = hcm_sm + XS * XB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm), ws0 = xs0 + XS * XB;
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * BM, M = s_t.S - m0 < BM ? s_t.S - m0 : BM, n0 = bx * 128;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int lr = t >> 1, lh = t & 1;
    const int orow = (n0 >> 1) + ((lr >> 4) << 3) + (lr & 7);
    const bool live_w = orow < O;
    const bd_u32 *Wr = (((lr >> 3) & 1) ? s_t.wu : s_t.wg) + (size_t)(live_w ? orow : 0) * rw;
    const int xr = t >> 2, xc = t & 3;
    const __half *Xp[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = xr + 64 * q < M;
        Xp[q] = s_t.xh + (size_t)(m0 + (xl[q] ? xr + 64 * q : 0)) * ldx + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }
    const int nk = I / HCM_BK;
    float acc[4][NJ][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) {
        if (s < nk) { for (int q = 0; q < NX; q++) hcm_cp16(xs0 + s * XB + xd[q], Xp[q] + (size_t)s * HCM_BK, xl[q]); }
        asm volatile("cp.async.commit_group;\n");
    }
    HcmRaw raw;
    #pragma unroll
    for (int k = 0; k < (T == 40 ? 3 : 6); k++) raw.r[k] = 0u;
    auto fetch = [&](int kb) { if (live_w) hcm_fetch<T>(raw, Wr, (bd_u32)(kb * HCM_BK + lh * 16)); };
    auto stw = [&](int st, int kb) {
        bd_u32 h_[8]; hcm_dec<T>(raw, (bd_u32)(kb * HCM_BK + lh * 16), h_, tab);
        unsigned char *d_ = Wsm + st * WB;
        *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
        *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
    };
    fetch(0); stw(0, 0); if (nk > 1) fetch(1);
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int ni_live = (M > wr * 64) ? (((M - wr * 64 + 15) >> 4) < 4 ? ((M - wr * 64 + 15) >> 4) : 4) : 0;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        int nx = kb + XS - 1;
        if (nx < nk) { for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (nx % XS) * XB + xd[q], Xp[q] + (size_t)nx * HCM_BK, xl[q]); }
        asm volatile("cp.async.commit_group;\n");
        const unsigned xb = xs0 + (kb % XS) * XB, wb = ws0 + (kb & 1) * WB;
        bd_u32 a[2][4], b[2][NJ / 2][4];
        #pragma unroll
        for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
        hcm_ldm4(a[0], xb + hcm_swz(wr * 64 + ar, ac));
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const int kk = q >> 2, i = q & 3;
            if (q < 7)
                hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
            if (q == 0) {
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
            }
            #pragma unroll
            for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
            if (q == 2) { stw((kb + 1) & 1, kb + 1); if (kb + 2 < nk) fetch(kb + 2); }
        }
    }
    asm volatile("cp.async.wait_all;\n"); __syncthreads();
    constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
    uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
        const int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8);
        const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
        const float v0 = ink2_pf_situ_val(acc[i][j][e],     acc[i][j + 1][e],     act_a, act_b);
        const float v1 = ink2_pf_situ_val(acc[i][j][e + 1], acc[i][j + 1][e + 1], act_a, act_b);
        epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
    }
    __syncthreads();
    const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
    __half *yh = reinterpret_cast<__half *>(s_t.y);
    for (int idx = t; idx < M * U4_ROW; idx += 256) {
        const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
        if ((n0 >> 1) + c4 * 8 < O)
            *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ldy_h + (n0 >> 1) + c4 * 8) = src4[idx];
    }
#else
    (void)tasks; (void)cum_blk; (void)M_tasks; (void)rw; (void)I; (void)O; (void)ldx; (void)ldy_h; (void)act_a; (void)act_b; (void)tab;
#endif
}
/* the grouped Q8_0 kernel (T = 8) with the split-K inside the CTA, for (64,128) and (128,64), with or without GLU:
 * no dPart, no hcm_sum_grp_k, no dU and no ink2_pf_act on the Q8_0 layers (20..23) */
template<int BM, int BN, bool GLU>
__global__ static void __launch_bounds__(256, 2) hcm_q8_grp_noscr_k(
        const Ink2HcmGluTask *__restrict__ tasks, const int *__restrict__ cum_blk, int M_tasks,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b, const bd_u32 *__restrict__ tab) {
    COLI_PDL_WAIT();
#if HCM_BODY
    using TL = Ink2HcmTile<BM, BN>;
    constexpr int XS = TL::XS, XB = TL::XB, WB = TL::WB, NJ = TL::NJ, NX = TL::NX, WN = TL::WN, WC = TL::WC;
    constexpr int W_THR = BN * 2;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    __shared__ Ink2HcmGluTask s_t;
    __shared__ int s_rem;
    const int t = (int)threadIdx.x;
    if (t == 0) {
        int b = (int)blockIdx.x, lo = 0, hi = M_tasks - 1;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (cum_blk[mid] <= b) lo = mid; else hi = mid - 1; }
        s_t = tasks[lo]; s_rem = b - cum_blk[lo];
    }
    __syncthreads();
    unsigned char *Wsm = hcm_sm + XS * XB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm), ws0 = xs0 + XS * XB;
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * BM, M = s_t.S - m0 < BM ? s_t.S - m0 : BM, n0 = bx * BN;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int lr = t >> 1, lh = t & 1;
    int orow = 0; bool is_up = false;
    if constexpr (GLU) { orow = (n0 >> 1) + ((lr >> 4) << 3) + (lr & 7); is_up = ((lr >> 3) & 1) != 0; }
    else               { orow = n0 + lr; is_up = false; }
    const bool live_w = (t < W_THR) && (orow < O);
    const bd_u32 *Wr = (is_up ? s_t.wu : s_t.wg) + (size_t)(live_w ? orow : 0) * rw;
    const int xr = t >> 2, xc = t & 3;
    const __half *Xp_base[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = xr + 64 * q < M;
        Xp_base[q] = s_t.xh + (size_t)(m0 + (xl[q] ? xr + 64 * q : 0)) * ldx + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int ni_live = (M > wr * 64) ? (((M - wr * 64 + 15) >> 4) < 4 ? ((M - wr * 64 + 15) >> 4) : 4) : 0;
    float tot[4][NJ][4];
    for (int z = 0; z < s_t.ns; z++) {
        const int kb0 = z * s_t.kc, nk = (I - kb0 < s_t.kc ? I - kb0 : s_t.kc) / HCM_BK;
        float acc[4][NJ][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
        #pragma unroll
        for (int s = 0; s < XS - 1; s++) {
            if (s < nk) { for (int q = 0; q < NX; q++) hcm_cp16(xs0 + s * XB + xd[q], Xp_base[q] + kb0 + (size_t)s * HCM_BK, xl[q]); }
            asm volatile("cp.async.commit_group;\n");
        }
        HcmRaw raw;
        #pragma unroll
        for (int k = 0; k < 6; k++) raw.r[k] = 0u;
        auto fetch = [&](int kb) { if (live_w) hcm_fetch<8>(raw, Wr, (bd_u32)(kb0 + kb * HCM_BK + lh * 16)); };
        auto stw = [&](int st, int kb) {
            if (t < W_THR) {
                bd_u32 h_[8]; hcm_dec<8>(raw, (bd_u32)(kb0 + kb * HCM_BK + lh * 16), h_, tab);
                unsigned char *d_ = Wsm + st * WB;
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
            }
        };
        fetch(0); stw(0, 0); if (nk > 1) fetch(1);
        for (int kb = 0; kb < nk; kb++) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
            __syncthreads();
            int nx = kb + XS - 1;
            if (nx < nk) { for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (nx % XS) * XB + xd[q], Xp_base[q] + kb0 + (size_t)nx * HCM_BK, xl[q]); }
            asm volatile("cp.async.commit_group;\n");
            const unsigned xb = xs0 + (kb % XS) * XB, wb = ws0 + (kb & 1) * WB;
            bd_u32 a[2][4], b[2][NJ / 2][4];
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
            hcm_ldm4(a[0], xb + hcm_swz(wr * 64 + ar, ac));
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const int kk = q >> 2, i = q & 3;
                if (q < 7)
                    hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
                if (q == 0) {
                    #pragma unroll
                    for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
                }
                #pragma unroll
                for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
                if (q == 2) { stw((kb + 1) & 1, kb + 1); if (kb + 2 < nk) fetch(kb + 2); }
            }
        }
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = __fadd_rn(tot[i][j][e], acc[i][j][e]);
        }
        if (z + 1 < s_t.ns) { asm volatile("cp.async.wait_all;\n"); __syncthreads(); }
    }
    if constexpr (GLU) {
        asm volatile("cp.async.wait_all;\n"); __syncthreads();
        constexpr int O_EFF = BN / 2, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
        uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
            const int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8);
            const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
            const float v0 = ink2_pf_situ_val(tot[i][j][e],     tot[i][j + 1][e],     act_a, act_b);
            const float v1 = ink2_pf_situ_val(tot[i][j][e + 1], tot[i][j + 1][e + 1], act_a, act_b);
            epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
        }
        __syncthreads();
        const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
        __half *yh = reinterpret_cast<__half *>(s_t.y);
        for (int idx = t; idx < M * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
            if ((n0 >> 1) + c4 * 8 < O)
                *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ldy_h + (n0 >> 1) + c4 * 8) = src4[idx];
        }
    } else {
        float *yf = reinterpret_cast<float *>(s_t.y);
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
            const int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * WN + j * 8 + tig * 2;
            if (r >= M) continue;
            float *yr = yf + (size_t)(m0 + r) * O + c;
            if (c + 1 < O && !(O & 1)) *reinterpret_cast<float2 *>(yr) = make_float2(tot[i][j][e], tot[i][j][e + 1]);
            else { if (c < O) yr[0] = tot[i][j][e]; if (c + 1 < O) yr[1] = tot[i][j][e + 1]; }
        }
    }
#else
    (void)tasks; (void)cum_blk; (void)M_tasks; (void)rw; (void)I; (void)O; (void)ldx; (void)ldy_h; (void)act_a; (void)act_b; (void)tab;
#endif
}
/* ---- the activation and the plain scatter-sum ---------------------------------------------------- */

__global__ static void __launch_bounds__(256) ink2_pf_act_k(
        float *__restrict__ g, const float *__restrict__ u, long long n, float a, float b) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    g[i] = ink2_pf_situ_val(g[i], u[i], a, b);
}
/* Fused SiTU-GLU + in-place FP16 conversion for big_e (ne>=16) rows (ldx = 2*I halves in dG):
 * a balanced CTA of 288 threads (nine warps) for I = 1152: one float4 a thread, all of them busy, no spills */
__global__ static void __launch_bounds__(288, 5) ink2_pf_act_mixed_1152_k(
        float *__restrict__ g, const float *__restrict__ u,
        const int *__restrict__ exp_of_pos, const uint8_t *__restrict__ big_e,
        int tot, float a, float b) {
    COLI_PDL_WAIT();
#if HCM_BODY
    const int pos = (int)blockIdx.x, j = (int)threadIdx.x;
    if (pos >= tot) return;
    const bool to_h = big_e[exp_of_pos[pos]] != 0;
    float4 *g4 = reinterpret_cast<float4 *>(g + (size_t)pos * 1152);
    const float4 *u4 = reinterpret_cast<const float4 *>(u + (size_t)pos * 1152);
    const float4 gv = g4[j], uv = u4[j];
    const float4 r = make_float4(
        ink2_pf_situ_val(gv.x, uv.x, a, b),
        ink2_pf_situ_val(gv.y, uv.y, a, b),
        ink2_pf_situ_val(gv.z, uv.z, a, b),
        ink2_pf_situ_val(gv.w, uv.w, a, b));
    if (to_h) {
        __syncthreads();
        uint2 *gh = reinterpret_cast<uint2 *>(g4);
        gh[j] = make_uint2(bd_h2u(__halves2half2(hcg_h(r.x), hcg_h(r.y))),
                           bd_h2u(__halves2half2(hcg_h(r.z), hcg_h(r.w))));
    } else {
        g4[j] = r;
    }
#else
    (void)g; (void)u; (void)exp_of_pos; (void)big_e; (void)tot; (void)a; (void)b;
#endif
}
/* General fused SiTU-GLU + in-place FP16 conversion for arbitrary I <= 2048 (I4 <= 512). */
__global__ static void __launch_bounds__(256) ink2_pf_act_mixed_k(
        float *__restrict__ g, const float *__restrict__ u,
        const int *__restrict__ exp_of_pos, const uint8_t *__restrict__ big_e,
        int tot, int I, float a, float b) {
    COLI_PDL_WAIT();
#if HCM_BODY
    const int pos = (int)blockIdx.x, j0 = (int)threadIdx.x, I4 = I >> 2;
    if (pos >= tot) return;
    const bool to_h = big_e[exp_of_pos[pos]] != 0;
    float4 *g4 = reinterpret_cast<float4 *>(g + (size_t)pos * I);
    const float4 *u4 = reinterpret_cast<const float4 *>(u + (size_t)pos * I);
    float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f), r1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (j0 < I4) {
        const float4 gv = g4[j0], uv = u4[j0];
        r0 = make_float4(ink2_pf_situ_val(gv.x, uv.x, a, b), ink2_pf_situ_val(gv.y, uv.y, a, b),
                         ink2_pf_situ_val(gv.z, uv.z, a, b), ink2_pf_situ_val(gv.w, uv.w, a, b));
    }
    if (j0 + 256 < I4) {
        const float4 gv = g4[j0 + 256], uv = u4[j0 + 256];
        r1 = make_float4(ink2_pf_situ_val(gv.x, uv.x, a, b), ink2_pf_situ_val(gv.y, uv.y, a, b),
                         ink2_pf_situ_val(gv.z, uv.z, a, b), ink2_pf_situ_val(gv.w, uv.w, a, b));
    }
    if (to_h) {
        __syncthreads();
        uint2 *gh = reinterpret_cast<uint2 *>(g4);
        if (j0 < I4)
            gh[j0] = make_uint2(bd_h2u(__halves2half2(hcg_h(r0.x), hcg_h(r0.y))),
                                bd_h2u(__halves2half2(hcg_h(r0.z), hcg_h(r0.w))));
        if (j0 + 256 < I4)
            gh[j0 + 256] = make_uint2(bd_h2u(__halves2half2(hcg_h(r1.x), hcg_h(r1.y))),
                                      bd_h2u(__halves2half2(hcg_h(r1.z), hcg_h(r1.w))));
    } else {
        if (j0 < I4) g4[j0] = r0;
        if (j0 + 256 < I4) g4[j0 + 256] = r1;
    }
#else
    (void)g; (void)u; (void)exp_of_pos; (void)big_e; (void)tot; (void)I; (void)a; (void)b;
#endif
}
template<bool FMA>
__global__ static void __launch_bounds__(256) ink2_pf_scatter_sum_k(
        float *__restrict__ y, const float *__restrict__ dY,
        const int *__restrict__ pos_of_rk, const float *__restrict__ w_eff,
        const int *__restrict__ ids, const float *__restrict__ down_scale, int S, int K, int D) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x;
    if (s >= S) return;
    __shared__ int sp[CC_ROUTE_KMAX];
    __shared__ float sw[CC_ROUTE_KMAX];
    if ((int)threadIdx.x < K) {
        sp[threadIdx.x] = pos_of_rk[(size_t)s * K + threadIdx.x];
        const size_t rk = (size_t)s * K + threadIdx.x;
        sw[threadIdx.x] = down_scale ? w_eff[rk] * down_scale[ids[rk]] : w_eff[rk];
    }
    __syncthreads();
    const int D4 = D >> 2;
    float4 *out4 = reinterpret_cast<float4 *>(y + (size_t)s * D);
    for (int j = (int)threadIdx.x; j < D4; j += 256) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int kk = 0; kk < K; kk++) {
            const int pos = sp[kk];
            if (pos < 0) continue;
            const float wk = sw[kk];
            const float4 v = reinterpret_cast<const float4 *>(dY + (size_t)pos * D)[j];
            if (FMA) {
                a0 = __fmaf_rn(wk, v.x, a0);
                a1 = __fmaf_rn(wk, v.y, a1);
                a2 = __fmaf_rn(wk, v.z, a2);
                a3 = __fmaf_rn(wk, v.w, a3);
            } else {
                a0 = __fadd_rn(a0, __fmul_rn(wk, v.x));
                a1 = __fadd_rn(a1, __fmul_rn(wk, v.y));
                a2 = __fadd_rn(a2, __fmul_rn(wk, v.z));
                a3 = __fadd_rn(a3, __fmul_rn(wk, v.w));
            }
        }
        out4[j] = make_float4(a0, a1, a2, a3);
    }
}

/* ---- the plan: the split-K, the waves ------------------------------------------------------------ */

static void ink2_pf_split_params(const DeviceContext *ctx, long long blocks, int per_sm, int I, int *out_ns, int *out_kc) {
    static int force = -1;
    if (force < 0) { const char *e = std::getenv("COLI_CUDA_HCG_SPLIT"); force = e && *e ? std::atoi(e) : 0; if (force < 0) force = 0; }
    const long long slots = (long long)ctx->sms * per_sm;
    int ns = 1;
    if (force > 0) ns = force;
    else if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 512 ? f : I / 512); }
    if (ns > 8) ns = 8;
    if (ns <= 1 || I < 512) { *out_ns = 1; *out_kc = I; return; }
    int kc = ((I + ns - 1) / ns + 255) / 256 * 256;
    if (kc >= I) { *out_ns = 1; *out_kc = I; return; }
    *out_ns = (I + kc - 1) / kc;
    *out_kc = kc;
}
static void ink2_pf_hcm_split_params(const DeviceContext *ctx, long long blocks, int per_sm, int I, int fsplit, int *out_ns, int *out_kc) {
    const long long slots = (long long)ctx->sms * per_sm;
    int ns = 1;
    if (fsplit > 0) ns = fsplit;
    else if (blocks < slots) {
        long long f = slots / blocks;
        ns = (int)(f < I / 512 ? f : I / 512);
        if (ns > 8) ns = 8;
        if (ns < 1) ns = 1;
    }
    int kc = ((I + ns - 1) / ns + 255) / 256 * 256;
    if (kc > I) kc = I;
    *out_ns = (I + kc - 1) / kc;
    *out_kc = kc;
}
static int ink2_pf_mm_single(DeviceContext *ctx, const bd_u32 *tab, const void *w, int fmt, int I_in, int O_out,
                             int rw, const float *x, float *y, int n, cudaStream_t st) {
    if (n >= 16) {
        ColiCudaTensor t{};
        t.weights = const_cast<void *>(w); t.fmt = fmt; t.I = I_in; t.O = O_out;
        t.device = ctx->device; t.row_words = rw;
        t.weight_bytes = (size_t)rw * 4 * (size_t)O_out;
        if (bd_tensor_gemm(ctx, &t, y, x, n, st)) return 1;
    }
    if (!bd_gemv_launch(y, x, (const bd_u32 *)w, tab, fmt, I_in, O_out, rw, n, ctx->smem_optin, 0, st)) return 0;
    return cuda_ok(cudaGetLastError(), "ink2 prefill moe gemv launch");
}

template<typename TaskT>
struct Ink2WavePlan {
    std::vector<TaskT> tasks;
    std::vector<size_t> part_off;
    std::vector<int> cum_blk;
    std::vector<Ink2SumTask> sum_tasks;
    std::vector<int> cum_sum;
    size_t part_bytes = 0;
    size_t off_tasks = 0, off_cum = 0, off_st = 0, off_cs = 0;
    void reset() {
        tasks.clear(); part_off.clear(); cum_blk.clear(); sum_tasks.clear(); cum_sum.clear();
        part_bytes = off_tasks = off_cum = off_st = off_cs = 0;
    }
};
template<typename TaskT>
struct Ink2WavePool {
    std::vector<Ink2WavePlan<TaskT>> pool;
    size_t used = 0;
    void reset() { used = 0; }
    bool empty() const { return used == 0; }
    Ink2WavePlan<TaskT> &back() { return pool[used - 1]; }
    Ink2WavePlan<TaskT> &push() {
        if (used == pool.size()) pool.emplace_back();
        else pool[used].reset();
        return pool[used++];
    }
};
template<typename TaskT>
struct Ink2NoscrPlan {
    std::vector<TaskT> tasks;
    std::vector<int> cum_blk;
    size_t off_tasks = 0, off_cum = 0;
    void reset() { tasks.clear(); cum_blk.clear(); off_tasks = off_cum = 0; }
    bool empty() const { return tasks.empty(); }
};
/* Merge the three parent lists in their original order. A float row in the
 * intermediate allocation also holds one FP16 GU row with stride 2*O. */
static void ink2_mix_tiles(Ink2NoscrPlan<Ink2MixedTileTask> &dest,
                           Ink2NoscrPlan<Ink2HcmGluTask> &source, Ink2TileShape parent,
                           int input_stride, int output_width, bool glu) {
    if (source.empty()) return;
    if (dest.cum_blk.empty()) dest.cum_blk.push_back(0);
    auto append = [&](Ink2HcmGluTask task, Ink2TileShape shape) {
        dest.tasks.push_back({task, shape});
        dest.cum_blk.push_back(dest.cum_blk.back() + task.gx * task.gy);
    };
    for (Ink2HcmGluTask task : source.tasks) {
        const int tail = task.S % 128;
        if (task.S > 128 && tail > 0 && tail <= 64) {
            const int head = task.S - tail;
            Ink2HcmGluTask prefix = task;
            prefix.S = head;
            prefix.gy = head / 128;
            append(prefix, parent);
            task.xh += (size_t)head * input_stride;
            task.y = static_cast<float *>(task.y) + (size_t)head * output_width;
            task.S = tail;
            task.gx = output_width / (glu ? 64 : 128);
            task.gy = 1;
        }
        Ink2TileShape shape = parent;
        if (task.S <= 32) shape = Ink2TileShape::Rows32;
        else if (task.S <= 48) shape = Ink2TileShape::Rows48;
        else if (task.S <= 64) shape = Ink2TileShape::Rows64;
        append(task, shape);
    }
    source.reset();
}

struct Ink2FallbackMm { const void *w; const float *x; float *y; int n; };
struct Ink2PfHostScratch {
    std::vector<Ink2S1Task> s1_gu, s1_dn;
    std::vector<Ink2S1GuTask> s1_gu_f;
    std::vector<Ink2SmGuTask> sm4_gu_f, sm8_gu_f, sm15_gu_f;
    std::vector<Ink2SmTask> sm2_gu, sm4_gu, sm8_gu, sm15_gu;
    std::vector<Ink2SmTask> sm2_g, sm2_u;
    std::vector<Ink2SmTask> sm2_dn, sm4_dn, sm8_dn, sm15_dn;
    std::vector<Ink2SmTask> q8_s1_gu, q8_s4_gu, q8_s8_gu, q8_s15_gu;
    std::vector<Ink2SmTask> q8_s1_g, q8_s1_u, q8_s4_g, q8_s4_u, q8_s8_g, q8_s8_u, q8_s15_g, q8_s15_u;
    std::vector<Ink2SmTask> q8_s1_dn, q8_s4_dn, q8_s8_dn, q8_s15_dn;
    std::vector<Ink2HcgTask> raw_hcg_gu, raw_hcg2_gu, raw_hcg_dn, raw_hcg2_dn;
    Ink2NoscrPlan<Ink2HcgTask> hcg_ns_gu, hcg2_ns_gu, hcg_ns_dn, hcg2_ns_dn;
    Ink2WavePool<Ink2HcgTask>  hcg_gu, hcg2_gu, hcg_dn, hcg2_dn;
    std::vector<Ink2HcmTask> raw_nvhcm64_gu, raw_nvhcm128_gu, raw_nvhcm64_dn, raw_nvhcm128_dn;
    Ink2NoscrPlan<Ink2HcmTask> nvhcm64_ns_gu, nvhcm64_ns_dn;
    Ink2WavePool<Ink2HcmTask>  nvhcm64_gu, nvhcm128_gu, nvhcm64_dn, nvhcm128_dn;
    Ink2NoscrPlan<Ink2MixedTileTask> mixed_gu, mixed_dn;
    Ink2NoscrPlan<Ink2HcmGluTask> nvc64_gu, nvc128_64_gu, nvc128_ns1_gu, nvc64_dn, nvc128_64_dn, nvc128_ns1_dn;
    Ink2NoscrPlan<Ink2HcmGluTask> q8_ns64_gu, q8_ns128_64_gu, q8_ns1_128_gu, q8_ns1_256_gu, q8_ns64_dn, q8_ns128_64_dn;
    std::vector<Ink2HcmTask> raw_hcm64_gu, raw_hcm64_d;
    std::vector<Ink2HcmTask> raw_hcm128_gu, raw_hcm128_d;
    std::vector<Ink2HcmTask> raw_hcm256_gu, raw_hcm256_d;
    Ink2NoscrPlan<Ink2HcmTask> hcm64_ns_gu, hcm64_ns_d;
    Ink2WavePool<Ink2HcmTask>  hcm64_gu, hcm64_d;
    Ink2WavePool<Ink2HcmTask>  hcm128_gu, hcm128_d;
    Ink2WavePool<Ink2HcmTask>  hcm256_gu, hcm256_d;
    std::vector<uint8_t> big_e_gu, big_e_dn;
    std::vector<Ink2FallbackMm> fb_gu, fb_dn;
    std::vector<Ink2Simt8Task> simt8_gu, simt8_dn;
    Ink2NoscrPlan<Ink2MoETileTask> mixed_mt16_gu, mixed_mt16_dn;
    void reset() {
        s1_gu.clear(); s1_dn.clear(); s1_gu_f.clear(); sm4_gu_f.clear(); sm8_gu_f.clear(); sm15_gu_f.clear();
        sm2_gu.clear(); sm4_gu.clear(); sm8_gu.clear(); sm15_gu.clear();
        sm2_g.clear(); sm2_u.clear();
        sm2_dn.clear(); sm4_dn.clear(); sm8_dn.clear(); sm15_dn.clear();
        q8_s1_gu.clear(); q8_s4_gu.clear(); q8_s8_gu.clear(); q8_s15_gu.clear();
        q8_s1_g.clear(); q8_s1_u.clear(); q8_s4_g.clear(); q8_s4_u.clear();
        q8_s8_g.clear(); q8_s8_u.clear(); q8_s15_g.clear(); q8_s15_u.clear();
        q8_s1_dn.clear(); q8_s4_dn.clear(); q8_s8_dn.clear(); q8_s15_dn.clear();
        raw_hcg_gu.clear(); raw_hcg2_gu.clear(); raw_hcg_dn.clear(); raw_hcg2_dn.clear();
        hcg_ns_gu.reset(); hcg2_ns_gu.reset(); hcg_ns_dn.reset(); hcg2_ns_dn.reset();
        hcg_gu.reset(); hcg2_gu.reset(); hcg_dn.reset(); hcg2_dn.reset();
        raw_nvhcm64_gu.clear(); raw_nvhcm128_gu.clear(); raw_nvhcm64_dn.clear(); raw_nvhcm128_dn.clear();
        nvhcm64_ns_gu.reset(); nvhcm64_ns_dn.reset();
        nvhcm64_gu.reset(); nvhcm128_gu.reset(); nvhcm64_dn.reset(); nvhcm128_dn.reset();
        mixed_gu.reset(); mixed_dn.reset();
        nvc64_gu.reset(); nvc128_64_gu.reset(); nvc128_ns1_gu.reset(); nvc64_dn.reset(); nvc128_64_dn.reset(); nvc128_ns1_dn.reset();
        q8_ns64_gu.reset(); q8_ns128_64_gu.reset(); q8_ns1_128_gu.reset(); q8_ns1_256_gu.reset();
        q8_ns64_dn.reset(); q8_ns128_64_dn.reset();
        raw_hcm64_gu.clear(); raw_hcm64_d.clear();
        raw_hcm128_gu.clear(); raw_hcm128_d.clear();
        raw_hcm256_gu.clear(); raw_hcm256_d.clear();
        hcm64_ns_gu.reset(); hcm64_ns_d.reset();
        hcm64_gu.reset(); hcm64_d.reset();
        hcm128_gu.reset(); hcm128_d.reset();
        hcm256_gu.reset(); hcm256_d.reset();
        big_e_gu.clear(); big_e_dn.clear();
        fb_gu.clear(); fb_dn.clear();
        simt8_gu.clear(); simt8_dn.clear();
        mixed_mt16_gu.reset(); mixed_mt16_dn.reset();
    }
};

/* ---- the repack, from the host ------------------------------------------------------------------- */

extern "C" int coli_cuda_ink2_expert_repack_async(int device, CcExpert *tabh, const int *fmts, const int *fmtds,
                                                  const char *dm_on, int n_layers, int E, int D, int I,
                                                  int target_planar, void *stream) {
    if (fault_injected()) return 0;
    if (!tabh || !fmts || !fmtds || n_layers < 1 || E < 1 || D != 2304 || I != 1152 ||
        (target_planar != 0 && target_planar != 16)) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (target_planar == 16 && ctx->compute_major < 8) return 1;
    int need_any = 0;
    for (int i = 0; i < n_layers && !need_any; i++) {
        const int fg = fmts[i], fd = fmtds[i] ? fmtds[i] : fg;
        if ((fg != 140 && fg != 108) || (fd != 140 && fd != 108)) continue;
        if (target_planar == 16 && dm_on && !dm_on[i]) continue;
        for (int e = 0; e < E; e++) {
            const CcExpert &ex = tabh[(size_t)i * E + e];
            if (!ex.g || !ex.u || !ex.d || ex.host || ex.planar == target_planar) continue;
            if (target_planar == 16 && (((uintptr_t)ex.g & 127u) || ((uintptr_t)ex.u & 127u) || ((uintptr_t)ex.d & 127u))) continue;
            need_any = 1;
            break;
        }
    }
    if (!need_any) return 1;
    cudaStream_t st = (cudaStream_t)stream;
    constexpr size_t SLOT_BYTES = 3u << 20; /* >= 2,820,096 B max Q8_0 matrix */
    char *tmp = static_cast<char *>(hcg_part_buf(ctx, st, 3u * SLOT_BYTES));
    if (!tmp) return 0;
    void *t0 = tmp, *t1 = tmp + SLOT_BYTES, *t2 = tmp + 2u * SLOT_BYTES;
    const int dir = (target_planar == 16) ? 1 : -1;
    for (int i = 0; i < n_layers; i++) {
        const int fg = fmts[i], fd = fmtds[i] ? fmtds[i] : fg;
        if ((fg != 140 && fg != 108) || (fd != 140 && fd != 108)) continue;
        if (target_planar == 16 && dm_on && !dm_on[i]) continue;
        const size_t bg = (fg == 140) ? (1296u * sizeof(Ink2Nvfp4MicroTile16x128)) : (1296u * sizeof(Ink2Q8MicroTile16x128));
        const size_t bd = (fd == 140) ? (1296u * sizeof(Ink2Nvfp4MicroTile16x128)) : (1296u * sizeof(Ink2Q8MicroTile16x128));
        for (int e = 0; e < E; e++) {
            CcExpert &ex = tabh[(size_t)i * E + e];
            if (!ex.g || !ex.u || !ex.d || ex.host || ex.planar == target_planar) continue;
            if (target_planar == 16 && (((uintptr_t)ex.g & 127u) || ((uintptr_t)ex.u & 127u) || ((uintptr_t)ex.d & 127u))) continue;
            void *dg = const_cast<void *>(ex.g);
            void *du = const_cast<void *>(ex.u);
            void *dd = const_cast<void *>(ex.d);
            if (!cuda_ok(cudaMemcpyAsync(t0, dg, bg, cudaMemcpyDeviceToDevice, st), "ink2 repack g d2d") ||
                !cuda_ok(cudaMemcpyAsync(t1, du, bg, cudaMemcpyDeviceToDevice, st), "ink2 repack u d2d") ||
                !cuda_ok(cudaMemcpyAsync(t2, dd, bd, cudaMemcpyDeviceToDevice, st), "ink2 repack d d2d"))
                return 0;
            if (fg == 140) {
                coli_launch(ink2_repack_nvfp4_16x128_k, 1296u, 64, 0, st, dg, t0, 18, dir);
                coli_launch(ink2_repack_nvfp4_16x128_k, 1296u, 64, 0, st, du, t1, 18, dir);
            } else {
                coli_launch(ink2_repack_q8_16x128_k, 1296u, 64, 0, st, dg, t0, 18, dir);
                coli_launch(ink2_repack_q8_16x128_k, 1296u, 64, 0, st, du, t1, 18, dir);
            }
            if (fd == 140) {
                coli_launch(ink2_repack_nvfp4_16x128_k, 1296u, 64, 0, st, dd, t2, 9, dir);
            } else {
                coli_launch(ink2_repack_q8_16x128_k, 1296u, 64, 0, st, dd, t2, 9, dir);
            }
            ex.planar = target_planar;
        }
    }
    if (!cuda_ok(cudaGetLastError(), "ink2 expert repack launch")) return 0;
    ctx->ink2_repacked = target_planar == 16;
    return 1;
}

extern "C" int coli_cuda_ink2_dense_q8_repack_async(int device, ColiCudaTensor *const *ts, int n_tensors,
                                                    int target_planar, void *stream) {
    if (fault_injected()) return 0;
    if (!ts || n_tensors < 1 || (target_planar != 0 && target_planar != 16)) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return 0;
    size_t max_bytes = 0;
    for (int i = 0; i < n_tensors; i++) {
        const ColiCudaTensor *t = ts[i];
        if (!t || t->device != device || t->fmt != 108 || !t->weights || t->planar == target_planar) continue;
        if ((t->I & 127) || (t->O & 127) || ((uintptr_t)t->weights & 127u)) continue;
        const size_t b = ((size_t)(t->O >> 4) * (size_t)(t->I >> 7)) * sizeof(Ink2Q8MicroTile16x128);
        if (b != t->weight_bytes) continue;
        if (b > max_bytes) max_bytes = b;
    }
    if (!max_bytes) return 1;
    cudaStream_t st = (cudaStream_t)stream;
    void *tmp = hcg_part_buf(ctx, st, max_bytes, 32u << 20);
    if (!tmp) return 0;
    const int dir = (target_planar == 16) ? 1 : -1;
    for (int i = 0; i < n_tensors; i++) {
        ColiCudaTensor *t = ts[i];
        if (!t || t->device != device || t->fmt != 108 || !t->weights || t->planar == target_planar) continue;
        if ((t->I & 127) || (t->O & 127) || ((uintptr_t)t->weights & 127u)) continue;
        const int nk128 = t->I >> 7;
        const unsigned n_mt = (unsigned)(t->O >> 4) * (unsigned)nk128;
        const size_t b = (size_t)n_mt * sizeof(Ink2Q8MicroTile16x128);
        if (b != t->weight_bytes) continue;
        if (!cuda_ok(cudaMemcpyAsync(tmp, t->weights, b, cudaMemcpyDeviceToDevice, st), "ink2 dense q8 repack d2d"))
            return 0;
        coli_launch(ink2_repack_q8_16x128_k, n_mt, 64, 0, st, t->weights, tmp, nk128, dir);
        t->planar = target_planar;
    }
    return cuda_ok(cudaGetLastError(), "ink2 dense q8 repack launch") ? 1 : 0;
}

#else
extern "C" int coli_cuda_ink2_expert_repack_async(int, CcExpert *, const int *, const int *, const char *,
                                                  int, int, int, int, int, void *) { return 1; }

#endif
