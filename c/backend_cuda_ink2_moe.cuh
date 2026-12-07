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

/* the scatter-sum for K = 8, D = 2304: dY_full read streaming (__ldcs) and discarded from L2 right after, coalesced */
template<bool FMA>
__global__ static void __launch_bounds__(256) ink2_vm_scatter_sum_2304_k(
        float *__restrict__ y, float *__restrict__ dY,
        const int *__restrict__ pos_of_rk, const float *__restrict__ w_eff, int S) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (s >= S) return;
    __shared__ int sp[8];
    __shared__ float sw[8];
    if (tid < 8) {
        sp[tid] = pos_of_rk[(size_t)s * 8u + tid];
        sw[tid] = w_eff[(size_t)s * 8u + tid];
    }
    __syncthreads();
    constexpr int D = 2304, D4 = 576, CL_ROW = 72;
    float4 *out4 = reinterpret_cast<float4 *>(y + (size_t)s * D);
    #pragma unroll
    for (int step = 0; step < 3; step++) {
        const int j = step * 256 + tid;
        if (j < D4) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const int pos = sp[kk];
                if (pos < 0) continue;
                const float wk = sw[kk];
                const float4 v = __ldcs(reinterpret_cast<const float4 *>(dY + (size_t)pos * D) + j);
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
    #pragma unroll
    for (int step = 0; step < 3; step++) {
        const int idx = step * 256 + tid;
        if (idx < 8 * CL_ROW) {
            const int kk = idx / CL_ROW, cl = idx - kk * CL_ROW;
            const int pos = sp[kk];
            if (pos >= 0) ink2_discard_128b(dY + (size_t)pos * D + (size_t)(cl << 5));
        }
    }
}

/* the scatter-sum for K = 8, D = 2304 fused with the CK = 4 static convolution, the residual add and the ring update,
 * over the whole super-batch: two slices of 288 threads (4,608 B, a GDDR6 page exactly), vw_x prefetched, the L2
 * discard batched four rows at a time; no mo_win traffic, bit-identical */
template<bool FMA>
__global__ static void __launch_bounds__(288, 3) ink2_vm_scatter_sconv3_2s_k(
        float *__restrict__ vw_x, float *__restrict__ dY,
        const int *__restrict__ pos_of_rk, const float *__restrict__ w_eff,
        const float *__restrict__ w_cw, const float *__restrict__ ring_in, float *__restrict__ ring_out,
        int S, int has_dy, float fc) {
    COLI_PDL_WAIT();
    constexpr int D = 2304, BS = 32;
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int s0 = by * BS;
    if (bx >= 2 || s0 >= S) return;
    const int n_rows = min(BS, S - s0);
    const bool is_last_y = (by + 1 == (int)gridDim.y);
    const int j = bx * 288 + tid;
    const int c0 = j * 4;
    const int disc_kk = tid / 36;
    const int disc_cl = tid - disc_kk * 36;

    __shared__ int sp[BS + 3][8];
    __shared__ float sw[BS + 3][8];
    if (tid < (n_rows + 3) * 8) {
        const int r = tid >> 3, kk = tid & 7;
        const int t = s0 - 3 + r;
        if (has_dy && t >= 0 && t < S) {
            sp[r][kk] = pos_of_rk[(size_t)t * 8u + kk];
            sw[r][kk] = w_eff[(size_t)t * 8u + kk];
        } else {
            sp[r][kk] = -1;
            sw[r][kk] = 0.f;
        }
    }
    __syncthreads();

    const float4 w0 = *reinterpret_cast<const float4 *>(w_cw + (size_t)(c0 + 0) * 4);
    const float4 w1 = *reinterpret_cast<const float4 *>(w_cw + (size_t)(c0 + 1) * 4);
    const float4 w2 = *reinterpret_cast<const float4 *>(w_cw + (size_t)(c0 + 2) * 4);
    const float4 w3 = *reinterpret_cast<const float4 *>(w_cw + (size_t)(c0 + 3) * 4);
    const float4 wc0 = make_float4(w0.x, w1.x, w2.x, w3.x);
    const float4 wc1 = make_float4(w0.y, w1.y, w2.y, w3.y);
    const float4 wc2 = make_float4(w0.z, w1.z, w2.z, w3.z);
    const float4 wl  = make_float4(w0.w, w1.w, w2.w, w3.w);

    #define INK2_SCAT4_ROW_2S(OUT4_, R_IDX_) do { \
        float a0_ = 0.f, a1_ = 0.f, a2_ = 0.f, a3_ = 0.f; \
        _Pragma("unroll") \
        for (int kk_ = 0; kk_ < 8; kk_++) { \
            const int pos_ = sp[R_IDX_][kk_]; \
            if (pos_ < 0) continue; \
            const float wk_ = sw[R_IDX_][kk_]; \
            const float4 v_ = __ldcs(reinterpret_cast<const float4 *>(dY + (size_t)pos_ * D) + j); \
            if constexpr (FMA) { \
                a0_ = __fmaf_rn(wk_, v_.x, a0_); a1_ = __fmaf_rn(wk_, v_.y, a1_); \
                a2_ = __fmaf_rn(wk_, v_.z, a2_); a3_ = __fmaf_rn(wk_, v_.w, a3_); \
            } else { \
                a0_ = __fadd_rn(a0_, __fmul_rn(wk_, v_.x)); a1_ = __fadd_rn(a1_, __fmul_rn(wk_, v_.y)); \
                a2_ = __fadd_rn(a2_, __fmul_rn(wk_, v_.z)); a3_ = __fadd_rn(a3_, __fmul_rn(wk_, v_.w)); \
            } \
        } \
        OUT4_ = make_float4(a0_, a1_, a2_, a3_); \
    } while (0)

    float4 h[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int t = s0 - 3 + k;
        if (t < 0) {
            h[k] = make_float4(ring_in[(size_t)(c0 + 0) * 3 + (3 + t)],
                               ring_in[(size_t)(c0 + 1) * 3 + (3 + t)],
                               ring_in[(size_t)(c0 + 2) * 3 + (3 + t)],
                               ring_in[(size_t)(c0 + 3) * 3 + (3 + t)]);
        } else {
            INK2_SCAT4_ROW_2S(h[k], k);
        }
    }

    const int disc_end = is_last_y ? n_rows : (n_rows - 3);
    const size_t disc_slice_off = (size_t)bx * 1152u + (size_t)(disc_cl << 5);
    #pragma unroll 1
    for (int m = 0; m < n_rows; m++) {
        float4 *xp4 = reinterpret_cast<float4 *>(vw_x + (size_t)(s0 + m) * D) + j;
        const float4 xv = *xp4;
        float4 cur;
        INK2_SCAT4_ROW_2S(cur, 3 + m);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        acc.x += wc0.x * h[0].x; acc.y += wc0.y * h[0].y; acc.z += wc0.z * h[0].z; acc.w += wc0.w * h[0].w;
        acc.x += wc1.x * h[1].x; acc.y += wc1.y * h[1].y; acc.z += wc1.z * h[1].z; acc.w += wc1.w * h[1].w;
        acc.x += wc2.x * h[2].x; acc.y += wc2.y * h[2].y; acc.z += wc2.z * h[2].z; acc.w += wc2.w * h[2].w;
        acc.x += wl.x  * cur.x;  acc.y += wl.y  * cur.y;  acc.z += wl.z  * cur.z;  acc.w += wl.w  * cur.w;
        const float4 val = make_float4((acc.x + cur.x) / fc, (acc.y + cur.y) / fc,
                                       (acc.z + cur.z) / fc, (acc.w + cur.w) / fc);
        *xp4 = make_float4(xv.x + val.x, xv.y + val.y, xv.z + val.z, xv.w + val.w);
        h[0] = h[1]; h[1] = h[2]; h[2] = cur;
        if (has_dy && ((m & 3) == 3) && m < disc_end) {
            __syncthreads();
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const int pos = sp[m + u][disc_kk];
                if (pos >= 0) ink2_discard_128b(dY + (size_t)pos * D + disc_slice_off);
            }
        }
    }
    #undef INK2_SCAT4_ROW_2S

    const int m_done = (disc_end >= 4) ? (disc_end & ~3) : 0;
    if (has_dy && m_done < disc_end) {
        __syncthreads();
        for (int md = m_done; md < disc_end; md++) {
            const int pos = sp[3 + md][disc_kk];
            if (pos >= 0) ink2_discard_128b(dY + (size_t)pos * D + disc_slice_off);
        }
    }

    if (is_last_y) {
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            ring_out[(size_t)(c0 + 0) * 3 + k] = h[k].x;
            ring_out[(size_t)(c0 + 1) * 3 + k] = h[k].y;
            ring_out[(size_t)(c0 + 2) * 3 + k] = h[k].z;
            ring_out[(size_t)(c0 + 3) * 3 + k] = h[k].w;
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

/* ---- a decode row's experts ---------------------------------------------------------------------- */

/* The one-row MoE GEMVs, NVFP4 and Q8_0: 128 threads, each warp with its own cp.async.cg stages and X in shared
 * memory, no __syncthreads() in the K loops, branchless bdi_ue4m3h_pair/bdi_km4_fast, the hidden row quantized to
 * Q8_0 on the way (into gq_d), DN's odd rows staged without reading out of bounds; bit-identical to moe_bd_gu_k and
 * moe_bd_dn_k.
 *
 * GU copies whole contiguous rows (NVFP4: two rows, 2,592 bytes, a sweep): requests of 288 bytes would make the
 * L4's GDDR6, with its inline ECC, fetch more than they need. 12.1 KiB of shared memory gives five blocks an SM, one
 * full wave; Q8_0 copies 1,088 bytes in two stages, also five blocks an SM. */
template <int TG, bool WRITE_HID, int ALIGN = 16>
__global__ static void __launch_bounds__(128, TG == 40 ? 7 : 5)
moe_bd_gu_s1_cp_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
                  const uint4 *__restrict__ gq_in, const float *__restrict__ gdx_in,
                  uint4 *__restrict__ gq_d, float *__restrict__ gdx_d,
                  float *__restrict__ hid, CcMoe p) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    const CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    constexpr int D_NB = 72, D_QR = bd_xq_row(2304);
    __shared__ __align__(16) uint4 sXq[D_QR];
    __shared__ float               sXdx[D_NB];
    __shared__ float               sHid[32];

    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int j = tid; j < D_QR; j += 128) sXq[j] = gq_in[j];
    if (tid < D_NB) sXdx[tid] = gdx_in[tid];
    __syncthreads();

    const float kg = moe_esc(tab, p, e).x;
    const int sub = lane >> 4, ql = lane & 15;
    const BdX X = {sXq, sXdx, nullptr, D_QR, D_NB};
    const int o_blk = (int)blockIdx.x * 32;

    if constexpr (TG == 40) {
        /* two whole contiguous NVFP4 rows: 2,592 B, 162 x 16 B, 648 u32 words (16-byte aligned, since o0 is even) */
        __shared__ __align__(ALIGN) bd_u32 sStg[4][648];
        if (ex.planar == 16) {
            /* [O/16, I/128]: four contiguous micro-tiles, 4,608 B (36 cache lines of 128 B), double-buffered in 9,216 B, within the 10,368 B */
            Ink2Nvfp4MicroTile16x128 *sm_mt = reinterpret_cast<Ink2Nvfp4MicroTile16x128 *>(&sStg[0][0]);
            const int r16_lo = warp * 2 + sub, r16_hi = 8 + r16_lo;
            for (int half16 = 0; half16 < 2; half16++) {
                const size_t o16 = (size_t)((o_blk >> 4) + half16);
                auto issue_nv = [&](int stp) {
                    const int it = stp >> 1, is_u = stp & 1;
                    const int n_mt = (it < 4) ? 4 : 2, c16 = n_mt * 72;
                    const Ink2Nvfp4MicroTile16x128 *src_mt =
                        (is_u ? (const Ink2Nvfp4MicroTile16x128 *)ex.u : (const Ink2Nvfp4MicroTile16x128 *)ex.g) + o16 * 18u + it * 4;
                    bd_u32 *dst_w = reinterpret_cast<bd_u32 *>(sm_mt + (stp & 1) * 4);
                    const char *src_b = reinterpret_cast<const char *>(src_mt);
                    for (int c = tid; c < c16; c += 128)
                        ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst_w + c * 4), src_b + c * 16);
                    ink2_cp_commit();
                };
                issue_nv(0);
                float g_lo = 0.f, u_lo = 0.f, g_hi = 0.f, u_hi = 0.f;
                for (int stp = 0; stp < 10; stp++) {
                    if (stp + 1 < 10) { issue_nv(stp + 1); ink2_cp_wait<1>(); }
                    else ink2_cp_wait<0>();
                    __syncthreads();
                    const int it = stp >> 1, is_u = stp & 1, q = it * 16 + ql;
                    if (q < D_NB) {
                        const Ink2Nvfp4MicroTile16x128 *mt = sm_mt + (stp & 1) * 4 + (ql >> 2);
                        if (!is_u) {
                            bdi_nvfp4_step_mt16_smem(mt, r16_lo, (bd_u32)q, X, &g_lo);
                            bdi_nvfp4_step_mt16_smem(mt, r16_hi, (bd_u32)q, X, &g_hi);
                        } else {
                            bdi_nvfp4_step_mt16_smem(mt, r16_lo, (bd_u32)q, X, &u_lo);
                            bdi_nvfp4_step_mt16_smem(mt, r16_hi, (bd_u32)q, X, &u_hi);
                        }
                    }
                    if (stp + 2 < 10) __syncthreads();
                }
                const float gv0 = mg_lanes_sum(g_lo, 16), uv0 = mg_lanes_sum(u_lo, 16);
                const float gv1 = mg_lanes_sum(g_hi, 16), uv1 = mg_lanes_sum(u_hi, 16);
                if (ql == 0) {
                    sHid[half16 * 16 + r16_lo] = moe_glu(p, gv0 * kg, uv0 * kg);
                    sHid[half16 * 16 + r16_hi] = moe_glu(p, gv1 * kg, uv1 * kg);
                }
                if (half16 == 0) __syncthreads();
            }
        } else {
            bd_u32 *dst = sStg[warp];
            const bd_u32 *Wrow = dst + sub * 324;
#ifdef COLI_INK2_TEST_MOE_GU_FAULT
            if constexpr (ALIGN == 32) Wrow = dst;
#endif
            for (int pass = 0; pass < 4; pass++) {
                const int o0 = o_blk + pass * 8 + warp * 2;
                const char *sg = (const char *)ex.g + (size_t)o0 * 1296u;
                #pragma unroll
                for (int c = lane; c < 162; c += 32)
                    ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst + c * 4), sg + c * 16);
                ink2_cp_commit();
                ink2_cp_wait<0>();
                __syncwarp();
                float g_acc = 0.f;
                #pragma unroll
                for (int it = 0; it < 5; it++) {
                    const int q = it * 16 + ql;
                    if (q < D_NB) bdi_nvfp4_step_smem(Wrow, (bd_u32)q, (bd_u32)q, X, &g_acc);
                }
                __syncwarp();
                const char *su = (const char *)ex.u + (size_t)o0 * 1296u;
                #pragma unroll
                for (int c = lane; c < 162; c += 32)
                    ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst + c * 4), su + c * 16);
                ink2_cp_commit();
                ink2_cp_wait<0>();
                __syncwarp();
                float u_acc = 0.f;
                #pragma unroll
                for (int it = 0; it < 5; it++) {
                    const int q = it * 16 + ql;
                    if (q < D_NB) bdi_nvfp4_step_smem(Wrow, (bd_u32)q, (bd_u32)q, X, &u_acc);
                }
                __syncwarp();
                const float gv = mg_lanes_sum(g_acc, 16);
                const float uv = mg_lanes_sum(u_acc, 16);
                if (ql == 0) sHid[pass * 8 + warp * 2 + sub] = moe_glu(p, gv * kg, uv * kg);
            }
        }
    } else {
        /* Q8_0: 2 rows x 1,088 B (32 Q8 blocks) double-buffered -> 17,408 B + 1,728 B = 19,136 B (+1,024 B = 20,160 B -> 5 blk/SM) */
        constexpr int ROW_BYTES = 2448, STEP_BYTES = 1088, LAST_BYTES = 272;
        constexpr int STEP_C16 = STEP_BYTES / 16, LAST_C16 = LAST_BYTES / 16;
        __shared__ __align__(ALIGN) bd_u32 sStg[4][2][2][ALIGN == 32 ? 276 : 272];
        if (ex.planar == 16) {
            /* [O/16, I/128]: four contiguous micro-tiles, 8,704 B, double-buffered in 17,408 B, within sizeof(sStg) */
            Ink2Q8MicroTile16x128 *sm_mt = reinterpret_cast<Ink2Q8MicroTile16x128 *>(&sStg[0][0][0][0]);
            const int r16_lo = warp * 2 + sub, r16_hi = 8 + r16_lo;
            for (int half16 = 0; half16 < 2; half16++) {
                const size_t o16 = (size_t)((o_blk >> 4) + half16);
                auto issue_q8 = [&](int stp) {
                    const int it = stp >> 1, is_u = stp & 1;
                    const int n_mt = (it < 4) ? 4 : 2, c16 = n_mt * 136;
                    const Ink2Q8MicroTile16x128 *src_mt =
                        (is_u ? (const Ink2Q8MicroTile16x128 *)ex.u : (const Ink2Q8MicroTile16x128 *)ex.g) + o16 * 18u + it * 4;
                    bd_u32 *dst_w = reinterpret_cast<bd_u32 *>(sm_mt + (stp & 1) * 4);
                    const char *src_b = reinterpret_cast<const char *>(src_mt);
                    for (int c = tid; c < c16; c += 128)
                        ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst_w + c * 4), src_b + c * 16);
                    ink2_cp_commit();
                };
                issue_q8(0);
                float g_lo = 0.f, u_lo = 0.f, g_hi = 0.f, u_hi = 0.f;
                for (int stp = 0; stp < 10; stp++) {
                    if (stp + 1 < 10) { issue_q8(stp + 1); ink2_cp_wait<1>(); }
                    else ink2_cp_wait<0>();
                    __syncthreads();
                    const int it = stp >> 1, is_u = stp & 1, q = it * 16 + ql;
                    if (q < D_NB) {
                        const Ink2Q8MicroTile16x128 *mt = sm_mt + (stp & 1) * 4 + (ql >> 2);
                        if (!is_u) {
                            bdi_q8_step_mt16_smem(mt, r16_lo, (bd_u32)q, X, &g_lo);
                            bdi_q8_step_mt16_smem(mt, r16_hi, (bd_u32)q, X, &g_hi);
                        } else {
                            bdi_q8_step_mt16_smem(mt, r16_lo, (bd_u32)q, X, &u_lo);
                            bdi_q8_step_mt16_smem(mt, r16_hi, (bd_u32)q, X, &u_hi);
                        }
                    }
                    if (stp + 2 < 10) __syncthreads();
                }
                const float gv0 = mg_lanes_sum(g_lo, 16), uv0 = mg_lanes_sum(u_lo, 16);
                const float gv1 = mg_lanes_sum(g_hi, 16), uv1 = mg_lanes_sum(u_hi, 16);
                if (ql == 0) {
                    sHid[half16 * 16 + r16_lo] = moe_glu(p, gv0 * kg, uv0 * kg);
                    sHid[half16 * 16 + r16_hi] = moe_glu(p, gv1 * kg, uv1 * kg);
                }
                if (half16 == 0) __syncthreads();
            }
        } else {
            auto issue = [&](int stp) {
                const int pass = stp / 6, rem = stp - pass * 6;
                const int it = rem >> 1, is_u = rem & 1;
                const int n16 = (it < 2) ? STEP_C16 : LAST_C16;
                const int tot_c = 2 * n16;
                const int o0 = o_blk + pass * 8 + warp * 2;
                const char *bp = is_u ? (const char *)ex.u : (const char *)ex.g;
                const char *src0 = bp + (size_t)o0 * ROW_BYTES + (size_t)it * STEP_BYTES;
                const char *src1 = src0 + ROW_BYTES;
                bd_u32 *dst0 = sStg[warp][stp & 1][0];
                bd_u32 *dst1 = sStg[warp][stp & 1][1];
                for (int c = lane; c < tot_c; c += 32) {
                    const bool r1 = (c >= n16);
                    const int lc = r1 ? (c - n16) : c;
                    ink2_cp16_cg((unsigned)__cvta_generic_to_shared((r1 ? dst1 : dst0) + lc * 4),
                                 (r1 ? src1 : src0) + lc * 16);
                }
                ink2_cp_commit();
            };
            issue(0);
            float g_acc = 0.f, u_acc = 0.f;
            for (int stp = 0; stp < 24; stp++) {
                if (stp + 1 < 24) { issue(stp + 1); ink2_cp_wait<1>(); }
                else ink2_cp_wait<0>();
                __syncwarp();
                const int rem = stp % 6;
                const int it = rem >> 1, is_u = rem & 1;
                const bd_u32 *Wsm = sStg[warp][stp & 1][sub];
#ifdef COLI_INK2_TEST_MOE_GU_FAULT
                if constexpr (ALIGN == 32) Wsm = sStg[warp][stp & 1][0];
#endif
                float acc = is_u ? u_acc : g_acc;
                const int q0 = it * 32 + ql;
                if (q0 < D_NB) bdi_q8_step_smem(Wsm, (bd_u32)ql, (bd_u32)q0, X, &acc);
                if (it < 2) {
                    const int q1 = it * 32 + 16 + ql;
                    bdi_q8_step_smem(Wsm, (bd_u32)(16 + ql), (bd_u32)q1, X, &acc);
                }
                if (is_u) u_acc = acc; else g_acc = acc;
                __syncwarp();
                if (rem == 5) {
                    const int pass = stp / 6;
                    const float gv = mg_lanes_sum(g_acc, 16);
                    const float uv = mg_lanes_sum(u_acc, 16);
                    if (ql == 0) sHid[pass * 8 + warp * 2 + sub] = moe_glu(p, gv * kg, uv * kg);
                    g_acc = 0.f; u_acc = 0.f;
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float hv = sHid[lane];
        if constexpr (WRITE_HID) hid[(size_t)k * p.I + (size_t)o_blk + lane] = hv;
        if (gq_d) bdx_quant_q8_warp(hv, k, (int)blockIdx.x, p.I >> 5, bd_xq_row(p.I), gq_d, gdx_d);
    }
}
/* the one-row MoE DN, four whole contiguous rows by cp.async.cg (NVFP4: 4 x 648 B, 162 x 16 B, eight blocks an SM;
 * Q8_0: 4 x 1,224 B, 306 x 16 B, four blocks an SM; about 80 KiB in flight an SM either way): no 8-byte overlap
 * between odd rows, no lanes split over nine fragments, a single cp.async.wait_group 0, and no bytes fetched for
 * nothing by GDDR6's inline ECC */
template <int TD, int NS, int ALIGN = 16>
__global__ static void __launch_bounds__(128, TD == 40 ? 8 : 4)
moe_bd_dn_s1_cp_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
                  const uint4 *__restrict__ gq_d, const float *__restrict__ gdx_d,
                  float *__restrict__ hid, CcMoe p) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    const CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    constexpr int I_NB = 36, I_QR = bd_xq_row(1152);
    constexpr int ROW_BYTES  = (TD == 40) ? 648  : 1224;
    constexpr int ROW_WORDS  = ROW_BYTES / 4;          /* 162 for NVFP4, 306 for Q8_0 (every row 4-byte aligned) */
    constexpr int QUAD_C16   = (4 * ROW_BYTES) / 16;   /* 162 NVFP4 (2,592 B), 306 Q8_0 (4,896 B) */
    __shared__ __align__(16) uint4  sXq[I_QR];
    __shared__ float                sXdx[I_NB];
    __shared__ __align__(ALIGN) bd_u32 sStg[4][4 * ROW_WORDS];

    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4 *xq_k = gq_d + (size_t)k * I_QR;
    const float *xd_k = gdx_d + (size_t)k * I_NB;
    if (tid < I_QR) sXq[tid] = xq_k[tid];
    if (tid < I_NB) sXdx[tid] = xd_k[tid];
    __syncthreads();

    const int sub = lane >> 3, ql = lane & 7;
    const int o_base = ((int)blockIdx.x * 4 + warp) * 4;
    const BdX X = {sXq, sXdx, nullptr, I_QR, I_NB};

    float v = 0.f;
    if (ex.planar == 16) {
        /* [O/16, I/128]: the nine micro-tiles of o16 = blockIdx.x are contiguous (10,368 B or 19,584 B, sizeof(sStg)) */
        constexpr int TOT_C16 = 4 * QUAD_C16;
        const char *src = (const char *)ex.d + (size_t)blockIdx.x * (size_t)(TOT_C16 * 16);
        bd_u32 *sm_all = &sStg[0][0];
        for (int c = tid; c < TOT_C16; c += 128)
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(sm_all + c * 4), src + c * 16);
        ink2_cp_commit();
        ink2_cp_wait<0>();
        __syncthreads();
        const int r16 = warp * 4 + sub;
        #pragma unroll
        for (int it = 0; it < 5; it++) {
            const int q = it * 8 + ql;
            if (q < I_NB) {
                if constexpr (TD == 40) {
                    const Ink2Nvfp4MicroTile16x128 *mt = reinterpret_cast<const Ink2Nvfp4MicroTile16x128 *>(sm_all) + (q >> 2);
                    bdi_nvfp4_step_mt16_smem(mt, r16, (bd_u32)q, X, &v);
                } else {
                    const Ink2Q8MicroTile16x128 *mt = reinterpret_cast<const Ink2Q8MicroTile16x128 *>(sm_all) + (q >> 2);
                    bdi_q8_step_mt16_smem(mt, r16, (bd_u32)q, X, &v);
                }
            }
        }
    } else {
        const char *src = (const char *)ex.d + (size_t)o_base * ROW_BYTES;
        bd_u32 *dst = sStg[warp];
        #pragma unroll
        for (int c = lane; c < QUAD_C16; c += 32)
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst + c * 4), src + c * 16);
        ink2_cp_commit();
        ink2_cp_wait<0>();
        __syncwarp();

        const bd_u32 *Wrow = dst + sub * ROW_WORDS;
#ifdef COLI_INK2_TEST_MOE_DN_FAULT
        if constexpr (ALIGN == 32) Wrow = dst;
#endif
        #pragma unroll
        for (int it = 0; it < 5; it++) {
            const int q = it * 8 + ql;
            if (q < I_NB) {
                if constexpr (TD == 40) bdi_nvfp4_step_smem(Wrow, (bd_u32)q, (bd_u32)q, X, &v);
                else                    bdi_q8_step_smem(Wrow, (bd_u32)q, (bd_u32)q, X, &v);
            }
        }
    }
    v = mg_lanes_sum(v, 8);
    if (ql == 0) hid[(size_t)p.K * p.I + (size_t)k * p.D + o_base + sub] = v;
}

static inline void ink2_moe_cp_carve_init(int device, bool l4) {
    if (device >= 0 && device < 32 && !(g_ink2_moe_cp_carve & (1u << device))) {
        cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<40, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<8,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<40, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<8,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_bd_dn_s1_cp_k<40, 3>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_bd_dn_s1_cp_k<8,  2>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (l4) {
            cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<40, false, 32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_bd_gu_s1_cp_k<8, false, 32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_bd_dn_s1_cp_k<8, 2, 32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        (void)cudaGetLastError();
        g_ink2_moe_cp_carve |= 1u << device;
    }
}
/* Fallback generic 0-SMEM S=1 MoE kernels (for non-2304/1152 shapes or unit tests). */
template <int TG, int LPR>
__global__ static void __launch_bounds__(128, (TG == 8 ? 8 : 10))
moe_bd_gu_s1_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
               const uint4 *__restrict__ gq, const float *__restrict__ gdx,
               float *__restrict__ hid, CcMoe p, int rw) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    const CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    const float kg = moe_esc(tab, p, e).x;
    constexpr int RPS = 32 / LPR;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane / LPR, ql = lane & (LPR - 1);
    const int o = ((int)blockIdx.x * 4 + warp) * RPS + sub;
    const bool live = o < p.I;
    const int nb = p.D >> 5, qr = bd_xq_row(p.D);
    const BdX X = {gq, gdx, nullptr, qr, nb};
    float g = 0.f, uu = 0.f;
    if (live) {
        if (ex.planar == 16) {
            const int nk128 = p.D >> 7;
            for (int q = ql; q < nb; q += LPR) {
                if constexpr (TG == 40) {
                    bdi_nvfp4_step_mt16((const Ink2Nvfp4MicroTile16x128 *)ex.g, nk128, o, (bd_u32)q, X, &g);
                    bdi_nvfp4_step_mt16((const Ink2Nvfp4MicroTile16x128 *)ex.u, nk128, o, (bd_u32)q, X, &uu);
                } else {
                    bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)ex.g, nk128, o, (bd_u32)q, X, &g);
                    bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)ex.u, nk128, o, (bd_u32)q, X, &uu);
                }
            }
        } else {
            const bd_u32 *wg = (const bd_u32 *)ex.g + (size_t)o * rw;
            const bd_u32 *wu = (const bd_u32 *)ex.u + (size_t)o * rw;
            for (int q = ql; q < nb; q += LPR) {
                if constexpr (TG == 40) {
                    bdi_nvfp4_step_s1(wg, (bd_u32)q, X, &g);
                    bdi_nvfp4_step_s1(wu, (bd_u32)q, X, &uu);
                } else {
                    bdi_q8_step_9w<1>(wg, (bd_u32)q, X, 1, &g);
                    bdi_q8_step_9w<1>(wu, (bd_u32)q, X, 1, &uu);
                }
            }
        }
    }
    g = mg_lanes_sum(g, LPR);
    uu = mg_lanes_sum(uu, LPR);
    if (ql == 0 && live) hid[(size_t)k * p.I + o] = moe_glu(p, g * kg, uu * kg);
}
template <int TD, int LPR>
__global__ static void __launch_bounds__(128, (TD == 8 ? 8 : 10))
moe_bd_dn_s1_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
               const uint4 *__restrict__ gq, const float *__restrict__ gdx,
               float *__restrict__ hid, CcMoe p, int rw) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y;
    const int e = ids[p.i_off + k];
    if (e < 0) return;
    const CcExpert ex = tab[p.t_off + e];
    if (!ex.g) return;
    constexpr int RPS = 32 / LPR;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane / LPR, ql = lane & (LPR - 1);
    const int o = ((int)blockIdx.x * 4 + warp) * RPS + sub;
    const bool live = o < p.D;
    const int nb = p.I >> 5, qr = bd_xq_row(p.I);
    const BdX X = {gq + (size_t)k * qr, gdx + (size_t)k * nb, nullptr, qr, nb};
    float v = 0.f;
    if (live) {
        if (ex.planar == 16) {
            const int nk128 = p.I >> 7;
            for (int q = ql; q < nb; q += LPR) {
                if constexpr (TD == 40) bdi_nvfp4_step_mt16((const Ink2Nvfp4MicroTile16x128 *)ex.d, nk128, o, (bd_u32)q, X, &v);
                else                    bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)ex.d, nk128, o, (bd_u32)q, X, &v);
            }
        } else {
            const bd_u32 *wd = (const bd_u32 *)ex.d + (size_t)o * rw;
            for (int q = ql; q < nb; q += LPR) {
                if constexpr (TD == 40) bdi_nvfp4_step_s1(wd, (bd_u32)q, X, &v);
                else                    bdi_q8_step_9w<1>(wd, (bd_u32)q, X, 1, &v);
            }
        }
    }
    v = mg_lanes_sum(v, LPR);
    if (ql == 0 && live) hid[(size_t)p.K * p.I + (size_t)k * p.D + o] = v;
}

static int ink2_moe_bd_s1_launch(DeviceContext *ctx, const CcExpert *tab, const float *x, const uint4 *xq8_in,
                                 const int *ids, float *hid, const CcMoe *p, int tg, int td, cudaStream_t st) {
    const int lg = bd_lpr(p->D), ld = bd_lpr(p->I);
    if ((lg != 8 && lg != 16 && lg != 32) || (ld != 8 && ld != 16 && ld != 32)) return 0;
    const size_t need_g = (bd_xq_q8_bytes(p->D, 1) + 255u) & ~(size_t)255u;
    const size_t need_d = bd_xq_q8_bytes(p->I, p->K);
    uint4 *buf = ink2_dec_xq_buf(ctx, need_g + need_d, st);
    if (!buf) return 0;
    const uint4 *gq_g = xq8_in;
    const float *gdx_g = nullptr;
    const int nbg = p->D >> 5, qrg = bd_xq_row(p->D);
    if (gq_g) {
        gdx_g = reinterpret_cast<const float *>(gq_g + (size_t)qrg);
    } else {
        if (!x) return 0;
        float *gdxg_w = reinterpret_cast<float *>(buf + (size_t)qrg);
        coli_launch(moe_bd_quant_s1_k, (unsigned)((nbg + 255) / 256), 256, 0, st, x + p->x_off, 1, p->D, p->x_row, buf, gdxg_w);
        gq_g = buf;
        gdx_g = gdxg_w;
    }
    uint4 *gq_d = buf + (need_g >> 4);
    const int qrd = bd_xq_row(p->I);
    float *gdx_d = reinterpret_cast<float *>(gq_d + (size_t)p->K * qrd);
    if (ink2_moe_cp_on() && p->D == 2304 && p->I == 1152 && (p->I % 32 == 0) && (p->D % 16 == 0)) {
        const bool l4 = ctx->device_profile == Q36_GPU_L4;
        ink2_moe_cp_carve_init(ctx->device, l4);
        dim3 gg((unsigned)(p->I / 32), (unsigned)p->K);
        if (l4 && tg == 40) coli_launch(moe_bd_gu_s1_cp_k<40, false, 32>, gg, 128, 0, st, tab, ids, gq_g, gdx_g, gq_d, gdx_d, hid, *p);
        else if (l4)       coli_launch(moe_bd_gu_s1_cp_k<8, false, 32>, gg, 128, 0, st, tab, ids, gq_g, gdx_g, gq_d, gdx_d, hid, *p);
        else if (tg == 40) coli_launch(moe_bd_gu_s1_cp_k<40, false>, gg, 128, 0, st, tab, ids, gq_g, gdx_g, gq_d, gdx_d, hid, *p);
        else          coli_launch(moe_bd_gu_s1_cp_k<8,  false>, gg, 128, 0, st, tab, ids, gq_g, gdx_g, gq_d, gdx_d, hid, *p);
        dim3 gd((unsigned)(p->D / 16), (unsigned)p->K);
        if (td == 40) coli_launch(moe_bd_dn_s1_cp_k<40, 3>, gd, 128, 0, st, tab, ids, gq_d, gdx_d, hid, *p);
        else if (l4)  coli_launch(moe_bd_dn_s1_cp_k<8, 2, 32>, gd, 128, 0, st, tab, ids, gq_d, gdx_d, hid, *p);
        else          coli_launch(moe_bd_dn_s1_cp_k<8,  2>, gd, 128, 0, st, tab, ids, gq_d, gdx_d, hid, *p);
        return 1;
    }
    const int rwg = (int)((size_t)p->D / BD_BLK[tg] * BD_BYTES[tg] + 3) / 4;
    const int rbg = 4 * (32 / lg);
    dim3 gg((unsigned)((p->I + rbg - 1) / rbg), (unsigned)p->K);
    #define INK2_GU(T_, L_) coli_launch(moe_bd_gu_s1_k<T_, L_>, gg, 128, 0, st, tab, ids, gq_g, gdx_g, hid, *p, rwg)
    if (tg == 40) {
        if (lg == 16) INK2_GU(40, 16); else if (lg == 8) INK2_GU(40, 8); else INK2_GU(40, 32);
    } else {
        if (lg == 16) INK2_GU(8, 16); else if (lg == 8) INK2_GU(8, 8); else INK2_GU(8, 32);
    }
    #undef INK2_GU
    const int nbd = p->I >> 5;
    coli_launch(moe_bd_quant_s1_k, (unsigned)((p->K * nbd + 255) / 256), 256, 0, st, hid, p->K, p->I, p->I, gq_d, gdx_d);
    const int rwd = (int)((size_t)p->I / BD_BLK[td] * BD_BYTES[td] + 3) / 4;
    const int rbd = 4 * (32 / ld);
    dim3 gd((unsigned)((p->D + rbd - 1) / rbd), (unsigned)p->K);
    #define INK2_DN(T_, L_) coli_launch(moe_bd_dn_s1_k<T_, L_>, gd, 128, 0, st, tab, ids, gq_d, gdx_d, hid, *p, rwd)
    if (td == 40) {
        if (ld == 8) INK2_DN(40, 8); else if (ld == 16) INK2_DN(40, 16); else INK2_DN(40, 32);
    } else {
        if (ld == 8) INK2_DN(8, 8); else if (ld == 16) INK2_DN(8, 16); else INK2_DN(8, 32);
    }
    #undef INK2_DN
    return 1;
}
extern "C" int coli_cuda_ink2_moe_s1_preq_async(int device, const CcExpert *tab, const void *xq8, const int *ids,
                                                const float *w, float *hid, float *y, const CcMoe *p, void *stream) {
    if (fault_injected()) return 0;
    if (!tab || !xq8 || !ids || !hid || !p || p->S != 1 || p->K < 1 || p->D < 32 || p->I < 32 ||
        p->D % 32 || p->I % 32 || p->act < 0 || p->act > 1 || p->esc_off < 0 || p->fmt < 100 || !moe_bd_ok(p)) return -1;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !ctx->ink2_decode_fast || ctx->moe_stage || !select_ctx(ctx)) return -1;
    const int tg = p->fmt - 100, td = (p->fmt_d ? p->fmt_d : p->fmt) - 100;
    if ((tg != 40 && tg != 8) || (td != 40 && td != 8)) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    if (p->parts & 1) {
        if (!ink2_moe_bd_s1_launch(ctx, tab, nullptr, (const uint4 *)xq8, ids, hid, p, tg, td, st)) return -1;
    }
    if (p->parts & 2) {
        if (!w || !y || p->h_off >= 0) return -1;
        dim3 g((unsigned)((p->D + 255) / 256), 1u);
        coli_launch(moe_sum_k, g, 256, 0, st, tab, ids, w, hid, (const float *)nullptr, y, *p);
    }
    return cuda_ok(cudaGetLastError(), "ink2 moe s1 preq launch") ? 1 : 0;
}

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
    return cuda_ok(cudaGetLastError(), "ink2 expert repack launch") ? 1 : 0;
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

/* ---- the super-batch over several windows (visit-major) ------------------------------------------ */

struct Ink2VmHmWin {
    int w, ne, ns_gu, kc_gu, ns_dn, kc_dn;
};
struct Ink2VmHmSlice {
    int e, row_off, rows;
    size_t dg_off;
};
struct Ink2VmWave {
    size_t dg_bytes = 0;
    std::vector<Ink2VmHmSlice> slices;
    Ink2NoscrPlan<Ink2MoETileTask> m_gu, m_dn;
    void reset() {
        dg_bytes = 0;
        slices.clear();
        m_gu.tasks.clear(); m_gu.cum_blk.clear(); m_gu.off_tasks = 0; m_gu.off_cum = 0;
        m_dn.tasks.clear(); m_dn.cum_blk.clear(); m_dn.off_tasks = 0; m_dn.off_cum = 0;
    }
};

static constexpr int INK2_VM_D = 2304, INK2_VM_I = 1152;

struct Ink2VmExpertPlan {
    int tot, y_pos0, n_hm;
    size_t dg_bytes, dg_off;
    Ink2VmHmWin hm_wins[INK2_VM_MAX_WINS];
};

/* Largest experts first. Pack their intermediate rows into the first wave with room;
 * a fixed reservation can split one expert into slices of at most 18 MiB. */
static size_t ink2_vm_pack_waves(std::vector<Ink2VmWave> &waves, Ink2VmExpertPlan *ep, const int *act_exps,
        int n_act, int keep_waves, int dg_grow, size_t dg_floor_sb) {
    constexpr int I = INK2_VM_I;
    constexpr size_t DG_WAVE_CAP = 18u << 20;
    size_t total_dg = 0;
    for (int ai = 0; ai < n_act; ai++) total_dg += ep[act_exps[ai]].dg_bytes;
    int target_waves = (int)((total_dg + DG_WAVE_CAP - 1u) / DG_WAVE_CAP);
    if (target_waves < 1) target_waves = 1;
    if (waves.size() < (size_t)target_waves) waves.resize((size_t)target_waves);
    for (size_t wi = 0; wi < waves.size(); wi++) waves[wi].reset();
    waves.resize((size_t)target_waves);
    size_t max_wave_dg = dg_floor_sb;
    for (int ai = 0; ai < n_act; ai++) {
        const int e = act_exps[ai];
        if (keep_waves && !dg_grow && ep[e].tot > 8192) {
            for (int ro = 0; ro < ep[e].tot; ro += 8192) {
                const int nr = (ep[e].tot - ro < 8192) ? (ep[e].tot - ro) : 8192;
                const size_t dge_c = (((size_t)nr * I * sizeof(__half)) + 255u) & ~(size_t)255u;
                int placed_c = -1;
                for (size_t wi = 0; wi < waves.size(); wi++) {
                    if (waves[wi].dg_bytes + dge_c <= DG_WAVE_CAP) { placed_c = (int)wi; break; }
                }
                if (placed_c < 0) {
                    placed_c = (int)waves.size();
                    waves.emplace_back();
                }
                Ink2VmWave &wvc = waves[placed_c];
                const size_t dgo = wvc.dg_bytes;
                wvc.dg_bytes += dge_c;
                if (wvc.dg_bytes > max_wave_dg) max_wave_dg = wvc.dg_bytes;
                wvc.slices.push_back({e, ro, nr, dgo});
            }
            continue;
        }
        const size_t dge = ep[e].dg_bytes;
        int placed = -1;
        for (size_t wi = 0; wi < waves.size(); wi++) {
            if (waves[wi].dg_bytes + dge <= DG_WAVE_CAP) { placed = (int)wi; break; }
        }
        if (placed < 0) {
            placed = (int)waves.size();
            waves.emplace_back();
        }
        Ink2VmWave &wv = waves[placed];
        ep[e].dg_off = wv.dg_bytes;
        wv.dg_bytes += dge;
        if (wv.dg_bytes > max_wave_dg) max_wave_dg = wv.dg_bytes;
        wv.slices.push_back({e, 0, ep[e].tot, ep[e].dg_off});
    }
    waves.erase(std::remove_if(waves.begin(), waves.end(),
                               [](const Ink2VmWave &w) { return w.dg_bytes == 0; }),
                waves.end());
    return max_wave_dg;
}

/* All pointers below address the already sized arena. Build the tile lists before copying
 * metadata so kernel order and per-expert offsets do not depend on allocation timing. */
static void ink2_vm_tile_tasks(std::vector<Ink2VmWave> &waves, const Ink2VmExpertPlan *ep,
        const CcInk2PrefillMoeVm *p, const __half *xh_visit, char *dG_wave_base,
        float *dY_full, int cp_vm, int keep_waves, int nv_glu, int nv_dn) {
    constexpr int D = INK2_VM_D, I = INK2_VM_I;
    auto push_hm = [cp_vm](Ink2NoscrPlan<Ink2MoETileTask> &pl, const void *wg, const void *wu,
                      const void *xin, void *yout, float xgsc_v, int32_t pos0_v,
                      int rows_v, int gx_v, int gy_v, int kc_v, int ystr_v, int ns_v,
                      Ink2MoEShape sh, int ex_v, uint8_t keep_v) {
        if (pl.cum_blk.empty()) pl.cum_blk.push_back(0);
        const uint8_t y_str = (pos0_v < 0 && cp_vm) ? 1u : 0u;
        pl.tasks.push_back({wg, wu, xin, yout, xgsc_v, pos0_v,
                            (uint16_t)rows_v, (uint16_t)gx_v, (uint16_t)gy_v,
                            (uint16_t)kc_v, 0u, (uint16_t)ystr_v,
                            (uint8_t)ns_v, sh, (uint16_t)ex_v, keep_v, {y_str, 0, 0, 0, 0, 0, 0}});
        pl.cum_blk.push_back(pl.cum_blk.back() + gx_v * gy_v);
    };

    const int gx_gu = I / 64, gx_dn = D / 128;

    for (Ink2VmWave &wv : waves) {
        for (const Ink2VmHmSlice &sl : wv.slices) {
            const int e = sl.e;
            constexpr uint8_t keep_flag = 0;  /* no second pass reads the weights of this slice */
            const CcExpert &ex = p->tabh[e];
            const float xgsc_e = p->xscaled && p->xgsc ? p->xgsc[e] : 0.f;
            const float xdsc_e = p->xscaled && p->xdsc ? p->xdsc[e] : 0.f;
            const void *x_nv_in = xh_visit;
            __half *ge_h_base = reinterpret_cast<__half *>(dG_wave_base + sl.dg_off);
            const int hm_pos0 = ep[e].y_pos0;
            const Ink2VmHmWin *hw = ep[e].hm_wins;
            const size_t n_hw = (size_t)ep[e].n_hm;

            if (keep_waves) {
                const int span_ne = sl.rows;
                __half *ge_h = ge_h_base;
                const int o0 = hm_pos0 + sl.row_off;
                float *ye_f = dY_full + (size_t)o0 * D;
                if (nv_glu) {
                    if (span_ne <= 32) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, D, I, 1, Ink2MoEShape::Rows32, e, keep_flag);
                    } else if (span_ne <= 48) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, D, I, 1, Ink2MoEShape::Rows48, e, keep_flag);
                    } else if (span_ne <= 64) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, D, I, 1, Ink2MoEShape::Rows64, e, keep_flag);
                    } else {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, head, gx_gu, head / 128, D, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, D, I, 1, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 127) / 128, D, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    }
                } else if (span_ne > 64) {
                    const int tail = span_ne % 128;
                    if (span_ne > 128 && tail > 0 && tail <= 64) {
                        const int head = span_ne - tail;
                        push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, head, gx_gu, head / 128, D, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                        push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, D, I, 1, Ink2MoEShape::Rows64, e, keep_flag);
                    } else {
                        push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 127) / 128, D, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                    }
                } else {
                    push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, D, I, 1, Ink2MoEShape::Rows64, e, keep_flag);
                }
                if (nv_dn) {
                    if (span_ne <= 32) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, I, D, 1, Ink2MoEShape::Rows32, e, keep_flag);
                    } else if (span_ne <= 48) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, I, D, 1, Ink2MoEShape::Rows48, e, keep_flag);
                    } else if (span_ne <= 64) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, I, D, 1, Ink2MoEShape::Rows64, e, keep_flag);
                    } else {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, head, gx_dn, head / 128, I, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_f + (size_t)head * D, xdsc_e, -1, tail, gx_dn, 1, I, D, 1, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 127) / 128, I, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    }
                } else if (span_ne > 64) {
                    const int tail = span_ne % 128;
                    if (span_ne > 128 && tail > 0 && tail <= 64) {
                        const int head = span_ne - tail;
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, head, gx_dn, head / 128, I, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_f + (size_t)head * D, xdsc_e, -1, tail, gx_dn, 1, I, D, 1, Ink2MoEShape::Rows64, e, keep_flag);
                    } else {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 127) / 128, I, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                    }
                } else {
                    push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, I, D, 1, Ink2MoEShape::Rows64, e, keep_flag);
                }
                continue;
            }

            /* Merge consecutive windows sharing identical (ns_gu, kc_gu) */
            for (size_t idx = 0; idx < n_hw; ) {
                const int ns_g = hw[idx].ns_gu, kc_g = hw[idx].kc_gu;
                int span_off = 0;
                for (size_t k = 0; k < idx; k++) span_off += hw[k].ne;
                int span_ne = hw[idx].ne;
                size_t nxt = idx + 1;
                while (nxt < n_hw && hw[nxt].ns_gu == ns_g && hw[nxt].kc_gu == kc_g) {
                    span_ne += hw[nxt].ne;
                    nxt++;
                }
                __half *ge_h = ge_h_base + (size_t)span_off * I;
                const int o0 = hm_pos0 + span_off;
                if (nv_glu) {
                    if (span_ne <= 32) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, kc_g, I, ns_g, Ink2MoEShape::Rows32, e, keep_flag);
                    } else if (span_ne <= 48) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, kc_g, I, ns_g, Ink2MoEShape::Rows48, e, keep_flag);
                    } else if (span_ne <= 64) {
                        push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, 1, kc_g, I, ns_g, Ink2MoEShape::Rows64, e, keep_flag);
                    } else if (ns_g == 1) {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, head, gx_gu, head / 128, kc_g, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_g, I, 1, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 127) / 128, kc_g, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    } else {
                        const int tail = span_ne % 64;
                        if (tail > 0 && tail <= 48) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, head, gx_gu, head / 64, kc_g, I, ns_g, Ink2MoEShape::Rows64, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : Ink2MoEShape::Rows48;
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_g, I, ns_g, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 63) / 64, kc_g, I, ns_g, Ink2MoEShape::Rows64, e, keep_flag);
                        }
                    }
                } else {
                    if (span_ne > 64 && ns_g == 1) {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, head, gx_gu, head / 128, kc_g, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                            push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_g, I, 1, Ink2MoEShape::Rows64, e, keep_flag);
                        } else {
                            push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 127) / 128, kc_g, I, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    } else {
                        push_hm(wv.m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, span_ne, gx_gu, (span_ne + 63) / 64, kc_g, I, ns_g, Ink2MoEShape::Rows64, e, keep_flag);
                    }
                }
                idx = nxt;
            }

            /* Merge consecutive windows sharing identical (ns_dn, kc_dn) */
            for (size_t idx = 0; idx < n_hw; ) {
                const int ns_d = hw[idx].ns_dn, kc_d = hw[idx].kc_dn;
                int span_off = 0;
                for (size_t k = 0; k < idx; k++) span_off += hw[k].ne;
                int span_ne = hw[idx].ne;
                size_t nxt = idx + 1;
                while (nxt < n_hw && hw[nxt].ns_dn == ns_d && hw[nxt].kc_dn == kc_d) {
                    span_ne += hw[nxt].ne;
                    nxt++;
                }
                __half *ge_h = ge_h_base + (size_t)span_off * I;
                float *ye_f = dY_full + (size_t)(hm_pos0 + span_off) * D;
                if (nv_dn) {
                    if (span_ne <= 32) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, kc_d, D, ns_d, Ink2MoEShape::Rows32, e, keep_flag);
                    } else if (span_ne <= 48) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, kc_d, D, ns_d, Ink2MoEShape::Rows48, e, keep_flag);
                    } else if (span_ne <= 64) {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, 1, kc_d, D, ns_d, Ink2MoEShape::Rows64, e, keep_flag);
                    } else if (ns_d == 1) {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, head, gx_dn, head / 128, kc_d, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_f + (size_t)head * D, xdsc_e, -1, tail, gx_dn, 1, kc_d, D, 1, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 127) / 128, kc_d, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    } else {
                        const int tail = span_ne % 64;
                        if (tail > 0 && tail <= 48) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, head, gx_dn, head / 64, kc_d, D, ns_d, Ink2MoEShape::Rows64, e, keep_flag);
                            const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : Ink2MoEShape::Rows48;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_f + (size_t)head * D, xdsc_e, -1, tail, gx_dn, 1, kc_d, D, ns_d, tsh, e, keep_flag);
                        } else {
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 63) / 64, kc_d, D, ns_d, Ink2MoEShape::Rows64, e, keep_flag);
                        }
                    }
                } else {
                    if (span_ne > 64 && ns_d == 1) {
                        const int tail = span_ne % 128;
                        if (span_ne > 128 && tail > 0 && tail <= 64) {
                            const int head = span_ne - tail;
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, head, gx_dn, head / 128, kc_d, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_f + (size_t)head * D, xdsc_e, -1, tail, gx_dn, 1, kc_d, D, 1, Ink2MoEShape::Rows64, e, keep_flag);
                        } else {
                            push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 127) / 128, kc_d, D, 1, Ink2MoEShape::Single128, e, keep_flag);
                        }
                    } else {
                        push_hm(wv.m_dn, ex.d, nullptr, ge_h, ye_f, xdsc_e, -1, span_ne, gx_dn, (span_ne + 63) / 64, kc_d, D, ns_d, Ink2MoEShape::Rows64, e, keep_flag);
                    }
                }
                idx = nxt;
            }
        }
    }
}

extern "C" int coli_cuda_ink2_prefill_moe_vm_prep_async(int device, const float *x_sb,
                                                        const CcInk2PrefillMoeVm *p, void *stream) {
    if (fault_injected()) return 0;
    if (!p || p->E != 128 || p->K != 8 || p->D != INK2_VM_D || p->I != INK2_VM_I || (x_sb && !p->moe_rows) ||
        !ink2_prefill_moe_tiles_on() || !ink2_prefill_visit_major_on()) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const int super_batch = ink2_prefill_super_batch_on();

    if (!x_sb && p->M_sb == 0) {
        if (super_batch) {
            (void)ink2_pf_l2_reserve(ctx, st, 0);
            ctx->ink2_vm_max_rows = 0;
        }
        return 1;
    }
    if (p->M_sb < 1 || p->M_sb > 65535 || p->n_wins < 1 || p->n_wins > INK2_VM_MAX_WINS) return 0;

    /* Probe / pre-reserve mode when x_sb == nullptr (non-fatal VRAM sizing before opening a frame). */
    const int dg_grow = ink2_prefill_norm_fuse_on();
    const size_t dg_max_1exp = ((((size_t)p->M_sb * 1152u * sizeof(__half)) + 255u) & ~(size_t)255u);
    const size_t dg_floor_sb = (dg_grow && dg_max_1exp > (18u << 20)) ? ((dg_max_1exp + 65535u) & ~(size_t)65535u) : (18u << 20);
    if (!x_sb) {
        const size_t dr_need = ink2_pf_vm_droute_layout(nullptr, p->M_sb).bytes;
        const size_t ar_need = dg_floor_sb + (((size_t)p->M_sb * 8u * 2304u * sizeof(float) + 255u) & ~(size_t)255u);
        const size_t xh_need = ((size_t)p->M_sb * 2304u * sizeof(__half) + 255u) & ~(size_t)255u;
        const size_t xh_cap  = super_batch ? (128u << 20) : (32u << 20);
        if (!ink2_pf_reserve_droute(ctx, dr_need, st) ||
            !(super_batch ? ink2_pf_l2_reserve(ctx, st, ar_need) : ink2_pf_l2_reserve_and_bind(ctx, st, ar_need)) ||
            (!p->nq_is_fp16 && !hcg_part_buf(ctx, st, xh_need, xh_cap))) return 0;
        ctx->ink2_vm_max_rows = p->M_sb;
        return 1;
    }

    if (((uintptr_t)x_sb & 15u) || !p->tabh || !p->win_rows || !p->win_ofs || !p->win_cnt ||
        !bd_fmt_ok(p->fmt) || !bd_fmt_ok(p->fmt_d) || !ctx->ink2_pf_droute || ctx->ink2_vm_max_rows < p->M_sb)
        return 0;
    if (!ctx->ink2_pf_ev) {
        if (!cuda_ok(cudaEventCreateWithFlags(&ctx->ink2_pf_ev, cudaEventDisableTiming), "ink2 vm pf event")) return 0;
    }
    if (super_batch && !ctx->ink2_pf_ev2) {
        if (!cuda_ok(cudaEventCreateWithFlags(&ctx->ink2_pf_ev2, cudaEventDisableTiming), "ink2 vm pf event2")) return 0;
    }

    static int tiles = -1, hcm_on = -1, bd_exact = -1;
    if (tiles < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_TILES"); tiles = !(e && *e == '0');
        e = std::getenv("COLI_CUDA_BD_HCM"); hcm_on = !(e && *e == '0');
        const char *ef = std::getenv("COLI_CUDA_BD_FLOAT"), *eq = std::getenv("GQ_EXACT");
        bd_exact = (ef && *ef == '1') || (eq && *eq == '1');
    }
    const int q8_on = ink2_q8_grp_on(), glu_on = ink2_glu_fuse_on();
    const int nv_fast = bd_nvfp4_fast_on();
    const int nv_glu = (p->fmt == 140) && nv_fast && tiles && hcg_ok(ctx) && hcm_on && !bd_exact && glu_on;
    const int nv_dn  = (p->fmt_d == 140) && nv_fast && tiles && hcg_ok(ctx) && hcm_on && !bd_exact && glu_on;
    const int q8_gu  = (p->fmt == 108) && q8_on && nv_fast && tiles && hcm_on && !bd_exact && glu_on &&
                       bd_xq_q8_bytes(2304, 15) <= ctx->smem_optin;
    const int q8_dn  = (p->fmt_d == 108) && q8_on && nv_fast && tiles && hcm_on && !bd_exact &&
                       bd_xq_q8_bytes(1152, 15) <= ctx->smem_optin;
    if (!(nv_glu || q8_gu) || !(nv_dn || q8_dn)) return 0;

    const int E = 128, D = INK2_VM_D, I = INK2_VM_I, nw = p->n_wins;
    const int keep_waves = ink2_prefill_kv16_direct_on();
    Ink2VmExpertPlan ep[128];
    int act_exps[128];
    int n_act = 0;
    int tot_sb = 0;
    int has_big_q8_gu = 0;

    for (int e = 0; e < E; e++) {
        ep[e].tot = 0; ep[e].y_pos0 = 0; ep[e].n_hm = 0;
        ep[e].dg_bytes = 0; ep[e].dg_off = 0;
        int te = 0;
        for (int w = 0; w < nw; w++) {
            const int ne = p->win_cnt[w * E + e];
            if (ne <= 0) continue;
            te += ne;
            /* Every run uses the same tile parameters, so window order is already the packing order. */
            has_big_q8_gu = 1;
            ep[e].hm_wins[ep[e].n_hm++] = {w, ne, 1, D, 1, I};
        }
        if (te <= 0) continue;
        const CcExpert &ex = p->tabh[e];
        if (!ex.g || !ex.u || !ex.d || ex.planar != 16 || te > 65535) return 0;
        ep[e].tot = te;
        ep[e].dg_bytes = ((size_t)te * I * sizeof(__half) + 255u) & ~(size_t)255u;
        tot_sb += te;
        act_exps[n_act++] = e;
    }

    if (tot_sb == 0) {
        if (!ink2_pf_l2_reserve_and_bind(ctx, st, dg_floor_sb)) return 0;
        ctx->ink2_vm_dg_res = dg_floor_sb;
        ctx->ink2_vm_tot_sb = 0;
        return 1;
    }

    /* sorted by tot_e, descending: the largest sink experts land at pos = 0.., inside the 15 MiB prefix of dY kept in L2 */
    std::sort(act_exps, act_exps + n_act, [&](int a, int b) {
        return ep[a].tot != ep[b].tot ? (ep[a].tot > ep[b].tot) : (a < b);
    });

    int super_base[INK2_VM_MAX_WINS * 128] = {};
    int win_ofs_ext[INK2_VM_MAX_WINS + 1] = {};
    for (int w = 0; w < nw; w++) win_ofs_ext[w] = p->win_ofs[w];
    win_ofs_ext[nw] = p->M_sb;

    int cur_y_pos = 0;
    for (int ai = 0; ai < n_act; ai++) {
        const int e = act_exps[ai];
        ep[e].y_pos0 = cur_y_pos;
        int p0 = cur_y_pos;
        for (int hi = 0; hi < ep[e].n_hm; hi++) {
            const auto &hw = ep[e].hm_wins[hi];
            super_base[hw.w * 128 + e] = p0;
            p0 += hw.ne;
        }
        cur_y_pos = p0;
    }

    static thread_local std::vector<Ink2VmWave> tl_waves;
    std::vector<Ink2VmWave> local_waves;
    std::vector<Ink2VmWave> &waves = keep_waves ? tl_waves : local_waves;
    const size_t max_wave_dg = ink2_vm_pack_waves(waves, ep, act_exps, n_act, keep_waves, dg_grow, dg_floor_sb);

    const int cp_vm = ink2_prefill_moe_cpasync_on();
    const size_t dg_wave_res = (max_wave_dg + 65535u) & ~(size_t)65535u;
    const size_t dy_bytes = (((size_t)tot_sb * (size_t)D * sizeof(float)) + 255u) & ~(size_t)255u;
    if (!ink2_pf_l2_reserve_and_bind(ctx, st, dg_wave_res + dy_bytes, cp_vm != 0)) return 0;
    ctx->ink2_vm_dg_res = dg_wave_res;
    ctx->ink2_vm_tot_sb = (size_t)tot_sb;

    char *arena = static_cast<char *>(ctx->ink2_pf_l2_arena);
    char *dG_wave_base = arena;
    float *dY_full = reinterpret_cast<float *>(arena + dg_wave_res);
    __half *xh_visit = nullptr;
    const size_t xh_bytes = has_big_q8_gu ? ((((size_t)p->M_sb * (size_t)D * sizeof(__half)) + 255u) & ~(size_t)255u) : 0u;
    if (p->nq_is_fp16) {
        xh_visit = const_cast<__half *>(reinterpret_cast<const __half *>(x_sb));
    } else if (has_big_q8_gu) {
        xh_visit = static_cast<__half *>(hcg_part_buf(ctx, st, xh_bytes, super_batch ? (128u << 20) : (32u << 20)));
        if (!xh_visit) return 0;
    }

    ink2_vm_tile_tasks(waves, ep, p, xh_visit, dG_wave_base, dY_full, cp_vm, keep_waves, nv_glu, nv_dn);

    size_t meta_sz = 0;
    auto alloc_vm = [&](size_t bytes) -> size_t {
        meta_sz = (meta_sz + 63u) & ~(size_t)63u;
        size_t o = meta_sz;
        meta_sz += bytes;
        return o;
    };
    const size_t off_sbase = alloc_vm((size_t)nw * 128u * sizeof(int));
    const size_t off_wofs  = alloc_vm((size_t)(nw + 1) * sizeof(int));
    for (Ink2VmWave &wv : waves) {
        if (!wv.m_gu.empty()) {
            wv.m_gu.off_tasks = alloc_vm(wv.m_gu.tasks.size() * sizeof(Ink2MoETileTask));
            wv.m_gu.off_cum   = alloc_vm(wv.m_gu.cum_blk.size() * sizeof(int));
        }
        if (!wv.m_dn.empty()) {
            wv.m_dn.off_tasks = alloc_vm(wv.m_dn.tasks.size() * sizeof(Ink2MoETileTask));
            wv.m_dn.off_cum   = alloc_vm(wv.m_dn.cum_blk.size() * sizeof(int));
        }
    }

    const int use_slot1 = super_batch ? (ctx->ink2_pf_meta_slot ^= 1) : 0;
    void **dmeta_p = use_slot1 ? &ctx->ink2_pf_dmeta2 : &ctx->ink2_pf_dmeta;
    void **hmeta_p = use_slot1 ? &ctx->ink2_pf_hmeta2 : &ctx->ink2_pf_hmeta;
    size_t *mcap_p = use_slot1 ? &ctx->ink2_pf_meta_cap2 : &ctx->ink2_pf_meta_cap;
    cudaEvent_t ev_cur = use_slot1 ? ctx->ink2_pf_ev2 : ctx->ink2_pf_ev;
    int *ev_set_p = use_slot1 ? &ctx->ink2_pf_ev2_set : &ctx->ink2_pf_ev_set;

    if (!ink2_pf_reserve_meta_slot(dmeta_p, hmeta_p, mcap_p, meta_sz, st)) return 0;
    if (*ev_set_p) {
        cudaError_t qe = cudaEventQuery(ev_cur);
        if (qe == cudaErrorNotReady) {
            if (!cuda_ok(cudaEventSynchronize(ev_cur), "ink2 vm meta sync")) return 0;
        } else if (qe != cudaSuccess) {
            return cuda_ok(qe, "ink2 vm meta query");
        }
    }
    char *hm = static_cast<char *>(*hmeta_p);
    char *dm = static_cast<char *>(*dmeta_p);
    std::memcpy(hm + off_sbase, super_base, (size_t)nw * 128u * sizeof(int));
    std::memcpy(hm + off_wofs,  win_ofs_ext, (size_t)(nw + 1) * sizeof(int));
    for (const Ink2VmWave &wv : waves) {
        if (!wv.m_gu.empty()) {
            std::memcpy(hm + wv.m_gu.off_tasks, wv.m_gu.tasks.data(), wv.m_gu.tasks.size() * sizeof(Ink2MoETileTask));
            std::memcpy(hm + wv.m_gu.off_cum,   wv.m_gu.cum_blk.data(), wv.m_gu.cum_blk.size() * sizeof(int));
        }
        if (!wv.m_dn.empty()) {
            std::memcpy(hm + wv.m_dn.off_tasks, wv.m_dn.tasks.data(), wv.m_dn.tasks.size() * sizeof(Ink2MoETileTask));
            std::memcpy(hm + wv.m_dn.off_cum,   wv.m_dn.cum_blk.data(), wv.m_dn.cum_blk.size() * sizeof(int));
        }
    }
    if (!cuda_ok(cudaMemcpyAsync(dm, hm, meta_sz, cudaMemcpyHostToDevice, st), "ink2 vm meta h2d") ||
        !cuda_ok(cudaEventRecord(ev_cur, st), "ink2 vm meta ev")) return 0;
    *ev_set_p = 1;

    const Ink2PfVmDroutePtrs dr = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, p->M_sb);
    ctx->ink2_vm_max_rows = p->M_sb;
    const int tot_slots = p->M_sb * 8;
    unsigned g_rem = (unsigned)((tot_slots + 255) / 256);
    if (g_rem > 1024u) g_rem = 1024u;
    coli_launch(ink2_pf_remap_super_k, g_rem, 256, 0, st, dr.pos, dr.tok,
                reinterpret_cast<const int *>(dm + off_sbase),
                reinterpret_cast<const int *>(dm + off_wofs), nw, tot_slots);

    const int imma_vm = cp_vm && ink2_prefill_imma_on() && !bd_exact;
    const int coal_vm = imma_vm && ink2_prefill_coal_i8_on();
    const uint32_t tile_flags_vm = coal_vm ? ink2_moe_tile_flags() : 0u;
    if (has_big_q8_gu) {
        if (imma_vm && !nv_glu) {
            const unsigned gx_q = (unsigned)(p->M_sb < 65535 ? p->M_sb : 65535);
            const size_t x_row_b = (size_t)D * 2u; /* 4,608 B/row (in-place when p->nq_is_fp16, else into xh_visit) */
            if (p->nq_is_fp16)
                coli_launch(ink2_quant_x_i8_row_k<true>,  gx_q, 256, 0, st, xh_visit, x_row_b, xh_visit, p->M_sb, D);
            else
                coli_launch(ink2_quant_x_i8_row_k<false>, gx_q, 256, 0, st, xh_visit, x_row_b, x_sb, p->M_sb, D);
        } else if (!p->nq_is_fp16) {
            const long long nx4 = (long long)p->M_sb * (D >> 2);
            coli_launch(hcm_half_k, (unsigned)((nx4 + 255) / 256), 256, 0, st,
                        reinterpret_cast<const float4 *>(x_sb), reinterpret_cast<uint2 *>(xh_visit), nx4);
        }
    }

    for (const Ink2VmWave &wv : waves) {
        if (!wv.m_gu.empty()) {
            if (nv_glu) {
                if (coal_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 4>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v4, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 4>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, nullptr, D, I, p->act_a, p->act_b, 0, tile_flags_vm);
                } else if (imma_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 3>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v3, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 3>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                } else if (cp_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v1, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 1>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                } else {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 0>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v0, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 0>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                }
            } else {
                if (coal_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<true, true, 2>, SM_INK2_MIXED_MT16, &g_ink2_imma_gu_v2, device);
                    coli_launch((ink2_q8_imma_k<true, true, 2>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, D, I, p->act_a, p->act_b, 0);
                } else if (imma_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<true, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_imma_gu_v1, device);
                    coli_launch((ink2_q8_imma_k<true, true, 1>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, D, I, p->act_a, p->act_b, 0);
                } else if (cp_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true, true, true>, SM_INK2_MIXED_MT16, &g_ink2_q8_gu_rows_v1, device);
                    coli_launch((ink2_q8_mixed_mt16_k<true, true, true>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, D, I, p->act_a, p->act_b, 0);
                } else {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true, true, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_gu_rows, device);
                    coli_launch((ink2_q8_mixed_mt16_k<true, true, false>), (unsigned)wv.m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_gu.off_cum), (int)wv.m_gu.tasks.size(),
                                dr.tok, D, I, p->act_a, p->act_b, 0);
                }
            }
        }
        if (!wv.m_dn.empty()) {
            if (nv_dn) {
                if (coal_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 4>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v4, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 4>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, nullptr, I, D, 0.f, 0.f, 0, tile_flags_vm);
                } else if (imma_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 3>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v3, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 3>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, nullptr, I, D, 0.f, 0.f, 0, 0u);
                } else if (cp_vm) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v1, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 1>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, nullptr, I, D, 0.f, 0.f, 0, 0u);
                } else {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 0>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v0, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 0>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, nullptr, I, D, 0.f, 0.f, 0, 0u);
                }
            } else {
                if (coal_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<false, true, 2>, SM_INK2_MIXED_MT16, &g_ink2_imma_dn_v2, device);
                    coli_launch((ink2_q8_imma_k<false, true, 2>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, I, D, 0.f, 0.f, 0);
                } else if (imma_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_imma_dn_v1, device);
                    coli_launch((ink2_q8_imma_k<false, true, 1>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, I, D, 0.f, 0.f, 0);
                } else if (cp_vm) {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false, true, true>, SM_INK2_MIXED_MT16, &g_ink2_q8_dn_rows_v1, device);
                    coli_launch((ink2_q8_mixed_mt16_k<false, true, true>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, I, D, 0.f, 0.f, 0);
                } else {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false, true, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_dn_rows, device);
                    coli_launch((ink2_q8_mixed_mt16_k<false, true, false>), (unsigned)wv.m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + wv.m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + wv.m_dn.off_cum), (int)wv.m_dn.tasks.size(),
                                nullptr, I, D, 0.f, 0.f, 0);
                }
            }
        }
        if (wv.dg_bytes >= 128u) {
            const size_t nl = wv.dg_bytes >> 7;
            unsigned gx_d = (unsigned)((nl + 255u) >> 8);
            if (gx_d > 1024u) gx_d = 1024u;
            coli_launch(ink2_discard_l2_lines_k, gx_d, 256, 0, st, dG_wave_base, nl);
        }
    }
    if (has_big_q8_gu && xh_bytes >= 128u) {
        const size_t nl = p->nq_is_fp16 ? (((size_t)p->M_sb * (size_t)D * sizeof(__half)) >> 7) : (xh_bytes >> 7);
        if (nl > 0) {
            unsigned gx_d = (unsigned)((nl + 255u) >> 8);
            if (gx_d > 1024u) gx_d = 1024u;
            coli_launch(ink2_discard_l2_lines_k, gx_d, 256, 0, st, xh_visit, nl);
        }
    }
    return cuda_ok(cudaGetLastError(), "ink2 prefill moe vm prep launch");
}

extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_sconv_async(
        int device, float *vw_x, const float *w_cw, const float *ring_in, float *ring_out,
        int win_idx, int n_w, int row_ofs_w, float fc, int host_fma, void *stream) {
    if (fault_injected()) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !ctx->ink2_pf_l2_arena || !vw_x || !w_cw || !ring_in || !ring_out ||
        ring_in == ring_out || win_idx < 0 || n_w < 1 || row_ofs_w < 0 ||
        ((uintptr_t)vw_x & 15u) || ((uintptr_t)w_cw & 15u) || !select_ctx(ctx))
        return 0;
    cudaStream_t st = (cudaStream_t)stream;
    char *arena = static_cast<char *>(ctx->ink2_pf_l2_arena);
    float *dY_full = reinterpret_cast<float *>(arena + ctx->ink2_vm_dg_res);
    const int has_dy = (ctx->ink2_vm_tot_sb > 0) ? 1 : 0;
    const Ink2PfVmDroutePtrs dr = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, ctx->ink2_vm_max_rows);
    const size_t rk_off = (size_t)row_ofs_w * 8u;
    const dim3 grid(2u, (unsigned)((n_w + 31) / 32));
    if (host_fma)
        coli_launch(ink2_vm_scatter_sconv3_2s_k<true>,  grid, 288, 0, st,
                    vw_x, dY_full, dr.pos + rk_off, dr.weff + rk_off, w_cw, ring_in, ring_out, n_w, has_dy, fc);
    else
        coli_launch(ink2_vm_scatter_sconv3_2s_k<false>, grid, 288, 0, st,
                    vw_x, dY_full, dr.pos + rk_off, dr.weff + rk_off, w_cw, ring_in, ring_out, n_w, has_dy, fc);
    return cuda_ok(cudaGetLastError(), "ink2 vm scatter sconv3 2s launch");
}

extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_async(int device, float **mo_ptr_out,
                                                           int win_idx, int n_w, int row_ofs_w,
                                                           int K, int D, int host_fma, int is_last_win, void *stream) {
    if (fault_injected()) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!ctx || !ctx->ink2_pf_l2_arena || !select_ctx(ctx)) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    char *arena = static_cast<char *>(ctx->ink2_pf_l2_arena);

    /* after the sconv, the last discard: [mo_win | the 15 MiB prefix of dY] inside the L2 window */
    if (win_idx < 0 && is_last_win) {
        size_t base_off = (win_idx == -2) ? (ctx->ink2_vm_dg_res & ~(size_t)127u) : 0u;
        size_t disc_end = ctx->ink2_vm_dg_res + ctx->ink2_vm_tot_sb * (size_t)D * sizeof(float);
        if (ctx->ink2_l2_win_bytes > 0 && disc_end > ctx->ink2_l2_win_bytes) disc_end = ctx->ink2_l2_win_bytes;
        if (disc_end > ctx->ink2_pf_l2_cap) disc_end = ctx->ink2_pf_l2_cap;
        disc_end &= ~(size_t)127u;
        if (disc_end > base_off && disc_end - base_off >= 128u) {
            const size_t nl = (disc_end - base_off) >> 7;
            unsigned gx_d = (unsigned)((nl + 255u) >> 8);
            if (gx_d > 1024u) gx_d = 1024u;
            coli_launch(ink2_discard_l2_lines_k, gx_d, 256, 0, st, arena + base_off, nl);
        }
        if (ink2_prefill_super_batch_on()) ink2_pf_l2_unbind(ctx, st);
        return cuda_ok(cudaGetLastError(), "ink2 vm final discard launch");
    }

    if (!mo_ptr_out || win_idx < 0 || n_w < 1 || row_ofs_w < 0 || K != 8 || D != 2304 ||
        (size_t)n_w * (size_t)D * sizeof(float) > ctx->ink2_vm_dg_res) return 0;
    float *mo_win = reinterpret_cast<float *>(arena); /* 9 MiB kept in L2: nothing goes to GDDR6 */
    *mo_ptr_out = mo_win;
    if (ctx->ink2_vm_tot_sb == 0) {
        return cuda_ok(cudaMemsetAsync(mo_win, 0, (size_t)n_w * (size_t)D * sizeof(float), st), "ink2 vm zero mo");
    }
    const Ink2PfVmDroutePtrs dr = ink2_pf_vm_droute_layout(ctx->ink2_pf_droute, ctx->ink2_vm_max_rows);
    float *dY_full = reinterpret_cast<float *>(arena + ctx->ink2_vm_dg_res);
    const size_t rk_off = (size_t)row_ofs_w * 8u;
    if (host_fma)
        coli_launch(ink2_vm_scatter_sum_2304_k<true>,  (unsigned)n_w, 256, 0, st, mo_win, dY_full, dr.pos + rk_off, dr.weff + rk_off, n_w);
    else
        coli_launch(ink2_vm_scatter_sum_2304_k<false>, (unsigned)n_w, 256, 0, st, mo_win, dY_full, dr.pos + rk_off, dr.weff + rk_off, n_w);
    return cuda_ok(cudaGetLastError(), "ink2 vm scatter win launch");
}
#else
extern "C" int coli_cuda_ink2_expert_repack_async(int, CcExpert *, const int *, const int *, const char *,
                                                  int, int, int, int, int, void *) { return 1; }

extern "C" int coli_cuda_ink2_prefill_moe_vm_prep_async(int, const float *, const CcInk2PrefillMoeVm *, void *) { return 0; }
extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_async(int, float **, int, int, int, int, int, int, int, void *) { return 0; }
extern "C" int coli_cuda_ink2_prefill_moe_vm_scatter_sconv_async(int, float *, const float *, const float *, float *, int, int, int, float, int, void *) { return 0; }
#endif

/* ---- the prompt's experts ------------------------------------------------------------------------ */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
struct Ink2PfTileOptions {
    int nv_gu, q8_gu, nv_dn, big, tile, split, exact;
};

/* The packed path owns its scratch layout: keep the compact gate/up result in L2 while
 * down and scatter consume it one slice at a time. No fallback is safe after the first enqueue. */
static int ink2_pf_window_tiles(DeviceContext *ctx, cudaStream_t st, const CcInk2PrefillMoe *p,
        const float *x, float *y, Ink2PfHostScratch &tl_pf, Ink2PfTileOptions opt) {
    const int device = ctx->device;
    const int S = p->S, E = p->E, K = p->K, D = p->D, I = p->I, tot = p->tot;
    size_t dg_bytes = 0;
    int has_big_q8_gu = p->moe_rows ? 1 : 0;
    for (int e = 0; e < E; e++) {
        const int ne = p->cnt[e];
        if (ne <= 0) continue;
        dg_bytes += (!p->moe_rows && ne < 16) ? ((size_t)ne * I * sizeof(float)) : ((size_t)ne * I * sizeof(__half));
        if ((p->moe_rows || ne >= 16) && opt.q8_gu) has_big_q8_gu = 1;
    }
    dg_bytes = (dg_bytes + 255u) & ~(size_t)255u;

    static const int k_slices[6] = {2304, 1152, 768, 384, 256, 128};
    const size_t pmax = ctx->ink2_l2_persist_max;
    const size_t l2_tot = ctx->ink2_l2_total > pmax ? ctx->ink2_l2_total : pmax;
    const size_t l2_cap_all = l2_tot > (4u << 20) ? (l2_tot - (4u << 20)) : l2_tot;
    int D_slice = 2304;
    if (pmax > 0u) {
        D_slice = 0;
        for (int k = 0; k < 6; k++) {
            const size_t dy_try = (size_t)tot * (size_t)k_slices[k] * sizeof(float);
            if (dy_try <= pmax && (dy_try + dg_bytes <= l2_cap_all || k == 5)) {
                D_slice = k_slices[k];
                break;
            }
        }
        if (D_slice == 0) D_slice = 2304;
    }
    const size_t dy_bytes = (((size_t)tot * (size_t)D_slice * sizeof(float)) + 255u) & ~(size_t)255u;
    const size_t xh_bytes = has_big_q8_gu ? ((((size_t)S * (size_t)D * sizeof(__half)) + 255u) & ~(size_t)255u) : 0u;
    const size_t head_bytes = dy_bytes > xh_bytes ? dy_bytes : xh_bytes;
    if (!ink2_pf_l2_reserve_and_bind(ctx, st, head_bytes + dg_bytes)) return 0;

    char *arena = static_cast<char *>(ctx->ink2_pf_l2_arena);
    /* dG first, in [0 .. dg_bytes) of the 33 MiB window kept in L2 (it outlives 445 MiB of gate, up and down weights
     * without going to DRAM), then dY_slice / xh_visit in [dg_bytes .. dg_bytes + head_bytes), discarded slice by slice */
    char *dG_base = arena;
    float *dY_slice = reinterpret_cast<float *>(arena + dg_bytes);
    __half *xh_visit = reinterpret_cast<__half *>(arena + dg_bytes);

    auto &s8_gu = tl_pf.simt8_gu;
    auto &s8_dn = tl_pf.simt8_dn;
    auto &m_gu  = tl_pf.mixed_mt16_gu;
    auto &m_dn  = tl_pf.mixed_mt16_dn;
    auto push_tiles = [](Ink2NoscrPlan<Ink2MoETileTask> &pl, const void *wg, const void *wu,
                       const void *xin, void *yout, float xgsc_v, int32_t pos0_v,
                       int rows_v, int gx_v, int gy_v, int kc_v, int ystr_v, int ns_v,
                       Ink2MoEShape sh, int ex_v) {
        if (pl.cum_blk.empty()) pl.cum_blk.push_back(0);
        pl.tasks.push_back({wg, wu, xin, yout, xgsc_v, pos0_v,
                            (uint16_t)rows_v, (uint16_t)gx_v, (uint16_t)gy_v,
                            (uint16_t)kc_v, 0u, (uint16_t)ystr_v,
                            (uint8_t)ns_v, sh, (uint16_t)ex_v, 0u, {0, 0, 0, 0, 0, 0, 0}});
        pl.cum_blk.push_back(pl.cum_blk.back() + gx_v * gy_v);
    };

    const int gx_gu = I / 64, gx_dn = D_slice / 128;
    size_t cur_dg = 0;
    for (int e = 0; e < E; e++) {
        const int ne = p->cnt[e];
        if (ne <= 0) continue;
        const CcExpert &ex = p->tabh[e];
        const int o0 = p->ofs[e];
        const float xgsc_e = p->moe_rows
            ? ((p->xscaled && p->xgsc) ? p->xgsc[e] : 0.f)
            : ((p->xscaled && p->xgsc) ? p->xgsc[e] : 1.f);
        const float xdsc_e = p->moe_rows
            ? ((p->xscaled && p->xdsc) ? p->xdsc[e] : 0.f)
            : 1.f;
        const void *x_nv_in = p->moe_rows ? (const void *)xh_visit : (const void *)x;
        if (!p->moe_rows && ne < 16) {
            float *ge_f = reinterpret_cast<float *>(dG_base + cur_dg);
            cur_dg += (size_t)ne * I * sizeof(float);
            for (int ro = 0; ro < ne; ro += 8) {
                const int nr = (ne - ro < 8) ? (ne - ro) : 8;
                s8_gu.push_back({ex.g, ex.u, x, ge_f + (size_t)ro * I, xgsc_e, o0 + ro, (uint16_t)nr, (uint16_t)e, 0u});
                s8_dn.push_back({ex.d, nullptr, ge_f + (size_t)ro * I, dY_slice + (size_t)(o0 + ro) * D_slice,
                                 1.f, -1, (uint16_t)nr, (uint16_t)e, 0u});
            }
        } else {
            __half *ge_h = reinterpret_cast<__half *>(dG_base + cur_dg);
            cur_dg += (size_t)ne * I * sizeof(__half);
            if (opt.nv_gu) {
                int ns_gu = 1, kc_gu = D;
                if (!p->moe_rows) {
                    const int is_big = (opt.big && ne > TCG_BM);
                    const int bm_d = is_big ? HCG2_BM : TCG_BM, bn_d = is_big ? HCG2_BN : TCG_BN, ps_d = is_big ? 1 : 2;
                    ink2_pf_split_params(ctx, (long long)((I + bn_d - 1) / bn_d) * ((ne + bm_d - 1) / bm_d), ps_d, D, &ns_gu, &kc_gu);
                }
                if (ne <= 32) {
                    push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, ne, gx_gu, 1, kc_gu, I, ns_gu, Ink2MoEShape::Rows32, e);
                } else if (ne <= 48) {
                    push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, ne, gx_gu, 1, kc_gu, I, ns_gu, Ink2MoEShape::Rows48, e);
                } else if (ne <= 64) {
                    push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, ne, gx_gu, 1, kc_gu, I, ns_gu, Ink2MoEShape::Rows64, e);
                } else if (ns_gu == 1) {
                    const int tail = ne % 128;
                    if (ne > 128 && tail > 0 && tail <= 64) {
                        const int head = ne - tail;
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, head, gx_gu, head / 128, kc_gu, I, 1, Ink2MoEShape::Single128, e);
                        const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_gu, I, 1, tsh, e);
                    } else {
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, ne, gx_gu, (ne + 127) / 128, kc_gu, I, 1, Ink2MoEShape::Single128, e);
                    }
                } else {
                    const int tail = ne % 64;
                    if (tail > 0 && tail <= 48) {
                        const int head = ne - tail;
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, head, gx_gu, head / 64, kc_gu, I, ns_gu, Ink2MoEShape::Rows64, e);
                        const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : Ink2MoEShape::Rows48;
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_gu, I, ns_gu, tsh, e);
                    } else {
                        push_tiles(m_gu, ex.g, ex.u, x_nv_in, ge_h, xgsc_e, o0, ne, gx_gu, (ne + 63) / 64, kc_gu, I, ns_gu, Ink2MoEShape::Rows64, e);
                    }
                }
            } else {
                int ns_gu = 1, kc_gu = D;
                if (!p->moe_rows) {
                    int tile = opt.tile >= 1 && opt.tile <= 4 ? opt.tile : ne <= 64 ? 4 : ne > 128 ? 3 : 1;
                    if (tile == 2) tile = 1;
                    if (tile == 3 && ctx->smem_optin < (size_t)Ink2HcmTile<256, 128>::SMEM) tile = 1;
                    const int bm_d = tile == 3 ? 256 : tile == 4 ? 64 : 128;
                    const int ps_d = (tile == 1 || tile == 4) ? 2 : 1;
                    ink2_pf_hcm_split_params(ctx, (long long)((I + 127) / 128) * ((ne + bm_d - 1) / bm_d), ps_d, D, opt.split, &ns_gu, &kc_gu);
                }
                if (ne > 64 && ns_gu == 1) {
                    const int tail = ne % 128;
                    if (ne > 128 && tail > 0 && tail <= 64) {
                        const int head = ne - tail;
                        push_tiles(m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, head, gx_gu, head / 128, kc_gu, I, 1, Ink2MoEShape::Single128, e);
                        push_tiles(m_gu, ex.g, ex.u, xh_visit, ge_h + (size_t)head * I, xgsc_e, o0 + head, tail, gx_gu, 1, kc_gu, I, 1, Ink2MoEShape::Rows64, e);
                    } else {
                        push_tiles(m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, ne, gx_gu, (ne + 127) / 128, kc_gu, I, 1, Ink2MoEShape::Single128, e);
                    }
                } else {
                    push_tiles(m_gu, ex.g, ex.u, xh_visit, ge_h, xgsc_e, o0, ne, gx_gu, (ne + 63) / 64, kc_gu, I, ns_gu, Ink2MoEShape::Rows64, e);
                }
            }

            float *ye_s = dY_slice + (size_t)o0 * D_slice;
            if (opt.nv_dn) {
                int ns_dn = 1, kc_dn = I;
                if (!p->moe_rows) {
                    const int is_big = (opt.big && ne > TCG_BM);
                    const int bm_d = is_big ? HCG2_BM : TCG_BM, bn_d = is_big ? HCG2_BN : TCG_BN, ps_d = is_big ? 1 : 2;
                    ink2_pf_split_params(ctx, (long long)((D + bn_d - 1) / bn_d) * ((ne + bm_d - 1) / bm_d), ps_d, I, &ns_dn, &kc_dn);
                }
                if (ne <= 32) {
                    push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, 1, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows32, e);
                } else if (ne <= 48) {
                    push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, 1, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows48, e);
                } else if (ne <= 64) {
                    push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, 1, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows64, e);
                } else if (ns_dn == 1) {
                    const int tail = ne % 128;
                    if (ne > 128 && tail > 0 && tail <= 64) {
                        const int head = ne - tail;
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, head, gx_dn, head / 128, kc_dn, D_slice, 1, Ink2MoEShape::Single128, e);
                        const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : tail <= 48 ? Ink2MoEShape::Rows48 : Ink2MoEShape::Rows64;
                        push_tiles(m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_s + (size_t)head * D_slice,
                                 xdsc_e, -1, tail, gx_dn, 1, kc_dn, D_slice, 1, tsh, e);
                    } else {
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, (ne + 127) / 128, kc_dn, D_slice, 1, Ink2MoEShape::Single128, e);
                    }
                } else {
                    const int tail = ne % 64;
                    if (tail > 0 && tail <= 48) {
                        const int head = ne - tail;
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, head, gx_dn, head / 64, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows64, e);
                        const Ink2MoEShape tsh = tail <= 32 ? Ink2MoEShape::Rows32 : Ink2MoEShape::Rows48;
                        push_tiles(m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_s + (size_t)head * D_slice,
                                 xdsc_e, -1, tail, gx_dn, 1, kc_dn, D_slice, ns_dn, tsh, e);
                    } else {
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, (ne + 63) / 64, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows64, e);
                    }
                }
            } else {
                int ns_dn = 1, kc_dn = I;
                if (!p->moe_rows) {
                    int tile = opt.tile >= 1 && opt.tile <= 4 ? opt.tile : ne <= 64 ? 4 : ne > 128 ? 3 : 1;
                    if (tile == 2) tile = 1;
                    if (tile == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile = 1;
                    const int bm_d = tile == 3 ? 256 : tile == 4 ? 64 : 128;
                    const int ps_d = (tile == 1 || tile == 4) ? 2 : 1;
                    ink2_pf_hcm_split_params(ctx, (long long)((D + 127) / 128) * ((ne + bm_d - 1) / bm_d), ps_d, I, opt.split, &ns_dn, &kc_dn);
                }
                if (ne > 64 && ns_dn == 1) {
                    const int tail = ne % 128;
                    if (ne > 128 && tail > 0 && tail <= 64) {
                        const int head = ne - tail;
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, head, gx_dn, head / 128, kc_dn, D_slice, 1, Ink2MoEShape::Single128, e);
                        push_tiles(m_dn, ex.d, nullptr, ge_h + (size_t)head * I, ye_s + (size_t)head * D_slice,
                                 xdsc_e, -1, tail, gx_dn, 1, kc_dn, D_slice, 1, Ink2MoEShape::Rows64, e);
                    } else {
                        push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, (ne + 127) / 128, kc_dn, D_slice, 1, Ink2MoEShape::Single128, e);
                    }
                } else {
                    push_tiles(m_dn, ex.d, nullptr, ge_h, ye_s, xdsc_e, -1, ne, gx_dn, (ne + 63) / 64, kc_dn, D_slice, ns_dn, Ink2MoEShape::Rows64, e);
                }
            }
        }
    }

    size_t meta_sz = 0;
    auto alloc_meta = [&](size_t bytes) -> size_t {
        meta_sz = (meta_sz + 63u) & ~(size_t)63u;
        size_t o = meta_sz;
        meta_sz += bytes;
        return o;
    };
    const int dev_rt = p->dev_routed != 0;
    const size_t off_pos    = dev_rt ? 0 : alloc_meta((size_t)S * K * sizeof(int));
    const size_t off_weff   = dev_rt ? 0 : alloc_meta((size_t)S * K * sizeof(float));
    const size_t off_tok    = dev_rt ? 0 : alloc_meta((size_t)tot * sizeof(int));
    const size_t off_xgsc   = (!dev_rt && p->xscaled) ? alloc_meta((size_t)E * sizeof(float)) : 0;
    const size_t off_s8_gu  = s8_gu.empty() ? 0 : alloc_meta(s8_gu.size() * sizeof(Ink2Simt8Task));
    const size_t off_s8_dn  = s8_dn.empty() ? 0 : alloc_meta(s8_dn.size() * sizeof(Ink2Simt8Task));
    if (!m_gu.empty()) {
        m_gu.off_tasks = alloc_meta(m_gu.tasks.size() * sizeof(Ink2MoETileTask));
        m_gu.off_cum   = alloc_meta(m_gu.cum_blk.size() * sizeof(int));
    }
    if (!m_dn.empty()) {
        m_dn.off_tasks = alloc_meta(m_dn.tasks.size() * sizeof(Ink2MoETileTask));
        m_dn.off_cum   = alloc_meta(m_dn.cum_blk.size() * sizeof(int));
    }

    if (!ink2_pf_reserve_meta(ctx, meta_sz, st)) return 0;
    if (ctx->ink2_pf_ev_set) {
        cudaError_t qe = cudaEventQuery(ctx->ink2_pf_ev);
        if (qe == cudaErrorNotReady) {
            if (!cuda_ok(cudaEventSynchronize(ctx->ink2_pf_ev), "ink2 pf moe meta sync")) return 0;
        } else if (qe != cudaSuccess) {
            return cuda_ok(qe, "ink2 pf moe meta query");
        }
    }
    char *hm = static_cast<char *>(ctx->ink2_pf_hmeta);
    char *dm = static_cast<char *>(ctx->ink2_pf_dmeta);
    if (!dev_rt) {
        std::memcpy(hm + off_pos,  p->pos_of_rk,  (size_t)S * K * sizeof(int));
        std::memcpy(hm + off_weff, p->w_eff,      (size_t)S * K * sizeof(float));
        std::memcpy(hm + off_tok,  p->tok_of_pos, (size_t)tot * sizeof(int));
        if (p->xscaled) std::memcpy(hm + off_xgsc, p->xgsc, (size_t)E * sizeof(float));
    }
    if (!s8_gu.empty()) std::memcpy(hm + off_s8_gu, s8_gu.data(), s8_gu.size() * sizeof(Ink2Simt8Task));
    if (!s8_dn.empty()) std::memcpy(hm + off_s8_dn, s8_dn.data(), s8_dn.size() * sizeof(Ink2Simt8Task));
    if (!m_gu.empty()) {
        std::memcpy(hm + m_gu.off_tasks, m_gu.tasks.data(), m_gu.tasks.size() * sizeof(Ink2MoETileTask));
        std::memcpy(hm + m_gu.off_cum,   m_gu.cum_blk.data(), m_gu.cum_blk.size() * sizeof(int));
    }
    if (!m_dn.empty()) {
        std::memcpy(hm + m_dn.off_tasks, m_dn.tasks.data(), m_dn.tasks.size() * sizeof(Ink2MoETileTask));
        std::memcpy(hm + m_dn.off_cum,   m_dn.cum_blk.data(), m_dn.cum_blk.size() * sizeof(int));
    }
    if (meta_sz > 0) {
        if (!cuda_ok(cudaMemcpyAsync(dm, hm, meta_sz, cudaMemcpyHostToDevice, st), "ink2 pf moe meta h2d") ||
            !cuda_ok(cudaEventRecord(ctx->ink2_pf_ev, st), "ink2 pf moe meta ev")) return 0;
        ctx->ink2_pf_ev_set = 1;
    }

    const Ink2PfDroutePtrs dr = dev_rt ? ink2_pf_droute_layout(ctx->ink2_pf_droute, S) : Ink2PfDroutePtrs{};
    const int   *d_pos  = dev_rt ? dr.pos  : reinterpret_cast<const int *>(dm + off_pos);
    const float *d_weff = dev_rt ? dr.weff : reinterpret_cast<const float *>(dm + off_weff);
    const int   *d_tok  = dev_rt ? dr.tok  : reinterpret_cast<const int *>(dm + off_tok);
    const float *d_xgsc = !p->moe_rows && p->xscaled ? reinterpret_cast<const float *>(dm + off_xgsc) : nullptr;

    /* phase 1: gate, up and the exact SiTU-GLU into the compact dG kept in L2 (no ink2_pf_gather_k, no dX) */
    const int cp_sw = ink2_prefill_moe_cpasync_on() && p->moe_rows != 0;
    const int imma_sw = cp_sw && ink2_prefill_imma_on() && !opt.exact;
    if (has_big_q8_gu) {
        if (imma_sw && !opt.nv_gu && p->moe_rows) {
            const unsigned gx_q = (unsigned)(S < 65535 ? S : 65535);
            coli_launch(ink2_quant_x_i8_row_k<false>, gx_q, 256, 0, st, xh_visit, (size_t)D * 2u, x, S, D);
        } else {
            const long long nx4 = (long long)S * (D >> 2);
            coli_launch(hcm_half_k, (unsigned)((nx4 + 255) / 256), 256, 0, st,
                        reinterpret_cast<const float4 *>(x), reinterpret_cast<uint2 *>(xh_visit), nx4);
        }
    }
    if (!s8_gu.empty()) {
        if (opt.nv_gu) {
            if (p->xscaled)
                coli_launch(ink2_nvfp4_simt8_gu_k<true>, dim3((unsigned)(I / 16), (unsigned)s8_gu.size()), 256, 0, st,
                            reinterpret_cast<const Ink2Simt8Task *>(dm + off_s8_gu), d_tok, d_xgsc, D, I, p->act_a, p->act_b);
            else
                coli_launch(ink2_nvfp4_simt8_gu_k<false>, dim3((unsigned)(I / 16), (unsigned)s8_gu.size()), 256, 0, st,
                            reinterpret_cast<const Ink2Simt8Task *>(dm + off_s8_gu), d_tok, d_xgsc, D, I, p->act_a, p->act_b);
        } else {
            coli_launch(ink2_q8_simt8_gu_k, dim3((unsigned)(I / 16), (unsigned)s8_gu.size()), 256, 0, st,
                        reinterpret_cast<const Ink2Simt8Task *>(dm + off_s8_gu), d_tok, D, I, p->act_a, p->act_b);
        }
    }
    if (!m_gu.empty()) {
        if (opt.nv_gu) {
            if (p->moe_rows) {
                if (imma_sw && ink2_prefill_coal_i8_on()) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 4>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v4, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 4>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, nullptr, D, I, p->act_a, p->act_b, 0, ink2_moe_tile_flags());
                } else if (imma_sw) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 3>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v3, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 3>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                } else if (cp_sw) {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v1, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 1>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                } else {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, true, 0>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_v0, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, true, 0>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, nullptr, D, I, p->act_a, p->act_b, 0, 0u);
                }
            } else if (p->xscaled) {
                ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, true, false>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_xs, device);
                coli_launch((ink2_nvfp4_mixed_mt16_k<true, true, false>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                            reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                            d_tok, d_xgsc, D, I, p->act_a, p->act_b, 0, 0u);
            } else {
                ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<true, false, false>, SM_INK2_MIXED_MT16, &g_ink2_nv_gu_nx, device);
                coli_launch((ink2_nvfp4_mixed_mt16_k<true, false, false>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                            reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                            d_tok, d_xgsc, D, I, p->act_a, p->act_b, 0, 0u);
            }
        } else {
            if (p->moe_rows) {
                if (imma_sw && ink2_prefill_coal_i8_on()) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<true, true, 2>, SM_INK2_MIXED_MT16, &g_ink2_imma_gu_v2, device);
                    coli_launch((ink2_q8_imma_k<true, true, 2>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, D, I, p->act_a, p->act_b, 0);
                } else if (imma_sw) {
                    ink2_set_smem_carve((const void *)ink2_q8_imma_k<true, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_imma_gu_v1, device);
                    coli_launch((ink2_q8_imma_k<true, true, 1>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, D, I, p->act_a, p->act_b, 0);
                } else if (cp_sw) {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true, true, true>, SM_INK2_MIXED_MT16, &g_ink2_q8_gu_rows_v1, device);
                    coli_launch((ink2_q8_mixed_mt16_k<true, true, true>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, D, I, p->act_a, p->act_b, 0);
                } else {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true, true, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_gu_rows, device);
                    coli_launch((ink2_q8_mixed_mt16_k<true, true, false>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                                reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                                d_tok, D, I, p->act_a, p->act_b, 0);
                }
            } else {
                ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<true, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_gu, device);
                coli_launch((ink2_q8_mixed_mt16_k<true, false>), (unsigned)m_gu.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                            reinterpret_cast<const Ink2MoETileTask *>(dm + m_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + m_gu.off_cum), (int)m_gu.tasks.size(),
                            d_tok, D, I, p->act_a, p->act_b, 0);
            }
        }
    }

    /* Phase 3 & 4: Column-sliced Down + exact kk=0..K-1 scatter-sum + immediate coalesced L2 discard on dY_slice */
    auto launch_scatter_slice = [&](int col0) {
        #define INK2_SCATTER(DS_) do { \
            if (p->host_fma || p->moe_rows) \
                coli_launch((ink2_pf_scatter_sum_slice_k<true, DS_>), (unsigned)S, 256, 0, st, \
                            y, dY_slice, d_pos, d_weff, S, K, D, col0); \
            else \
                coli_launch((ink2_pf_scatter_sum_slice_k<false, DS_>), (unsigned)S, 256, 0, st, \
                            y, dY_slice, d_pos, d_weff, S, K, D, col0); \
        } while (0)
        switch (D_slice) {
        case 2304: INK2_SCATTER(2304); break;
        case 1152: INK2_SCATTER(1152); break;
        case 768:  INK2_SCATTER(768);  break;
        case 384:  INK2_SCATTER(384);  break;
        case 256:  INK2_SCATTER(256);  break;
        default:   INK2_SCATTER(128);  break;
        }
        #undef INK2_SCATTER
    };
    for (int col0 = 0; col0 < D; col0 += D_slice) {
        if (!s8_dn.empty()) {
            if (opt.nv_dn)
                coli_launch(ink2_nvfp4_simt8_dn_k, dim3((unsigned)(D_slice / 16), (unsigned)s8_dn.size()), 256, 0, st,
                            reinterpret_cast<const Ink2Simt8Task *>(dm + off_s8_dn), I, D, col0, D_slice);
            else
                coli_launch(ink2_q8_simt8_dn_k, dim3((unsigned)(D_slice / 16), (unsigned)s8_dn.size()), 128, 0, st,
                            reinterpret_cast<const Ink2Simt8Task *>(dm + off_s8_dn), I, D, col0, D_slice);
        }
        if (!m_dn.empty()) {
            if (opt.nv_dn) {
                if (p->moe_rows) {
                    if (imma_sw && ink2_prefill_coal_i8_on()) {
                        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 4>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v4, device);
                        coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 4>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, nullptr, I, D, 0.f, 0.f, col0, ink2_moe_tile_flags());
                    } else if (imma_sw) {
                        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 3>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v3, device);
                        coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 3>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, nullptr, I, D, 0.f, 0.f, col0, 0u);
                    } else if (cp_sw) {
                        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v1, device);
                        coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 1>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, nullptr, I, D, 0.f, 0.f, col0, 0u);
                    } else {
                        ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, true, 0>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn_v0, device);
                        coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, true, 0>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, nullptr, I, D, 0.f, 0.f, col0, 0u);
                    }
                } else {
                    ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_mt16_k<false, false, false>, SM_INK2_MIXED_MT16, &g_ink2_nv_dn, device);
                    coli_launch((ink2_nvfp4_mixed_mt16_k<false, false, false>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                nullptr, nullptr, I, D, 0.f, 0.f, col0, 0u);
                }
            } else {
                if (p->moe_rows) {
                    if (imma_sw && ink2_prefill_coal_i8_on()) {
                        ink2_set_smem_carve((const void *)ink2_q8_imma_k<false, true, 2>, SM_INK2_MIXED_MT16, &g_ink2_imma_dn_v2, device);
                        coli_launch((ink2_q8_imma_k<false, true, 2>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, I, D, 0.f, 0.f, col0);
                    } else if (imma_sw) {
                        ink2_set_smem_carve((const void *)ink2_q8_imma_k<false, true, 1>, SM_INK2_MIXED_MT16, &g_ink2_imma_dn_v1, device);
                        coli_launch((ink2_q8_imma_k<false, true, 1>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, I, D, 0.f, 0.f, col0);
                    } else if (cp_sw) {
                        ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false, true, true>, SM_INK2_MIXED_MT16, &g_ink2_q8_dn_rows_v1, device);
                        coli_launch((ink2_q8_mixed_mt16_k<false, true, true>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, I, D, 0.f, 0.f, col0);
                    } else {
                        ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false, true, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_dn_rows, device);
                        coli_launch((ink2_q8_mixed_mt16_k<false, true, false>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                    reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                    reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                    nullptr, I, D, 0.f, 0.f, col0);
                    }
                } else {
                    ink2_set_smem_carve((const void *)ink2_q8_mixed_mt16_k<false, false>, SM_INK2_MIXED_MT16, &g_ink2_q8_dn, device);
                    coli_launch((ink2_q8_mixed_mt16_k<false, false>), (unsigned)m_dn.cum_blk.back(), 256, SM_INK2_MIXED_MT16, st,
                                reinterpret_cast<const Ink2MoETileTask *>(dm + m_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + m_dn.off_cum), (int)m_dn.tasks.size(),
                                nullptr, I, D, 0.f, 0.f, col0);
                }
            }
        }
        launch_scatter_slice(col0);
    }

    if (xh_bytes > dy_bytes && (xh_bytes - dy_bytes) >= 128u) {
        const size_t n_xh_rem = (xh_bytes - dy_bytes) >> 7;
        unsigned gx_x = (unsigned)((n_xh_rem + 255u) >> 8);
        if (gx_x > 1024u) gx_x = 1024u;
        coli_launch(ink2_discard_l2_lines_k, gx_x, 256, 0, st, arena + dg_bytes + dy_bytes, n_xh_rem);
    }
    if (dg_bytes >= 128u) {
        const size_t n_lines = dg_bytes >> 7;
        unsigned gx_d = (unsigned)((n_lines + 255u) >> 8);
        if (gx_d > 1024u) gx_d = 1024u;
        coli_launch(ink2_discard_l2_lines_k, gx_d, 256, 0, st, dG_base, n_lines);
    }
    if (ink2_prefill_super_batch_on()) ink2_pf_l2_unbind(ctx, st);
    return cuda_ok(cudaGetLastError(), "ink2 prefill moe tiles launch");
}

/* If enough tiles can run side by side, no split-K scratch is needed. Otherwise
 * pack the partials into bounded waves; HCG alone has a per-matrix fallback. */
template<class Task>
static void ink2_pf_plan_bucket(const std::vector<Task> &raw, Ink2NoscrPlan<Task> *no_scratch,
        Ink2WavePool<Task> &waves, int O_out, long long xy_thresh, size_t &max_part_bytes,
        std::vector<Ink2FallbackMm> *fallback = nullptr) {
    constexpr size_t cap = 32u << 20;
    if (raw.empty()) return;
    if (no_scratch) {
        long long total_xy = 0;
        for (const auto &tk : raw) total_xy += (long long)tk.gx * tk.gy;
        if (total_xy >= xy_thresh) {
            no_scratch->tasks = raw;
            no_scratch->cum_blk.resize(raw.size() + 1);
            no_scratch->cum_blk[0] = 0;
            for (size_t k = 0; k < raw.size(); k++)
                no_scratch->cum_blk[k + 1] = no_scratch->cum_blk[k] + raw[k].gx * raw[k].gy;
            return;
        }
    }
    for (const auto &tk : raw) {
        const size_t pb = tk.ns > 1 ? (((size_t)tk.ns * tk.S * O_out * sizeof(float) + 255u) & ~(size_t)255u) : 0;
        if constexpr (std::is_same_v<Task, Ink2HcgTask>) {
            if (pb > cap) { fallback->push_back({tk.w, tk.x, tk.y, tk.S}); continue; }
        }
        if (waves.empty() || (pb > 0 && waves.back().part_bytes + pb > cap && !waves.back().tasks.empty())) waves.push();
        auto &wv = waves.back();
        const size_t poff = wv.part_bytes;
        wv.part_bytes += pb;
        if (wv.part_bytes > max_part_bytes) max_part_bytes = wv.part_bytes;
        wv.tasks.push_back(tk);
        wv.part_off.push_back(poff);
    }
}

template<class Task>
static void ink2_pf_bind_partials(Ink2WavePool<Task> &waves, int O_out, char *dPart) {
    for (size_t wi = 0; wi < waves.used; wi++) {
        auto &wv = waves.pool[wi];
        wv.cum_blk.resize(wv.tasks.size() + 1);
        wv.cum_blk[0] = 0;
        wv.cum_sum.push_back(0);
        for (size_t k = 0; k < wv.tasks.size(); k++) {
            auto &tk = wv.tasks[k];
            if (tk.ns > 1) {
                tk.yp = reinterpret_cast<float *>(dPart + wv.part_off[k]);
                const int ny = tk.S * O_out;
                wv.sum_tasks.push_back({tk.y, tk.yp, ny, tk.ns});
                wv.cum_sum.push_back(wv.cum_sum.back() + (ny + 255) / 256);
            }
            wv.cum_blk[k + 1] = wv.cum_blk[k] + tk.gx * tk.gy * tk.ns;
        }
    }
}
#endif

/* the prompt's MoE on the device (CC_INK2_L4_PREFILL_MOE), bit-identical to the host's: no round trip through the host
 * (no D2H and H2D of the rows, no scaling and no scatter-sum on the CPU), and grouped NVFP4 launches in place of
 * about 1.1M split-K drains one after the other; a GGUF layer that is not NVFP4 takes the per-expert
 * bd_gemv_launch/bd_tensor_gemm path */
extern "C" int coli_cuda_ink2_prefill_moe_async(int device, const float *x, float *y,
                                                const CcInk2PrefillMoe *p, void *stream) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)device; (void)x; (void)y; (void)p; (void)stream; return 0;
#else
    if (fault_injected()) return 0;
    if (!x || !y || !p || p->S < 1 || p->E < 1 || p->K < 1 || p->K > CC_ROUTE_KMAX ||
        p->D < 32 || p->I < 32 || (p->D & 31) || (p->I & 31) || ((uintptr_t)x & 15) || ((uintptr_t)y & 15) ||
        p->tot < 0 || p->tot > p->S * p->K || !bd_fmt_ok(p->fmt) || !bd_fmt_ok(p->fmt_d) ||
        !p->tabh || !p->ofs || !p->cnt ||
        (!p->dev_routed && (!p->pos_of_rk || !p->w_eff || (p->tot > 0 && (!p->tok_of_pos || !p->exp_of_pos)) || (p->xscaled && !p->xgsc)))) return 0;
    DeviceContext *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (p->dev_routed && (!p->moe_rows || !ctx->ink2_pf_droute ||
                          ctx->ink2_pf_droute_cap < ink2_pf_droute_layout(nullptr, p->S).bytes)) return 0;
    const bd_u32 *tab = bd_table(ctx);
    if (!tab) return 0;
    const size_t rb_gu = bd_file_row_bytes(p->fmt, p->D), rb_dn = bd_file_row_bytes(p->fmt_d, p->I);
    if (!rb_gu || !rb_dn) return 0;
    const int rw_gu = (int)((rb_gu + 3) / 4), rw_dn = (int)((rb_dn + 3) / 4);
    cudaStream_t st = (cudaStream_t)stream;
    g_bd_x_same = 0;

    if (!ctx->ink2_pf_ev) {
        if (!cuda_ok(cudaEventCreateWithFlags(&ctx->ink2_pf_ev, cudaEventDisableTiming), "ink2 pf event")) return 0;
    }
    const int S = p->S, E = p->E, K = p->K, D = p->D, I = p->I, tot = p->tot;

    static int tiles = -1, big = -1, hcm_on = -1, ftile = 0, fsplit = 0, bd_exact = -1;
    if (tiles < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_TILES"); tiles = !(e && *e == '0');
        e = std::getenv("COLI_CUDA_BD_TILE2"); big = !(e && *e == '0');
        e = std::getenv("COLI_CUDA_BD_HCM"); hcm_on = !(e && *e == '0');
        e = std::getenv("COLI_CUDA_HCM_TILE"); ftile = e ? std::atoi(e) : 0;
        e = std::getenv("COLI_CUDA_HCM_SPLIT"); fsplit = e ? std::atoi(e) : 0;
        const char *ef = std::getenv("COLI_CUDA_BD_FLOAT"), *eq = std::getenv("GQ_EXACT");
        bd_exact = (ef && *ef == '1') || (eq && *eq == '1');
    }
    const int q8_on = ink2_q8_grp_on(), glu_on = ink2_glu_fuse_on();
    const int nv_fast = bd_nvfp4_fast_on();
    const int gu_nv = tot > 0 && p->fmt == 140 && nv_fast && tiles && hcg_ok(ctx) && (D % 64 == 0) && (I % 64 == 0);
    const int dn_nv = tot > 0 && p->fmt_d == 140 && nv_fast && tiles && hcg_ok(ctx) && (D % 64 == 0) && (I % 64 == 0);
    const int nv_hcm_gu = gu_nv && ctx->compute_major >= 8 && hcm_on && !bd_exact;
    const int nv_hcm_dn = dn_nv && ctx->compute_major >= 8 && hcm_on && !bd_exact;
    const int gu_q8 = tot > 0 && p->fmt == 108 && q8_on && nv_fast && tiles && hcm_on && !bd_exact &&
                      ctx->compute_major >= 8 && (D % 32 == 0) && (I % 32 == 0) &&
                      bd_xq_q8_bytes(D, 15) <= ctx->smem_optin;
    const int dn_q8 = tot > 0 && p->fmt_d == 108 && q8_on && nv_fast && tiles && hcm_on && !bd_exact &&
                      ctx->compute_major >= 8 && (D % 32 == 0) && (I % 32 == 0) &&
                      bd_xq_q8_bytes(I, 15) <= ctx->smem_optin;
    const int nv_glu_fused = nv_hcm_gu && glu_on && (nv_hcm_dn || dn_q8) && (D % 128 == 0) && (I % 128 == 0);
    const int nv_coal_dn   = nv_hcm_dn && glu_on && (D % 128 == 0) && (I % 128 == 0);
    const int q8_glu_fused = gu_q8 && glu_on && (nv_hcm_dn || dn_q8) && (I % 64 == 0);
    const int fused_no_act = nv_glu_fused || q8_glu_fused;
    const int can_act_fused_dn = (nv_hcm_dn || dn_q8) && (I <= 2048);
    const int dn_fp16_in_dg = fused_no_act || can_act_fused_dn;

    static thread_local Ink2PfHostScratch tl_pf;
    tl_pf.reset();

    /* Choose before packing metadata: the tiles carry each expert's scales in their tasks.
     * Any other layout or disabled tile path falls through to the grouped gather and scatter below. */
    int tiles_ok = (tot > 0 && S <= 65535 && ctx->compute_major >= 8 && ink2_prefill_moe_tiles_on() &&
                  D == 2304 && I == 1152 && (nv_glu_fused || q8_glu_fused) && (nv_coal_dn || dn_q8));
    if (tiles_ok) {
        for (int e = 0; e < E; e++) {
            const int ne = p->cnt[e];
            if (ne <= 0) continue;
            const CcExpert &ex = p->tabh[e];
            if (!ex.g || !ex.u || !ex.d || ex.planar != 16 || ne > 65535) { tiles_ok = 0; break; }
        }
    }
    if (tiles_ok) return ink2_pf_window_tiles(ctx, st, p, x, y, tl_pf,
        {nv_glu_fused, q8_glu_fused, nv_coal_dn, big, ftile, fsplit, bd_exact});

    float *dX = nullptr, *dG = nullptr, *dU = nullptr;
    if (tot > 0) {
        if (!ink2_pf_reserve_dev(&ctx->ink2_pf_x, &ctx->ink2_pf_x_cap, (size_t)tot * D * sizeof(float), st) ||
            !ink2_pf_reserve_dev(&ctx->ink2_pf_g, &ctx->ink2_pf_g_cap, (size_t)tot * I * sizeof(float), st))
            return 0;
        if (!fused_no_act) {
            if (!ink2_pf_reserve_dev(&ctx->ink2_pf_u, &ctx->ink2_pf_u_cap, (size_t)tot * I * sizeof(float), st))
                return 0;
            dU = ctx->ink2_pf_u;
        }
        dX = ctx->ink2_pf_x; dG = ctx->ink2_pf_g;
    }
    float *dY = dX;   /* hazard-free alias on single in-order stream: Phase 3 writes dY after Phase 1 reads dX */

    auto &s1_gu = tl_pf.s1_gu; auto &s1_dn = tl_pf.s1_dn;
    auto &s1_gu_f = tl_pf.s1_gu_f; auto &sm4_gu_f = tl_pf.sm4_gu_f; auto &sm8_gu_f = tl_pf.sm8_gu_f; auto &sm15_gu_f = tl_pf.sm15_gu_f;
    auto &sm2_gu = tl_pf.sm2_gu; auto &sm4_gu = tl_pf.sm4_gu; auto &sm8_gu = tl_pf.sm8_gu; auto &sm15_gu = tl_pf.sm15_gu;
    auto &sm2_g = tl_pf.sm2_g; auto &sm2_u = tl_pf.sm2_u;
    auto &sm2_dn = tl_pf.sm2_dn; auto &sm4_dn = tl_pf.sm4_dn; auto &sm8_dn = tl_pf.sm8_dn; auto &sm15_dn = tl_pf.sm15_dn;
    auto &q8_s1_gu = tl_pf.q8_s1_gu; auto &q8_s4_gu = tl_pf.q8_s4_gu; auto &q8_s8_gu = tl_pf.q8_s8_gu; auto &q8_s15_gu = tl_pf.q8_s15_gu;
    auto &q8_s1_g = tl_pf.q8_s1_g; auto &q8_s1_u = tl_pf.q8_s1_u;
    auto &q8_s4_g = tl_pf.q8_s4_g; auto &q8_s4_u = tl_pf.q8_s4_u;
    auto &q8_s8_g = tl_pf.q8_s8_g; auto &q8_s8_u = tl_pf.q8_s8_u;
    auto &q8_s15_g = tl_pf.q8_s15_g; auto &q8_s15_u = tl_pf.q8_s15_u;
    auto &q8_s1_dn = tl_pf.q8_s1_dn; auto &q8_s4_dn = tl_pf.q8_s4_dn; auto &q8_s8_dn = tl_pf.q8_s8_dn; auto &q8_s15_dn = tl_pf.q8_s15_dn;
    auto &raw_hcg_gu = tl_pf.raw_hcg_gu; auto &raw_hcg2_gu = tl_pf.raw_hcg2_gu;
    auto &raw_hcg_dn = tl_pf.raw_hcg_dn; auto &raw_hcg2_dn = tl_pf.raw_hcg2_dn;
    auto &hcg_ns_gu = tl_pf.hcg_ns_gu; auto &hcg2_ns_gu = tl_pf.hcg2_ns_gu;
    auto &hcg_ns_dn = tl_pf.hcg_ns_dn; auto &hcg2_ns_dn = tl_pf.hcg2_ns_dn;
    auto &hcg_gu = tl_pf.hcg_gu; auto &hcg2_gu = tl_pf.hcg2_gu;
    auto &hcg_dn = tl_pf.hcg_dn; auto &hcg2_dn = tl_pf.hcg2_dn;
    auto &raw_nvhcm64_gu = tl_pf.raw_nvhcm64_gu; auto &raw_nvhcm128_gu = tl_pf.raw_nvhcm128_gu;
    auto &raw_nvhcm64_dn = tl_pf.raw_nvhcm64_dn; auto &raw_nvhcm128_dn = tl_pf.raw_nvhcm128_dn;
    auto &nvhcm64_ns_gu = tl_pf.nvhcm64_ns_gu; auto &nvhcm64_ns_dn = tl_pf.nvhcm64_ns_dn;
    auto &nvhcm64_gu = tl_pf.nvhcm64_gu; auto &nvhcm128_gu = tl_pf.nvhcm128_gu;
    auto &nvhcm64_dn = tl_pf.nvhcm64_dn; auto &nvhcm128_dn = tl_pf.nvhcm128_dn;
    auto &nvc64_gu = tl_pf.nvc64_gu; auto &nvc128_64_gu = tl_pf.nvc128_64_gu; auto &nvc128_ns1_gu = tl_pf.nvc128_ns1_gu;
    auto &nvc64_dn = tl_pf.nvc64_dn; auto &nvc128_64_dn = tl_pf.nvc128_64_dn; auto &nvc128_ns1_dn = tl_pf.nvc128_ns1_dn;
    auto &q8_ns64_gu = tl_pf.q8_ns64_gu; auto &q8_ns128_64_gu = tl_pf.q8_ns128_64_gu;
    auto &q8_ns1_128_gu = tl_pf.q8_ns1_128_gu; auto &q8_ns1_256_gu = tl_pf.q8_ns1_256_gu;
    auto &q8_ns64_dn = tl_pf.q8_ns64_dn; auto &q8_ns128_64_dn = tl_pf.q8_ns128_64_dn;
    auto &raw_hcm64_gu = tl_pf.raw_hcm64_gu; auto &raw_hcm64_d = tl_pf.raw_hcm64_d;
    auto &raw_hcm128_gu = tl_pf.raw_hcm128_gu; auto &raw_hcm128_d = tl_pf.raw_hcm128_d;
    auto &raw_hcm256_gu = tl_pf.raw_hcm256_gu; auto &raw_hcm256_d = tl_pf.raw_hcm256_d;
    auto &hcm64_ns_gu = tl_pf.hcm64_ns_gu; auto &hcm64_ns_d = tl_pf.hcm64_ns_d;
    auto &hcm64_gu = tl_pf.hcm64_gu; auto &hcm64_d = tl_pf.hcm64_d;
    auto &hcm128_gu = tl_pf.hcm128_gu; auto &hcm128_d = tl_pf.hcm128_d;
    auto &hcm256_gu = tl_pf.hcm256_gu; auto &hcm256_d = tl_pf.hcm256_d;
    auto &big_e_gu = tl_pf.big_e_gu; auto &big_e_dn = tl_pf.big_e_dn;
    auto &fb_gu = tl_pf.fb_gu; auto &fb_dn = tl_pf.fb_dn;

    int max_sm2_gu = 0, max_sm4_gu = 0, max_sm8_gu = 0, max_sm15_gu = 0;
    int max_sm2_dn = 0, max_sm4_dn = 0, max_sm8_dn = 0, max_sm15_dn = 0;
    int max_q8_4_gu = 0, max_q8_8_gu = 0, max_q8_15_gu = 0;
    int max_q8_4_dn = 0, max_q8_8_dn = 0, max_q8_15_dn = 0;
    int has_big_gu = 0, has_big_dn = 0;
    if (nv_hcm_gu || gu_q8) big_e_gu.assign((size_t)E, 0);
    if (nv_hcm_dn || dn_q8) big_e_dn.assign((size_t)E, 0);

    size_t max_part_bytes = 0;

    auto push_glu_plan = [&](Ink2NoscrPlan<Ink2HcmGluTask> &pl, const void *wg, const void *wu,
                             const __half *xhe, void *ye, int ne, int gx, int gy, int ns, int kc) {
        if (pl.cum_blk.empty()) pl.cum_blk.push_back(0);
        pl.tasks.push_back({(const bd_u32 *)wg, (const bd_u32 *)wu, xhe, ye, ne, gx, gy, ns, kc});
        pl.cum_blk.push_back(pl.cum_blk.back() + gx * gy);
    };
    auto push_hcg_raw = [&](std::vector<Ink2HcgTask> &dst, const void *w, const float *xe, float *ye, int ne, int I_in, int O_out, int is_big) {
        const int bm = is_big ? HCG2_BM : TCG_BM, bn = is_big ? HCG2_BN : TCG_BN, per_sm = is_big ? 1 : 2;
        const int gx = (O_out + bn - 1) / bn, gy = (ne + bm - 1) / bm;
        int ns = 1, kc = I_in;
        ink2_pf_split_params(ctx, (long long)gx * gy, per_sm, I_in, &ns, &kc);
        dst.push_back({(const uint8_t *)w, xe, ye, ye, ne, gx, gy, ns, kc});
    };
    auto push_nvhcm_raw = [&](std::vector<Ink2HcmTask> &dst64, std::vector<Ink2HcmTask> &dst128,
                              const void *w, const __half *xhe, float *ye, int ne, int I_in, int O_out) {
        const int is_big = (big && ne > TCG_BM);
        const int bm_dev = is_big ? HCG2_BM : TCG_BM, bn_dev = is_big ? HCG2_BN : TCG_BN, per_sm_dev = is_big ? 1 : 2;
        const long long blk_dev = (long long)((O_out + bn_dev - 1) / bn_dev) * ((ne + bm_dev - 1) / bm_dev);
        int ns = 1, kc = I_in;
        ink2_pf_split_params(ctx, blk_dev, per_sm_dev, I_in, &ns, &kc);
        const int gx = (O_out + 127) / 128;
        if (ns == 1 && ne > 64) {
            const int gy = (ne + 127) / 128;
            dst128.push_back({(const bd_u32 *)w, xhe, ye, ye, ne, gx, gy, 1, kc});
        } else {
            const int gy = (ne + 63) / 64;
            dst64.push_back({(const bd_u32 *)w, xhe, ye, ye, ne, gx, gy, ns, kc});
        }
    };
    auto push_nv_coal_gu = [&](const void *wg, const void *wu, const __half *xhe, float *ge, int ne, int I_in, int O_out) {
        /* dev's (ns, kc) as they are, then coalesced Wraw with gate, up, SiTU-GLU and FP16 fused (two blocks an SM, no dPart,
         * no act); ns == 1 && ne > 64 goes to 128x128 (half the CTAs and X loads, every thread decoding weights) */
        const int is_big = (big && ne > TCG_BM);
        const int bm_dev = is_big ? HCG2_BM : TCG_BM, bn_dev = is_big ? HCG2_BN : TCG_BN, per_sm_dev = is_big ? 1 : 2;
        const long long blk_dev = (long long)((O_out + bn_dev - 1) / bn_dev) * ((ne + bm_dev - 1) / bm_dev);
        int ns = 1, kc = I_in;
        ink2_pf_split_params(ctx, blk_dev, per_sm_dev, I_in, &ns, &kc);
        if (ne <= 64) {
            push_glu_plan(nvc64_gu, wg, wu, xhe, ge, ne, (O_out + 63) / 64, 1, ns, kc);
        } else if (ns == 1) {
            push_glu_plan(nvc128_ns1_gu, wg, wu, xhe, ge, ne, (O_out + 63) / 64, (ne + 127) / 128, 1, kc);
        } else {
            push_glu_plan(nvc128_64_gu, wg, wu, xhe, ge, ne, (O_out + 31) / 32, (ne + 127) / 128, ns, kc);
        }
    };
    auto push_nv_coal_dn = [&](const void *wd, const __half *ghe, float *ye, int ne, int I_in, int O_out) {
        const int is_big = (big && ne > TCG_BM);
        const int bm_dev = is_big ? HCG2_BM : TCG_BM, bn_dev = is_big ? HCG2_BN : TCG_BN, per_sm_dev = is_big ? 1 : 2;
        const long long blk_dev = (long long)((O_out + bn_dev - 1) / bn_dev) * ((ne + bm_dev - 1) / bm_dev);
        int ns = 1, kc = I_in;
        ink2_pf_split_params(ctx, blk_dev, per_sm_dev, I_in, &ns, &kc);
        if (ne <= 64) {
            push_glu_plan(nvc64_dn, wd, nullptr, ghe, ye, ne, (O_out + 127) / 128, 1, ns, kc);
        } else if (ns == 1) {
            push_glu_plan(nvc128_ns1_dn, wd, nullptr, ghe, ye, ne, (O_out + 127) / 128, (ne + 127) / 128, 1, kc);
        } else {
            push_glu_plan(nvc128_64_dn, wd, nullptr, ghe, ye, ne, (O_out + 63) / 64, (ne + 127) / 128, ns, kc);
        }
    };
    auto push_q8_glu = [&](const void *wg, const void *wu, const __half *xhe, float *ge, int ne, int I_in, int O_out) {
        int tile = ftile >= 1 && ftile <= 4 ? ftile : ne <= 64 ? 4 : ne > 128 ? 3 : 1;
        if (tile == 2) tile = 1;
        if (tile == 3 && ctx->smem_optin < (size_t)Ink2HcmTile<256, 128>::SMEM) tile = 1;
        const int bm = tile == 3 ? 256 : tile == 4 ? 64 : 128;
        const int per_sm = (tile == 1 || tile == 4) ? 2 : 1;
        const int gx_dev = (O_out + 127) / 128, gy_dev = (ne + bm - 1) / bm;
        int ns = 1, kc = I_in;
        ink2_pf_hcm_split_params(ctx, (long long)gx_dev * gy_dev, per_sm, I_in, fsplit, &ns, &kc);
        if (ne <= 64) {
            push_glu_plan(q8_ns64_gu, wg, wu, xhe, ge, ne, (O_out + 63) / 64, 1, ns, kc);
        } else if (ns == 1 && tile == 3) {
            push_glu_plan(q8_ns1_256_gu, wg, wu, xhe, ge, ne, (O_out + 63) / 64, (ne + 255) / 256, 1, kc);
        } else if (ns == 1) {
            push_glu_plan(q8_ns1_128_gu, wg, wu, xhe, ge, ne, (O_out + 63) / 64, (ne + 127) / 128, 1, kc);
        } else {
            push_glu_plan(q8_ns128_64_gu, wg, wu, xhe, ge, ne, (O_out + 31) / 32, (ne + 127) / 128, ns, kc);
        }
    };
    auto push_q8_dn = [&](const void *wd, const __half *ghe, float *ye, int ne, int I_in, int O_out) {
        int tile = ftile >= 1 && ftile <= 4 ? ftile : ne <= 64 ? 4 : ne > 128 ? 3 : 1;
        if (tile == 2) tile = 1;
        if (tile == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile = 1;
        const int bm = tile == 3 ? 256 : tile == 4 ? 64 : 128;
        const int per_sm = (tile == 1 || tile == 4) ? 2 : 1;
        const int gx_dev = (O_out + 127) / 128, gy_dev = (ne + bm - 1) / bm;
        int ns = 1, kc = I_in;
        ink2_pf_hcm_split_params(ctx, (long long)gx_dev * gy_dev, per_sm, I_in, fsplit, &ns, &kc);
        if (ne <= 64) {
            push_glu_plan(q8_ns64_dn, wd, nullptr, ghe, ye, ne, (O_out + 127) / 128, 1, ns, kc);
        } else if (ns == 1) {
            Ink2HcmTask tk = {(const bd_u32 *)wd, ghe, ye, ye, ne, gx_dev, gy_dev, 1, kc};
            if (tile == 3) raw_hcm256_d.push_back(tk);
            else           raw_hcm128_d.push_back(tk);
        } else {
            push_glu_plan(q8_ns128_64_dn, wd, nullptr, ghe, ye, ne, (O_out + 63) / 64, (ne + 127) / 128, ns, kc);
        }
    };
    auto push_hcm_raw = [&](std::vector<Ink2HcmTask> &dst64, std::vector<Ink2HcmTask> &dst128, std::vector<Ink2HcmTask> &dst256,
                            const void *w, const __half *xhe, float *ye, int ne, int I_in, int O_out) {
        int tile = ftile >= 1 && ftile <= 4 ? ftile : ne <= 64 ? 4 : ne > 128 ? 3 : 1;
        if (tile == 2) tile = 1;
        if (tile == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile = 1;
        const int bm = tile == 3 ? 256 : tile == 4 ? 64 : 128;
        const int per_sm = (tile == 1 || tile == 4) ? 2 : 1;
        const int gx = (O_out + 127) / 128, gy = (ne + bm - 1) / bm;
        int ns = 1, kc = I_in;
        ink2_pf_hcm_split_params(ctx, (long long)gx * gy, per_sm, I_in, fsplit, &ns, &kc);
        Ink2HcmTask tk = {(const bd_u32 *)w, xhe, ye, ye, ne, gx, gy, ns, kc};
        if (tile == 4) dst64.push_back(tk);
        else if (tile == 1) dst128.push_back(tk);
        else dst256.push_back(tk);
    };

    if (tot > 0) {
        for (int e = 0; e < E; e++) {
            const int ne = p->cnt[e];
            if (ne <= 0) continue;
            const CcExpert &ex = p->tabh[e];
            if (!ex.g || !ex.u || !ex.d) return 0;
            const int o0 = p->ofs[e];
            const float *xe = dX + (size_t)o0 * D;
            float *ge = dG + (size_t)o0 * I;
            float *ue = dU ? (dU + (size_t)o0 * I) : nullptr;
            float *ye = dY + (size_t)o0 * D;
            if (nv_glu_fused) {
                if (ne == 1) {
                    s1_gu_f.push_back({(const bd_u32 *)ex.g, (const bd_u32 *)ex.u, xe, ge});
                } else if (ne == 2) {
                    sm2_g.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    sm2_u.push_back({(const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_sm2_gu) max_sm2_gu = ne;
                } else if (ne <= 4) {
                    sm4_gu_f.push_back({(const bd_u32 *)ex.g, (const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_sm4_gu) max_sm4_gu = ne;
                } else if (ne <= 8) {
                    sm8_gu_f.push_back({(const bd_u32 *)ex.g, (const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_sm8_gu) max_sm8_gu = ne;
                } else if (ne < 16) {
                    sm15_gu_f.push_back({(const bd_u32 *)ex.g, (const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_sm15_gu) max_sm15_gu = ne;
                } else {
                    big_e_gu[e] = 1;
                    has_big_gu = 1;
                    const __half *xhe = reinterpret_cast<const __half *>(dX + (size_t)o0 * D);
                    push_nv_coal_gu(ex.g, ex.u, xhe, ge, ne, D, I);
                }
            } else if (gu_nv) {
                if (ne == 1) {
                    s1_gu.push_back({(const bd_u32 *)ex.g, xe, ge});
                    s1_gu.push_back({(const bd_u32 *)ex.u, xe, ue});
                } else if (ne == 2) {
                    sm2_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    sm2_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_sm2_gu) max_sm2_gu = ne;
                } else if (ne <= 4) {
                    sm4_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    sm4_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_sm4_gu) max_sm4_gu = ne;
                } else if (ne <= 8) {
                    sm8_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    sm8_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_sm8_gu) max_sm8_gu = ne;
                } else if (ne < 16) {
                    sm15_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    sm15_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_sm15_gu) max_sm15_gu = ne;
                } else if (nv_hcm_gu) {
                    big_e_gu[e] = 1;
                    has_big_gu = 1;
                    const __half *xhe = reinterpret_cast<const __half *>(dX + (size_t)o0 * D);
                    push_nvhcm_raw(raw_nvhcm64_gu, raw_nvhcm128_gu, ex.g, xhe, ge, ne, D, I);
                    push_nvhcm_raw(raw_nvhcm64_gu, raw_nvhcm128_gu, ex.u, xhe, ue, ne, D, I);
                } else if (big && ne > TCG_BM) {
                    push_hcg_raw(raw_hcg2_gu, ex.g, xe, ge, ne, D, I, 1);
                    push_hcg_raw(raw_hcg2_gu, ex.u, xe, ue, ne, D, I, 1);
                } else {
                    push_hcg_raw(raw_hcg_gu, ex.g, xe, ge, ne, D, I, 0);
                    push_hcg_raw(raw_hcg_gu, ex.u, xe, ue, ne, D, I, 0);
                }
            } else if (q8_glu_fused) {
                if (ne == 1) {
                    q8_s1_g.push_back({(const bd_u32 *)ex.g, xe, ge, 1});
                    q8_s1_u.push_back({(const bd_u32 *)ex.u, xe, ge, 1});
                } else if (ne <= 4) {
                    q8_s4_g.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s4_u.push_back({(const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_q8_4_gu) max_q8_4_gu = ne;
                } else if (ne <= 8) {
                    q8_s8_g.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s8_u.push_back({(const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_q8_8_gu) max_q8_8_gu = ne;
                } else if (ne < 16) {
                    q8_s15_g.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s15_u.push_back({(const bd_u32 *)ex.u, xe, ge, ne});
                    if (ne > max_q8_15_gu) max_q8_15_gu = ne;
                } else {
                    big_e_gu[e] = 1;
                    has_big_gu = 1;
                    const __half *xhe = reinterpret_cast<const __half *>(dX + (size_t)o0 * D);
                    push_q8_glu(ex.g, ex.u, xhe, ge, ne, D, I);
                }
            } else if (gu_q8) {
                if (ne == 1) {
                    q8_s1_gu.push_back({(const bd_u32 *)ex.g, xe, ge, 1});
                    q8_s1_gu.push_back({(const bd_u32 *)ex.u, xe, ue, 1});
                } else if (ne <= 4) {
                    q8_s4_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s4_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_q8_4_gu) max_q8_4_gu = ne;
                } else if (ne <= 8) {
                    q8_s8_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s8_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_q8_8_gu) max_q8_8_gu = ne;
                } else if (ne < 16) {
                    q8_s15_gu.push_back({(const bd_u32 *)ex.g, xe, ge, ne});
                    q8_s15_gu.push_back({(const bd_u32 *)ex.u, xe, ue, ne});
                    if (ne > max_q8_15_gu) max_q8_15_gu = ne;
                } else {
                    big_e_gu[e] = 1;
                    has_big_gu = 1;
                    const __half *xhe = reinterpret_cast<const __half *>(dX + (size_t)o0 * D);
                    push_hcm_raw(raw_hcm64_gu, raw_hcm128_gu, raw_hcm256_gu, ex.g, xhe, ge, ne, D, I);
                    push_hcm_raw(raw_hcm64_gu, raw_hcm128_gu, raw_hcm256_gu, ex.u, xhe, ue, ne, D, I);
                }
            }
            if (dn_nv) {
                if (ne == 1) {
                    s1_dn.push_back({(const bd_u32 *)ex.d, ge, ye});
                } else if (ne == 2) {
                    sm2_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_sm2_dn) max_sm2_dn = ne;
                } else if (ne <= 4) {
                    sm4_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_sm4_dn) max_sm4_dn = ne;
                } else if (ne <= 8) {
                    sm8_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_sm8_dn) max_sm8_dn = ne;
                } else if (ne < 16) {
                    sm15_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_sm15_dn) max_sm15_dn = ne;
                } else if (nv_coal_dn) {
                    big_e_dn[e] = 1;
                    has_big_dn = 1;
                    const __half *ghe = dn_fp16_in_dg ? reinterpret_cast<const __half *>(dG + (size_t)o0 * I)
                                                      : (reinterpret_cast<const __half *>(dU) + (size_t)o0 * I);
                    push_nv_coal_dn(ex.d, ghe, ye, ne, I, D);
                } else if (nv_hcm_dn) {
                    big_e_dn[e] = 1;
                    has_big_dn = 1;
                    const __half *ghe = dn_fp16_in_dg ? reinterpret_cast<const __half *>(dG + (size_t)o0 * I)
                                                      : (reinterpret_cast<const __half *>(dU) + (size_t)o0 * I);
                    push_nvhcm_raw(raw_nvhcm64_dn, raw_nvhcm128_dn, ex.d, ghe, ye, ne, I, D);
                } else if (big && ne > TCG_BM) {
                    push_hcg_raw(raw_hcg2_dn, ex.d, ge, ye, ne, I, D, 1);
                } else {
                    push_hcg_raw(raw_hcg_dn, ex.d, ge, ye, ne, I, D, 0);
                }
            } else if (dn_q8) {
                if (ne == 1) {
                    q8_s1_dn.push_back({(const bd_u32 *)ex.d, ge, ye, 1});
                } else if (ne <= 4) {
                    q8_s4_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_q8_4_dn) max_q8_4_dn = ne;
                } else if (ne <= 8) {
                    q8_s8_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_q8_8_dn) max_q8_8_dn = ne;
                } else if (ne < 16) {
                    q8_s15_dn.push_back({(const bd_u32 *)ex.d, ge, ye, ne});
                    if (ne > max_q8_15_dn) max_q8_15_dn = ne;
                } else {
                    big_e_dn[e] = 1;
                    has_big_dn = 1;
                    const __half *ghe = dn_fp16_in_dg ? reinterpret_cast<const __half *>(dG + (size_t)o0 * I)
                                                      : (reinterpret_cast<const __half *>(dU) + (size_t)o0 * I);
                    if (glu_on) push_q8_dn(ex.d, ghe, ye, ne, I, D);
                    else        push_hcm_raw(raw_hcm64_d, raw_hcm128_d, raw_hcm256_d, ex.d, ghe, ye, ne, I, D);
                }
            }
        }
    }

    ink2_pf_plan_bucket<Ink2HcgTask>(raw_hcg_gu, &hcg_ns_gu, hcg_gu, I, 2LL * ctx->sms, max_part_bytes, &fb_gu);
    ink2_pf_plan_bucket<Ink2HcgTask>(raw_hcg2_gu, &hcg2_ns_gu, hcg2_gu, I, 1LL * ctx->sms, max_part_bytes, &fb_gu);
    ink2_pf_plan_bucket<Ink2HcgTask>(raw_hcg_dn, &hcg_ns_dn, hcg_dn, D, 2LL * ctx->sms, max_part_bytes, &fb_dn);
    ink2_pf_plan_bucket<Ink2HcgTask>(raw_hcg2_dn, &hcg2_ns_dn, hcg2_dn, D, 1LL * ctx->sms, max_part_bytes, &fb_dn);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_nvhcm64_gu, &nvhcm64_ns_gu, nvhcm64_gu, I, 2LL * ctx->sms, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_nvhcm128_gu, nullptr, nvhcm128_gu, I, 0, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_nvhcm64_dn, &nvhcm64_ns_dn, nvhcm64_dn, D, 2LL * ctx->sms, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_nvhcm128_dn, nullptr, nvhcm128_dn, D, 0, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm64_gu, &hcm64_ns_gu, hcm64_gu, I, 2LL * ctx->sms, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm64_d, &hcm64_ns_d, hcm64_d, D, 2LL * ctx->sms, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm128_gu, nullptr, hcm128_gu, I, 0, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm128_d, nullptr, hcm128_d, D, 0, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm256_gu, nullptr, hcm256_gu, I, 0, max_part_bytes);
    ink2_pf_plan_bucket<Ink2HcmTask>(raw_hcm256_d, nullptr, hcm256_d, D, 0, max_part_bytes);

    char *dPart = nullptr;
    if (max_part_bytes > 0) {
        dPart = (char *)hcg_part_buf(ctx, st, max_part_bytes);
        if (!dPart) return 0;
    }
    ink2_pf_bind_partials(hcg_gu, I, dPart); ink2_pf_bind_partials(hcg2_gu, I, dPart);
    ink2_pf_bind_partials(hcg_dn, D, dPart); ink2_pf_bind_partials(hcg2_dn, D, dPart);
    ink2_pf_bind_partials(nvhcm64_gu, I, dPart); ink2_pf_bind_partials(nvhcm128_gu, I, dPart);
    ink2_pf_bind_partials(nvhcm64_dn, D, dPart); ink2_pf_bind_partials(nvhcm128_dn, D, dPart);
    ink2_pf_bind_partials(hcm64_gu, I, dPart); ink2_pf_bind_partials(hcm64_d, D, dPart);
    ink2_pf_bind_partials(hcm128_gu, I, dPart); ink2_pf_bind_partials(hcm128_d, D, dPart);
    ink2_pf_bind_partials(hcm256_gu, I, dPart); ink2_pf_bind_partials(hcm256_d, D, dPart);

    /* Pack all per-layer metadata into one contiguous H2D upload (disjoint offsets). */
    size_t meta_sz = 0;
    auto alloc_off = [&](size_t bytes) -> size_t {
        meta_sz = (meta_sz + 15u) & ~(size_t)15u;
        size_t o = meta_sz;
        meta_sz += bytes;
        return o;
    };
    const int dev_rt = p->dev_routed != 0;
    const size_t off_pos     = dev_rt ? 0 : alloc_off((size_t)S * K * sizeof(int));
    const size_t off_weff    = dev_rt ? 0 : alloc_off((size_t)S * K * sizeof(float));
    const size_t off_tok     = (!dev_rt && tot > 0) ? alloc_off((size_t)tot * sizeof(int)) : 0;
    const size_t off_exp     = (!dev_rt && tot > 0) ? alloc_off((size_t)tot * sizeof(int)) : 0;
    /* The layer owns the scales. Host routing already multiplied its weights by the down scales;
     * device routing supplies bare weights and expert IDs instead. */
    const bool scaled = tot > 0 && p->xscaled;
    if (scaled && (!p->xgsc || (dev_rt && !p->xdsc))) return 0;
    const size_t off_xgsc = scaled ? alloc_off((size_t)E * sizeof(float)) : 0;
    const size_t off_xdsc = scaled && dev_rt ? alloc_off((size_t)E * sizeof(float)) : 0;
    const size_t off_bige_gu = (!dev_rt && has_big_gu) ? alloc_off((size_t)E * sizeof(uint8_t)) : 0;
    const size_t off_bige_dn = (!dev_rt && !fused_no_act && has_big_dn && can_act_fused_dn) ? alloc_off((size_t)E * sizeof(uint8_t)) : 0;
    const size_t off_s1g   = s1_gu.empty()    ? 0 : alloc_off(s1_gu.size()    * sizeof(Ink2S1Task));
    const size_t off_s1gf  = s1_gu_f.empty()  ? 0 : alloc_off(s1_gu_f.size()  * sizeof(Ink2S1GuTask));
    const size_t off_sm4gf = sm4_gu_f.empty() ? 0 : alloc_off(sm4_gu_f.size() * sizeof(Ink2SmGuTask));
    const size_t off_sm8gf = sm8_gu_f.empty() ? 0 : alloc_off(sm8_gu_f.size() * sizeof(Ink2SmGuTask));
    const size_t off_sm15gf= sm15_gu_f.empty()? 0 : alloc_off(sm15_gu_f.size()* sizeof(Ink2SmGuTask));
    const size_t off_s1d   = s1_dn.empty()    ? 0 : alloc_off(s1_dn.size()    * sizeof(Ink2S1Task));
    const size_t off_sm2g  = sm2_gu.empty()   ? 0 : alloc_off(sm2_gu.size()   * sizeof(Ink2SmTask));
    const size_t off_sm4g  = sm4_gu.empty()   ? 0 : alloc_off(sm4_gu.size()   * sizeof(Ink2SmTask));
    const size_t off_sm8g  = sm8_gu.empty()   ? 0 : alloc_off(sm8_gu.size()   * sizeof(Ink2SmTask));
    const size_t off_sm15g = sm15_gu.empty()  ? 0 : alloc_off(sm15_gu.size()  * sizeof(Ink2SmTask));
    const size_t off_sm2_g  = sm2_g.empty()   ? 0 : alloc_off(sm2_g.size()    * sizeof(Ink2SmTask));
    const size_t off_sm2_u  = sm2_u.empty()   ? 0 : alloc_off(sm2_u.size()    * sizeof(Ink2SmTask));
    const size_t off_sm2d  = sm2_dn.empty()   ? 0 : alloc_off(sm2_dn.size()   * sizeof(Ink2SmTask));
    const size_t off_sm4d  = sm4_dn.empty()   ? 0 : alloc_off(sm4_dn.size()   * sizeof(Ink2SmTask));
    const size_t off_sm8d  = sm8_dn.empty()   ? 0 : alloc_off(sm8_dn.size()   * sizeof(Ink2SmTask));
    const size_t off_sm15d = sm15_dn.empty()  ? 0 : alloc_off(sm15_dn.size()  * sizeof(Ink2SmTask));
    const size_t off_q1g   = q8_s1_gu.empty()  ? 0 : alloc_off(q8_s1_gu.size()  * sizeof(Ink2SmTask));
    const size_t off_q4g   = q8_s4_gu.empty()  ? 0 : alloc_off(q8_s4_gu.size()  * sizeof(Ink2SmTask));
    const size_t off_q8g   = q8_s8_gu.empty()  ? 0 : alloc_off(q8_s8_gu.size()  * sizeof(Ink2SmTask));
    const size_t off_q15g  = q8_s15_gu.empty() ? 0 : alloc_off(q8_s15_gu.size() * sizeof(Ink2SmTask));
    const size_t off_q1_g  = q8_s1_g.empty()   ? 0 : alloc_off(q8_s1_g.size()   * sizeof(Ink2SmTask));
    const size_t off_q1_u  = q8_s1_u.empty()   ? 0 : alloc_off(q8_s1_u.size()   * sizeof(Ink2SmTask));
    const size_t off_q4_g  = q8_s4_g.empty()   ? 0 : alloc_off(q8_s4_g.size()   * sizeof(Ink2SmTask));
    const size_t off_q4_u  = q8_s4_u.empty()   ? 0 : alloc_off(q8_s4_u.size()   * sizeof(Ink2SmTask));
    const size_t off_q8_g  = q8_s8_g.empty()   ? 0 : alloc_off(q8_s8_g.size()   * sizeof(Ink2SmTask));
    const size_t off_q8_u  = q8_s8_u.empty()   ? 0 : alloc_off(q8_s8_u.size()   * sizeof(Ink2SmTask));
    const size_t off_q15_g = q8_s15_g.empty()  ? 0 : alloc_off(q8_s15_g.size()  * sizeof(Ink2SmTask));
    const size_t off_q15_u = q8_s15_u.empty()  ? 0 : alloc_off(q8_s15_u.size()  * sizeof(Ink2SmTask));
    const size_t off_q1d   = q8_s1_dn.empty()  ? 0 : alloc_off(q8_s1_dn.size()  * sizeof(Ink2SmTask));
    const size_t off_q4d   = q8_s4_dn.empty()  ? 0 : alloc_off(q8_s4_dn.size()  * sizeof(Ink2SmTask));
    const size_t off_q8d   = q8_s8_dn.empty()  ? 0 : alloc_off(q8_s8_dn.size()  * sizeof(Ink2SmTask));
    const size_t off_q15d  = q8_s15_dn.empty() ? 0 : alloc_off(q8_s15_dn.size() * sizeof(Ink2SmTask));
    auto plan_ns_offs = [&](auto &ns_plan) {
        if (ns_plan.empty()) return;
        ns_plan.off_tasks = alloc_off(ns_plan.tasks.size() * sizeof(ns_plan.tasks[0]));
        ns_plan.off_cum   = alloc_off(ns_plan.cum_blk.size() * sizeof(int));
    };
    auto plan_wave_offs = [&](auto &waves) {
        for (size_t wi = 0; wi < waves.used; wi++) {
            auto &wv = waves.pool[wi];
            wv.off_tasks = alloc_off(wv.tasks.size() * sizeof(wv.tasks[0]));
            wv.off_cum   = alloc_off(wv.cum_blk.size() * sizeof(int));
            if (!wv.sum_tasks.empty()) {
                wv.off_st = alloc_off(wv.sum_tasks.size() * sizeof(Ink2SumTask));
                wv.off_cs = alloc_off(wv.cum_sum.size() * sizeof(int));
            }
        }
    };
    plan_ns_offs(hcg_ns_gu); plan_ns_offs(hcg2_ns_gu); plan_ns_offs(hcg_ns_dn); plan_ns_offs(hcg2_ns_dn);
    plan_ns_offs(nvhcm64_ns_gu); plan_ns_offs(nvhcm64_ns_dn);
    auto &mixed_gu = tl_pf.mixed_gu;
    auto &mixed_dn = tl_pf.mixed_dn;
    if (ctx->device_profile == Q36_GPU_L4 && nv_glu_fused && nv_coal_dn && p->dev_routed &&
        D == 2304 && I == 1152 && S >= 256) {
        ink2_mix_tiles(mixed_gu, nvc64_gu,      Ink2TileShape::Rows64,    2 * D, I, true);
        ink2_mix_tiles(mixed_gu, nvc128_64_gu,  Ink2TileShape::Split128,  2 * D, I, true);
        ink2_mix_tiles(mixed_gu, nvc128_ns1_gu, Ink2TileShape::Single128, 2 * D, I, true);
        ink2_mix_tiles(mixed_dn, nvc64_dn,      Ink2TileShape::Rows64,    2 * I, D, false);
        ink2_mix_tiles(mixed_dn, nvc128_64_dn,  Ink2TileShape::Split128,  2 * I, D, false);
        ink2_mix_tiles(mixed_dn, nvc128_ns1_dn, Ink2TileShape::Single128, 2 * I, D, false);
    }
    plan_ns_offs(mixed_gu); plan_ns_offs(mixed_dn);
    plan_ns_offs(nvc64_gu); plan_ns_offs(nvc128_64_gu); plan_ns_offs(nvc128_ns1_gu);
    plan_ns_offs(nvc64_dn); plan_ns_offs(nvc128_64_dn); plan_ns_offs(nvc128_ns1_dn);
    plan_ns_offs(q8_ns64_gu); plan_ns_offs(q8_ns128_64_gu); plan_ns_offs(q8_ns1_128_gu); plan_ns_offs(q8_ns1_256_gu);
    plan_ns_offs(q8_ns64_dn); plan_ns_offs(q8_ns128_64_dn);
    plan_ns_offs(hcm64_ns_gu); plan_ns_offs(hcm64_ns_d);
    plan_wave_offs(hcg_gu); plan_wave_offs(hcg2_gu); plan_wave_offs(hcg_dn); plan_wave_offs(hcg2_dn);
    plan_wave_offs(nvhcm64_gu); plan_wave_offs(nvhcm128_gu); plan_wave_offs(nvhcm64_dn); plan_wave_offs(nvhcm128_dn);
    plan_wave_offs(hcm64_gu); plan_wave_offs(hcm64_d);
    plan_wave_offs(hcm128_gu); plan_wave_offs(hcm128_d);
    plan_wave_offs(hcm256_gu); plan_wave_offs(hcm256_d);

    if (!ink2_pf_reserve_meta(ctx, meta_sz, st)) return 0;
    if (ctx->ink2_pf_ev_set) {
        cudaError_t qe = cudaEventQuery(ctx->ink2_pf_ev);
        if (qe == cudaErrorNotReady) {
            if (!cuda_ok(cudaEventSynchronize(ctx->ink2_pf_ev), "ink2 pf meta sync")) return 0;
        } else if (qe != cudaSuccess) {
            return cuda_ok(qe, "ink2 pf meta query");
        }
    }
    char *hm = (char *)ctx->ink2_pf_hmeta, *dm = (char *)ctx->ink2_pf_dmeta;
    if (!dev_rt) {
        std::memcpy(hm + off_pos,  p->pos_of_rk, (size_t)S * K * sizeof(int));
        std::memcpy(hm + off_weff, p->w_eff,     (size_t)S * K * sizeof(float));
        if (tot > 0) {
            std::memcpy(hm + off_tok, p->tok_of_pos, (size_t)tot * sizeof(int));
            std::memcpy(hm + off_exp, p->exp_of_pos, (size_t)tot * sizeof(int));
            if (has_big_gu) std::memcpy(hm + off_bige_gu, big_e_gu.data(), (size_t)E * sizeof(uint8_t));
            if (!fused_no_act && has_big_dn && can_act_fused_dn)
                std::memcpy(hm + off_bige_dn, big_e_dn.data(), (size_t)E * sizeof(uint8_t));
        }
    }
    if (scaled) {
        std::memcpy(hm + off_xgsc, p->xgsc, (size_t)E * sizeof(float));
        if (dev_rt) std::memcpy(hm + off_xdsc, p->xdsc, (size_t)E * sizeof(float));
    }
    auto cp_vec = [&](size_t off, const auto &v) {
        if (!v.empty()) std::memcpy(hm + off, v.data(), v.size() * sizeof(v[0]));
    };
    cp_vec(off_s1g, s1_gu); cp_vec(off_s1gf, s1_gu_f); cp_vec(off_sm4gf, sm4_gu_f);
    cp_vec(off_sm8gf, sm8_gu_f); cp_vec(off_sm15gf, sm15_gu_f); cp_vec(off_s1d, s1_dn);
    cp_vec(off_sm2g, sm2_gu); cp_vec(off_sm4g, sm4_gu); cp_vec(off_sm8g, sm8_gu); cp_vec(off_sm15g, sm15_gu);
    cp_vec(off_sm2_g, sm2_g); cp_vec(off_sm2_u, sm2_u);
    cp_vec(off_sm2d, sm2_dn); cp_vec(off_sm4d, sm4_dn); cp_vec(off_sm8d, sm8_dn); cp_vec(off_sm15d, sm15_dn);
    cp_vec(off_q1g, q8_s1_gu); cp_vec(off_q4g, q8_s4_gu); cp_vec(off_q8g, q8_s8_gu); cp_vec(off_q15g, q8_s15_gu);
    cp_vec(off_q1_g, q8_s1_g); cp_vec(off_q1_u, q8_s1_u); cp_vec(off_q4_g, q8_s4_g); cp_vec(off_q4_u, q8_s4_u);
    cp_vec(off_q8_g, q8_s8_g); cp_vec(off_q8_u, q8_s8_u); cp_vec(off_q15_g, q8_s15_g); cp_vec(off_q15_u, q8_s15_u);
    cp_vec(off_q1d, q8_s1_dn); cp_vec(off_q4d, q8_s4_dn); cp_vec(off_q8d, q8_s8_dn); cp_vec(off_q15d, q8_s15_dn);
    auto copy_ns = [&](const auto &ns_plan) {
        if (ns_plan.empty()) return;
        std::memcpy(hm + ns_plan.off_tasks, ns_plan.tasks.data(), ns_plan.tasks.size() * sizeof(ns_plan.tasks[0]));
        std::memcpy(hm + ns_plan.off_cum,   ns_plan.cum_blk.data(), ns_plan.cum_blk.size() * sizeof(int));
    };
    auto copy_waves = [&](const auto &waves) {
        for (size_t wi = 0; wi < waves.used; wi++) {
            const auto &wv = waves.pool[wi];
            std::memcpy(hm + wv.off_tasks, wv.tasks.data(), wv.tasks.size() * sizeof(wv.tasks[0]));
            std::memcpy(hm + wv.off_cum, wv.cum_blk.data(), wv.cum_blk.size() * sizeof(int));
            if (!wv.sum_tasks.empty()) {
                std::memcpy(hm + wv.off_st, wv.sum_tasks.data(), wv.sum_tasks.size() * sizeof(Ink2SumTask));
                std::memcpy(hm + wv.off_cs, wv.cum_sum.data(), wv.cum_sum.size() * sizeof(int));
            }
        }
    };
    copy_ns(hcg_ns_gu); copy_ns(hcg2_ns_gu); copy_ns(hcg_ns_dn); copy_ns(hcg2_ns_dn);
    copy_ns(nvhcm64_ns_gu); copy_ns(nvhcm64_ns_dn);
    copy_ns(mixed_gu); copy_ns(mixed_dn);
    copy_ns(nvc64_gu); copy_ns(nvc128_64_gu); copy_ns(nvc128_ns1_gu);
    copy_ns(nvc64_dn); copy_ns(nvc128_64_dn); copy_ns(nvc128_ns1_dn);
    copy_ns(q8_ns64_gu); copy_ns(q8_ns128_64_gu); copy_ns(q8_ns1_128_gu); copy_ns(q8_ns1_256_gu);
    copy_ns(q8_ns64_dn); copy_ns(q8_ns128_64_dn);
    copy_ns(hcm64_ns_gu); copy_ns(hcm64_ns_d);
    copy_waves(hcg_gu); copy_waves(hcg2_gu); copy_waves(hcg_dn); copy_waves(hcg2_dn);
    copy_waves(nvhcm64_gu); copy_waves(nvhcm128_gu); copy_waves(nvhcm64_dn); copy_waves(nvhcm128_dn);
    copy_waves(hcm64_gu); copy_waves(hcm64_d);
    copy_waves(hcm128_gu); copy_waves(hcm128_d);
    copy_waves(hcm256_gu); copy_waves(hcm256_d);

    if (meta_sz > 0) {
        if (!cuda_ok(cudaMemcpyAsync(dm, hm, meta_sz, cudaMemcpyHostToDevice, st), "ink2 pf meta h2d") ||
            !cuda_ok(cudaEventRecord(ctx->ink2_pf_ev, st), "ink2 pf meta ev")) return 0;
        ctx->ink2_pf_ev_set = 1;
    }

    Ink2PfDroutePtrs dr = dev_rt ? ink2_pf_droute_layout(ctx->ink2_pf_droute, S) : Ink2PfDroutePtrs{};
    const int *d_pos  = dev_rt ? dr.pos  : reinterpret_cast<const int *>(dm + off_pos);
    const float *d_weff = dev_rt ? dr.weff : reinterpret_cast<const float *>(dm + off_weff);

    if (tot > 0) {
        const int *d_tok = dev_rt ? dr.tok : reinterpret_cast<const int *>(dm + off_tok);
        const int *d_exp = dev_rt ? dr.exp : reinterpret_cast<const int *>(dm + off_exp);
        const float *d_xgsc = scaled ? reinterpret_cast<const float *>(dm + off_xgsc) : nullptr;
        const uint8_t *d_bige_gu = has_big_gu ? (dev_rt ? dr.bige : reinterpret_cast<const uint8_t *>(dm + off_bige_gu)) : nullptr;
        const uint8_t *d_bige_dn = (!fused_no_act && has_big_dn && can_act_fused_dn)
                                   ? (dev_rt ? dr.bige : reinterpret_cast<const uint8_t *>(dm + off_bige_dn)) : nullptr;

        /* Phase 0: gather + optional xgsc prescale into dX (FP32 for ne<16; fused FP16 at stride 2*D for ne>=16) */
        if (has_big_gu) {
            if (p->xscaled) coli_launch(ink2_pf_gather_k<true,  true>,  (unsigned)tot, 256, 0, st, dX, x, d_tok, d_exp, d_xgsc, d_bige_gu, tot, D);
            else            coli_launch(ink2_pf_gather_k<false, true>,  (unsigned)tot, 256, 0, st, dX, x, d_tok, d_exp, d_xgsc, d_bige_gu, tot, D);
        } else {
            if (p->xscaled) coli_launch(ink2_pf_gather_k<true,  false>, (unsigned)tot, 256, 0, st, dX, x, d_tok, d_exp, d_xgsc, nullptr, tot, D);
            else            coli_launch(ink2_pf_gather_k<false, false>, (unsigned)tot, 256, 0, st, dX, x, d_tok, d_exp, d_xgsc, nullptr, tot, D);
        }

        auto launch_nv_sm = [&](const auto &v, size_t off, int max_nr, int I_in, int O_out, int rw, auto tag_nr) {
            constexpr int NR = decltype(tag_nr)::value;
            if (v.empty()) return;
            const size_t sm = (size_t)max_nr * 128u * sizeof(float4);
            if constexpr (NR == 8)  ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_sm_k<8, false>,  (int)sm, &g_ink2_nv8, device);
            if constexpr (NR == 15) ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_sm_k<15, false>, (int)sm, &g_ink2_nv15, device);
            coli_launch(bd_gemv_nvfp4_grp_sm_k<NR, false>, dim3((unsigned)((O_out + 15) / 16), (unsigned)v.size()), 256, sm, st,
                        reinterpret_cast<const Ink2SmTask *>(dm + off), I_in, O_out, rw, 0.f, 0.f);
        };
        auto launch_q8_sm = [&](const auto &v, size_t off, int max_nr, int I_in, int O_out, int rw, auto tag_nr) {
            constexpr int NR = decltype(tag_nr)::value;
            if (v.empty()) return;
            const int lpr = bd_lpr(I_in), rps = 32 / lpr;
            const size_t sm = bd_xq_q8_bytes(I_in, max_nr);
            if constexpr (NR == 8)  ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<8, false>,  (int)sm, &g_ink2_q8_8, device);
            if constexpr (NR == 15) ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<15, false>, (int)sm, &g_ink2_q8_15, device);
            coli_launch(bd_gemv_i8_grp_q8_k<NR, false>, dim3((unsigned)((O_out + 8 * rps - 1) / (8 * rps)), (unsigned)v.size()), 256, sm, st,
                        reinterpret_cast<const Ink2SmTask *>(dm + off), I_in, O_out, rw, lpr, 0.f, 0.f);
        };
        auto launch_q8_sm_u = [&](const auto &v, size_t off, int max_nr, int I_in, int O_out, int rw, auto tag_nr) {
            constexpr int NR = decltype(tag_nr)::value;
            if (v.empty()) return;
            const int lpr = bd_lpr(I_in), rps = 32 / lpr;
            const size_t sm = bd_xq_q8_bytes(I_in, max_nr);
            if constexpr (NR == 8)  ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<8, true>,  (int)sm, &g_ink2_q8_8_u, device);
            if constexpr (NR == 15) ink2_set_smem_carve((const void *)bd_gemv_i8_grp_q8_k<15, true>, (int)sm, &g_ink2_q8_15_u, device);
            coli_launch(bd_gemv_i8_grp_q8_k<NR, true>, dim3((unsigned)((O_out + 8 * rps - 1) / (8 * rps)), (unsigned)v.size()), 256, sm, st,
                        reinterpret_cast<const Ink2SmTask *>(dm + off), I_in, O_out, rw, lpr, p->act_a, p->act_b);
        };
        auto launch_hcm_waves = [&](const auto &waves, int rw, int I_in, int O_out, int ldx, auto tag_t, auto tag_bm) {
            constexpr int T = decltype(tag_t)::value;
            constexpr int BM = decltype(tag_bm)::value;
            constexpr int SM = HcmTile<BM, 128>::SMEM;
            if (waves.empty()) return;
            if constexpr (T == 40 && BM == 64)  ink2_set_smem_carve((const void *)hcm_grp_k<40, 64, 128>,  SM, &g_ink2_nvhcm64, device);
            if constexpr (T == 40 && BM == 128) ink2_set_smem_carve((const void *)hcm_grp_k<40, 128, 128>, SM, &g_ink2_nvhcm128, device);
            if constexpr (T == 8  && BM == 64)  ink2_set_smem_carve((const void *)hcm_grp_k<8, 64, 128>,   SM, &g_ink2_hcm64, device);
            if constexpr (T == 8  && BM == 128) ink2_set_smem_carve((const void *)hcm_grp_k<8, 128, 128>,  SM, &g_ink2_hcm128, device);
            if constexpr (T == 8  && BM == 256) ink2_set_smem_carve((const void *)hcm_grp_k<8, 256, 128>,  SM, &g_ink2_hcm256, device);
            for (size_t wi = 0; wi < waves.used; wi++) {
                const auto &wv = waves.pool[wi];
                coli_launch(hcm_grp_k<T, BM, 128>, (unsigned)wv.cum_blk.back(), 256, SM, st,
                            reinterpret_cast<const Ink2HcmTask *>(dm + wv.off_tasks),
                            reinterpret_cast<const int *>(dm + wv.off_cum), (int)wv.tasks.size(), rw, I_in, O_out, ldx, tab);
                if (!wv.sum_tasks.empty())
                    coli_launch(hcm_sum_grp_k, (unsigned)wv.cum_sum.back(), 256, 0, st,
                                reinterpret_cast<const Ink2SumTask *>(dm + wv.off_st),
                                reinterpret_cast<const int *>(dm + wv.off_cs), (int)wv.sum_tasks.size());
            }
        };

        /* phase 1: gate and up, with the SiTU-GLU fused straight into dG (no dU, no ink2_pf_act launch) */
        const float *bt = reinterpret_cast<const float *>(tab);
        const int ldx_gu = 2 * D, ldy_h_gu = 2 * I;
        constexpr int SM_NVC64     = 3 * (64 * HCM_BK * 2)  + 2 * (128 * HCM_BK * 2) + 2 * (128 * 18 * 4);
        constexpr int SM_NVC128    = 3 * (128 * HCM_BK * 2) + 2 * (64 * HCM_BK * 2)  + 2 * (64 * 18 * 4);
        constexpr int SM_NVC128_N1 = 2 * (128 * HCM_BK * 2) + 2 * (128 * HCM_BK * 2) + 2 * (128 * 9 * 4);
        if (nv_glu_fused) {
            if (!s1_gu_f.empty())
                coli_launch(bd_gemv_nvfp4_grp_gu_s1_k, dim3((unsigned)((I + 7) / 8), (unsigned)s1_gu_f.size()), 128, 0, st,
                            reinterpret_cast<const Ink2S1GuTask *>(dm + off_s1gf), D, I, rw_gu, p->act_a, p->act_b);
            if (!sm4_gu_f.empty()) {
                const size_t sm4 = (size_t)max_sm4_gu * 128u * sizeof(float4);
                coli_launch(bd_gemv_nvfp4_grp_gu_z_k<4, 4, 4>, dim3((unsigned)((I + 15) / 16), (unsigned)sm4_gu_f.size()), 256, sm4, st,
                            reinterpret_cast<const Ink2SmGuTask *>(dm + off_sm4gf), D, I, rw_gu, p->act_a, p->act_b);
            }
            if (!sm8_gu_f.empty()) {
                const size_t sm8 = (size_t)max_sm8_gu * 128u * sizeof(float4);
                ink2_set_smem_carve((const void *)bd_gemv_nvfp4_grp_gu_z_k<8, 2, 3>, (int)sm8, &g_ink2_nvz8_gu, device);
                coli_launch(bd_gemv_nvfp4_grp_gu_z_k<8, 2, 3>, dim3((unsigned)((I + 15) / 16), (unsigned)sm8_gu_f.size()), 256, sm8, st,
                            reinterpret_cast<const Ink2SmGuTask *>(dm + off_sm8gf), D, I, rw_gu, p->act_a, p->act_b);
            }
            if (!sm15_gu_f.empty()) {
                const size_t sm15 = (size_t)max_sm15_gu * 128u * sizeof(float4);
                const bool row_situ = ctx->device_profile == Q36_GPU_L4 && p->dev_routed && D == 2304 && I == 1152;
                auto kernel = row_situ ? ink2_pf_gu15_situ_k : bd_gemv_nvfp4_grp_gu_z_k<15, 3, 2>;
                ink2_set_smem_carve((const void *)kernel, (int)sm15, row_situ ? &g_ink2_gu15_situ : &g_ink2_nvz15_gu, device);
                coli_launch(kernel, dim3((unsigned)((I + 15) / 16), (unsigned)sm15_gu_f.size()), 256, sm15, st,
                            reinterpret_cast<const Ink2SmGuTask *>(dm + off_sm15gf), D, I, rw_gu, p->act_a, p->act_b);
            }
            launch_nv_sm(sm2_g, off_sm2_g, max_sm2_gu, D, I, rw_gu, std::integral_constant<int, 2>{});
            if (!sm2_u.empty()) {
                const size_t sm = (size_t)max_sm2_gu * 128u * sizeof(float4);
                coli_launch(bd_gemv_nvfp4_grp_sm_k<2, true>, dim3((unsigned)((I + 15) / 16), (unsigned)sm2_u.size()), 256, sm, st,
                            reinterpret_cast<const Ink2SmTask *>(dm + off_sm2_u), D, I, rw_gu, p->act_a, p->act_b);
            }
            if (!mixed_gu.empty()) {
                ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_k<true>, SM_NVC64, &g_ink2_mixed_gu, device);
                coli_launch(ink2_nvfp4_mixed_k<true>, (unsigned)mixed_gu.cum_blk.back(), 256, SM_NVC64, st,
                            reinterpret_cast<const Ink2MixedTileTask *>(dm + mixed_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + mixed_gu.off_cum), (int)mixed_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b);
            }
            if (!nvc64_gu.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<64, 128, true>, SM_NVC64, &g_ink2_nvc64_g, device);
                coli_launch(hcm_nvfp4_grp_coal_k<64, 128, true>, (unsigned)nvc64_gu.cum_blk.back(), 256, SM_NVC64, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc64_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc64_gu.off_cum), (int)nvc64_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b);
            }
            if (!nvc128_64_gu.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<128, 64, true>, SM_NVC128, &g_ink2_nvc128_64_g, device);
                coli_launch(hcm_nvfp4_grp_coal_k<128, 64, true>, (unsigned)nvc128_64_gu.cum_blk.back(), 256, SM_NVC128, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc128_64_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc128_64_gu.off_cum), (int)nvc128_64_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b);
            }
            if (!nvc128_ns1_gu.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_ns1_128_k<true>, SM_NVC128_N1, &g_ink2_nvc128_ns1_g, device);
                coli_launch(hcm_nvfp4_grp_coal_ns1_128_k<true>, (unsigned)nvc128_ns1_gu.cum_blk.back(), 256, SM_NVC128_N1, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc128_ns1_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc128_ns1_gu.off_cum), (int)nvc128_ns1_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b);
            }
        } else if (gu_nv) {
            if (!s1_gu.empty())
                coli_launch(bd_gemv_nvfp4_grp_s1_k, dim3((unsigned)((I + 15) / 16), (unsigned)s1_gu.size()), 128, 0, st,
                            reinterpret_cast<const Ink2S1Task *>(dm + off_s1g), D, I, rw_gu);
            launch_nv_sm(sm2_gu,  off_sm2g,  max_sm2_gu,  D, I, rw_gu, std::integral_constant<int, 2>{});
            launch_nv_sm(sm4_gu,  off_sm4g,  max_sm4_gu,  D, I, rw_gu, std::integral_constant<int, 4>{});
            launch_nv_sm(sm8_gu,  off_sm8g,  max_sm8_gu,  D, I, rw_gu, std::integral_constant<int, 8>{});
            launch_nv_sm(sm15_gu, off_sm15g, max_sm15_gu, D, I, rw_gu, std::integral_constant<int, 15>{});
            if (!nvhcm64_ns_gu.empty()) {
                constexpr int SM64 = HcmTile<64, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_grp_noscr_k<40, 64, 128>, SM64, &g_ink2_nvhcm64_ns, device);
                coli_launch(hcm_grp_noscr_k<40, 64, 128>, (unsigned)nvhcm64_ns_gu.cum_blk.back(), 256, SM64, st,
                            reinterpret_cast<const Ink2HcmTask *>(dm + nvhcm64_ns_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + nvhcm64_ns_gu.off_cum), (int)nvhcm64_ns_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, tab);
            }
            launch_hcm_waves(nvhcm64_gu,  rw_gu, D, I, ldx_gu, std::integral_constant<int, 40>{}, std::integral_constant<int, 64>{});
            launch_hcm_waves(nvhcm128_gu, rw_gu, D, I, ldx_gu, std::integral_constant<int, 40>{}, std::integral_constant<int, 128>{});
            if (!hcg_ns_gu.empty())
                coli_launch(hcg_grp_noscr_k<240>, (unsigned)hcg_ns_gu.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + hcg_ns_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + hcg_ns_gu.off_cum), (int)hcg_ns_gu.tasks.size(), bt, 140, D, I);
            for (size_t wi = 0; wi < hcg_gu.used; wi++) {
                const auto &wv = hcg_gu.pool[wi];
                coli_launch(hcg_grp_k<240>, (unsigned)wv.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + wv.off_tasks),
                            reinterpret_cast<const int *>(dm + wv.off_cum), (int)wv.tasks.size(), bt, 140, D, I);
                if (!wv.sum_tasks.empty())
                    coli_launch(hcm_sum_grp_k, (unsigned)wv.cum_sum.back(), 256, 0, st,
                                reinterpret_cast<const Ink2SumTask *>(dm + wv.off_st),
                                reinterpret_cast<const int *>(dm + wv.off_cs), (int)wv.sum_tasks.size());
            }
            if (!hcg2_ns_gu.empty())
                coli_launch(hcg2_grp_noscr_k<240>, (unsigned)hcg2_ns_gu.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + hcg2_ns_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + hcg2_ns_gu.off_cum), (int)hcg2_ns_gu.tasks.size(), bt, 140, D, I);
            for (size_t wi = 0; wi < hcg2_gu.used; wi++) {
                const auto &wv = hcg2_gu.pool[wi];
                coli_launch(hcg2_grp_k<240>, (unsigned)wv.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + wv.off_tasks),
                            reinterpret_cast<const int *>(dm + wv.off_cum), (int)wv.tasks.size(), bt, 140, D, I);
                if (!wv.sum_tasks.empty())
                    coli_launch(hcm_sum_grp_k, (unsigned)wv.cum_sum.back(), 256, 0, st,
                                reinterpret_cast<const Ink2SumTask *>(dm + wv.off_st),
                                reinterpret_cast<const int *>(dm + wv.off_cs), (int)wv.sum_tasks.size());
            }
            for (const auto &fb : fb_gu)
                if (!ink2_pf_mm_single(ctx, tab, fb.w, p->fmt, D, I, rw_gu, fb.x, fb.y, fb.n, st)) return 0;
        } else if (q8_glu_fused) {
            launch_q8_sm  (q8_s1_g,  off_q1_g,  1,            D, I, rw_gu, std::integral_constant<int, 1>{});
            launch_q8_sm_u(q8_s1_u,  off_q1_u,  1,            D, I, rw_gu, std::integral_constant<int, 1>{});
            launch_q8_sm  (q8_s4_g,  off_q4_g,  max_q8_4_gu,  D, I, rw_gu, std::integral_constant<int, 4>{});
            launch_q8_sm_u(q8_s4_u,  off_q4_u,  max_q8_4_gu,  D, I, rw_gu, std::integral_constant<int, 4>{});
            launch_q8_sm  (q8_s8_g,  off_q8_g,  max_q8_8_gu,  D, I, rw_gu, std::integral_constant<int, 8>{});
            launch_q8_sm_u(q8_s8_u,  off_q8_u,  max_q8_8_gu,  D, I, rw_gu, std::integral_constant<int, 8>{});
            launch_q8_sm  (q8_s15_g, off_q15_g, max_q8_15_gu, D, I, rw_gu, std::integral_constant<int, 15>{});
            launch_q8_sm_u(q8_s15_u, off_q15_u, max_q8_15_gu, D, I, rw_gu, std::integral_constant<int, 15>{});
            if (!q8_ns64_gu.empty()) {
                constexpr int SM = Ink2HcmTile<64, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<64, 128, true>, SM, &g_ink2_q8ns64_g, device);
                coli_launch(hcm_q8_grp_noscr_k<64, 128, true>, (unsigned)q8_ns64_gu.cum_blk.back(), 256, SM, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns64_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + q8_ns64_gu.off_cum), (int)q8_ns64_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b, tab);
            }
            if (!q8_ns128_64_gu.empty()) {
                constexpr int SM = Ink2HcmTile<128, 64>::SMEM;
                ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<128, 64, true>, SM, &g_ink2_q8ns128_g, device);
                coli_launch(hcm_q8_grp_noscr_k<128, 64, true>, (unsigned)q8_ns128_64_gu.cum_blk.back(), 256, SM, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns128_64_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + q8_ns128_64_gu.off_cum), (int)q8_ns128_64_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b, tab);
            }
            if (!q8_ns1_128_gu.empty()) {
                constexpr int SM = Ink2HcmTile<128, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_grp_ns1_glu_k<8, 128>, SM, &g_ink2_q8ns1_128, device);
                coli_launch(hcm_grp_ns1_glu_k<8, 128>, (unsigned)q8_ns1_128_gu.cum_blk.back(), 256, SM, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns1_128_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + q8_ns1_128_gu.off_cum), (int)q8_ns1_128_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b, tab);
            }
            if (!q8_ns1_256_gu.empty()) {
                constexpr int SM = Ink2HcmTile<256, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_grp_ns1_glu_k<8, 256>, SM, &g_ink2_q8ns1_256, device);
                coli_launch(hcm_grp_ns1_glu_k<8, 256>, (unsigned)q8_ns1_256_gu.cum_blk.back(), 256, SM, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns1_256_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + q8_ns1_256_gu.off_cum), (int)q8_ns1_256_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, ldy_h_gu, p->act_a, p->act_b, tab);
            }
        } else if (gu_q8) {
            /* Step 1: ne < 16 Gate+Up from FP32 dX -> dG, dU */
            launch_q8_sm(q8_s1_gu,  off_q1g,  1,           D, I, rw_gu, std::integral_constant<int, 1>{});
            launch_q8_sm(q8_s4_gu,  off_q4g,  max_q8_4_gu, D, I, rw_gu, std::integral_constant<int, 4>{});
            launch_q8_sm(q8_s8_gu,  off_q8g,  max_q8_8_gu, D, I, rw_gu, std::integral_constant<int, 8>{});
            launch_q8_sm(q8_s15_gu, off_q15g, max_q8_15_gu, D, I, rw_gu, std::integral_constant<int, 15>{});
            /* Step 2: ne >= 16 unified Gate+Up reading FP16 directly from dX (ldx = 2*D, 0 copy) -> dG, dU */
            if (!hcm64_ns_gu.empty()) {
                constexpr int SM64 = HcmTile<64, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_grp_noscr_k<8, 64, 128>, SM64, &g_ink2_hcm64_ns, device);
                coli_launch(hcm_grp_noscr_k<8, 64, 128>, (unsigned)hcm64_ns_gu.cum_blk.back(), 256, SM64, st,
                            reinterpret_cast<const Ink2HcmTask *>(dm + hcm64_ns_gu.off_tasks),
                            reinterpret_cast<const int *>(dm + hcm64_ns_gu.off_cum), (int)hcm64_ns_gu.tasks.size(),
                            rw_gu, D, I, ldx_gu, tab);
            }
            launch_hcm_waves(hcm64_gu,  rw_gu, D, I, ldx_gu, std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{});
            launch_hcm_waves(hcm128_gu, rw_gu, D, I, ldx_gu, std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
            launch_hcm_waves(hcm256_gu, rw_gu, D, I, ldx_gu, std::integral_constant<int, 8>{}, std::integral_constant<int, 256>{});
        } else {
            for (int e = 0; e < E; e++) {
                const int ne = p->cnt[e];
                if (ne <= 0) continue;
                const CcExpert &ex = p->tabh[e];
                const int o0 = p->ofs[e];
                if (!ink2_pf_mm_single(ctx, tab, ex.g, p->fmt, D, I, rw_gu, dX + (size_t)o0 * D, dG + (size_t)o0 * I, ne, st) ||
                    !ink2_pf_mm_single(ctx, tab, ex.u, p->fmt, D, I, rw_gu, dX + (size_t)o0 * D, dU + (size_t)o0 * I, ne, st))
                    return 0;
            }
        }

        /* phase 2: the exact SiTU-GLU, skipped altogether when fused_no_act */
        const int ldx_dn = dn_fp16_in_dg ? (2 * I) : I;
        if (!fused_no_act) {
            if (has_big_dn && can_act_fused_dn) {
                if (I == 1152) {
                    coli_launch(ink2_pf_act_mixed_1152_k, (unsigned)tot, 288, 0, st, dG, dU, d_exp, d_bige_dn, tot, p->act_a, p->act_b);
                } else {
                    coli_launch(ink2_pf_act_mixed_k, (unsigned)tot, 256, 0, st, dG, dU, d_exp, d_bige_dn, tot, I, p->act_a, p->act_b);
                }
            } else {
                const long long nact = (long long)tot * I;
                coli_launch(ink2_pf_act_k, (unsigned)((nact + 255) / 256), 256, 0, st, dG, dU, nact, p->act_a, p->act_b);
                if (has_big_dn) {
                    const long long ng4 = (long long)tot * (I >> 2);
                    hcm_half_k<<<(unsigned)((ng4 + 255) / 256), 256, 0, st>>>(
                        reinterpret_cast<const float4 *>(dG), reinterpret_cast<uint2 *>(dU), ng4);
                }
            }
        }

        /* Phase 3: Down into dY = dX */
        if (dn_nv) {
            if (!s1_dn.empty())
                coli_launch(bd_gemv_nvfp4_grp_s1_k, dim3((unsigned)((D + 15) / 16), (unsigned)s1_dn.size()), 128, 0, st,
                            reinterpret_cast<const Ink2S1Task *>(dm + off_s1d), I, D, rw_dn);
            launch_nv_sm(sm2_dn,  off_sm2d,  max_sm2_dn,  I, D, rw_dn, std::integral_constant<int, 2>{});
            launch_nv_sm(sm4_dn,  off_sm4d,  max_sm4_dn,  I, D, rw_dn, std::integral_constant<int, 4>{});
            launch_nv_sm(sm8_dn,  off_sm8d,  max_sm8_dn,  I, D, rw_dn, std::integral_constant<int, 8>{});
            launch_nv_sm(sm15_dn, off_sm15d, max_sm15_dn, I, D, rw_dn, std::integral_constant<int, 15>{});
            if (!mixed_dn.empty()) {
                ink2_set_smem_carve((const void *)ink2_nvfp4_mixed_k<false>, SM_NVC64, &g_ink2_mixed_dn, device);
                coli_launch(ink2_nvfp4_mixed_k<false>, (unsigned)mixed_dn.cum_blk.back(), 256, SM_NVC64, st,
                            reinterpret_cast<const Ink2MixedTileTask *>(dm + mixed_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + mixed_dn.off_cum), (int)mixed_dn.tasks.size(),
                            rw_dn, I, D, ldx_dn, 0, 0.f, 0.f);
            }
            if (!nvc64_dn.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<64, 128, false>, SM_NVC64, &g_ink2_nvc64_d, device);
                coli_launch(hcm_nvfp4_grp_coal_k<64, 128, false>, (unsigned)nvc64_dn.cum_blk.back(), 256, SM_NVC64, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc64_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc64_dn.off_cum), (int)nvc64_dn.tasks.size(),
                            rw_dn, I, D, ldx_dn, 0, 0.f, 0.f);
            }
            if (!nvc128_64_dn.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_k<128, 64, false>, SM_NVC128, &g_ink2_nvc128_64_d, device);
                coli_launch(hcm_nvfp4_grp_coal_k<128, 64, false>, (unsigned)nvc128_64_dn.cum_blk.back(), 256, SM_NVC128, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc128_64_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc128_64_dn.off_cum), (int)nvc128_64_dn.tasks.size(),
                            rw_dn, I, D, ldx_dn, 0, 0.f, 0.f);
            }
            if (!nvc128_ns1_dn.empty()) {
                ink2_set_smem_carve((const void *)hcm_nvfp4_grp_coal_ns1_128_k<false>, SM_NVC128_N1, &g_ink2_nvc128_ns1_d, device);
                coli_launch(hcm_nvfp4_grp_coal_ns1_128_k<false>, (unsigned)nvc128_ns1_dn.cum_blk.back(), 256, SM_NVC128_N1, st,
                            reinterpret_cast<const Ink2HcmGluTask *>(dm + nvc128_ns1_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + nvc128_ns1_dn.off_cum), (int)nvc128_ns1_dn.tasks.size(),
                            rw_dn, I, D, ldx_dn, 0, 0.f, 0.f);
            }
            if (!nvhcm64_ns_dn.empty()) {
                constexpr int SM64 = HcmTile<64, 128>::SMEM;
                ink2_set_smem_carve((const void *)hcm_grp_noscr_k<40, 64, 128>, SM64, &g_ink2_nvhcm64_ns, device);
                coli_launch(hcm_grp_noscr_k<40, 64, 128>, (unsigned)nvhcm64_ns_dn.cum_blk.back(), 256, SM64, st,
                            reinterpret_cast<const Ink2HcmTask *>(dm + nvhcm64_ns_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + nvhcm64_ns_dn.off_cum), (int)nvhcm64_ns_dn.tasks.size(),
                            rw_dn, I, D, ldx_dn, tab);
            }
            launch_hcm_waves(nvhcm64_dn,  rw_dn, I, D, ldx_dn, std::integral_constant<int, 40>{}, std::integral_constant<int, 64>{});
            launch_hcm_waves(nvhcm128_dn, rw_dn, I, D, ldx_dn, std::integral_constant<int, 40>{}, std::integral_constant<int, 128>{});
            if (!hcg_ns_dn.empty())
                coli_launch(hcg_grp_noscr_k<240>, (unsigned)hcg_ns_dn.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + hcg_ns_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + hcg_ns_dn.off_cum), (int)hcg_ns_dn.tasks.size(), bt, 140, I, D);
            for (size_t wi = 0; wi < hcg_dn.used; wi++) {
                const auto &wv = hcg_dn.pool[wi];
                coli_launch(hcg_grp_k<240>, (unsigned)wv.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + wv.off_tasks),
                            reinterpret_cast<const int *>(dm + wv.off_cum), (int)wv.tasks.size(), bt, 140, I, D);
                if (!wv.sum_tasks.empty())
                    coli_launch(hcm_sum_grp_k, (unsigned)wv.cum_sum.back(), 256, 0, st,
                                reinterpret_cast<const Ink2SumTask *>(dm + wv.off_st),
                                reinterpret_cast<const int *>(dm + wv.off_cs), (int)wv.sum_tasks.size());
            }
            if (!hcg2_ns_dn.empty())
                coli_launch(hcg2_grp_noscr_k<240>, (unsigned)hcg2_ns_dn.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + hcg2_ns_dn.off_tasks),
                            reinterpret_cast<const int *>(dm + hcg2_ns_dn.off_cum), (int)hcg2_ns_dn.tasks.size(), bt, 140, I, D);
            for (size_t wi = 0; wi < hcg2_dn.used; wi++) {
                const auto &wv = hcg2_dn.pool[wi];
                coli_launch(hcg2_grp_k<240>, (unsigned)wv.cum_blk.back(), 256, 0, st,
                            reinterpret_cast<const Ink2HcgTask *>(dm + wv.off_tasks),
                            reinterpret_cast<const int *>(dm + wv.off_cum), (int)wv.tasks.size(), bt, 140, I, D);
                if (!wv.sum_tasks.empty())
                    coli_launch(hcm_sum_grp_k, (unsigned)wv.cum_sum.back(), 256, 0, st,
                                reinterpret_cast<const Ink2SumTask *>(dm + wv.off_st),
                                reinterpret_cast<const int *>(dm + wv.off_cs), (int)wv.sum_tasks.size());
            }
            for (const auto &fb : fb_dn)
                if (!ink2_pf_mm_single(ctx, tab, fb.w, p->fmt_d, I, D, rw_dn, fb.x, fb.y, fb.n, st)) return 0;
        } else if (dn_q8) {
            launch_q8_sm(q8_s1_dn,  off_q1d,  1,           I, D, rw_dn, std::integral_constant<int, 1>{});
            launch_q8_sm(q8_s4_dn,  off_q4d,  max_q8_4_dn, I, D, rw_dn, std::integral_constant<int, 4>{});
            launch_q8_sm(q8_s8_dn,  off_q8d,  max_q8_8_dn, I, D, rw_dn, std::integral_constant<int, 8>{});
            launch_q8_sm(q8_s15_dn, off_q15d, max_q8_15_dn, I, D, rw_dn, std::integral_constant<int, 15>{});
            if (has_big_dn) {
                if (!q8_ns64_dn.empty()) {
                    constexpr int SM = Ink2HcmTile<64, 128>::SMEM;
                    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<64, 128, false>, SM, &g_ink2_q8ns64_d, device);
                    coli_launch(hcm_q8_grp_noscr_k<64, 128, false>, (unsigned)q8_ns64_dn.cum_blk.back(), 256, SM, st,
                                reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns64_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + q8_ns64_dn.off_cum), (int)q8_ns64_dn.tasks.size(),
                                rw_dn, I, D, ldx_dn, 0, 0.f, 0.f, tab);
                }
                if (!q8_ns128_64_dn.empty()) {
                    constexpr int SM = Ink2HcmTile<128, 64>::SMEM;
                    ink2_set_smem_carve((const void *)hcm_q8_grp_noscr_k<128, 64, false>, SM, &g_ink2_q8ns128_d, device);
                    coli_launch(hcm_q8_grp_noscr_k<128, 64, false>, (unsigned)q8_ns128_64_dn.cum_blk.back(), 256, SM, st,
                                reinterpret_cast<const Ink2HcmGluTask *>(dm + q8_ns128_64_dn.off_tasks),
                                reinterpret_cast<const int *>(dm + q8_ns128_64_dn.off_cum), (int)q8_ns128_64_dn.tasks.size(),
                                rw_dn, I, D, ldx_dn, 0, 0.f, 0.f, tab);
                }
                if (!hcm64_ns_d.empty()) {
                    constexpr int SM64 = HcmTile<64, 128>::SMEM;
                    ink2_set_smem_carve((const void *)hcm_grp_noscr_k<8, 64, 128>, SM64, &g_ink2_hcm64_ns, device);
                    coli_launch(hcm_grp_noscr_k<8, 64, 128>, (unsigned)hcm64_ns_d.cum_blk.back(), 256, SM64, st,
                                reinterpret_cast<const Ink2HcmTask *>(dm + hcm64_ns_d.off_tasks),
                                reinterpret_cast<const int *>(dm + hcm64_ns_d.off_cum), (int)hcm64_ns_d.tasks.size(),
                                rw_dn, I, D, ldx_dn, tab);
                }
                launch_hcm_waves(hcm64_d,  rw_dn, I, D, ldx_dn, std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{});
                launch_hcm_waves(hcm128_d, rw_dn, I, D, ldx_dn, std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
                launch_hcm_waves(hcm256_d, rw_dn, I, D, ldx_dn, std::integral_constant<int, 8>{}, std::integral_constant<int, 256>{});
            }
        } else {
            for (int e = 0; e < E; e++) {
                const int ne = p->cnt[e];
                if (ne <= 0) continue;
                const CcExpert &ex = p->tabh[e];
                const int o0 = p->ofs[e];
                if (!ink2_pf_mm_single(ctx, tab, ex.d, p->fmt_d, I, D, rw_dn, dG + (size_t)o0 * I, dY + (size_t)o0 * D, ne, st))
                    return 0;
            }
        }
    }

    /* Consume the gathered rows in rank order, with exactly one down scale per routed weight. */
    const float *down_scale = scaled && dev_rt ? reinterpret_cast<const float *>(dm + off_xdsc) : nullptr;
    if (p->host_fma)
        coli_launch(ink2_pf_scatter_sum_k<true>, (unsigned)S, 256, 0, st, y, dY, d_pos, d_weff, dr.ids, down_scale, S, K, D);
    else
        coli_launch(ink2_pf_scatter_sum_k<false>, (unsigned)S, 256, 0, st, y, dY, d_pos, d_weff, dr.ids, down_scale, S, K, D);
    return cuda_ok(cudaGetLastError(), "ink2 prefill moe launch");
#endif
}
