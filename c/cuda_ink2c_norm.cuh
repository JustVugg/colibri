/* cuda_ink2c_norm.cuh -- the residual mixes and the norms, included by cuda_inkc.cuh after the attention: the
 * mixes for D = 2304 in one pass (cc_ink2_mix_2304_go, which Inkling's cc_ink2_mix calls), the prompt's mixes with
 * their norms, and the loop pass's preparation. */

/* ---- the residual mixes for D = 2304 ------------------------------------------------------------- */

template <int NB, bool DO_NORM, bool RMS_OUT = false>
__global__ static void __launch_bounds__(256)
ccg_ink2_mix_2304_evict_k(const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                       float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2, float *__restrict__ y3,
                       __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                       float *__restrict__ r_out, int S_rows, int evict_blk,
                       int x_off, int x_row, int b_off, int b_row, int q_off, int y_off, int y_row,
                       float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps, float div_fc) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, qidx = (int)blockIdx.y, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][NB + 1], pdt[8][NB + 1], s_rr[NB + 1], s_sc[NB + 1], red[256], s_xs[72];
    const float *xb = x + x_off + (long)s * x_row;
    const float *bb = blk + b_off + (long)s * b_row;
    const float *qp = prm + q_off + (long)qidx * 2304;
    float vv[NB + 1][9];
#pragma unroll
    for (int e = 0; e < NB; e++) {
        const float *be = bb + (long)e * 2304;
        if (evict_blk) {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = __ldcs(&be[tid + j * 256]);
        } else {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = be[tid + j * 256];
        }
    }
#pragma unroll
    for (int j = 0; j < 9; j++) vv[NB][j] = xb[tid + j * 256];
    float ms[NB + 1], dt[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { ms[e] = 0.f; dt[e] = 0.f; }
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const float qv = __ldg(qp + tid + j * 256);
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            const float v = vv[e][j];
            ms[e] += v * v;
            dt[e] += v * qv;
        }
    }
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = ms[e], b = dt[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += cc_shfl_xor(a, off);
            b += cc_shfl_xor(b, off);
        }
        if (ln == 0) { pms[wp][e] = a; pdt[wp][e] = b; }
    }
    __syncthreads();
    if (tid == 0) {
        float sc_l[NB + 1];
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) { a += pms[g][e]; b += pdt[g][e]; }
            const float r = 1.f / sqrtf(a / 2304.f + mix_eps);
            s_rr[e] = r;
            sc_l[e] = (b * r) * scale;
        }
        float mx = sc_l[0];
#pragma unroll
        for (int e = 1; e <= NB; e++) if (sc_l[e] > mx) mx = sc_l[e];
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e <= NB; e++) { sc_l[e] = expf(sc_l[e] - mx); sm += sc_l[e]; }
#pragma unroll
        for (int e = 0; e <= NB; e++) s_sc[e] = sc_l[e] / sm;
    }
    __syncthreads();
    float rr[NB + 1], sc[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { rr[e] = s_rr[e]; sc[e] = s_sc[e]; }
    float *yb_base = (qidx == 0 ? y0 : qidx == 1 ? y1 : qidx == 2 ? y2 : y3);
    float *yb = yb_base ? (yb_base + y_off + (long)s * y_row) : nullptr;
    if constexpr (!DO_NORM && !RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            yb[tid + j * 256] = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
        }
    } else if constexpr (!DO_NORM && RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
        float nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            yb[tid + j * 256] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce_w0(red, nacc, tid);
        if (tid == 0) r_out[(size_t)qidx * S_rows + s] = 1.f / sqrtf(nsum / 2304.f + norm_eps);
    } else {
        __half *hb_base = (qidx == 0 ? h0 : qidx == 1 ? h1 : qidx == 2 ? h2 : nullptr);
        __half *hb = hb_base ? (hb_base + (long)s * y_row) : nullptr;
        const float *nwp = prm + (qidx == 0 ? nw0 : qidx == 1 ? nw1 : nw2);
        float mv[9], nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            mv[j] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce_2b(red, nacc, tid);
        const float nr = 1.f / sqrtf(nsum / 2304.f + norm_eps);
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const int idx = tid + j * 256;
            float out = mv[j] * __ldg(nwp + idx) * nr;
            if (div_fc != 1.f) out = out / div_fc;
            if (yb) yb[idx] = out;
            if (hb) {
                if (h_clamp == 2) ccg_quant_warp32_i8(out, j * 8 + wp, ln, hb, s_xs);
                else hb[idx] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
            }
        }
        if (hb && h_clamp == 2) {
            __syncthreads();
            if (tid < 72) reinterpret_cast<float *>(reinterpret_cast<char *>(hb) + 2304)[tid] = s_xs[tid];
        }
    }
}

/* ccg_ink2_mix_2304_evict_k's text as a device body (s, qidx given), for the pair below */
template <int NB, bool DO_NORM, bool RMS_OUT>
__device__ __forceinline__ void ccg_ink2_mix_2304_evict_body(const int s, const int qidx, const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                       float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2, float *__restrict__ y3,
                       __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                       float *__restrict__ r_out, int S_rows, int evict_blk,
                       int x_off, int x_row, int b_off, int b_row, int q_off, int y_off, int y_row,
                       float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps, float div_fc) {
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][NB + 1], pdt[8][NB + 1], s_rr[NB + 1], s_sc[NB + 1], red[256], s_xs[72];
    const float *xb = x + x_off + (long)s * x_row;
    const float *bb = blk + b_off + (long)s * b_row;
    const float *qp = prm + q_off + (long)qidx * 2304;
    float vv[NB + 1][9];
#pragma unroll
    for (int e = 0; e < NB; e++) {
        const float *be = bb + (long)e * 2304;
        if (evict_blk) {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = __ldcs(&be[tid + j * 256]);
        } else {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = be[tid + j * 256];
        }
    }
#pragma unroll
    for (int j = 0; j < 9; j++) vv[NB][j] = xb[tid + j * 256];
    float ms[NB + 1], dt[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { ms[e] = 0.f; dt[e] = 0.f; }
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const float qv = __ldg(qp + tid + j * 256);
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            const float v = vv[e][j];
            ms[e] += v * v;
            dt[e] += v * qv;
        }
    }
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = ms[e], b = dt[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += cc_shfl_xor(a, off);
            b += cc_shfl_xor(b, off);
        }
        if (ln == 0) { pms[wp][e] = a; pdt[wp][e] = b; }
    }
    __syncthreads();
    if (tid == 0) {
        float sc_l[NB + 1];
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) { a += pms[g][e]; b += pdt[g][e]; }
            const float r = 1.f / sqrtf(a / 2304.f + mix_eps);
            s_rr[e] = r;
            sc_l[e] = (b * r) * scale;
        }
        float mx = sc_l[0];
#pragma unroll
        for (int e = 1; e <= NB; e++) if (sc_l[e] > mx) mx = sc_l[e];
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e <= NB; e++) { sc_l[e] = expf(sc_l[e] - mx); sm += sc_l[e]; }
#pragma unroll
        for (int e = 0; e <= NB; e++) s_sc[e] = sc_l[e] / sm;
    }
    __syncthreads();
    float rr[NB + 1], sc[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { rr[e] = s_rr[e]; sc[e] = s_sc[e]; }
    float *yb_base = (qidx == 0 ? y0 : qidx == 1 ? y1 : qidx == 2 ? y2 : y3);
    float *yb = yb_base ? (yb_base + y_off + (long)s * y_row) : nullptr;
    if constexpr (!DO_NORM && !RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            yb[tid + j * 256] = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
        }
    } else if constexpr (!DO_NORM && RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
        float nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            yb[tid + j * 256] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce_w0(red, nacc, tid);
        if (tid == 0) r_out[(size_t)qidx * S_rows + s] = 1.f / sqrtf(nsum / 2304.f + norm_eps);
    } else {
        __half *hb_base = (qidx == 0 ? h0 : qidx == 1 ? h1 : qidx == 2 ? h2 : nullptr);
        __half *hb = hb_base ? (hb_base + (long)s * y_row) : nullptr;
        const float *nwp = prm + (qidx == 0 ? nw0 : qidx == 1 ? nw1 : nw2);
        float mv[9], nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            mv[j] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce_2b(red, nacc, tid);
        const float nr = 1.f / sqrtf(nsum / 2304.f + norm_eps);
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const int idx = tid + j * 256;
            float out = mv[j] * __ldg(nwp + idx) * nr;
            if (div_fc != 1.f) out = out / div_fc;
            if (yb) yb[idx] = out;
            if (hb) {
                if (h_clamp == 2) ccg_quant_warp32_i8(out, j * 8 + wp, ln, hb, s_xs);
                else hb[idx] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
            }
        }
        if (hb && h_clamp == 2) {
            __syncthreads();
            if (tid < 72) reinterpret_cast<float *>(reinterpret_cast<char *>(hb) + 2304)[tid] = s_xs[tid];
        }
    }
}

/* a msg layer's two independent mixes (the messages, nq1 queries over NB1 blocks; the attention's input,
 * the next queries over NB2) in one launch of nq1 + nq2 CTAs: blockIdx.y picks the set, each CTA
 * ccg_ink2_mix_2304_evict_k's text (one row, no norm). */
typedef struct {
    const float *x, *blk, *prm; float *y0, *y1, *y2, *y3;
    int x_off, x_row, b_off, b_row, q_off, y_off, y_row; float mix_eps, scale;
} CcInk2MixPair;
template <int NB1, int NB2>
__global__ static void __launch_bounds__(256) ccg_ink2_mix_2304_evict_pair_k(CcInk2MixPair a, int nq1, CcInk2MixPair b) {
    COLI_PDL_WAIT();
    const int y = (int)blockIdx.y;
    if (y < nq1)
        ccg_ink2_mix_2304_evict_body<NB1, false, false>(0, y, a.x, a.blk, a.prm, a.y0, a.y1, a.y2, a.y3, nullptr, nullptr, nullptr, 0,
                                                     nullptr, 1, 0, a.x_off, a.x_row, a.b_off, a.b_row, a.q_off, a.y_off, a.y_row,
                                                     a.mix_eps, a.scale, 0, 0, 0, 0.f, 1.f);
    else
        ccg_ink2_mix_2304_evict_body<NB2, false, false>(0, y - nq1, b.x, b.blk, b.prm, b.y0, b.y1, b.y2, b.y3, nullptr, nullptr, nullptr, 0,
                                                     nullptr, 1, 0, b.x_off, b.x_row, b.b_off, b.b_row, b.q_off, b.y_off, b.y_row,
                                                     b.mix_eps, b.scale, 0, 0, 0, 0.f, 1.f);
}

template <int NB, bool ONLY_RMS = false>
__global__ static void __launch_bounds__(256)
ccg_ink2_mix_multi3_norm_evict_k(const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                              float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                              __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                              float *__restrict__ r_out, int S_rows, int evict_blk,
                              int x_off, int x_row, int b_off, int b_row, int q_off, int y_row,
                              float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][NB + 1], pdt[3][8][NB + 1], s_rr[NB + 1], s_sc[3][NB + 1], red[256], s_xs[72];
    const float *xb = x + x_off + (long)s * x_row;
    const float *bb = blk + b_off + (long)s * b_row;
    const float *qb = prm + q_off;
    float vv[NB + 1][9];
#pragma unroll
    for (int e = 0; e < NB; e++) {
        const float *be = bb + (long)e * 2304;
        if (evict_blk) {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = __ldcs(&be[tid + j * 256]);
        } else {
#pragma unroll
            for (int j = 0; j < 9; j++) vv[e][j] = be[tid + j * 256];
        }
    }
#pragma unroll
    for (int j = 0; j < 9; j++) vv[NB][j] = xb[tid + j * 256];
    float ms[NB + 1], dt[3][NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { ms[e] = 0.f; dt[0][e] = dt[1][e] = dt[2][e] = 0.f; }
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        const float q0 = __ldg(qb + d), q1 = __ldg(qb + 2304 + d), q2 = __ldg(qb + 4608 + d);
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            const float v = vv[e][j];
            ms[e] += v * v;
            dt[0][e] += v * q0; dt[1][e] += v * q1; dt[2][e] += v * q2;
        }
    }
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = ms[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += cc_shfl_xor(a, off);
        if (ln == 0) pms[wp][e] = a;
#pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            float b = dt[qi][e];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) b += cc_shfl_xor(b, off);
            if (ln == 0) pdt[qi][wp][e] = b;
        }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            float a = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) a += pms[g][e];
            const float r = 1.f / sqrtf(a / 2304.f + mix_eps);
            s_rr[e] = r;
#pragma unroll
            for (int qi = 0; qi < 3; qi++) {
                float b = 0.f;
#pragma unroll
                for (int g = 0; g < 8; g++) b += pdt[qi][g][e];
                s_sc[qi][e] = (b * r) * scale;
            }
        }
#pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            float mx = s_sc[qi][0];
#pragma unroll
            for (int e = 1; e <= NB; e++) if (s_sc[qi][e] > mx) mx = s_sc[qi][e];
            float sm = 0.f;
#pragma unroll
            for (int e = 0; e <= NB; e++) { float ex = expf(s_sc[qi][e] - mx); s_sc[qi][e] = ex; sm += ex; }
#pragma unroll
            for (int e = 0; e <= NB; e++) s_sc[qi][e] /= sm;
        }
    }
    __syncthreads();
    float rr[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) rr[e] = s_rr[e];
#pragma unroll 1
    for (int qi = 0; qi < 3; qi++) {
        float sc_q[NB + 1];
#pragma unroll
        for (int e = 0; e <= NB; e++) sc_q[e] = s_sc[qi][e];
        float mv[9], nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc_q[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc_q[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            mv[j] = m;
            nacc += m * m;
        }
        float *yb_base = (qi == 0 ? y0 : qi == 1 ? y1 : y2);
        float *yb = yb_base ? (yb_base + (long)s * y_row) : nullptr;
        if constexpr (ONLY_RMS) {
            (void)h0; (void)h1; (void)h2; (void)h_clamp;
#pragma unroll
            for (int j = 0; j < 9; j++) yb[tid + j * 256] = mv[j];
            const float nsum = cc_norm_reduce_w0(red, nacc, tid);
            if (tid == 0) r_out[(size_t)qi * S_rows + s] = 1.f / sqrtf(nsum / 2304.f + norm_eps);
            if (qi < 2) __syncthreads();
        } else {
            const float nsum = cc_norm_reduce_2b(red, nacc, tid);
            const float nr = 1.f / sqrtf(nsum / 2304.f + norm_eps);
            __half *hb_base = (qi == 0 ? h0 : qi == 1 ? h1 : h2);
            __half *hb = hb_base ? (hb_base + (long)s * y_row) : nullptr;
            const float *nwp = prm + (qi == 0 ? nw0 : qi == 1 ? nw1 : nw2);
            if (hb && h_clamp == 2 && qi > 0) __syncthreads();
#pragma unroll
            for (int j = 0; j < 9; j++) {
                const int idx = tid + j * 256;
                const float out = mv[j] * __ldg(nwp + idx) * nr;
                if (yb) yb[idx] = out;
                if (hb) {
                    if (h_clamp == 2) ccg_quant_warp32_i8(out, j * 8 + wp, ln, hb, s_xs);
                    else hb[idx] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
                }
            }
            if (hb && h_clamp == 2) {
                __syncthreads();
                if (tid < 72) reinterpret_cast<float *>(reinterpret_cast<char *>(hb) + 2304)[tid] = s_xs[tid];
                if (qi < 2) __syncthreads();
            }
        }
    }
}

template <int NB, bool DO_NORM, bool Q8_OUT = false, bool RMS_OUT = false>
__global__ static void __launch_bounds__(256)
ccg_ink2_mix_2304_k(const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                    float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2, float *__restrict__ y3,
                    __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                    uint4 *__restrict__ q8_out, float *__restrict__ gdx_out, float *__restrict__ r_out, int S_rows,
                    int x_off, int x_row, int b_off, int b_row, int q_off, int y_off, int y_row,
                    float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps, float div_fc) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, qidx = (int)blockIdx.y, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][NB + 1], pdt[8][NB + 1];
    const float *xb = x + x_off + (long)s * x_row;
    const float *bb = blk + b_off + (long)s * b_row;
    const float *qp = prm + q_off + (long)qidx * 2304;
    float qv[9], vv[NB + 1][9];
#pragma unroll
    for (int j = 0; j < 9; j++) qv[j] = qp[tid + j * 256];
#pragma unroll
    for (int e = 0; e < NB; e++) {
        const float *be = bb + (long)e * 2304;
#pragma unroll
        for (int j = 0; j < 9; j++) vv[e][j] = be[tid + j * 256];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) vv[NB][j] = xb[tid + j * 256];
    float ms[NB + 1], dt[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { ms[e] = 0.f; dt[e] = 0.f; }
#pragma unroll
    for (int j = 0; j < 9; j++) {
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            const float v = vv[e][j];
            ms[e] += v * v;
            dt[e] += v * qv[j];
        }
    }
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = ms[e], b = dt[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += cc_shfl_xor(a, off);
            b += cc_shfl_xor(b, off);
        }
        if (ln == 0) { pms[wp][e] = a; pdt[wp][e] = b; }
    }
    __syncthreads();
    float rr[NB + 1], sc[NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) { a += pms[g][e]; b += pdt[g][e]; }
        const float r = 1.f / sqrtf(a / 2304.f + mix_eps);
        rr[e] = r;
        sc[e] = (b * r) * scale;
    }
    float mx = sc[0];
#pragma unroll
    for (int e = 1; e <= NB; e++) if (sc[e] > mx) mx = sc[e];
    float sm = 0.f;
#pragma unroll
    for (int e = 0; e <= NB; e++) { sc[e] = expf(sc[e] - mx); sm += sc[e]; }
#pragma unroll
    for (int e = 0; e <= NB; e++) sc[e] /= sm;
    float *yb_base = (qidx == 0 ? y0 : qidx == 1 ? y1 : qidx == 2 ? y2 : y3);
    float *yb = yb_base ? (yb_base + y_off + (long)s * y_row) : nullptr;
    if constexpr (!DO_NORM && !RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            yb[tid + j * 256] = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
        }
    } else if constexpr (!DO_NORM && RMS_OUT) {
        (void)h0; (void)h1; (void)h2; (void)h_clamp;
        __shared__ float red[256];
        float nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            yb[tid + j * 256] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce(red, nacc, tid);
        if (tid == 0) r_out[(size_t)qidx * S_rows + s] = 1.f / sqrtf(nsum / 2304.f + norm_eps);
    } else {
        __shared__ float red[256];
        __half *hb_base = (qidx == 0 ? h0 : qidx == 1 ? h1 : qidx == 2 ? h2 : nullptr);
        __half *hb = hb_base ? (hb_base + (long)s * y_row) : nullptr;
        const float *nwp = prm + (qidx == 0 ? nw0 : qidx == 1 ? nw1 : nw2);
        float mv[9], nw[9], nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) nw[j] = nwp[tid + j * 256];
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            mv[j] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce(red, nacc, tid);
        const float nr = 1.f / sqrtf(nsum / 2304.f + norm_eps);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        __shared__ float sOut_q8[Q8_OUT ? 72 : 1][Q8_OUT ? 33 : 1];
        __shared__ __align__(16) float sm_i8[!Q8_OUT ? 2304 : 4];
#endif
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float out = mv[j] * nw[j] * nr;
            if (div_fc != 1.f) out = out / div_fc;
            if (yb) yb[tid + j * 256] = out;
            if (hb) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
                if constexpr (!Q8_OUT) {
                    if (h_clamp == 2) sm_i8[tid + j * 256] = out;
                    else hb[tid + j * 256] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
                } else
#endif
                {
                    hb[tid + j * 256] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
                }
            }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            if constexpr (Q8_OUT) {
                if (s == 0 && q8_out) sOut_q8[j * 8 + wp][ln] = out;
            }
#endif
        }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if constexpr (!Q8_OUT) {
            if (hb && h_clamp == 2) {
                __syncthreads();
                ccg_quant_row2304_i8_smem(sm_i8, hb, tid);
            }
        }
        if constexpr (Q8_OUT) {
            if (s == 0 && q8_out) {
                __syncthreads();
                if (tid < 72) ccg_quant_q8_smem32(sOut_q8[tid], qidx, tid, 72, ccg_bd_xq_row(2304), q8_out, gdx_out);
            }
        }
#endif
    }
}
template <bool DO_NORM, bool Q8_OUT = false, bool RMS_OUT = false>
static inline void cc_ink2_mix_2304_go(CcCtx *c, int S, int nq, int nb, const float *x, const float *blk, const float *prm,
                                       float *y0, float *y1, float *y2, float *y3, uint4 *q8_out,
                                       int x_off, int x_row, int b_off, int b_row, int q_off, int y_off, int y_row,
                                       float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps, float div_fc,
                                       float *r_out = nullptr,
                                       __half *h0 = nullptr, __half *h1 = nullptr, __half *h2 = nullptr, int h_clamp = 0) {
    dim3 g((unsigned)S, (unsigned)nq);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if constexpr (!Q8_OUT) {
        if (ink2_prefill_norm_fuse_on() && !ink2_gq_exact()) {
            const int evict_blk = (S >= 1024) ? 1 : 0;
            #define CC_M2304_EVICT(NB_) coli_launch((ccg_ink2_mix_2304_evict_k<NB_, DO_NORM, RMS_OUT>), g, 256, 0, c->stream, \
                x, blk, prm, y0, y1, y2, y3, h0, h1, h2, h_clamp, r_out, S, evict_blk, \
                x_off, x_row, b_off, b_row, q_off, y_off, y_row, mix_eps, scale, nw0, nw1, nw2, norm_eps, div_fc)
            if (nb == 1) CC_M2304_EVICT(1);
            else if (nb == 2) CC_M2304_EVICT(2);
            else if (nb == 3) CC_M2304_EVICT(3);
            else CC_M2304_EVICT(4);
            #undef CC_M2304_EVICT
            return;
        }
    }
#endif
    float *gdx = q8_out ? reinterpret_cast<float *>(q8_out + (size_t)nq * ccg_bd_xq_row(2304)) : nullptr;
    #define CC_M2304(NB_) coli_launch(ccg_ink2_mix_2304_k<NB_, DO_NORM, Q8_OUT, RMS_OUT>, g, 256, 0, c->stream, \
        x, blk, prm, y0, y1, y2, y3, h0, h1, h2, h_clamp, q8_out, gdx, r_out, S, \
        x_off, x_row, b_off, b_row, q_off, y_off, y_row, mix_eps, scale, nw0, nw1, nw2, norm_eps, div_fc)
    if (nb == 1) CC_M2304(1);
    else if (nb == 2) CC_M2304(2);
    else if (nb == 3) CC_M2304(3);
    else CC_M2304(4);
    #undef CC_M2304
}

/* ---- mixes and norms of several rows ------------------------------------------------------------- */

/* the prompt's (S > 8) three-query mix and its three RMSNorms in one block, or ONLY_RMS, the norms alone, for the
 * loop layers (NB in {1..4}, D == 2304): x and blk[0..NB-1] read once, no hq/hk/hv round trip through memory */
template <int NB, bool ONLY_RMS = false>
__global__ static void __launch_bounds__(256)
ccg_ink2_mix_multi3_norm_k(const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                           float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                           __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                           float *__restrict__ r_out, int S_rows,
                           int x_off, int x_row, int b_off, int b_row, int q_off, int y_row,
                           float mix_eps, float scale, int nw0, int nw1, int nw2, float norm_eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][NB + 1], pdt[3][8][NB + 1], red[3][256];
    const float *xb = x + x_off + (long)s * x_row;
    const float *bb = blk + b_off + (long)s * b_row;
    const float *qb = prm + q_off;
    float vv[NB + 1][9];
#pragma unroll
    for (int e = 0; e < NB; e++) {
        const float *be = bb + (long)e * 2304;
#pragma unroll
        for (int j = 0; j < 9; j++) vv[e][j] = be[tid + j * 256];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) vv[NB][j] = xb[tid + j * 256];
    float ms[NB + 1], dt[3][NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) { ms[e] = 0.f; dt[0][e] = dt[1][e] = dt[2][e] = 0.f; }
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        const float q0 = qb[d], q1 = qb[2304 + d], q2 = qb[4608 + d];
#pragma unroll
        for (int e = 0; e <= NB; e++) {
            const float v = vv[e][j];
            ms[e] += v * v;
            dt[0][e] += v * q0; dt[1][e] += v * q1; dt[2][e] += v * q2;
        }
    }
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = ms[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += cc_shfl_xor(a, off);
        if (ln == 0) pms[wp][e] = a;
#pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            float b = dt[qi][e];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) b += cc_shfl_xor(b, off);
            if (ln == 0) pdt[qi][wp][e] = b;
        }
    }
    __syncthreads();
    float rr[NB + 1], sc[3][NB + 1];
#pragma unroll
    for (int e = 0; e <= NB; e++) {
        float a = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) a += pms[g][e];
        const float r = 1.f / sqrtf(a / 2304.f + mix_eps);
        rr[e] = r;
#pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            float b = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) b += pdt[qi][g][e];
            sc[qi][e] = (b * r) * scale;
        }
    }
#pragma unroll
    for (int qi = 0; qi < 3; qi++) {
        float mx = sc[qi][0];
#pragma unroll
        for (int e = 1; e <= NB; e++) if (sc[qi][e] > mx) mx = sc[qi][e];
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e <= NB; e++) { sc[qi][e] = expf(sc[qi][e] - mx); sm += sc[qi][e]; }
#pragma unroll
        for (int e = 0; e <= NB; e++) sc[qi][e] /= sm;
    }
#pragma unroll
    for (int qi = 0; qi < 3; qi++) {
        float mv[9], nacc = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < NB; e++) a = __fmaf_rn(sc[qi][e], __fmul_rn(vv[e][j], rr[e]), a);
            const float m = __fmaf_rn(sc[qi][NB], __fmul_rn(vv[NB][j], rr[NB]), a);
            mv[j] = m;
            nacc += m * m;
        }
        const float nsum = cc_norm_reduce(red[qi], nacc, tid);
        const float nr = 1.f / sqrtf(nsum / 2304.f + norm_eps);
        float *yb_base = (qi == 0 ? y0 : qi == 1 ? y1 : y2);
        float *yb = yb_base ? (yb_base + (long)s * y_row) : nullptr;
        if constexpr (ONLY_RMS) {
            (void)h0; (void)h1; (void)h2; (void)h_clamp;
#pragma unroll
            for (int j = 0; j < 9; j++) yb[tid + j * 256] = mv[j];
            if (tid == 0) r_out[(size_t)qi * S_rows + s] = nr;
        } else {
            __shared__ __align__(16) float sm_i8_m3[2304];
            __half *hb_base = (qi == 0 ? h0 : qi == 1 ? h1 : h2);
            __half *hb = hb_base ? (hb_base + (long)s * y_row) : nullptr;
            const float *nwp = prm + (qi == 0 ? nw0 : qi == 1 ? nw1 : nw2);
#pragma unroll
            for (int j = 0; j < 9; j++) {
                const float out = mv[j] * nwp[tid + j * 256] * nr;
                if (yb) yb[tid + j * 256] = out;
                if (hb) {
                    if (h_clamp == 2) sm_i8_m3[tid + j * 256] = out;
                    else hb[tid + j * 256] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
                }
            }
            if (hb && h_clamp == 2) {
                __syncthreads();
                ccg_quant_row2304_i8_smem(sm_i8_m3, hb, tid);
                if (qi < 2) __syncthreads();
            }
        }
    }
}

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* Single-pass register-cached D == 2304 (9 x 256) multi-norm (count = 1..3), reusing Qwen20's cc_norm_reduce */
template <bool NOW, int THREADS>
__global__ static void __launch_bounds__(THREADS)
ccg_ink2_norm_multi_2304_k(const float *__restrict__ x0, const float *__restrict__ x1, const float *__restrict__ x2,
                         const float *__restrict__ w, float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                         __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                         float *__restrict__ r_out, int r_off, CcInk2NormMulti p) {
    COLI_PDL_WAIT();
    static_assert(THREADS == 64 || THREADS == 128, "THREADS must be 64 or 128");
    __shared__ __align__(16) float s_red[256];
    const int s = (int)blockIdx.x, k = (int)blockIdx.y, q = (int)threadIdx.x;
    const float *xs = (k == 0 ? x0 : k == 1 ? x1 : x2) + p.x_off + (size_t)s * 2304;
    float *yb_base = p.y_stride > 0 ? y0 : (k == 0 ? y0 : k == 1 ? y1 : y2);
    float *ys = yb_base ? (p.y_stride > 0 ? (yb_base + (size_t)s * p.y_stride + (size_t)k * 2304)
                                          : (yb_base + (size_t)s * 2304))
                        : nullptr;
    __half *hb_base = (k == 0 ? h0 : k == 1 ? h1 : h2);
    __half *hs = hb_base ? (hb_base + (size_t)s * 2304) : nullptr;
    const float *ws = NOW ? nullptr : (w + p.w_off[k]);

    if constexpr (THREADS == 64) {
        float4 xv[9];
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const float4 fv = reinterpret_cast<const float4 *>(xs + j * 256)[q];
            xv[j] = fv;
            acc0 += fv.x * fv.x;
            acc1 += fv.y * fv.y;
            acc2 += fv.z * fv.z;
            acc3 += fv.w * fv.w;
        }
        *reinterpret_cast<float4 *>(&s_red[4 * q]) = make_float4(acc0, acc1, acc2, acc3);
        __syncthreads();
        if (q < 32) {
            const float a0 = s_red[q]      + s_red[q + 128];
            const float a1 = s_red[q + 64] + s_red[q + 192];
            const float a2 = s_red[q + 32] + s_red[q + 160];
            const float a3 = s_red[q + 96] + s_red[q + 224];
            float v = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += cc_shfl_xor(v, off);
            if (q == 0) {
                const float r_val = 1.f / sqrtf(v / 2304.f + p.eps);
                s_red[0] = r_val;
                if (r_out) r_out[(size_t)r_off + (size_t)k * p.S + s] = r_val;
            }
        }
        __syncthreads();
        const float r = s_red[0];
        const int grp = q >> 3, lane8 = q & 7;
        uint32_t *xq4 = hs ? reinterpret_cast<uint32_t *>(hs) : nullptr;
        float *xs_sc = hs ? reinterpret_cast<float *>(reinterpret_cast<char *>(hs) + 2304) : nullptr;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float4 out;
            if constexpr (NOW) {
                out = make_float4(xv[j].x * r, xv[j].y * r, xv[j].z * r, xv[j].w * r);
            } else {
                const float4 wv = __ldg(reinterpret_cast<const float4 *>(ws + j * 256) + q);
                out = make_float4(xv[j].x * wv.x * r, xv[j].y * wv.y * r, xv[j].z * wv.z * r, xv[j].w * wv.w * r);
            }
            if (p.div_fc != 1.f) {
                out.x = out.x / p.div_fc; out.y = out.y / p.div_fc;
                out.z = out.z / p.div_fc; out.w = out.w / p.div_fc;
            }
            if (ys) reinterpret_cast<float4 *>(ys + j * 256)[q] = out;
            if (hs) {
                if (!NOW && h_clamp == 2) {
                    const int b32 = j * 8 + grp;
                    float amax = fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)), fmaxf(fabsf(out.z), fabsf(out.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs_sc[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(out, inv);
                } else if (h_clamp) {
                    const __half2 h01(ccg_hcg_h(out.x), ccg_hcg_h(out.y));
                    const __half2 h23(ccg_hcg_h(out.z), ccg_hcg_h(out.w));
                    reinterpret_cast<uint2 *>(hs + j * 256)[q] =
                        make_uint2(*reinterpret_cast<const unsigned *>(&h01), *reinterpret_cast<const unsigned *>(&h23));
                } else {
                    const __half2 h01 = __float22half2_rn(make_float2(out.x, out.y));
                    const __half2 h23 = __float22half2_rn(make_float2(out.z, out.w));
                    reinterpret_cast<uint2 *>(hs + j * 256)[q] =
                        make_uint2(*reinterpret_cast<const unsigned *>(&h01), *reinterpret_cast<const unsigned *>(&h23));
                }
            }
        }
        if ((p.flags & CC_NORM_DISC_X) && (((uintptr_t)xs & 127u) == 0)) {
            __syncthreads();
            ink2_discard_128b(xs + q * 32);
            if (q < 8) ink2_discard_128b(xs + (64 + q) * 32);
        }
    } else {
        float2 xv[9];
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const float2 fv = reinterpret_cast<const float2 *>(xs + j * 256)[q];
            xv[j] = fv;
            acc0 += fv.x * fv.x;
            acc1 += fv.y * fv.y;
        }
        *reinterpret_cast<float2 *>(&s_red[2 * q]) = make_float2(acc0, acc1);
        __syncthreads();
        if (q < 32) {
            const float a0 = s_red[q]      + s_red[q + 128];
            const float a1 = s_red[q + 64] + s_red[q + 192];
            const float a2 = s_red[q + 32] + s_red[q + 160];
            const float a3 = s_red[q + 96] + s_red[q + 224];
            float v = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += cc_shfl_xor(v, off);
            if (q == 0) {
                const float r_val = 1.f / sqrtf(v / 2304.f + p.eps);
                s_red[0] = r_val;
                if (r_out) r_out[(size_t)r_off + (size_t)k * p.S + s] = r_val;
            }
        }
        __syncthreads();
        const float r = s_red[0];
        const int grp = q >> 4, lane16 = q & 15;
        uint32_t *xq4 = hs ? reinterpret_cast<uint32_t *>(hs) : nullptr;
        float *xs_sc = hs ? reinterpret_cast<float *>(reinterpret_cast<char *>(hs) + 2304) : nullptr;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float2 out;
            if constexpr (NOW) {
                out = make_float2(xv[j].x * r, xv[j].y * r);
            } else {
                const float2 wv = __ldg(reinterpret_cast<const float2 *>(ws + j * 256) + q);
                out = make_float2(xv[j].x * wv.x * r, xv[j].y * wv.y * r);
            }
            if (p.div_fc != 1.f) { out.x = out.x / p.div_fc; out.y = out.y / p.div_fc; }
            if (ys) reinterpret_cast<float2 *>(ys + j * 256)[q] = out;
            if (hs) {
                if (!NOW && h_clamp == 2) {
                    const int b32 = j * 8 + grp;
                    float amax = fmaxf(fabsf(out.x), fabsf(out.y));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane16 == 0) xs_sc[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    uint32_t b0, b1;
                    const float x0s = out.x * inv, x1s = out.y * inv;
                    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0) : "f"(x0s));
                    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1) : "f"(x1s));
                    const uint32_t p01 = __byte_perm(b0, b1, 0x1040u);
                    const uint32_t p23 = __shfl_xor_sync(0xffffffffu, p01, 1);
                    if ((q & 1) == 0) xq4[b32 * 8 + (lane16 >> 1)] = __byte_perm(p01, p23, 0x5410u);
                } else if (h_clamp) {
                    reinterpret_cast<__half2 *>(hs + j * 256)[q] = __half2(ccg_hcg_h(out.x), ccg_hcg_h(out.y));
                } else {
                    reinterpret_cast<__half2 *>(hs + j * 256)[q] = __float22half2_rn(out);
                }
            }
        }
        if ((p.flags & CC_NORM_DISC_X) && (((uintptr_t)xs & 127u) == 0)) {
            __syncthreads();
            if (q < 72) ink2_discard_128b(xs + q * 32);
        }
    }
}
#endif

template <bool NOW, bool Q8_OUT = false>
__global__ static void __launch_bounds__(256)
ccg_ink2_norm_multi_k(const float *__restrict__ x0, const float *__restrict__ x1, const float *__restrict__ x2,
                      const float *__restrict__ w, float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                      __half *__restrict__ h0, __half *__restrict__ h1, __half *__restrict__ h2, int h_clamp,
                      uint4 *__restrict__ q8_out, float *__restrict__ gdx_out,
                      float *__restrict__ r_out, int r_off, CcInk2NormMulti p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int s = (int)blockIdx.x, k = (int)blockIdx.y, tid = (int)threadIdx.x;
    const float *xs = (k == 0 ? x0 : k == 1 ? x1 : x2) + p.x_off + (size_t)s * 2304;
    float *yb_base = p.y_stride > 0 ? y0 : (k == 0 ? y0 : k == 1 ? y1 : y2);
    float *ys = yb_base ? (p.y_stride > 0 ? (yb_base + (size_t)s * p.y_stride + (size_t)k * 2304)
                                          : (yb_base + (size_t)s * 2304))
                        : nullptr;
    __half *hb_base = (k == 0 ? h0 : k == 1 ? h1 : h2);
    __half *hs = hb_base ? (hb_base + (size_t)s * 2304) : nullptr;
    const float *ws = NOW ? nullptr : (w + p.w_off[k]);
    float xv[9], wv[9], acc = 0.f;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int i = tid + j * 256;
        const float v = xs[i];
        xv[j] = v;
        if (!NOW) wv[j] = ws[i];
        acc += v * v;
    }
    const float sum = cc_norm_reduce(red, acc, tid);
    const float r = 1.f / sqrtf(sum / 2304.f + p.eps);
    if (r_out && tid == 0) r_out[(size_t)r_off + (size_t)k * p.S + s] = r;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    __shared__ float sOut_q8[(!NOW && Q8_OUT) ? 72 : 1][(!NOW && Q8_OUT) ? 33 : 1];
    __shared__ __align__(16) float sm_i8_nm[(!NOW && !Q8_OUT) ? 2304 : 4];
#endif
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int i = tid + j * 256;
        float out = NOW ? (xv[j] * r) : (xv[j] * wv[j] * r);
        if (p.div_fc != 1.f) out = out / p.div_fc;
        if (ys) ys[i] = out;
        if (hs) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            if constexpr (!NOW && !Q8_OUT) {
                if (h_clamp == 2) sm_i8_nm[i] = out;
                else hs[i] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
            } else
#endif
            {
                hs[i] = h_clamp ? ccg_hcg_h(out) : __float2half_rn(out);
            }
        }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if constexpr (!NOW && Q8_OUT) {
            if (s == 0 && q8_out) sOut_q8[j * 8 + (tid >> 5)][tid & 31] = out;
        }
#endif
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if constexpr (!NOW && !Q8_OUT) {
        if (hs && h_clamp == 2) {
            __syncthreads();
            ccg_quant_row2304_i8_smem(sm_i8_nm, hs, tid);
        }
    }
    if constexpr (!NOW && Q8_OUT) {
        if (s == 0 && q8_out) {
            __syncthreads();
            if (tid < 72) ccg_quant_q8_smem32(sOut_q8[tid], k, tid, 72, ccg_bd_xq_row(2304), q8_out, gdx_out);
        }
    }
#endif
}

/* Multi-query residual mix (NQ in {3, 4}, NE in {2, 5, 10}, 0 B stack): reads blk & x ONCE across all NQ queries */
template <int NQ, int NE>
__global__ static void __launch_bounds__(256)
ccg_ink2_mix_multi_k(const float *__restrict__ x, const float *__restrict__ blk, const float *__restrict__ prm,
                     float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2, float *__restrict__ y3,
                     CcInk2MixMulti p) {
    COLI_PDL_WAIT();
    const int s = (int)(blockIdx.x + blockIdx.y * gridDim.x), tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    if (s >= p.S) return;
    __shared__ float pms[8 * NE], pdt[NQ][8 * NE], sc[NQ][NE], rr[NE];
    const float *xb = x + p.x_off + (long)s * p.x_row;
    const float *bb = blk ? blk + p.b_off + (long)s * p.b_row : xb;
    const float *qb = prm + p.w_off;
    float ms[NE], dt[NQ][NE];
#pragma unroll
    for (int e = 0; e < NE; e++) {
        ms[e] = 0.f;
#pragma unroll
        for (int q = 0; q < NQ; q++) dt[q][e] = 0.f;
    }
    for (int d = tid; d < p.D; d += 256) {
        float qv[NQ];
#pragma unroll
        for (int q = 0; q < NQ; q++) qv[q] = qb[(long)q * p.D + d];
#pragma unroll
        for (int e = 0; e < NE; e++) {
            if (e > p.nb) break;
            const float v = e < p.nb ? bb[(long)e * p.D + d] : xb[d];
            ms[e] += v * v;
#pragma unroll
            for (int q = 0; q < NQ; q++) dt[q][e] += v * qv[q];
        }
    }
#pragma unroll
    for (int e = 0; e < NE; e++) {
        if (e > p.nb) break;
        float a = ms[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += cc_shfl_xor(a, off);
        if (ln == 0) pms[wp * NE + e] = a;
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float b = dt[q][e];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) b += cc_shfl_xor(b, off);
            if (ln == 0) pdt[q][wp * NE + e] = b;
        }
    }
    __syncthreads();
    if (tid <= p.nb) {
        float a = 0.f;
        for (int g = 0; g < 8; g++) a += pms[g * NE + tid];
        const float r = 1.f / sqrtf(a / (float)p.D + p.eps);
        rr[tid] = r;
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float b = 0.f;
            for (int g = 0; g < 8; g++) b += pdt[q][g * NE + tid];
            sc[q][tid] = (b * r) * p.scale;
        }
    }
    __syncthreads();
    if (tid < NQ) {
        float m = sc[tid][0];
        for (int e = 1; e <= p.nb; e++) if (sc[tid][e] > m) m = sc[tid][e];
        float sum = 0.f;
        for (int e = 0; e <= p.nb; e++) { sc[tid][e] = expf(sc[tid][e] - m); sum += sc[tid][e]; }
        for (int e = 0; e <= p.nb; e++) sc[tid][e] /= sum;
    }
    __syncthreads();
    float *ys[4] = {y0 + (long)s * p.y_row, y1 + (long)s * p.y_row,
                    NQ > 2 ? y2 + (long)s * p.y_row : nullptr,
                    NQ > 3 ? y3 + (long)s * p.y_row : nullptr};
    for (int d = tid; d < p.D; d += 256) {
        float acc[NQ];
#pragma unroll
        for (int q = 0; q < NQ; q++) acc[q] = 0.f;
        for (int e = 0; e < p.nb; e++) {
            const float vr = __fmul_rn(bb[(long)e * p.D + d], rr[e]);
#pragma unroll
            for (int q = 0; q < NQ; q++) acc[q] = __fmaf_rn(sc[q][e], vr, acc[q]);
        }
        const float xvr = __fmul_rn(xb[d], rr[p.nb]);
#pragma unroll
        for (int q = 0; q < NQ; q++) ys[q][d] = __fmaf_rn(sc[q][p.nb], xvr, acc[q]);
    }
}

static int cc_ink2_norm_multi_impl(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                   CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                   CcBuf *q8_out, CcBuf *r_out, int r_off, const CcInk2NormMulti *p) {
    CcCtx *c = live();
    if (!c || !p || !x0 || (!y0 && !h0 && !r_out) || p->S < 0 || p->D != 2304 || p->count < 1 || p->count > 3) return 0;
    const bool now = (p->flags & CC_NORM_NOW) != 0;
    if (!now && !w) return 0;
    if (p->count >= 2 && (!x1 || (p->y_stride == 0 && !y1 && !h1 && !r_out))) return 0;
    if (p->count == 3 && (!x2 || (p->y_stride == 0 && !y2 && !h2 && !r_out))) return 0;
    if (r_out && (r_off < 0 || (size_t)(r_off + p->count * p->S) * sizeof(float) > r_out->bytes)) return 0;
    if (p->S == 0) return 1;
    const size_t nh = (size_t)p->S * 2304;
    if ((h0 && (h0_off + nh) * sizeof(__half) > h0->bytes) ||
        (h1 && (h1_off + nh) * sizeof(__half) > h1->bytes) ||
        (h2 && (h2_off + nh) * sizeof(__half) > h2->bytes)) return 0;
    __half *hp0 = h0 ? ((__half *)fpw(h0) + h0_off) : nullptr;
    __half *hp1 = h1 ? ((__half *)fpw(h1) + h1_off) : nullptr;
    __half *hp2 = h2 ? ((__half *)fpw(h2) + h2_off) : nullptr;
    float *rp = r_out ? fpw(r_out) : nullptr;
    dim3 g((unsigned)p->S, (unsigned)p->count);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (!q8_out && ink2_prefill_norm_fuse_on() && !ink2_gq_exact()) {
        const bool use_64 = (p->S >= 256);
        const uintptr_t align_mask = use_64 ? 15u : 7u;
        const int elem_mask = use_64 ? 3 : 1;
        const size_t h_mask = use_64 ? 3u : 1u;
        uintptr_t ptr_or = (uintptr_t)fp(x0);
        if (p->count >= 2) ptr_or |= (uintptr_t)fp(x1);
        if (p->count == 3) ptr_or |= (uintptr_t)fp(x2);
        if (!now) ptr_or |= (uintptr_t)fp(w);
        if (y0) ptr_or |= (uintptr_t)fpw(y0);
        if (y1) ptr_or |= (uintptr_t)fpw(y1);
        if (y2) ptr_or |= (uintptr_t)fpw(y2);
        int w_align = p->x_off | p->y_stride;
        if (!now) {
            w_align |= p->w_off[0];
            if (p->count >= 2) w_align |= p->w_off[1];
            if (p->count == 3) w_align |= p->w_off[2];
        }
        const bool h_ok = (!hp0 || (((uintptr_t)hp0 & align_mask) == 0 && (h0_off & h_mask) == 0)) &&
                          (!hp1 || (((uintptr_t)hp1 & align_mask) == 0 && (h1_off & h_mask) == 0)) &&
                          (!hp2 || (((uintptr_t)hp2 & align_mask) == 0 && (h2_off & h_mask) == 0));
        if ((ptr_or & align_mask) == 0 && (w_align & elem_mask) == 0 && h_ok) {
            if (use_64) {
                if (now)
                    coli_launch((ccg_ink2_norm_multi_2304_k<true, 64>), g, 64, 0, c->stream,
                                fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, (const float *)nullptr,
                                y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                                hp0, hp1, hp2, h_clamp, rp, r_off, *p);
                else
                    coli_launch((ccg_ink2_norm_multi_2304_k<false, 64>), g, 64, 0, c->stream,
                                fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, fp(w),
                                y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                                hp0, hp1, hp2, h_clamp, rp, r_off, *p);
            } else {
                if (now)
                    coli_launch((ccg_ink2_norm_multi_2304_k<true, 128>), g, 128, 0, c->stream,
                                fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, (const float *)nullptr,
                                y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                                hp0, hp1, hp2, h_clamp, rp, r_off, *p);
                else
                    coli_launch((ccg_ink2_norm_multi_2304_k<false, 128>), g, 128, 0, c->stream,
                                fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, fp(w),
                                y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                                hp0, hp1, hp2, h_clamp, rp, r_off, *p);
            }
            return launched(c, "ink2 norm multi 2304");
        }
    }
#endif
    if (now)
        coli_launch(ccg_ink2_norm_multi_k<true, false>, g, 256, 0, c->stream,
                    fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, nullptr,
                    y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                    hp0, hp1, hp2, h_clamp, (uint4 *)nullptr, (float *)nullptr, rp, r_off, *p);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    else if (q8_out && p->S == 1 && q8_out->bytes >= (size_t)p->count * ((size_t)ccg_bd_xq_row(2304) * 16 + 72 * 4)) {
        uint4 *q8p = (uint4 *)fpw(q8_out);
        float *gdx = reinterpret_cast<float *>(q8p + (size_t)p->count * ccg_bd_xq_row(2304));
        coli_launch(ccg_ink2_norm_multi_k<false, true>, g, 256, 0, c->stream,
                    fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, fp(w),
                    y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                    hp0, hp1, hp2, h_clamp, q8p, gdx, rp, r_off, *p);
    }
#endif
    else
        coli_launch(ccg_ink2_norm_multi_k<false, false>, g, 256, 0, c->stream,
                    fp(x0), x1 ? fp(x1) : nullptr, x2 ? fp(x2) : nullptr, fp(w),
                    y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr,
                    hp0, hp1, hp2, h_clamp, (uint4 *)nullptr, (float *)nullptr, rp, r_off, *p);
    return launched(c, "ink2 norm multi");
}
static int cc_ink2_norm_multi(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2, const CcInk2NormMulti *p) {
    return cc_ink2_norm_multi_impl(x0, x1, x2, w, y0, y1, y2, nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, 0, p);
}
static int cc_ink2_norm_multi_f16(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                  CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                  const CcInk2NormMulti *p) {
    return cc_ink2_norm_multi_impl(x0, x1, x2, w, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, nullptr, nullptr, 0, p);
}
static int cc_ink2_norm_multi_r(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                CcBuf *r_out, int r_off, const CcInk2NormMulti *p) {
    return cc_ink2_norm_multi_impl(x0, x1, x2, w, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, nullptr, r_out, r_off, p);
}
static int cc_ink2_norm_multi_q8(CcBuf *x0, CcBuf *x1, CcBuf *x2, CcBuf *w, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                 CcBuf *q8_out, const CcInk2NormMulti *p) {
    return cc_ink2_norm_multi_impl(x0, x1, x2, w, y0, y1, y2, nullptr, 0, nullptr, 0, nullptr, 0, 0, q8_out, nullptr, 0, p);
}

/* a msg layer's messages mix (a: cc_ink2_mix_multi's, 3 or 4 queries) and the attention's input mix
 * (b: cc_ink2_mix's, 1 query, or cc_ink2_mix_multi's, 3) in one launch when both would be one
 * ccg_ink2_mix_2304_evict_k<nb, false, false> over one row; -1 when not (nothing launched) */
static int cc_ink2_mix_pair(CcBuf *xa, CcBuf *ba, CcBuf *const *ya, const CcInk2MixMulti *pa,
                            CcBuf *xb, CcBuf *bb, CcBuf *const *yb, const CcInk2MixMulti *pb, CcBuf *prm) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !pa || !pb || !xa || !xb || !ba || !bb || !prm || !ya || !yb || !(ink2_prefill_norm_fuse_on() && !ink2_gq_exact())) return -1;
    const CcInk2MixMulti *ps[2] = {pa, pb};
    CcBuf *const *ys[2] = {ya, yb};
    CcBuf *xs[2] = {xa, xb}, *bs[2] = {ba, bb};
    for (int k = 0; k < 2; k++) {
        const CcInk2MixMulti *p = ps[k];
        if (p->S != 1 || p->D != 2304 || p->nb < 1 || p->nb > 4 || !(p->nq == 1 || p->nq == 3 || p->nq == 4)) return -1;
        for (int q = 0; q < p->nq; q++)
            if (!ys[k][q] || ys[k][q] == xs[k] || ys[k][q] == bs[k]) return -1;
    }
    if (pa->nq == 1) return -1;
    if (pb->nq == 1 && !cc_ink2_mix_fast_on()) return -1;   /* cc_ink2_mix's fast path */
    CcInk2MixPair m[2];
    for (int k = 0; k < 2; k++) {
        const CcInk2MixMulti *p = ps[k];
        m[k] = {fp(xs[k]), fp(bs[k]), fp(prm), fpw(ys[k][0]), p->nq >= 3 ? fpw(ys[k][1]) : nullptr,
                p->nq >= 3 ? fpw(ys[k][2]) : nullptr, p->nq == 4 ? fpw(ys[k][3]) : nullptr,
                p->x_off, p->x_row, p->b_off, p->b_row, p->w_off, 0, p->y_row, p->eps, p->scale};
    }
    const dim3 g(1u, (unsigned)(pa->nq + pb->nq));
    #define CC_MP(A_, B_) coli_launch((ccg_ink2_mix_2304_evict_pair_k<A_, B_>), g, 256, 0, c->stream, m[0], pa->nq, m[1])
    #define CC_MP_B(A_) do { if (pb->nb == 1) CC_MP(A_, 1); else if (pb->nb == 2) CC_MP(A_, 2); \
                             else if (pb->nb == 3) CC_MP(A_, 3); else CC_MP(A_, 4); } while (0)
    if (pa->nb == 1) CC_MP_B(1);
    else if (pa->nb == 2) CC_MP_B(2);
    else if (pa->nb == 3) CC_MP_B(3);
    else CC_MP_B(4);
    #undef CC_MP_B
    #undef CC_MP
    return launched(c, "ink2 mix pair 2304");
#else
    (void)xa; (void)ba; (void)ya; (void)pa; (void)xb; (void)bb; (void)yb; (void)pb; (void)prm; return -1;
#endif
}
static int cc_ink2_mix_multi(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *y3, const CcInk2MixMulti *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y0 || !y1 || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb >= 10 || (p->nb > 0 && !blk)) return 0;
    if (p->nq < 3 || p->nq > 4 || (p->nq >= 3 && !y2) || (p->nq == 4 && !y3)) return 0;
    if (y0 == x || y1 == x || y2 == x || (y3 && y3 == x) || (blk && (y0 == blk || y1 == blk || y2 == blk || y3 == blk))) return 0;
    if (p->S == 0) return 1;
    if (p->S <= 65535 && p->D == 2304 && p->nb >= 1 && p->nb <= 4 && (p->S <= 8 || p->nq == 3)) {
        cc_ink2_mix_2304_go<false, false>(c, p->S, p->nq, p->nb, fp(x), fp(blk), fp(prm),
                                          fpw(y0), fpw(y1), fpw(y2), p->nq == 4 ? fpw(y3) : nullptr, nullptr,
                                          p->x_off, p->x_row, p->b_off, p->b_row, p->w_off, 0, p->y_row,
                                          p->eps, p->scale, 0, 0, 0, 0.f, 1.f);
        return launched(c, "ink2 mix multi 2304");
    }
    dim3 g; cg_grid(p->S, &g);
    const float *bp = p->nb > 0 ? fp(blk) : nullptr;
    #define CC_MM_GO(NQ_, NE_) coli_launch(ccg_ink2_mix_multi_k<NQ_, NE_>, g, 256, 0, c->stream, \
        fp(x), bp, fp(prm), fpw(y0), fpw(y1), fpw(y2), NQ_ == 4 ? fpw(y3) : nullptr, *p)
    if (p->nq == 3) {
        if (p->nb <= 1) CC_MM_GO(3, 2);
        else if (p->nb <= 4) CC_MM_GO(3, 5);
        else CC_MM_GO(3, 10);
    } else {
        if (p->nb <= 1) CC_MM_GO(4, 2);
        else if (p->nb <= 4) CC_MM_GO(4, 5);
        else CC_MM_GO(4, 10);
    }
    #undef CC_MM_GO
    return launched(c, "ink2 mix multi");
}
static int cc_ink2_mix_norm_impl(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y,
                                 CcBuf *h_out, size_t h_off, int h_clamp, CcBuf *q8_out,
                                 const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    CcCtx *c = live();
    if (!c || !pm || !x || !blk || !prm || (!y && !h_out) || pm->S < 0 || pm->S > 65535 || pm->D != 2304 ||
        pm->nb < 1 || pm->nb > 4 || y == x || y == blk || h_out == x || h_out == blk) return 0;
    if (pm->S == 0) return 1;
    if (h_out && (h_off + (size_t)pm->S * (size_t)pm->y_row) * sizeof(__half) > h_out->bytes) return 0;
    __half *hp0 = h_out ? ((__half *)fpw(h_out) + h_off) : nullptr;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (q8_out && pm->S == 1 && q8_out->bytes >= (size_t)ccg_bd_xq_row(2304) * 16 + 72 * 4) {
        cc_ink2_mix_2304_go<true, true>(c, pm->S, 1, pm->nb, fp(x), fp(blk), fp(prm), y ? fpw(y) : nullptr, nullptr, nullptr, nullptr,
                                        (uint4 *)fpw(q8_out), pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_off, pm->y_row,
                                        pm->eps, pm->scale, nw_off, 0, 0, norm_eps, div_fc, nullptr, hp0, nullptr, nullptr, h_clamp);
        return launched(c, "ink2 mix norm q8");
    }
#endif
    cc_ink2_mix_2304_go<true, false>(c, pm->S, 1, pm->nb, fp(x), fp(blk), fp(prm), y ? fpw(y) : nullptr, nullptr, nullptr, nullptr, nullptr,
                                     pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_off, pm->y_row,
                                     pm->eps, pm->scale, nw_off, 0, 0, norm_eps, div_fc, nullptr, hp0, nullptr, nullptr, h_clamp);
    return launched(c, "ink2 mix norm");
}
static int cc_ink2_mix_norm(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    return cc_ink2_mix_norm_impl(x, blk, prm, y, nullptr, 0, 0, nullptr, pm, nw_off, norm_eps, div_fc);
}
static int cc_ink2_mix_norm_f16(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *h_out, size_t h_off, int h_clamp,
                                const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    return cc_ink2_mix_norm_impl(x, blk, prm, y, h_out, h_off, h_clamp, nullptr, pm, nw_off, norm_eps, div_fc);
}
static int cc_ink2_mix_norm_q8(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *q8_out,
                               const CcInk2Mix *pm, int nw_off, float norm_eps, float div_fc) {
    return cc_ink2_mix_norm_impl(x, blk, prm, y, nullptr, 0, 0, q8_out, pm, nw_off, norm_eps, div_fc);
}
static int cc_ink2_mix_multi_norm_impl(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                       CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                       CcBuf *q8_out, const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    CcCtx *c = live();
    if (!c || !pm || !x || !blk || !prm || (!y0 && !h0) || (!y1 && !h1) || (!y2 && !h2) || pm->S < 0 || pm->S > 65535 ||
        pm->D != 2304 || pm->nq != 3 || pm->nb < 1 || pm->nb > 4 ||
        y0 == x || y1 == x || y2 == x || y0 == blk || y1 == blk || y2 == blk ||
        h0 == x || h1 == x || h2 == x || h0 == blk || h1 == blk || h2 == blk) return 0;
    if (pm->S == 0) return 1;
    const size_t nh = (size_t)pm->S * (size_t)pm->y_row;
    if ((h0 && (h0_off + nh) * sizeof(__half) > h0->bytes) ||
        (h1 && (h1_off + nh) * sizeof(__half) > h1->bytes) ||
        (h2 && (h2_off + nh) * sizeof(__half) > h2->bytes)) return 0;
    __half *hp0 = h0 ? ((__half *)fpw(h0) + h0_off) : nullptr;
    __half *hp1 = h1 ? ((__half *)fpw(h1) + h1_off) : nullptr;
    __half *hp2 = h2 ? ((__half *)fpw(h2) + h2_off) : nullptr;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (q8_out && pm->S == 1 && q8_out->bytes >= (size_t)3 * ((size_t)ccg_bd_xq_row(2304) * 16 + 72 * 4)) {
        cc_ink2_mix_2304_go<true, true>(c, pm->S, 3, pm->nb, fp(x), fp(blk), fp(prm),
                                        y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr, nullptr,
                                        (uint4 *)fpw(q8_out), pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, 0, pm->y_row,
                                        pm->eps, pm->scale, nw0, nw1, nw2, norm_eps, 1.f, nullptr, hp0, hp1, hp2, h_clamp);
        return launched(c, "ink2 mix multi norm q8");
    }
#endif
    if (pm->S > 8) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if (ink2_prefill_norm_fuse_on() && !ink2_gq_exact()) {
            const int evict_blk = (pm->S >= 1024) ? 1 : 0;
            #define CC_MM3N_V2(NB_) coli_launch((ccg_ink2_mix_multi3_norm_evict_k<NB_, false>), (unsigned)pm->S, 256, 0, c->stream, \
                fp(x), fp(blk), fp(prm), y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr, \
                hp0, hp1, hp2, h_clamp, (float *)nullptr, pm->S, evict_blk, \
                pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_row, \
                pm->eps, pm->scale, nw0, nw1, nw2, norm_eps)
            if (pm->nb == 1) CC_MM3N_V2(1);
            else if (pm->nb == 2) CC_MM3N_V2(2);
            else if (pm->nb == 3) CC_MM3N_V2(3);
            else CC_MM3N_V2(4);
            #undef CC_MM3N_V2
            return launched(c, "ink2 mix multi3 norm evict");
        }
#endif
        #define CC_MM3N(NB_) coli_launch(ccg_ink2_mix_multi3_norm_k<NB_, false>, (unsigned)pm->S, 256, 0, c->stream, \
            fp(x), fp(blk), fp(prm), y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr, \
            hp0, hp1, hp2, h_clamp, (float *)nullptr, pm->S, \
            pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_row, \
            pm->eps, pm->scale, nw0, nw1, nw2, norm_eps)
        if (pm->nb == 1) CC_MM3N(1);
        else if (pm->nb == 2) CC_MM3N(2);
        else if (pm->nb == 3) CC_MM3N(3);
        else CC_MM3N(4);
        #undef CC_MM3N
        return launched(c, "ink2 mix multi3 norm");
    }
    cc_ink2_mix_2304_go<true, false>(c, pm->S, 3, pm->nb, fp(x), fp(blk), fp(prm),
                                     y0 ? fpw(y0) : nullptr, y1 ? fpw(y1) : nullptr, y2 ? fpw(y2) : nullptr, nullptr, nullptr,
                                     pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, 0, pm->y_row,
                                     pm->eps, pm->scale, nw0, nw1, nw2, norm_eps, 1.f, nullptr, hp0, hp1, hp2, h_clamp);
    return launched(c, "ink2 mix multi norm");
}
static int cc_ink2_mix_multi_norm(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                  const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    return cc_ink2_mix_multi_norm_impl(x, blk, prm, y0, y1, y2, nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, pm, nw0, nw1, nw2, norm_eps);
}
static int cc_ink2_mix_multi_norm_f16(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                      CcBuf *h0, size_t h0_off, CcBuf *h1, size_t h1_off, CcBuf *h2, size_t h2_off, int h_clamp,
                                      const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    return cc_ink2_mix_multi_norm_impl(x, blk, prm, y0, y1, y2, h0, h0_off, h1, h1_off, h2, h2_off, h_clamp, nullptr, pm, nw0, nw1, nw2, norm_eps);
}
static int cc_ink2_mix_multi_norm_q8(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2, CcBuf *q8_out,
                                     const CcInk2MixMulti *pm, int nw0, int nw1, int nw2, float norm_eps) {
    return cc_ink2_mix_multi_norm_impl(x, blk, prm, y0, y1, y2, nullptr, 0, nullptr, 0, nullptr, 0, 0, q8_out, pm, nw0, nw1, nw2, norm_eps);
}

/* ---- the loop pass's preparation ----------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* loop_prep_pf_4w_k: four warps reduce in parallel, 25 barriers where loop_prep_pf_k has 265; SWAP_XPRE swaps the
 * buffers instead of copying them, with the L2 discard inline */
template <bool SWAP_XPRE>
__global__ static void __launch_bounds__(256, 4)
ccg_ink2_loop_prep_pf_4w_k(float *__restrict__ x, const float *__restrict__ xpre, const float *__restrict__ blk,
                           const float *__restrict__ prm, float *__restrict__ vr_buf, float *__restrict__ meta_buf,
                           int S, int maxb, int blk_slot, int n_layers, int lq_off,
                           float mix_eps, float scale, float norm_eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][2], pdt[4][8][2], s_sc[4][2], red[4][256];
    float *xb = x + (size_t)s * 2304;
    const float *xpb = xpre + (size_t)s * 2304;
    const float *bb = blk + ((size_t)s * maxb + blk_slot) * 2304;
    const bool stream_blk = (S >= 1024);
    float v0[9], v1[9];
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        v0[j] = stream_blk ? __ldcs(&bb[d]) : bb[d];
        if constexpr (SWAP_XPRE) {
            v1[j] = xpb[d];
        } else {
            v1[j] = xb[d];
            xb[d] = xpb[d];
        }
    }
    float ms0 = 0.f, ms1 = 0.f;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        ms0 += v0[j] * v0[j];
        ms1 += v1[j] * v1[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ms0 += cc_shfl_xor(ms0, off);
        ms1 += cc_shfl_xor(ms1, off);
    }
    if (ln == 0) { pms[wp][0] = ms0; pms[wp][1] = ms1; }
    __syncthreads();
    if (tid == 0) {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) { a0 += pms[g][0]; a1 += pms[g][1]; }
        pms[0][0] = 1.f / sqrtf(a0 / 2304.f + mix_eps);
        pms[0][1] = 1.f / sqrtf(a1 / 2304.f + mix_eps);
    }
    __syncthreads();
    const float rr0 = pms[0][0], rr1 = pms[0][1];
    float vr0_j[9], vr1_j[9];
    float *vr0_out = vr_buf + (size_t)s * 2304;
    float *vr1_out = vr_buf + (size_t)(S + s) * 2304;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        vr0_j[j] = __fmul_rn(v0[j], rr0);
        vr1_j[j] = __fmul_rn(v1[j], rr1);
        vr0_out[d] = vr0_j[j];
        vr1_out[d] = vr1_j[j];
    }
    float2 *sc_tab = reinterpret_cast<float2 *>(meta_buf);
    float *r_msg_tab = meta_buf + (size_t)8 * n_layers * S;
    for (int l_idx = 0; l_idx < n_layers; l_idx++) {
        const float *qb = prm + lq_off + (size_t)l_idx * 4 * 2304;
        float dt[4][2];
#pragma unroll
        for (int q = 0; q < 4; q++) { dt[q][0] = 0.f; dt[q][1] = 0.f; }
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const int d = tid + j * 256;
            const float x0 = v0[j], x1 = v1[j];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float qv = __ldg(qb + (size_t)q * 2304 + d);
                dt[q][0] += x0 * qv;
                dt[q][1] += x1 * qv;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float b0 = dt[q][0], b1 = dt[q][1];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                b0 += cc_shfl_xor(b0, off);
                b1 += cc_shfl_xor(b1, off);
            }
            if (ln == 0) { pdt[q][wp][0] = b0; pdt[q][wp][1] = b1; }
        }
        __syncthreads();
        if (wp < 4 && ln == 0) {
            float b0 = 0.f, b1 = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) { b0 += pdt[wp][g][0]; b1 += pdt[wp][g][1]; }
            float s0 = (b0 * rr0) * scale, s1 = (b1 * rr1) * scale;
            const float m = s1 > s0 ? s1 : s0;
            s0 = expf(s0 - m);
            s1 = expf(s1 - m);
            const float sm = s0 + s1;
            s_sc[wp][0] = s0 / sm;
            s_sc[wp][1] = s1 / sm;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float s0 = s_sc[q][0], s1 = s_sc[q][1];
            float nacc = 0.f;
#pragma unroll
            for (int j = 0; j < 9; j++) {
                const float mv = __fmaf_rn(s1, vr1_j[j], __fmaf_rn(s0, vr0_j[j], 0.f));
                nacc += mv * mv;
            }
            red[q][tid] = nacc;
        }
        __syncthreads();
        if (wp < 4) {
            const float *rq = red[wp];
            const float a0 = rq[ln]      + rq[ln + 128];
            const float a1 = rq[ln + 64] + rq[ln + 192];
            const float a2 = rq[ln + 32] + rq[ln + 160];
            const float a3 = rq[ln + 96] + rq[ln + 224];
            float v = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += cc_shfl_xor(v, off);
            if (ln == 0) {
                const size_t idx = (size_t)(l_idx * 4 + wp) * S + s;
                sc_tab[idx] = make_float2(s_sc[wp][0], s_sc[wp][1]);
                r_msg_tab[idx] = 1.f / sqrtf(v / 2304.f + norm_eps);
            }
        }
        if (l_idx + 1 < n_layers) __syncthreads();
    }
    if constexpr (SWAP_XPRE) {
        __syncthreads();
        if ((((uintptr_t)xpb & 127u) == 0) && tid < 72) ink2_discard_128b(xpb + tid * 32);
    }
}

__global__ static void __launch_bounds__(256)
ccg_ink2_loop_prep_pf_k(float *__restrict__ x, const float *__restrict__ xpre, const float *__restrict__ blk,
                        const float *__restrict__ prm, float *__restrict__ vr_buf, float *__restrict__ meta_buf,
                        int S, int maxb, int blk_slot, int n_layers, int lq_off,
                        float mix_eps, float scale, float norm_eps) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float pms[8][2], pdt[4][8][2], red[4][256];
    float *xb = x + (size_t)s * 2304;
    const float *xpb = xpre + (size_t)s * 2304;
    const float *bb = blk + ((size_t)s * maxb + blk_slot) * 2304;
    float v0[9], v1[9];
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        v0[j] = bb[d];
        v1[j] = xb[d];
        xb[d] = xpb[d];
    }
    float ms0 = 0.f, ms1 = 0.f;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        ms0 += v0[j] * v0[j];
        ms1 += v1[j] * v1[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ms0 += cc_shfl_xor(ms0, off);
        ms1 += cc_shfl_xor(ms1, off);
    }
    if (ln == 0) { pms[wp][0] = ms0; pms[wp][1] = ms1; }
    __syncthreads();
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int g = 0; g < 8; g++) { a0 += pms[g][0]; a1 += pms[g][1]; }
    const float rr0 = 1.f / sqrtf(a0 / 2304.f + mix_eps);
    const float rr1 = 1.f / sqrtf(a1 / 2304.f + mix_eps);
    float vr0_j[9], vr1_j[9];
    float *vr0_out = vr_buf + (size_t)s * 2304;
    float *vr1_out = vr_buf + (size_t)(S + s) * 2304;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int d = tid + j * 256;
        vr0_j[j] = __fmul_rn(v0[j], rr0);
        vr1_j[j] = __fmul_rn(v1[j], rr1);
        vr0_out[d] = vr0_j[j];
        vr1_out[d] = vr1_j[j];
    }
    float2 *sc_tab = reinterpret_cast<float2 *>(meta_buf);
    float *r_msg_tab = meta_buf + (size_t)8 * n_layers * S;
    for (int l_idx = 0; l_idx < n_layers; l_idx++) {
        const float *qb = prm + lq_off + (size_t)l_idx * 4 * 2304;
        float dt[4][2];
#pragma unroll
        for (int q = 0; q < 4; q++) { dt[q][0] = 0.f; dt[q][1] = 0.f; }
#pragma unroll
        for (int j = 0; j < 9; j++) {
            const int d = tid + j * 256;
            const float x0 = v0[j], x1 = v1[j];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float qv = qb[(size_t)q * 2304 + d];
                dt[q][0] += x0 * qv;
                dt[q][1] += x1 * qv;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float b0 = dt[q][0], b1 = dt[q][1];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                b0 += cc_shfl_xor(b0, off);
                b1 += cc_shfl_xor(b1, off);
            }
            if (ln == 0) { pdt[q][wp][0] = b0; pdt[q][wp][1] = b1; }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float b0 = 0.f, b1 = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) { b0 += pdt[q][g][0]; b1 += pdt[q][g][1]; }
            float s0 = (b0 * rr0) * scale, s1 = (b1 * rr1) * scale;
            const float m = s1 > s0 ? s1 : s0;
            s0 = expf(s0 - m);
            s1 = expf(s1 - m);
            const float sm = s0 + s1;
            s0 /= sm;
            s1 /= sm;
            float nacc = 0.f;
#pragma unroll
            for (int j = 0; j < 9; j++) {
                const float mv = __fmaf_rn(s1, vr1_j[j], __fmaf_rn(s0, vr0_j[j], 0.f));
                nacc += mv * mv;
            }
            const float nsum = cc_norm_reduce(red[q], nacc, tid);
            if (tid == 0) {
                const size_t idx = (size_t)(l_idx * 4 + q) * S + s;
                sc_tab[idx] = make_float2(s0, s1);
                r_msg_tab[idx] = 1.f / sqrtf(nsum / 2304.f + norm_eps);
            }
        }
        __syncthreads();
    }
}
#endif

static int cc_ink2_mix_rms(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, CcBuf *r_out, int r_off,
                           const CcInk2Mix *pm, float norm_eps) {
    CcCtx *c = live();
    if (!c || !pm || !x || !blk || !prm || !y || !r_out || r_off < 0 || pm->S < 0 || pm->S > 65535 ||
        pm->D != 2304 || pm->nb < 1 || pm->nb > 4 || y == x || y == blk ||
        (size_t)(r_off + pm->S) * sizeof(float) > r_out->bytes) return 0;
    if (pm->S == 0) return 1;
    cc_ink2_mix_2304_go<false, false, true>(c, pm->S, 1, pm->nb, fp(x), fp(blk), fp(prm),
                                            fpw(y), nullptr, nullptr, nullptr, nullptr,
                                            pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_off, pm->y_row,
                                            pm->eps, pm->scale, 0, 0, 0, norm_eps, 1.f, fpw(r_out) + r_off);
    return launched(c, "ink2 mix rms");
}

static int cc_ink2_mix_multi_rms(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y0, CcBuf *y1, CcBuf *y2,
                                 CcBuf *r_out, int r_off, const CcInk2MixMulti *pm, float norm_eps) {
    CcCtx *c = live();
    if (!c || !pm || !x || !blk || !prm || !y0 || !y1 || !y2 || !r_out || r_off < 0 ||
        pm->S < 0 || pm->S > 65535 || pm->D != 2304 || pm->nq != 3 || pm->nb < 1 || pm->nb > 4 ||
        y0 == x || y1 == x || y2 == x || y0 == blk || y1 == blk || y2 == blk ||
        (size_t)(r_off + 3 * pm->S) * sizeof(float) > r_out->bytes) return 0;
    if (pm->S == 0) return 1;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (ink2_prefill_norm_fuse_on() && !ink2_gq_exact()) {
        const int evict_blk = (pm->S >= 1024) ? 1 : 0;
        #define CC_MM3R_V2(NB_) coli_launch((ccg_ink2_mix_multi3_norm_evict_k<NB_, true>), (unsigned)pm->S, 256, 0, c->stream, \
            fp(x), fp(blk), fp(prm), fpw(y0), fpw(y1), fpw(y2), \
            (__half *)nullptr, (__half *)nullptr, (__half *)nullptr, 0, fpw(r_out) + r_off, pm->S, evict_blk, \
            pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_row, \
            pm->eps, pm->scale, 0, 0, 0, norm_eps)
        if (pm->nb == 1) CC_MM3R_V2(1);
        else if (pm->nb == 2) CC_MM3R_V2(2);
        else if (pm->nb == 3) CC_MM3R_V2(3);
        else CC_MM3R_V2(4);
        #undef CC_MM3R_V2
        return launched(c, "ink2 mix multi3 rms evict");
    }
#endif
    #define CC_MM3R(NB_) coli_launch(ccg_ink2_mix_multi3_norm_k<NB_, true>, (unsigned)pm->S, 256, 0, c->stream, \
        fp(x), fp(blk), fp(prm), fpw(y0), fpw(y1), fpw(y2), \
        (__half *)nullptr, (__half *)nullptr, (__half *)nullptr, 0, fpw(r_out) + r_off, pm->S, \
        pm->x_off, pm->x_row, pm->b_off, pm->b_row, pm->w_off, pm->y_row, \
        pm->eps, pm->scale, 0, 0, 0, norm_eps)
    if (pm->nb == 1) CC_MM3R(1);
    else if (pm->nb == 2) CC_MM3R(2);
    else if (pm->nb == 3) CC_MM3R(3);
    else CC_MM3R(4);
    #undef CC_MM3R
    return launched(c, "ink2 mix multi3 rms");
}

static int cc_ink2_loop_prep_pf(CcBuf *x, CcBuf *xpre, CcBuf *blk, CcBuf *prm, CcBuf *vr_buf, CcBuf *meta_buf,
                                int S, int maxb, int blk_slot, int n_layers, int lq_off,
                                float mix_eps, float scale, float norm_eps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    const bool swap_xpre = (blk_slot & 512) != 0;
    blk_slot &= 511;
    if (!c || !x || !xpre || !blk || !prm || !vr_buf || !meta_buf || S < 0 || S > 65535 ||
        maxb < 1 || blk_slot < 0 || blk_slot >= maxb || n_layers < 1 || n_layers > 32 || lq_off < 0) return 0;
    if (S == 0) return 1;
    if ((size_t)S * 2304 * 4 > x->bytes || (size_t)S * 2304 * 4 > xpre->bytes ||
        (size_t)S * maxb * 2304 * 4 > blk->bytes ||
        (size_t)(lq_off + n_layers * 4 * 2304) * 4 > prm->bytes ||
        (size_t)2 * S * 2304 * 4 > vr_buf->bytes ||
        (size_t)12 * n_layers * S * 4 > meta_buf->bytes) return 0;
    if (ink2_prefill_norm_fuse_on() && !ink2_gq_exact()) {
        if (swap_xpre)
            coli_launch(ccg_ink2_loop_prep_pf_4w_k<true>, (unsigned)S, 256, 0, c->stream,
                        fpw(x), fp(xpre), fp(blk), fp(prm), fpw(vr_buf), fpw(meta_buf),
                        S, maxb, blk_slot, n_layers, lq_off, mix_eps, scale, norm_eps);
        else
            coli_launch(ccg_ink2_loop_prep_pf_4w_k<false>, (unsigned)S, 256, 0, c->stream,
                        fpw(x), fp(xpre), fp(blk), fp(prm), fpw(vr_buf), fpw(meta_buf),
                        S, maxb, blk_slot, n_layers, lq_off, mix_eps, scale, norm_eps);
        return launched(c, "ink2 loop prep pf 4w");
    }
    if (swap_xpre) return 0;
    coli_launch(ccg_ink2_loop_prep_pf_k, (unsigned)S, 256, 0, c->stream,
                fpw(x), fp(xpre), fp(blk), fp(prm), fpw(vr_buf), fpw(meta_buf),
                S, maxb, blk_slot, n_layers, lq_off, mix_eps, scale, norm_eps);
    return launched(c, "ink2 loop prep pf");
#else
    (void)x; (void)xpre; (void)blk; (void)prm; (void)vr_buf; (void)meta_buf;
    (void)S; (void)maxb; (void)blk_slot; (void)n_layers; (void)lq_off;
    (void)mix_eps; (void)scale; (void)norm_eps;
    return 0;
#endif
}
