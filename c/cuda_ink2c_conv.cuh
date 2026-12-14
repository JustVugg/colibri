/* cuda_ink2c_conv.cuh -- Inkling-2's convolutions, included by cuda_inkc.cuh after the embedding: the short
 * convolutions with their rings, the K/V scatter into the cache, the qkrv preparation (clips and norms), a decode
 * row's K/V convolution with q, k, r and v in one launch, the prompt's convolutions in one launch each, and the
 * K/V preparation written straight into the FP16 rings. */

/* ---- the short convolutions, the K/V scatter, the qkrv preparation ------------------------------- */

static inline int cc_ink2_kv_cap_mask(int pb, int S, int cap) {
    if (!ink2_prefill_gemm_tiles_on() || cap < 1) return -1;
    if ((cap & (cap - 1)) == 0) return cap - 1;
    return (pb >= 0 && S >= 0 && (long)pb + (long)S <= (long)cap) ? -2 : -1;
}

/* Fused short convolution (+ div by fc + optional ADD [post=1] or BLK copy [post=2]):
 *   - ccg_sconv_fused_k: S <= 8 or in-place (x == y), serial over S with ring update in-kernel
 *   - ccg_sconv_pf_k + ccg_sconv_pf_ring_k: S > 8 and out-of-place (x != y), parallel over (C, S/8) */
__global__ static void __launch_bounds__(64)
ccg_sconv_fused_k(const float *x, const float *__restrict__ w, float *__restrict__ ring,
                  float *y, const float *res, float *__restrict__ blk, CcSconvFused p) {
    COLI_PDL_WAIT();
    const long c = (long)(blockIdx.x + blockIdx.y * gridDim.x) * 64 + threadIdx.x;
    if (c >= p.C) return;
    const int nh = p.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const float *wc = w + p.w_off + c * p.CK;
    const float wl = wc[p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        const float cur = x[p.x_off + (long)s * p.x_row + c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        const float val = (acc + cur) / p.fc;
        const long yi = p.y_off + (long)s * p.y_row + c;
        if (p.post == 1) y[yi] = res[p.res_off + (long)s * p.res_row + c] + val;
        else if (p.post == 2) {
            const float rv = res[p.res_off + (long)s * p.res_row + c];
            y[yi] = val;
            blk[p.blk_off + (long)s * p.blk_row + c] = rv;
        } else y[yi] = val;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

__global__ static void __launch_bounds__(256)
ccg_sconv_pf_k(const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ ring,
               float *y, const float *res, float *__restrict__ blk, CcSconvFused p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    const int s0 = (int)blockIdx.y * 8;
    if (c >= p.C || s0 >= p.S) return;
    const int nh = p.CK - 1, s_end = min(p.S, s0 + 8);
    float wc[9], hist[8];
#pragma unroll
    for (int k = 0; k < 9; k++) wc[k] = k < p.CK ? w[p.w_off + c * p.CK + k] : 0.f;
    const float wl = wc[nh];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k < nh) {
            const int t = s0 - nh + k;
            hist[k] = t < 0 ? ring[p.ring_off + c * nh + (nh + t)] : x[p.x_off + (long)t * p.x_row + c];
        } else hist[k] = 0.f;
    }
    for (int s = s0; s < s_end; s++) {
        const float cur = x[p.x_off + (long)s * p.x_row + c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        const float val = (acc + cur) / p.fc;
        const long yi = p.y_off + (long)s * p.y_row + c;
        if (p.post == 1) y[yi] = res[p.res_off + (long)s * p.res_row + c] + val;
        else if (p.post == 2) {
            const float rv = res[p.res_off + (long)s * p.res_row + c];
            y[yi] = val;
            blk[p.blk_off + (long)s * p.blk_row + c] = rv;
        } else y[yi] = val;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
}

__global__ static void __launch_bounds__(256)
ccg_sconv_pf_ring_k(const float *__restrict__ x, float *__restrict__ ring, int S, int C, int CK,
                    int x_off, int x_row, int ring_off) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    const int nh = CK - 1;
    if (c >= C || nh <= 0) return;
    float nv[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k < nh) {
            const int t = S - nh + k;
            nv[k] = t < 0 ? ring[ring_off + c * nh + (nh + t)] : x[x_off + (long)t * x_row + c];
        }
    }
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[ring_off + c * nh + k] = nv[k];
}

/* Out-of-place parallel-S dynamic short convolution (global layers prefill, S > 8) */
__global__ static void __launch_bounds__(256)
ccg_ink2_dconv_pf_k(const float *__restrict__ x, const float *__restrict__ dyn, const float *__restrict__ st,
                    const float *__restrict__ ring, float *__restrict__ y, CcInk2Dconv p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    const int s0 = (int)blockIdx.y * 8;
    if (c >= p.C || s0 >= p.S) return;
    const int K = p.K, nh = K - 1, h = (int)(c / p.hd), s_end = min(p.S, s0 + 8);
    float sw[9], hist[8];
#pragma unroll
    for (int lag = 0; lag < 9; lag++) sw[lag] = lag < K ? st[p.st_off + (long)lag * p.C + c] : 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k < nh) {
            const int t = s0 - nh + k;
            hist[k] = t < 0 ? ring[p.ring_off + c * nh + (nh + t)] : x[p.x_off + (long)t * p.x_row + c];
        } else hist[k] = 0.f;
    }
    for (int s = s0; s < s_end; s++) {
        const long xi = p.x_off + (long)s * p.x_row + c;
        const float cur = x[xi];
        const float *dw = dyn + p.d_off + (long)s * p.d_row + h * K;
        float acc = cur * (sw[0] + dw[0]);
#pragma unroll
        for (int lag = 1; lag < 9; lag++) if (lag < K) acc += hist[nh - lag] * (sw[lag] + dw[lag]);
        y[xi] = (acc + cur) / p.fc;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
}

/* Coalesced K+V scatter into ring cache (hd == 128, 1 warp = 32 x 4 elems = 128 floats or halves) */
template <typename KT = float>
__global__ static void __launch_bounds__(32)
ccg_ink2_kv_scatter_k(KT *__restrict__ kc, KT *__restrict__ vc, const float *__restrict__ kvs,
                      CcInk2KvScatter p, int s0, const int *pos_dev) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, s = s0 + (int)blockIdx.y, ln = (int)threadIdx.x;
    const int pb = pos_dev ? *pos_dev : p.pb;
    const size_t dst = ((size_t)h * p.cap + (size_t)(pb + s) % p.cap) * 128;
    const size_t src = (size_t)s * p.kv_row + (size_t)h * 128;
    if constexpr (sizeof(KT) == 4) {
        reinterpret_cast<uint4 *>(kc + dst)[ln] = reinterpret_cast<const uint4 *>(kvs + p.ks_off + src)[ln];
        reinterpret_cast<uint4 *>(vc + dst)[ln] = reinterpret_cast<const uint4 *>(kvs + p.vs_off + src)[ln];
    } else {
        const float4 fk = reinterpret_cast<const float4 *>(kvs + p.ks_off + src)[ln];
        const float4 fv = reinterpret_cast<const float4 *>(kvs + p.vs_off + src)[ln];
        const __half2 hk0 = __float22half2_rn(make_float2(fk.x, fk.y)), hk1 = __float22half2_rn(make_float2(fk.z, fk.w));
        const __half2 hv0 = __float22half2_rn(make_float2(fv.x, fv.y)), hv1 = __float22half2_rn(make_float2(fv.z, fv.w));
        reinterpret_cast<uint2 *>(kc + dst)[ln] = make_uint2(*reinterpret_cast<const unsigned *>(&hk0),
                                                             *reinterpret_cast<const unsigned *>(&hk1));
        reinterpret_cast<uint2 *>(vc + dst)[ln] = make_uint2(*reinterpret_cast<const unsigned *>(&hv0),
                                                             *reinterpret_cast<const unsigned *>(&hv1));
    }
}

/* a decode step's ccg_ink2_kv_scatter_k<__half> in the launch of the ccg_sconv_fused_k that follows the
 * attention (one row): CTAs [0, nsc) the sconv body, CTA nsc + h head h's scatter (lanes 0-31 as the scatter's warp).
 * The scatter still runs after the attention and the O projection, the next launch on the stream. */
__global__ static void __launch_bounds__(64)
ccg_sconv_fused_kvs_k(const float *x, const float *__restrict__ w, float *__restrict__ ring,
                      float *y, const float *res, float *__restrict__ blk, CcSconvFused p,
                      __half *__restrict__ kc, __half *__restrict__ vc, const float *__restrict__ kvs,
                      CcInk2KvScatter q, const int *pos_dev, int nsc) {
    COLI_PDL_WAIT();
    if ((int)blockIdx.x >= nsc) {
        const int h = (int)blockIdx.x - nsc, ln = (int)threadIdx.x;
        if (ln >= 32) return;
        const int pb = pos_dev ? *pos_dev : q.pb;
        const size_t dst = ((size_t)h * q.cap + (size_t)pb % q.cap) * 128;
        const size_t src = (size_t)h * 128;
        const float4 fk = reinterpret_cast<const float4 *>(kvs + q.ks_off + src)[ln];
        const __half2 hk0 = __float22half2_rn(make_float2(fk.x, fk.y)), hk1 = __float22half2_rn(make_float2(fk.z, fk.w));
        reinterpret_cast<uint2 *>(kc + dst)[ln] = make_uint2(*reinterpret_cast<const unsigned *>(&hk0),
                                                             *reinterpret_cast<const unsigned *>(&hk1));
        const float4 fv = reinterpret_cast<const float4 *>(kvs + q.vs_off + src)[ln];
        const __half2 hv0 = __float22half2_rn(make_float2(fv.x, fv.y)), hv1 = __float22half2_rn(make_float2(fv.z, fv.w));
        reinterpret_cast<uint2 *>(vc + dst)[ln] = make_uint2(*reinterpret_cast<const unsigned *>(&hv0),
                                                             *reinterpret_cast<const unsigned *>(&hv1));
        return;
    }
    const long c = (long)blockIdx.x * 64 + threadIdx.x;
    if (c >= p.C) return;
    const int nh = p.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const float *wc = w + p.w_off + c * p.CK;
    const float wl = wc[p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        const float cur = x[p.x_off + (long)s * p.x_row + c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        const float val = (acc + cur) / p.fc;
        const long yi = p.y_off + (long)s * p.y_row + c;
        if (p.post == 1) y[yi] = res[p.res_off + (long)s * p.res_row + c] + val;
        else if (p.post == 2) {
            const float rv = res[p.res_off + (long)s * p.res_row + c];
            y[yi] = val;
            blk[p.blk_off + (long)s * p.blk_row + c] = rv;
        } else y[yi] = val;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

/* Fused Q_clip (hd=128) + K_clip (hd=128) + V_norm (hd=128) + R_clip (dr=16) in 1 launch:
 * 2 heads/block (3 barriers, 1 DRAM read) for Q/K/V, 16 heads/block (0 SMEM, 0 barriers) for R. */
__global__ static void __launch_bounds__(256)
ccg_ink2_qkrv_prep_k(float *__restrict__ q, float *__restrict__ r, float *__restrict__ kvs,
                     const float *__restrict__ prm, CcInk2QkrvPrep p, int bQ, int bK, int bV) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (b >= bQ + bK + bV) {
        /* R_clip: 16 segments of dr == 16 per 256-thread block, 0 SMEM, 0 block barriers */
        const int seg = (b - bQ - bK - bV) * 16 + (tid >> 4), i = tid & 15;
        const int tot = p.S * p.H;
        float a = 0.f, ss = 0.f;
        float *vp = nullptr;
        if (seg < tot) {
            const int s = seg / p.H, h = seg - s * p.H;
            vp = r + p.r_off + (long)s * p.r_row + (long)h * 16;
            a = vp[i] * prm[p.rc_off + (long)h * 16 + i];
            ss = a * a;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += ccg_shfl_down16(ss, off);
        ss = ccg_shfl_src16(ss, 0);
        if (seg < tot) {
            const float f = p.rel_thr / (sqrtf(ss) + 1e-6f);
            vp[i] = f < 1.f ? a * f : a;
        }
        return;
    }
    __shared__ float red[2][128];
    const int half = tid >> 7, i = tid & 127;
    float a = 0.f;
    float *vp = nullptr;
    int kind = 0, seg = 0, tot = 0;
    if (b < bQ) {
        kind = 0; seg = b * 2 + half; tot = p.S * p.H;
        if (seg < tot) {
            const int s = seg / p.H, h = seg - s * p.H;
            vp = q + p.q_off + (long)s * p.q_row + (long)h * 128;
            a = vp[i] * prm[p.qc_off + (long)h * 128 + i];
        }
    } else if (b < bQ + bK) {
        kind = 1; seg = (b - bQ) * 2 + half; tot = p.S * p.KV;
        if (seg < tot) {
            const int s = seg / p.KV, h = seg - s * p.KV;
            vp = kvs + p.k_off + (long)s * p.kv_row + (long)h * 128;
            a = vp[i];
        }
    } else {
        kind = 2; seg = (b - bQ - bK) * 2 + half; tot = p.S * p.KV;
        if (seg < tot) {
            const int s = seg / p.KV, h = seg - s * p.KV;
            vp = kvs + p.v_off + (long)s * p.kv_row + (long)h * 128;
            a = vp[i];
        }
    }
    red[half][i] = a * a;
    __syncthreads();
    if (i < 64) red[half][i] += red[half][i + 64];
    __syncthreads();
    if (i < 32) {
        float v = red[half][i] + red[half][i + 32];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
        if (i == 0) red[half][0] = v;
    }
    __syncthreads();
    if (seg < tot) {
        const float sum = red[half][0];
        if (kind == 2) {
            const float inv = 1.f / sqrtf(sum / (float)p.hd + p.eps);
            vp[i] = a * inv;
        } else {
            const float f = p.qk_thr / (sqrtf(sum) + 1e-6f);
            vp[i] = f < 1.f ? a * f : a;
        }
    }
}

static int cc_ink2_sconv_fused(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !w || !ring || !y || p->S < 0 || p->C < 1 || p->CK < 1 || p->CK > 9) return 0;
    if ((p->post == 1 && !res) || (p->post == 2 && (!res || !blk))) return 0;
    if (p->S == 0) return 1;
    if (p->S > 8 && x != y) {
        dim3 g((unsigned)((p->C + 255) / 256), (unsigned)((p->S + 7) / 8));
        coli_launch(ccg_sconv_pf_k, g, 256, 0, c->stream, fp(x), fp(w), fp(ring), fpw(y),
                    res ? fp(res) : nullptr, blk ? fpw(blk) : nullptr, *p);
        if (p->CK > 1) {
            coli_launch(ccg_sconv_pf_ring_k, (unsigned)((p->C + 255) / 256), 256, 0, c->stream,
                        fp(x), fpw(ring), p->S, p->C, p->CK, p->x_off, p->x_row, p->ring_off);
        }
        return launched(c, "ink2 sconv pf");
    }
    dim3 g; cg_grid(((long)p->C + 63) / 64, &g);
    coli_launch(ccg_sconv_fused_k, g, 64, 0, c->stream, fp(x), fp(w), fpw(ring), fpw(y),
                res ? fp(res) : nullptr, blk ? fpw(blk) : nullptr, *p);
    return launched(c, "ink2 sconv fused");
}
static int cc_ink2_dconv_pf(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *ring, CcBuf *y, const CcInk2Dconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !dyn || !st || !ring || !y || x == y || p->S < 0 || p->C < 1 || p->K < 1 || p->K > 9 || p->hd < 1 || p->C % p->hd) return 0;
    if (p->S == 0) return 1;
    dim3 g((unsigned)((p->C + 255) / 256), (unsigned)((p->S + 7) / 8));
    coli_launch(ccg_ink2_dconv_pf_k, g, 256, 0, c->stream, fp(x), fp(dyn), fp(st), fp(ring), fpw(y), *p);
    if (p->K > 1) {
        coli_launch(ccg_sconv_pf_ring_k, (unsigned)((p->C + 255) / 256), 256, 0, c->stream,
                    fp(x), fpw(ring), p->S, p->C, p->K, p->x_off, p->x_row, p->ring_off);
    }
    return launched(c, "ink2 dconv pf");
}
static int cc_ink2_kv_scatter(CcBuf *kc, CcBuf *vc, CcBuf *kvs, const CcInk2KvScatter *p) {
    CcCtx *c = live();
    if (!c || !p || !kc || !vc || !kvs || p->S < 0 || p->KV < 1 || p->hd != 128 || p->cap < 1 ||
        ((p->ks_off | p->vs_off | p->kv_row) & 3)) return 0;
    if (p->S == 0) return 1;
    const int s0 = p->S > p->cap ? p->S - p->cap : 0, m = p->S - s0;
    if (g_cc_rel16)
        coli_launch(ccg_ink2_kv_scatter_k<__half>, dim3((unsigned)p->KV, (unsigned)m), 32, 0, c->stream,
                    (__half *)fpw(kc), (__half *)fpw(vc), fp(kvs), *p, s0, c->ink2_graph_pos);
    else
        coli_launch(ccg_ink2_kv_scatter_k<float>, dim3((unsigned)p->KV, (unsigned)m), 32, 0, c->stream,
                    fpw(kc), fpw(vc), fp(kvs), *p, s0, c->ink2_graph_pos);
    return launched(c, "ink2 kv scatter");
}
/* cc_ink2_sconv_fused (one row) with the pending cc_ink2_kv_scatter (one row, fp16 cache) in its launch;
 * -1 when either would have launched something else (nothing launched) */
static int cc_ink2_sconv_fused_kvs(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *y, CcBuf *res, CcBuf *blk, const CcSconvFused *p,
                                   CcBuf *kc, CcBuf *vc, CcBuf *kvs, const CcInk2KvScatter *q) {
    CcCtx *c = live();
    if (!c || !p || !q || !x || !w || !ring || !y || !kc || !vc || !kvs || !g_cc_rel16) return -1;
    if (p->S != 1 || p->C < 1 || p->CK < 1 || p->CK > 9 || (p->post == 1 && !res) || (p->post == 2 && (!res || !blk))) return -1;
    if (q->S != 1 || q->KV < 1 || q->hd != 128 || q->cap < 1 || ((q->ks_off | q->vs_off | q->kv_row) & 3)) return -1;
    const long nsc = ((long)p->C + 63) / 64;
    if (nsc + q->KV > 65535) return -1;
    coli_launch(ccg_sconv_fused_kvs_k, (unsigned)(nsc + q->KV), 64, 0, c->stream, fp(x), fp(w), fpw(ring), fpw(y),
                res ? fp(res) : nullptr, blk ? fpw(blk) : nullptr, *p, (__half *)fpw(kc), (__half *)fpw(vc), fp(kvs), *q,
                c->ink2_graph_pos, (int)nsc);
    return launched(c, "ink2 sconv fused + kv scatter");
}

static int cc_ink2_qkrv_prep(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *prm, const CcInk2QkrvPrep *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !r || !kvs || !prm || p->S < 0 || p->H < 1 || p->KV < 1 || p->hd != 128 || p->dr != 16) return 0;
    if (p->S == 0) return 1;
    const int bQ = (p->S * p->H + 1) / 2, bK = (p->S * p->KV + 1) / 2, bV = bK, bR = (p->S * p->H + 15) / 16;
    coli_launch(ccg_ink2_qkrv_prep_k, (unsigned)(bQ + bK + bV + bR), 256, 0, c->stream,
                fpw(q), fpw(r), fpw(kvs), fp(prm), *p, bQ, bK, bV);
    return launched(c, "ink2 qkrv prep");
}

/* ---- a decode row's K/V convolution with q, k, r and v ------------------------------------------- */

/* Inkling-2 Mini decode: clip Q and R, convolve and normalize the two K/V banks. */
template <bool IS_DCONV, int FIXED_CK = 0>
__global__ static void __launch_bounds__(128, 6)
ccg_ink2_kv_conv_qkrv_s1_k(float *__restrict__ q, float *__restrict__ r, float *__restrict__ kvs,
                           const float *__restrict__ dyn, const float *__restrict__ prm, float *__restrict__ ring,
                           CcInk2KvConvQkrvS1 p, int fi) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int bQ = p.H, bK = p.KV, bV = p.KV;
    if (b >= bQ + bK + bV) {
        // R_clip: 8 heads of dr=16 per 128-thread block, 0 SMEM, 0 block barriers
        const int h = (b - bQ - bK - bV) * 8 + (tid >> 4), i = tid & 15;
        float a = 0.f, ss = 0.f; float *vp = nullptr;
        if (h < p.H) {
            vp = r + p.r_off + (long)h * 16;
            a = vp[i] * prm[p.rc_off + (long)h * 16 + i];
            ss = a * a;
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += ccg_shfl_down16(ss, off);
        ss = ccg_shfl_src16(ss, 0);
        if (h < p.H) {
            const float f = p.rel_thr / (sqrtf(ss) + 1e-6f);
            vp[i] = f < 1.f ? a * f : a;
        }
        return;
    }
    __shared__ float red[128];
    float a = 0.f;
    float *vp = nullptr;
    int kind = 0;
    if (b < bQ) {
        kind = 0;
        vp = q + p.q_off + (long)b * 128;
        a = vp[tid] * prm[p.qc_off + (long)b * 128 + tid];
    } else {
        const bool is_v = (b >= bQ + bK);
        kind = is_v ? 2 : 1;
        const int h = is_v ? (b - bQ - bK) : (b - bQ);
        const long c = (long)h * 128 + tid;
        const int C = p.KV * 128;
        const int CK = FIXED_CK ? FIXED_CK : p.CK, nh = CK - 1;
        const int ring_off = is_v ? p.rv_off : p.rk_off;
        const int cw_off = is_v ? p.cw1_off : p.cw0_off;
        vp = kvs + (is_v ? p.v_off : p.k_off) + (long)h * 128;
        const float cur = vp[tid];
        float hist[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[ring_off + c * nh + k] : 0.f;
        float acc;
        if constexpr (!IS_DCONV) {
            const float *wc = prm + cw_off + c * CK;
            const float wl = wc[CK - 1];
            acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
            acc += wl * cur;
        } else {
            const float *dw = dyn + (is_v ? p.dyn_v_off : p.dyn_k_off) + h * CK;
            acc = cur * (prm[cw_off + c] + dw[0]);
            #pragma unroll
            for (int lag = 1; lag < 9; lag++) if (lag < CK) acc += hist[nh - lag] * (prm[cw_off + (long)lag * C + c] + dw[lag]);
        }
        a = (acc + cur) / p.fc;
        #pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) ring[ring_off + c * nh + k] = hist[k];
    }
    red[tid] = a * a;
    __syncthreads();
    if (tid < 64) red[tid] += red[tid + 64];
    __syncthreads();
    if (tid < 32) {
        float v = red[tid] + red[tid + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float sum = red[0];
    float out_v;
    if (kind == 2) {
        const float inv = 1.f / sqrtf(sum / 128.f + p.eps);
        out_v = a * inv;
    } else {
        const float f = p.qk_thr / (sqrtf(sum) + 1e-6f);
        out_v = f < 1.f ? a * f : a;
    }
#ifdef COLI_INK2_TEST_B1_FAULT
    if (fi && b == bQ && tid == 7) out_v = __uint_as_float(__float_as_uint(out_v) ^ 1u);
#endif
    vp[tid] = out_v;
}

/* the conv kernel above with the sink rows in more CTAs */
template <bool IS_DCONV, int FIXED_CK, class W>
__global__ static void __launch_bounds__(128, 6)
ccg_ink2_kv_conv_qkrv_sink_s1_k(float *__restrict__ q, float *__restrict__ r, float *__restrict__ kvs,
                           const float *__restrict__ dyn, const float *__restrict__ prm, float *__restrict__ ring,
                           CcInk2KvConvQkrvS1 p, int fi,
                           const float *__restrict__ sx, const W *__restrict__ sw, float *__restrict__ sy, int nconv) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int bQ = p.H, bK = p.KV, bV = p.KV;
    if (b >= nconv) {
        /* sink row b - nconv, f32_gemv_ink2_k<2304, W>'s 256 lanes as two a thread (lanes tid and
         * tid + 128), each lane's 9 fmaf and the 256-leaf tree as there */
        __shared__ float sp[256];
        const int o = b - nconv;
        const W *wr = sw + (size_t)o * 2304;
        float a0[9], b0[9], a1[9], b1[9], s_lo = 0.f, s_hi = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; k++) { a0[k] = sx[tid + k * 256]; b0[k] = ink2_gate_weight(wr[tid + k * 256]); }
        #pragma unroll
        for (int k = 0; k < 9; k++) { a1[k] = sx[tid + 128 + k * 256]; b1[k] = ink2_gate_weight(wr[tid + 128 + k * 256]); }
        #pragma unroll
        for (int k = 0; k < 9; k++) s_lo = fmaf(a0[k], b0[k], s_lo);
        #pragma unroll
        for (int k = 0; k < 9; k++) s_hi = fmaf(a1[k], b1[k], s_hi);
        if (tid >= 32) sp[tid] = s_lo;
        sp[tid + 128] = s_hi;
        __syncthreads();
        if (tid < 32) {
            const float s0 = (s_lo + sp[tid + 128]) + (sp[tid + 64] + sp[tid + 192]);
            const float s1 = (sp[tid + 32] + sp[tid + 160]) + (sp[tid + 96] + sp[tid + 224]);
            float sum = s0 + s1;
            #pragma unroll
            for (int n = 16; n; n >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, n);
            if (!tid) sy[o] = sum;
        }
        return;
    }
    if (b >= bQ + bK + bV) {
        // R_clip: 8 heads of dr=16 per 128-thread block, 0 SMEM, 0 block barriers
        const int h = (b - bQ - bK - bV) * 8 + (tid >> 4), i = tid & 15;
        float a = 0.f, ss = 0.f; float *vp = nullptr;
        if (h < p.H) {
            vp = r + p.r_off + (long)h * 16;
            a = vp[i] * prm[p.rc_off + (long)h * 16 + i];
            ss = a * a;
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += ccg_shfl_down16(ss, off);
        ss = ccg_shfl_src16(ss, 0);
        if (h < p.H) {
            const float f = p.rel_thr / (sqrtf(ss) + 1e-6f);
            vp[i] = f < 1.f ? a * f : a;
        }
        return;
    }
    __shared__ float red[128];
    float a = 0.f;
    float *vp = nullptr;
    int kind = 0;
    if (b < bQ) {
        kind = 0;
        vp = q + p.q_off + (long)b * 128;
        a = vp[tid] * prm[p.qc_off + (long)b * 128 + tid];
    } else {
        const bool is_v = (b >= bQ + bK);
        kind = is_v ? 2 : 1;
        const int h = is_v ? (b - bQ - bK) : (b - bQ);
        const long c = (long)h * 128 + tid;
        const int C = p.KV * 128;
        const int CK = FIXED_CK ? FIXED_CK : p.CK, nh = CK - 1;
        const int ring_off = is_v ? p.rv_off : p.rk_off;
        const int cw_off = is_v ? p.cw1_off : p.cw0_off;
        vp = kvs + (is_v ? p.v_off : p.k_off) + (long)h * 128;
        const float cur = vp[tid];
        float hist[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[ring_off + c * nh + k] : 0.f;
        float acc;
        if constexpr (!IS_DCONV) {
            const float *wc = prm + cw_off + c * CK;
            const float wl = wc[CK - 1];
            acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
            acc += wl * cur;
        } else {
            const float *dw = dyn + (is_v ? p.dyn_v_off : p.dyn_k_off) + h * CK;
            acc = cur * (prm[cw_off + c] + dw[0]);
            #pragma unroll
            for (int lag = 1; lag < 9; lag++) if (lag < CK) acc += hist[nh - lag] * (prm[cw_off + (long)lag * C + c] + dw[lag]);
        }
        a = (acc + cur) / p.fc;
        #pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) ring[ring_off + c * nh + k] = hist[k];
    }
    red[tid] = a * a;
    __syncthreads();
    if (tid < 64) red[tid] += red[tid + 64];
    __syncthreads();
    if (tid < 32) {
        float v = red[tid] + red[tid + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float sum = red[0];
    float out_v;
    if (kind == 2) {
        const float inv = 1.f / sqrtf(sum / 128.f + p.eps);
        out_v = a * inv;
    } else {
        const float f = p.qk_thr / (sqrtf(sum) + 1e-6f);
        out_v = f < 1.f ? a * f : a;
    }
#ifdef COLI_INK2_TEST_B1_FAULT
    if (fi && b == bQ && tid == 7) out_v = __uint_as_float(__float_as_uint(out_v) ^ 1u);
#endif
    vp[tid] = out_v;
}

static int cc_ink2_conv_qkrv_s1(CcBuf *q, CcBuf *r, CcBuf *kv, CcBuf *dyn, CcBuf *prm,
                                CcBuf *ring, const CcInk2KvConvQkrvS1 *p) {
    CcCtx *c = live();
    if (!c || !cc_ink2_l4_s1() || !q || !r || !kv || !prm || !ring || !p ||
        p->H != 24 || p->KV != 8 || p->CK < 1 || p->CK > 9) return 0;
    const int C = p->KV * 128, K = p->CK;
    auto fits = [](CcBuf *b, int off, int n) {
        return off >= 0 && (size_t)off + (size_t)n <= b->bytes / sizeof(float);
    };
    if (!fits(q, p->q_off, p->H * 128) || !fits(r, p->r_off, p->H * 16) ||
        !fits(kv, p->k_off, C) || !fits(kv, p->v_off, C) ||
        !fits(prm, p->qc_off, p->H * 128) || !fits(prm, p->rc_off, p->H * 16) ||
        !fits(prm, p->cw0_off, C * K) || !fits(prm, p->cw1_off, C * K) ||
        !fits(ring, p->rk_off, C * (K - 1)) || !fits(ring, p->rv_off, C * (K - 1)) ||
        (dyn && (!fits(dyn, p->dyn_k_off, p->KV * K) || !fits(dyn, p->dyn_v_off, p->KV * K)))) return 0;
    const unsigned g = p->H + 2 * p->KV + (p->H + 7) / 8;
    // Keep the dynamic tap loop's original FP32 contraction order.
    auto kernel = dyn ? ccg_ink2_kv_conv_qkrv_s1_k<true>
                      : (K == 4 ? ccg_ink2_kv_conv_qkrv_s1_k<false, 4> : ccg_ink2_kv_conv_qkrv_s1_k<false>);
    coli_launch(kernel, g, 128, 0, c->stream, fpw(q), fpw(r), fpw(kv), fp(dyn), fp(prm), fpw(ring), *p, 1);
    return launched(c, "ink2 conv qkrv s1");
}
/* cc_ink2_conv_qkrv_s1 with the sink's O rows (sy + sy_off = W_sink sx, f32_gemv_ink2_k<2304>'s and
 * f32_gemv_k's bits: each lane's 9 fmaf at a stride of 256, the same 256-leaf tree) in O more CTAs; -1 when not
 * (nothing launched) */
static int cc_ink2_conv_qkrv_sink_s1(CcBuf *q, CcBuf *r, CcBuf *kv, CcBuf *dyn, CcBuf *prm, CcBuf *ring,
                                     const CcInk2KvConvQkrvS1 *p, ColiCudaTensor *ts, CcBuf *sx, CcBuf *sy, size_t sy_off) {
    CcCtx *c = live();
    if (!c || !cc_ink2_l4_s1() || !q || !r || !kv || !prm || !ring || !p || !ts || !sx || !sy ||
        p->H != 24 || p->KV != 8 || p->CK < 1 || p->CK > 9) return -1;
    int fmt = 0, I = 0, O = 0;
    const void *w = nullptr;
    if (!coli_cuda_tensor_shape(ts, &fmt, &I, &O) || fmt != 0 || I != 2304 || O < 1 || O > 512 ||
        coli_cuda_tensor_device(ts) != c->device || !coli_cuda_tensor_dev(ts, &w, nullptr, nullptr) || !w ||
        sx->bytes < 2304 * sizeof(float) || sy_off + (size_t)O > sy->bytes / sizeof(float)) return -1;
    const int C = p->KV * 128, K = p->CK;
    auto fits = [](CcBuf *b, int off, int n) {
        return off >= 0 && (size_t)off + (size_t)n <= b->bytes / sizeof(float);
    };
    if (!fits(q, p->q_off, p->H * 128) || !fits(r, p->r_off, p->H * 16) ||
        !fits(kv, p->k_off, C) || !fits(kv, p->v_off, C) ||
        !fits(prm, p->qc_off, p->H * 128) || !fits(prm, p->rc_off, p->H * 16) ||
        !fits(prm, p->cw0_off, C * K) || !fits(prm, p->cw1_off, C * K) ||
        !fits(ring, p->rk_off, C * (K - 1)) || !fits(ring, p->rv_off, C * (K - 1)) ||
        (dyn && (!fits(dyn, p->dyn_k_off, p->KV * K) || !fits(dyn, p->dyn_v_off, p->KV * K)))) return -1;
    const unsigned g = p->H + 2 * p->KV + (p->H + 7) / 8;
    const uint16_t *bw = coli_cuda_ink2_exact_bf16(ts);
    float *yo = fpw(sy) + sy_off;
    if (bw) {
        auto kernel = dyn ? ccg_ink2_kv_conv_qkrv_sink_s1_k<true, 0, uint16_t>
                          : (K == 4 ? ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 4, uint16_t> : ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 0, uint16_t>);
        coli_launch(kernel, g + (unsigned)O, 128, 0, c->stream, fpw(q), fpw(r), fpw(kv), fp(dyn), fp(prm), fpw(ring), *p, 1,
                    fp(sx), bw, yo, (int)g);
    } else {
        auto kernel = dyn ? ccg_ink2_kv_conv_qkrv_sink_s1_k<true, 0, float>
                          : (K == 4 ? ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 4, float> : ccg_ink2_kv_conv_qkrv_sink_s1_k<false, 0, float>);
        coli_launch(kernel, g + (unsigned)O, 128, 0, c->stream, fpw(q), fpw(r), fpw(kv), fp(dyn), fp(prm), fpw(ring), *p, 1,
                    fp(sx), (const float *)w, yo, (int)g);
    }
    g_st.matmuls++;
    return launched(c, "ink2 conv qkrv s1 + sink");
}

/* ---- the prompt's convolutions, one launch each -------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* the short convolution ping-ponging between two rings, the K/V convolution with its clip, norm and ring scatter,
 * and the QR clip, each bit-identical to the launches it replaces */
template<int FIXED_CK = 0>
__global__ static void __launch_bounds__(256)
ccg_sconv_pf_1l_k(const float *__restrict__ x, const float *__restrict__ w,
                  const float *__restrict__ ring_in, float *__restrict__ ring_out,
                  float *y, const float *res, float *__restrict__ blk, CcSconvFused p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    const int s0 = (int)blockIdx.y * 8;
    if (c >= p.C || s0 >= p.S) return;
    const int CK = FIXED_CK ? FIXED_CK : p.CK;
    const int nh = CK - 1, s_end = min(p.S, s0 + 8);
    float wc[9], hist[8];
#pragma unroll
    for (int k = 0; k < 9; k++) wc[k] = k < CK ? w[p.w_off + c * CK + k] : 0.f;
    const float wl = wc[nh];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k < nh) {
            const int t = s0 - nh + k;
            hist[k] = t < 0 ? ring_in[p.ring_off + c * nh + (nh + t)] : x[p.x_off + (long)t * p.x_row + c];
        } else hist[k] = 0.f;
    }
    for (int s = s0; s < s_end; s++) {
        const float cur = x[p.x_off + (long)s * p.x_row + c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        const float val = (acc + cur) / p.fc;
        const long yi = p.y_off + (long)s * p.y_row + c;
        if (p.post == 1) y[yi] = res[p.res_off + (long)s * p.res_row + c] + val;
        else if (p.post == 2) {
            const float rv = res[p.res_off + (long)s * p.res_row + c];
            y[yi] = val;
            blk[p.blk_off + (long)s * p.blk_row + c] = rv;
        } else y[yi] = val;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
    if (nh > 0 && blockIdx.y + 1u == gridDim.y) {
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) ring_out[p.ring_off + c * nh + k] = hist[k];
    }
}

__device__ __forceinline__ size_t ccg_kv_ring_slot(int pb, int s, int cap, int cap_mask) {
    const unsigned pos = (unsigned)(pb + s);
    if (cap_mask >= 0) return (size_t)(pos & (unsigned)cap_mask);
    if (cap_mask == -2) return (size_t)pos;
    return (size_t)(pos % (unsigned)cap);
}

/* Fuses K & V static short conv + ring update + K L2-clip + V RMSNorm + ring KV scatter into 1 launch
 * (z=0: K, z=1: V; 256 threads = 2 KV-heads x 128 dims; optional L2-hot FP32 kvs_dst under KV16). */
template<int CK_T = 0, typename KT = float>
__global__ static void __launch_bounds__(256)
ccg_ink2_kv_sconv_prep_pf_k(const float *__restrict__ x_kv, const float *__restrict__ prm,
                            const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                            const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                            KT *__restrict__ kc_dst, KT *__restrict__ vc_dst, float *__restrict__ kvs_dst,
                            int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                            int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    __shared__ float red[2][8][128];
    const int tid = (int)threadIdx.x, half = tid >> 7, d = tid & 127;
    const int h = (int)blockIdx.x * 2 + half;
    const int s0 = (int)blockIdx.y * 8;
    const int is_v = (int)blockIdx.z;
    if (s0 >= S) return;
    const int C = KV * 128, c = h * 128 + d;
    const int s_end = min(S, s0 + 8), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *w_base = prm + (is_v ? wv_off : wk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    float val[8];
#pragma unroll
    for (int m = 0; m < 8; m++) { val[m] = 0.f; red[half][m][d] = 0.f; }
    if (h < KV) {
        if constexpr (CK_T == 4) {
            const float wc0 = w_base[(long)c * 4 + 0], wc1 = w_base[(long)c * 4 + 1];
            const float wc2 = w_base[(long)c * 4 + 2], wl  = w_base[(long)c * 4 + 3];
            float h0 = (s0 - 3 < 0) ? r_in[(long)c * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + c];
            float h1 = (s0 - 2 < 0) ? r_in[(long)c * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + c];
            float h2 = (s0 - 1 < 0) ? r_in[(long)c * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + c];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < n_rows) {
                    const float cur = x_base[(long)(s0 + m) * C + c];
                    float acc = 0.f;
                    acc = __fmaf_rn(wc0, h0, acc);
                    acc = __fmaf_rn(wc1, h1, acc);
                    acc = __fmaf_rn(wc2, h2, acc);
                    acc = __fmaf_rn(wl, cur, acc);
                    const float v = __fadd_rn(acc, cur) / fc;
                    val[m] = v;
                    red[half][m][d] = v * v;
                    h0 = h1; h1 = h2; h2 = cur;
                }
            }
            if (blockIdx.y + 1u == gridDim.y) {
                r_out[(long)c * 3 + 0] = h0;
                r_out[(long)c * 3 + 1] = h1;
                r_out[(long)c * 3 + 2] = h2;
            }
        } else {
            const int nh = CK - 1;
            float wc[9], hist[8];
#pragma unroll
            for (int k = 0; k < 9; k++) wc[k] = k < CK ? w_base[(long)c * CK + k] : 0.f;
            const float wl = wc[nh];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if (k < nh) {
                    const int t = s0 - nh + k;
                    hist[k] = t < 0 ? r_in[(long)c * nh + (nh + t)] : x_base[(long)t * C + c];
                } else hist[k] = 0.f;
            }
#pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < n_rows) {
                    const float cur = x_base[(long)(s0 + m) * C + c];
                    float acc = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
                    acc += wl * cur;
                    const float v = (acc + cur) / fc;
                    val[m] = v;
                    red[half][m][d] = v * v;
#pragma unroll
                    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
                    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
                }
            }
            if (nh > 0 && blockIdx.y + 1u == gridDim.y) {
#pragma unroll
                for (int k = 0; k < 8; k++) if (k < nh) r_out[(long)c * nh + k] = hist[k];
            }
        }
    }
    __syncthreads();
    if (d < 64) {
#pragma unroll
        for (int m = 0; m < 8; m++) if (m < n_rows) red[half][m][d] += red[half][m][d + 64];
    }
    __syncthreads();
    if (d < 32) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
            if (m < n_rows) {
                float v = red[half][m][d] + red[half][m][d + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
                if (d == 0) red[half][m][0] = v;
            }
        }
    }
    __syncthreads();
    if (h < KV) {
        const int s0_sc = S > cap ? S - cap : 0;
        KT *dst_base = is_v ? vc_dst : kc_dst;
        float *kvs_base = kvs_dst ? (kvs_dst + (is_v ? (size_t)vs_off : 0u)) : nullptr;
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int s = s0 + m;
            if (m < n_rows && (kvs_base != nullptr || s >= s0_sc)) {
                const float sum = red[half][m][0];
                float out;
                if (is_v) {
                    const float inv = 1.f / sqrtf(sum / 128.f + eps);
                    out = val[m] * inv;
                } else {
                    const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                    out = f < 1.f ? val[m] * f : val[m];
                }
                if (kvs_base) kvs_base[(size_t)s * C + c] = out;
                if (s >= s0_sc) {
                    const size_t idx = ((size_t)h * cap + ccg_kv_ring_slot(pb, s, cap, cap_mask)) * 128 + d;
                    if constexpr (sizeof(KT) == 2) dst_base[idx] = __float2half_rn(out);
                    else dst_base[idx] = out;
                }
            }
        }
    }
}

/* Fuses K & V dynamic short conv (global layers) + ring update + K L2-clip + V RMSNorm + direct write into kc/vc
 * in 1 launch (z=0: K, z=1: V; 256 threads = 2 KV-heads x 128 dims). */
template<int CK_T = 0, typename KT = float>
__global__ static void __launch_bounds__(256)
ccg_ink2_kv_dconv_prep_pf_k(const float *__restrict__ x_kv, const float *__restrict__ dyn_k,
                            const float *__restrict__ dyn_v, const float *__restrict__ prm,
                            const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                            const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                            KT *__restrict__ kc_dst, KT *__restrict__ vc_dst, float *__restrict__ kvs_dst,
                            int S, int KV, int CK, int vs_off, int stk_off, int stv_off, int rk_off, int rv_off,
                            int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    __shared__ float red[2][8][128];
    const int tid = (int)threadIdx.x, half = tid >> 7, d = tid & 127;
    const int h = (int)blockIdx.x * 2 + half;
    const int s0 = (int)blockIdx.y * 8;
    const int is_v = (int)blockIdx.z;
    if (s0 >= S) return;
    const int C = KV * 128, c = h * 128 + d, d_row = KV * CK;
    const int s_end = min(S, s0 + 8), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *dyn    = is_v ? dyn_v : dyn_k;
    const float *st     = prm + (is_v ? stv_off : stk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    float val[8];
#pragma unroll
    for (int m = 0; m < 8; m++) { val[m] = 0.f; red[half][m][d] = 0.f; }
    if (h < KV) {
        if constexpr (CK_T == 4) {
            const float sw0 = st[0L * C + c], sw1 = st[1L * C + c], sw2 = st[2L * C + c], sw3 = st[3L * C + c];
            float h0 = (s0 - 3 < 0) ? r_in[(long)c * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + c];
            float h1 = (s0 - 2 < 0) ? r_in[(long)c * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + c];
            float h2 = (s0 - 1 < 0) ? r_in[(long)c * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + c];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < n_rows) {
                    const int s = s0 + m;
                    const float cur = x_base[(long)s * C + c];
                    const float *dw = dyn + (long)s * d_row + h * 4;
                    float acc = __fmul_rn(cur, __fadd_rn(sw0, dw[0]));
                    acc = __fmaf_rn(h2, __fadd_rn(sw1, dw[1]), acc);
                    acc = __fmaf_rn(h1, __fadd_rn(sw2, dw[2]), acc);
                    acc = __fmaf_rn(h0, __fadd_rn(sw3, dw[3]), acc);
                    const float v = __fadd_rn(acc, cur) / fc;
                    val[m] = v;
                    red[half][m][d] = v * v;
                    h0 = h1; h1 = h2; h2 = cur;
                }
            }
            if (blockIdx.y + 1u == gridDim.y) {
                r_out[(long)c * 3 + 0] = h0;
                r_out[(long)c * 3 + 1] = h1;
                r_out[(long)c * 3 + 2] = h2;
            }
        } else {
            const int nh = CK - 1;
            float sw[9], hist[8];
#pragma unroll
            for (int lag = 0; lag < 9; lag++) sw[lag] = lag < CK ? st[(long)lag * C + c] : 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if (k < nh) {
                    const int t = s0 - nh + k;
                    hist[k] = t < 0 ? r_in[(long)c * nh + (nh + t)] : x_base[(long)t * C + c];
                } else hist[k] = 0.f;
            }
#pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < n_rows) {
                    const int s = s0 + m;
                    const float cur = x_base[(long)s * C + c];
                    const float *dw = dyn + (long)s * d_row + h * CK;
                    float acc = cur * (sw[0] + dw[0]);
#pragma unroll
                    for (int lag = 1; lag < 9; lag++) if (lag < CK) acc += hist[nh - lag] * (sw[lag] + dw[lag]);
                    const float v = (acc + cur) / fc;
                    val[m] = v;
                    red[half][m][d] = v * v;
#pragma unroll
                    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
                    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
                }
            }
            if (nh > 0 && blockIdx.y + 1u == gridDim.y) {
#pragma unroll
                for (int k = 0; k < 8; k++) if (k < nh) r_out[(long)c * nh + k] = hist[k];
            }
        }
    }
    __syncthreads();
    if (d < 64) {
#pragma unroll
        for (int m = 0; m < 8; m++) if (m < n_rows) red[half][m][d] += red[half][m][d + 64];
    }
    __syncthreads();
    if (d < 32) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
            if (m < n_rows) {
                float v = red[half][m][d] + red[half][m][d + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
                if (d == 0) red[half][m][0] = v;
            }
        }
    }
    __syncthreads();
    if (h < KV) {
        const int s0_sc = S > cap ? S - cap : 0;
        KT *dst_base = is_v ? vc_dst : kc_dst;
        float *kvs_base = kvs_dst ? (kvs_dst + (is_v ? (size_t)vs_off : 0u)) : nullptr;
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int s = s0 + m;
            if (m < n_rows && (kvs_base != nullptr || s >= s0_sc)) {
                const float sum = red[half][m][0];
                float out;
                if (is_v) {
                    const float inv = 1.f / sqrtf(sum / 128.f + eps);
                    out = val[m] * inv;
                } else {
                    const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                    out = f < 1.f ? val[m] * f : val[m];
                }
                if (kvs_base) kvs_base[(size_t)s * C + c] = out;
                if (s >= s0_sc) {
                    const size_t idx = ((size_t)h * cap + ccg_kv_ring_slot(pb, s, cap, cap_mask)) * 128 + d;
                    if constexpr (sizeof(KT) == 2) dst_base[idx] = __float2half_rn(out);
                    else dst_base[idx] = out;
                }
            }
        }
    }
}

/* Fused Q_clip (hd=128) + R_clip (dr=16) in 1 launch (K and V already prepared inside kv_*conv_prep_pf). */
__global__ static void __launch_bounds__(256)
ccg_ink2_qr_clip_pf_k(float *__restrict__ q, float *__restrict__ r, const float *__restrict__ prm,
                      int S, int H, int qc_off, int rc_off, float qk_thr, float rel_thr, int bQ) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int tot = S * H;
    if (b >= bQ) {
        const int seg = (b - bQ) * 16 + (tid >> 4), i = tid & 15;
        float a = 0.f, ss = 0.f;
        float *vp = nullptr;
        if (seg < tot) {
            const int s = seg / H, h = seg - s * H;
            vp = r + (long)s * (H * 16) + (long)h * 16;
            a = vp[i] * prm[rc_off + (long)h * 16 + i];
            ss = a * a;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += ccg_shfl_down16(ss, off);
        ss = ccg_shfl_src16(ss, 0);
        if (seg < tot) {
            const float f = rel_thr / (sqrtf(ss) + 1e-6f);
            vp[i] = f < 1.f ? a * f : a;
        }
        return;
    }
    __shared__ float red[2][128];
    const int half = tid >> 7, i = tid & 127;
    const int seg = b * 2 + half;
    float a = 0.f;
    float *vp = nullptr;
    if (seg < tot) {
        const int s = seg / H, h = seg - s * H;
        vp = q + (long)s * (H * 128) + (long)h * 128;
        a = vp[i] * prm[qc_off + (long)h * 128 + i];
    }
    red[half][i] = a * a;
    __syncthreads();
    if (i < 64) red[half][i] += red[half][i + 64];
    __syncthreads();
    if (i < 32) {
        float v = red[half][i] + red[half][i + 32];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += ccg_shfl_down(v, off);
        if (i == 0) red[half][0] = v;
    }
    __syncthreads();
    if (seg < tot) {
        const float f = qk_thr / (sqrtf(red[half][0]) + 1e-6f);
        vp[i] = f < 1.f ? a * f : a;
    }
}

/* Merges S newly-written slots [pb .. pb + S - 1] mod cap from spare ring into authoritative ring
 * (used only on partial tail chunks S < cap when pb > 0 on sliding layers). */
template <typename KT = float>
__global__ static void __launch_bounds__(32)
ccg_ink2_kv_ring_merge_k(KT *__restrict__ kc_dst, KT *__restrict__ vc_dst,
                         const KT *__restrict__ kc_src, const KT *__restrict__ vc_src,
                         int pb, int cap, int cap_mask) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, s = (int)blockIdx.y, ln = (int)threadIdx.x;
    const size_t off = ((size_t)h * cap + ccg_kv_ring_slot(pb, s, cap, cap_mask)) * 128;
    if constexpr (sizeof(KT) == 4) {
        reinterpret_cast<uint4 *>(kc_dst + off)[ln] = reinterpret_cast<const uint4 *>(kc_src + off)[ln];
        reinterpret_cast<uint4 *>(vc_dst + off)[ln] = reinterpret_cast<const uint4 *>(vc_src + off)[ln];
    } else {
        reinterpret_cast<uint2 *>(kc_dst + off)[ln] = reinterpret_cast<const uint2 *>(kc_src + off)[ln];
        reinterpret_cast<uint2 *>(vc_dst + off)[ln] = reinterpret_cast<const uint2 *>(vc_src + off)[ln];
    }
}

/* the static convolution for CK = 4 and C = 2304: 9 slices of 128 threads, float2 loads, four rows loaded ahead,
 * so that post = 2 no longer turns GDDR6 between reads and writes all the time; bit-identical */
template<int POST, int BS>
__global__ static void __launch_bounds__(128, 8)
ccg_sconv_pf_1l_2304_ck4_k(const float *__restrict__ x, const float *__restrict__ w,
                           const float *__restrict__ ring_in, float *__restrict__ ring_out,
                           float *y, const float *res, float *__restrict__ blk, CcSconvFused p) {
    COLI_PDL_WAIT();
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int s0 = by * BS;
    if (bx >= 9 || s0 >= p.S) return;
    const int c0 = (bx * 128 + tid) * 2;
    const float4 w0 = *reinterpret_cast<const float4 *>(w + p.w_off + (long)c0 * 4);
    const float4 w1 = *reinterpret_cast<const float4 *>(w + p.w_off + (long)(c0 + 1) * 4);
    const float2 wc0 = make_float2(w0.x, w1.x);
    const float2 wc1 = make_float2(w0.y, w1.y);
    const float2 wc2 = make_float2(w0.z, w1.z);
    const float2 wl  = make_float2(w0.w, w1.w);

    float2 h0, h1, h2;
    {
        const int t0 = s0 - 3, t1 = s0 - 2, t2 = s0 - 1;
        h0 = (t0 < 0) ? make_float2(ring_in[p.ring_off + (long)c0 * 3 + (3 + t0)],
                                    ring_in[p.ring_off + (long)(c0 + 1) * 3 + (3 + t0)])
                      : *reinterpret_cast<const float2 *>(x + (size_t)t0 * 2304u + c0);
        h1 = (t1 < 0) ? make_float2(ring_in[p.ring_off + (long)c0 * 3 + (3 + t1)],
                                    ring_in[p.ring_off + (long)(c0 + 1) * 3 + (3 + t1)])
                      : *reinterpret_cast<const float2 *>(x + (size_t)t1 * 2304u + c0);
        h2 = (t2 < 0) ? make_float2(ring_in[p.ring_off + (long)c0 * 3 + (3 + t2)],
                                    ring_in[p.ring_off + (long)(c0 + 1) * 3 + (3 + t2)])
                      : *reinterpret_cast<const float2 *>(x + (size_t)t2 * 2304u + c0);
    }

    #pragma unroll
    for (int m0 = 0; m0 < BS; m0 += 4) {
        if (s0 + m0 >= p.S) break;
        float2 cur[4], rv[4], out_y[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int s = s0 + m0 + u;
            if (s < p.S) {
                const float2 *xp = reinterpret_cast<const float2 *>(x + (size_t)s * 2304u + c0);
                cur[u] = (BS == 16) ? __ldcs(xp) : *xp;
                rv[u]  = *reinterpret_cast<const float2 *>(res + (size_t)s * 2304u + c0);
            } else {
                cur[u] = rv[u] = make_float2(0.f, 0.f);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            if (s0 + m0 + u < p.S) {
                float ax = 0.f, ay = 0.f;
                ax += wc0.x * h0.x; ay += wc0.y * h0.y;
                ax += wc1.x * h1.x; ay += wc1.y * h1.y;
                ax += wc2.x * h2.x; ay += wc2.y * h2.y;
                ax += wl.x  * cur[u].x; ay += wl.y  * cur[u].y;
                const float vx = (ax + cur[u].x) / p.fc;
                const float vy = (ay + cur[u].y) / p.fc;
                out_y[u] = (POST == 1) ? make_float2(rv[u].x + vx, rv[u].y + vy) : make_float2(vx, vy);
                h0 = h1; h1 = h2; h2 = cur[u];
            } else {
                out_y[u] = make_float2(0.f, 0.f);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int s = s0 + m0 + u;
            if (s < p.S) {
                *reinterpret_cast<float2 *>(y + (size_t)s * 2304u + c0) = out_y[u];
                if constexpr (POST == 2) {
                    *reinterpret_cast<float2 *>(blk + (size_t)p.blk_off + (size_t)s * (size_t)p.blk_row + c0) = rv[u];
                }
            }
        }
    }

    if (blockIdx.y + 1u == gridDim.y) {
        ring_out[p.ring_off + (long)c0 * 3 + 0] = h0.x;
        ring_out[p.ring_off + (long)c0 * 3 + 1] = h1.x;
        ring_out[p.ring_off + (long)c0 * 3 + 2] = h2.x;
        ring_out[p.ring_off + (long)(c0 + 1) * 3 + 0] = h0.y;
        ring_out[p.ring_off + (long)(c0 + 1) * 3 + 1] = h1.y;
        ring_out[p.ring_off + (long)(c0 + 1) * 3 + 2] = h2.y;
    }
}
#endif

static int cc_ink2_sconv_pf_1l(CcBuf *x, CcBuf *w, CcBuf *ring_in, CcBuf *ring_out, CcBuf *y,
                               CcBuf *res, CcBuf *blk, const CcSconvFused *p) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !p || !x || !w || !ring_in || !ring_out || ring_in == ring_out || !y || x == y ||
        p->S < 0 || p->C < 1 || p->CK < 1 || p->CK > 9) return 0;
    if ((p->post == 1 && !res) || (p->post == 2 && (!res || !blk))) return 0;
    if (p->S == 0) return 1;
    if (ink2_prefill_sconv_route_on() && !ink2_gq_exact() && p->C == 2304 && p->CK == 4 && (p->post == 1 || p->post == 2) &&
        p->x_off == 0 && p->x_row == 2304 && p->y_off == 0 && p->y_row == 2304 &&
        p->res_off == 0 && p->res_row == 2304 &&
        (p->post != 2 || ((p->blk_off & 1) == 0 && (p->blk_row & 1) == 0)) &&
        (((uintptr_t)fp(x) | (uintptr_t)fpw(y) | (uintptr_t)fp(res) |
          (uintptr_t)(fp(w) + p->w_off) | (p->post == 2 ? (uintptr_t)fpw(blk) : 0u)) & 7u) == 0 &&
        (((uintptr_t)(fp(w) + p->w_off)) & 15u) == 0) {
        if (p->S >= 256) {
            dim3 g4(9u, (unsigned)((p->S + 15) / 16));
            if (p->post == 2)
                coli_launch((ccg_sconv_pf_1l_2304_ck4_k<2, 16>), g4, 128, 0, c->stream,
                            fp(x), fp(w), fp(ring_in), fpw(ring_out), fpw(y), fp(res), fpw(blk), *p);
            else
                coli_launch((ccg_sconv_pf_1l_2304_ck4_k<1, 16>), g4, 128, 0, c->stream,
                            fp(x), fp(w), fp(ring_in), fpw(ring_out), fpw(y), fp(res), nullptr, *p);
        } else {
            dim3 g4(9u, (unsigned)((p->S + 3) / 4));
            if (p->post == 2)
                coli_launch((ccg_sconv_pf_1l_2304_ck4_k<2, 4>), g4, 128, 0, c->stream,
                            fp(x), fp(w), fp(ring_in), fpw(ring_out), fpw(y), fp(res), fpw(blk), *p);
            else
                coli_launch((ccg_sconv_pf_1l_2304_ck4_k<1, 4>), g4, 128, 0, c->stream,
                            fp(x), fp(w), fp(ring_in), fpw(ring_out), fpw(y), fp(res), nullptr, *p);
        }
        return launched(c, "ink2 sconv pf 1l ck4");
    }
    dim3 g((unsigned)((p->C + 255) / 256), (unsigned)((p->S + 7) / 8));
    auto kernel = p->CK == 4 ? ccg_sconv_pf_1l_k<4> : ccg_sconv_pf_1l_k<>;
    coli_launch(kernel, g, 256, 0, c->stream, fp(x), fp(w), fp(ring_in), fpw(ring_out), fpw(y),
                res ? fp(res) : nullptr, blk ? fpw(blk) : nullptr, *p);
    return launched(c, "ink2 sconv pf 1l");
#else
    (void)x; (void)w; (void)ring_in; (void)ring_out; (void)y; (void)res; (void)blk; (void)p; return 0;
#endif
}

/* ---- the K/V preparation into the FP16 rings ----------------------------------------------------- */

/* the static and dynamic short convolutions with the L2 clip and the RMSNorm, a warp a K/V head (four heads in a
 * 128-thread CTA), no shared memory, no barrier, written straight into the FP16 K/V ring with no FP32 kvs_pf in
 * between; bit-identical through an explicit __fadd_rn(__fmul_rn(v, v)) tree */
__global__ static void __launch_bounds__(128)
ccg_ink2_kv_sconv_prep_w4_k(const float *__restrict__ x_kv, const float *__restrict__ prm,
                            const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                            const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                            __half *__restrict__ kc_dst, __half *__restrict__ vc_dst,
                            int S, int KV, int bs, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                            int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int h = (int)blockIdx.x * 4 + wp;
    const int s0 = (int)blockIdx.y * bs;
    const int is_v = (int)blockIdx.z;
    if (h >= KV || s0 >= S) return;
    const int C = KV * 128, s_end = min(S, s0 + bs), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *w_base = prm + (is_v ? wv_off : wk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    __half *dst_base    = is_v ? vc_dst : kc_dst;
    const int s0_sc     = S > cap ? S - cap : 0;

    float wc0[4], wc1[4], wc2[4], wl[4], h0[4], h1[4], h2[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const long cu = (long)(h * 128 + u * 32 + ln);
        wc0[u] = w_base[cu * 4 + 0];
        wc1[u] = w_base[cu * 4 + 1];
        wc2[u] = w_base[cu * 4 + 2];
        wl[u]  = w_base[cu * 4 + 3];
        h0[u]  = (s0 - 3 < 0) ? r_in[cu * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + cu];
        h1[u]  = (s0 - 2 < 0) ? r_in[cu * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + cu];
        h2[u]  = (s0 - 1 < 0) ? r_in[cu * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + cu];
    }

    for (int m = 0; m < n_rows; m++) {
        const int s = s0 + m;
        float v[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = (long)(h * 128 + u * 32 + ln);
            const float cur = x_base[(long)s * C + cu];
            float acc = 0.f;
            acc = __fmaf_rn(wc0[u], h0[u], acc);
            acc = __fmaf_rn(wc1[u], h1[u], acc);
            acc = __fmaf_rn(wc2[u], h2[u], acc);
            acc = __fmaf_rn(wl[u],  cur,   acc);
            v[u] = __fadd_rn(acc, cur) / fc;
            h0[u] = h1[u]; h1[u] = h2[u]; h2[u] = cur;
        }
        const float p02 = __fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2]));
        const float p13 = __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3]));
        float sum = __fadd_rn(p02, p13);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum = __fadd_rn(sum, ccg_shfl_down(sum, off));
        sum = ccg_shfl_src(sum, 0);
        if (s >= s0_sc) {
            const size_t base_idx = ((size_t)h * cap + ccg_kv_ring_slot(pb, s, cap, cap_mask)) * 128u + (size_t)ln;
            if (is_v) {
                const float inv = 1.f / sqrtf(sum / 128.f + eps);
                #pragma unroll
                for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(v[u] * inv);
            } else {
                const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                #pragma unroll
                for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(f < 1.f ? v[u] * f : v[u]);
            }
        }
    }

    if (blockIdx.y + 1u == gridDim.y) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = (long)(h * 128 + u * 32 + ln);
            r_out[cu * 3 + 0] = h0[u];
            r_out[cu * 3 + 1] = h1[u];
            r_out[cu * 3 + 2] = h2[u];
        }
    }
}

__global__ static void __launch_bounds__(128)
ccg_ink2_kv_dconv_prep_w4_k(const float *__restrict__ x_kv, const float *__restrict__ dyn_k,
                            const float *__restrict__ dyn_v, const float *__restrict__ prm,
                            const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                            const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                            __half *__restrict__ kc_dst, __half *__restrict__ vc_dst,
                            int S, int KV, int bs, int vs_off, int stk_off, int stv_off, int rk_off, int rv_off,
                            int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int h = (int)blockIdx.x * 4 + wp;
    const int s0 = (int)blockIdx.y * bs;
    const int is_v = (int)blockIdx.z;
    if (h >= KV || s0 >= S) return;
    const int C = KV * 128, d_row = KV * 4, s_end = min(S, s0 + bs), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *dyn    = is_v ? dyn_v : dyn_k;
    const float *st     = prm + (is_v ? stv_off : stk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    __half *dst_base    = is_v ? vc_dst : kc_dst;
    const int s0_sc     = S > cap ? S - cap : 0;

    float sw0[4], sw1[4], sw2[4], sw3[4], h0[4], h1[4], h2[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const long cu = (long)(h * 128 + u * 32 + ln);
        sw0[u] = st[0L * C + cu];
        sw1[u] = st[1L * C + cu];
        sw2[u] = st[2L * C + cu];
        sw3[u] = st[3L * C + cu];
        h0[u]  = (s0 - 3 < 0) ? r_in[cu * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + cu];
        h1[u]  = (s0 - 2 < 0) ? r_in[cu * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + cu];
        h2[u]  = (s0 - 1 < 0) ? r_in[cu * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + cu];
    }

    for (int m = 0; m < n_rows; m++) {
        const int s = s0 + m;
        const float *dw = dyn + (long)s * d_row + h * 4;
        const float dw0 = dw[0], dw1 = dw[1], dw2 = dw[2], dw3 = dw[3];
        float v[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = (long)(h * 128 + u * 32 + ln);
            const float cur = x_base[(long)s * C + cu];
            float acc = __fmul_rn(cur, __fadd_rn(sw0[u], dw0));
            acc = __fmaf_rn(h2[u], __fadd_rn(sw1[u], dw1), acc);
            acc = __fmaf_rn(h1[u], __fadd_rn(sw2[u], dw2), acc);
            acc = __fmaf_rn(h0[u], __fadd_rn(sw3[u], dw3), acc);
            v[u] = __fadd_rn(acc, cur) / fc;
            h0[u] = h1[u]; h1[u] = h2[u]; h2[u] = cur;
        }
        const float p02 = __fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2]));
        const float p13 = __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3]));
        float sum = __fadd_rn(p02, p13);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum = __fadd_rn(sum, ccg_shfl_down(sum, off));
        sum = ccg_shfl_src(sum, 0);
        if (s >= s0_sc) {
            const size_t base_idx = ((size_t)h * cap + ccg_kv_ring_slot(pb, s, cap, cap_mask)) * 128u + (size_t)ln;
            if (is_v) {
                const float inv = 1.f / sqrtf(sum / 128.f + eps);
                #pragma unroll
                for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(v[u] * inv);
            } else {
                const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                #pragma unroll
                for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(f < 1.f ? v[u] * f : v[u]);
            }
        }
    }

    if (blockIdx.y + 1u == gridDim.y) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = (long)(h * 128 + u * 32 + ln);
            r_out[cu * 3 + 0] = h0[u];
            r_out[cu * 3 + 1] = h1[u];
            r_out[cu * 3 + 2] = h2[u];
        }
    }
}

/* the K/V sconv and dconv preparation, a warp a head over eight unrolled rows: the current row fetched ahead, the
 * ring slot advanced in 32 bits with no modulo a row, no shared memory, no barriers; bit-identical */
__global__ static void __launch_bounds__(128)
ccg_ink2_kv_sconv_prep_w4u_k(const float *__restrict__ x_kv, const float *__restrict__ prm,
                             const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                             const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                             __half *__restrict__ kc_dst, __half *__restrict__ vc_dst,
                             int S, int KV, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                             int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int h = (int)blockIdx.x * 4 + wp;
    const int s0 = (int)blockIdx.y * 8;
    const int is_v = (int)blockIdx.z;
    if (h >= KV || s0 >= S) return;
    const int C = KV * 128, s_end = min(S, s0 + 8), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *w_base = prm + (is_v ? wv_off : wk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    __half *dst_base    = is_v ? vc_dst : kc_dst;
    const int s0_sc     = S > cap ? S - cap : 0;
    const long cu0      = (long)(h * 128 + ln);

    float wc0[4], wc1[4], wc2[4], wl[4], h0[4], h1[4], h2[4], cur[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const long cu = cu0 + (long)(u * 32);
        wc0[u] = w_base[cu * 4 + 0];
        wc1[u] = w_base[cu * 4 + 1];
        wc2[u] = w_base[cu * 4 + 2];
        wl[u]  = w_base[cu * 4 + 3];
        h0[u]  = (s0 - 3 < 0) ? r_in[cu * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + cu];
        h1[u]  = (s0 - 2 < 0) ? r_in[cu * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + cu];
        h2[u]  = (s0 - 1 < 0) ? r_in[cu * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + cu];
        cur[u] = x_base[(long)s0 * C + cu];
    }
    unsigned slot = ccg_kv_ring_slot(pb, s0, cap, cap_mask);
    const size_t dst_head = (size_t)h * (size_t)cap * 128u + (size_t)ln;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        if (m < n_rows) {
            const int s = s0 + m;
            float nxt[4];
            if (m + 1 < n_rows) {
                const float *x_nx = x_base + (long)(s + 1) * C + cu0;
                #pragma unroll
                for (int u = 0; u < 4; u++) nxt[u] = x_nx[u * 32];
            }
            float v[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                float acc = 0.f;
                acc = __fmaf_rn(wc0[u], h0[u], acc);
                acc = __fmaf_rn(wc1[u], h1[u], acc);
                acc = __fmaf_rn(wc2[u], h2[u], acc);
                acc = __fmaf_rn(wl[u],  cur[u], acc);
                v[u] = __fadd_rn(acc, cur[u]) / fc;
                h0[u] = h1[u]; h1[u] = h2[u]; h2[u] = cur[u];
            }
            const float p02 = __fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2]));
            const float p13 = __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3]));
            float sum = __fadd_rn(p02, p13);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum = __fadd_rn(sum, ccg_shfl_down(sum, off));
            sum = ccg_shfl_src(sum, 0);
            if (s >= s0_sc) {
                const size_t base_idx = dst_head + (size_t)slot * 128u;
                if (is_v) {
                    const float inv = 1.f / sqrtf(sum / 128.f + eps);
                    #pragma unroll
                    for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(v[u] * inv);
                } else {
                    const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                    #pragma unroll
                    for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(f < 1.f ? v[u] * f : v[u]);
                }
            }
            if (++slot == (unsigned)cap) slot = 0u;
            if (m + 1 < n_rows) {
                #pragma unroll
                for (int u = 0; u < 4; u++) cur[u] = nxt[u];
            }
        }
    }

    if (blockIdx.y + 1u == gridDim.y) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = cu0 + (long)(u * 32);
            r_out[cu * 3 + 0] = h0[u];
            r_out[cu * 3 + 1] = h1[u];
            r_out[cu * 3 + 2] = h2[u];
        }
    }
}

__global__ static void __launch_bounds__(128)
ccg_ink2_kv_dconv_prep_w4u_k(const float *__restrict__ x_kv, const float *__restrict__ dyn_k,
                             const float *__restrict__ dyn_v, const float *__restrict__ prm,
                             const float *__restrict__ ring_k_in, float *__restrict__ ring_k_out,
                             const float *__restrict__ ring_v_in, float *__restrict__ ring_v_out,
                             __half *__restrict__ kc_dst, __half *__restrict__ vc_dst,
                             int S, int KV, int vs_off, int stk_off, int stv_off, int rk_off, int rv_off,
                             int pb, int cap, float fc, float qk_thr, float eps, int cap_mask) {
    COLI_PDL_WAIT();
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int h = (int)blockIdx.x * 4 + wp;
    const int s0 = (int)blockIdx.y * 8;
    const int is_v = (int)blockIdx.z;
    if (h >= KV || s0 >= S) return;
    const int C = KV * 128, d_row = KV * 4, s_end = min(S, s0 + 8), n_rows = s_end - s0;
    const float *x_base = x_kv + (is_v ? vs_off : 0);
    const float *dyn    = is_v ? dyn_v : dyn_k;
    const float *st     = prm + (is_v ? stv_off : stk_off);
    const float *r_in   = (is_v ? ring_v_in : ring_k_in) + (is_v ? rv_off : rk_off);
    float *r_out        = (is_v ? ring_v_out : ring_k_out) + (is_v ? rv_off : rk_off);
    __half *dst_base    = is_v ? vc_dst : kc_dst;
    const int s0_sc     = S > cap ? S - cap : 0;
    const long cu0      = (long)(h * 128 + ln);

    float sw0[4], sw1[4], sw2[4], sw3[4], h0[4], h1[4], h2[4], cur[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const long cu = cu0 + (long)(u * 32);
        sw0[u] = st[0L * C + cu];
        sw1[u] = st[1L * C + cu];
        sw2[u] = st[2L * C + cu];
        sw3[u] = st[3L * C + cu];
        h0[u]  = (s0 - 3 < 0) ? r_in[cu * 3 + (s0 + 0)] : x_base[(long)(s0 - 3) * C + cu];
        h1[u]  = (s0 - 2 < 0) ? r_in[cu * 3 + (s0 + 1)] : x_base[(long)(s0 - 2) * C + cu];
        h2[u]  = (s0 - 1 < 0) ? r_in[cu * 3 + (s0 + 2)] : x_base[(long)(s0 - 1) * C + cu];
        cur[u] = x_base[(long)s0 * C + cu];
    }
    const float *dw_cur = dyn + (long)s0 * d_row + h * 4;
    float dw0 = dw_cur[0], dw1 = dw_cur[1], dw2 = dw_cur[2], dw3 = dw_cur[3];
    unsigned slot = ccg_kv_ring_slot(pb, s0, cap, cap_mask);
    const size_t dst_head = (size_t)h * (size_t)cap * 128u + (size_t)ln;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        if (m < n_rows) {
            const int s = s0 + m;
            float nxt[4], ndw0 = 0.f, ndw1 = 0.f, ndw2 = 0.f, ndw3 = 0.f;
            if (m + 1 < n_rows) {
                const float *x_nx = x_base + (long)(s + 1) * C + cu0;
                #pragma unroll
                for (int u = 0; u < 4; u++) nxt[u] = x_nx[u * 32];
                const float *dw_nx = dyn + (long)(s + 1) * d_row + h * 4;
                ndw0 = dw_nx[0]; ndw1 = dw_nx[1]; ndw2 = dw_nx[2]; ndw3 = dw_nx[3];
            }
            float v[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                float acc = __fmul_rn(cur[u], __fadd_rn(sw0[u], dw0));
                acc = __fmaf_rn(h2[u], __fadd_rn(sw1[u], dw1), acc);
                acc = __fmaf_rn(h1[u], __fadd_rn(sw2[u], dw2), acc);
                acc = __fmaf_rn(h0[u], __fadd_rn(sw3[u], dw3), acc);
                v[u] = __fadd_rn(acc, cur[u]) / fc;
                h0[u] = h1[u]; h1[u] = h2[u]; h2[u] = cur[u];
            }
            const float p02 = __fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2]));
            const float p13 = __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3]));
            float sum = __fadd_rn(p02, p13);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum = __fadd_rn(sum, ccg_shfl_down(sum, off));
            sum = ccg_shfl_src(sum, 0);
            if (s >= s0_sc) {
                const size_t base_idx = dst_head + (size_t)slot * 128u;
                if (is_v) {
                    const float inv = 1.f / sqrtf(sum / 128.f + eps);
                    #pragma unroll
                    for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(v[u] * inv);
                } else {
                    const float f = qk_thr / (sqrtf(sum) + 1e-6f);
                    #pragma unroll
                    for (int u = 0; u < 4; u++) dst_base[base_idx + u * 32] = __float2half_rn(f < 1.f ? v[u] * f : v[u]);
                }
            }
            if (++slot == (unsigned)cap) slot = 0u;
            if (m + 1 < n_rows) {
                #pragma unroll
                for (int u = 0; u < 4; u++) cur[u] = nxt[u];
                dw0 = ndw0; dw1 = ndw1; dw2 = ndw2; dw3 = ndw3;
            }
        }
    }

    if (blockIdx.y + 1u == gridDim.y) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const long cu = cu0 + (long)(u * 32);
            r_out[cu * 3 + 0] = h0[u];
            r_out[cu * 3 + 1] = h1[u];
            r_out[cu * 3 + 2] = h2[u];
        }
    }
}

static int cc_ink2_kv_sconv_prep_pf_h_(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                       CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst,
                                       int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                       int pb, int cap, float fc, float qk_thr, float eps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !x_kv || !prm || !ring_k_in || !ring_k_out || !ring_v_in || !ring_v_out ||
        ring_k_in == ring_k_out || ring_v_in == ring_v_out || !kc_dst || !vc_dst ||
        S < 0 || KV < 1 || CK < 1 || CK > 9 || cap < 1 || pb < 0) return 0;
    if (S == 0) return 1;
    const int cap_mask = cc_ink2_kv_cap_mask(pb, S, cap);
    if (g_cc_rel16 && !kvs_dst && CK == 4 && ink2_prefill_super_batch_on() && ink2_prefill_kv16_direct_on() && !ink2_gq_exact() &&
        ink2_prefill_gemm_tiles_on()) {
        dim3 gw((unsigned)((KV + 3) / 4), (unsigned)((S + 7) / 8), 2u);
        coli_launch(ccg_ink2_kv_sconv_prep_w4u_k, gw, 128, 0, c->stream,
                    fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    (__half *)fpw(kc_dst), (__half *)fpw(vc_dst),
                    S, KV, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        return launched(c, "ink2 kv sconv prep w4u");
    }
    if (g_cc_rel16 && !kvs_dst && CK == 4 && ink2_prefill_super_batch_on() && ink2_prefill_kv16_direct_on() && !ink2_gq_exact() &&
        !ink2_prefill_norm_fuse_on()) {
        const int bs = (S >= 256) ? 32 : 8;
        dim3 gw((unsigned)((KV + 3) / 4), (unsigned)((S + bs - 1) / bs), 2u);
        coli_launch(ccg_ink2_kv_sconv_prep_w4_k, gw, 128, 0, c->stream,
                    fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    (__half *)fpw(kc_dst), (__half *)fpw(vc_dst),
                    S, KV, bs, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        return launched(c, "ink2 kv sconv prep w4");
    }
    dim3 g((unsigned)((KV + 1) / 2), (unsigned)((S + 7) / 8), 2u);
    if (g_cc_rel16) {
        float *kvp = kvs_dst ? fpw(kvs_dst) : (float *)nullptr;
        if (CK == 4 && ink2_prefill_super_batch_on()) {
            coli_launch((ccg_ink2_kv_sconv_prep_pf_k<4, __half>), g, 256, 0, c->stream,
                        fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                        (__half *)fpw(kc_dst), (__half *)fpw(vc_dst), kvp,
                        S, KV, 4, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        } else {
            coli_launch((ccg_ink2_kv_sconv_prep_pf_k<0, __half>), g, 256, 0, c->stream,
                        fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                        (__half *)fpw(kc_dst), (__half *)fpw(vc_dst), kvp,
                        S, KV, CK, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        }
    } else if (CK == 4 && ink2_prefill_super_batch_on()) {
        coli_launch((ccg_ink2_kv_sconv_prep_pf_k<4, float>), g, 256, 0, c->stream,
                    fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    fpw(kc_dst), fpw(vc_dst), kvs_dst ? fpw(kvs_dst) : (float *)nullptr,
                    S, KV, 4, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
    } else {
        coli_launch((ccg_ink2_kv_sconv_prep_pf_k<0, float>), g, 256, 0, c->stream,
                    fp(x_kv), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    fpw(kc_dst), fpw(vc_dst), kvs_dst ? fpw(kvs_dst) : (float *)nullptr,
                    S, KV, CK, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
    }
    return launched(c, "ink2 kv sconv prep pf");
#else
    (void)x_kv; (void)prm; (void)ring_k_in; (void)ring_k_out; (void)ring_v_in; (void)ring_v_out;
    (void)kc_dst; (void)vc_dst; (void)kvs_dst; (void)S; (void)KV; (void)CK; (void)vs_off; (void)wk_off; (void)wv_off;
    (void)rk_off; (void)rv_off; (void)pb; (void)cap; (void)fc; (void)qk_thr; (void)eps;
    return 0;
#endif
}

static int cc_ink2_kv_sconv_prep_pf(CcBuf *x_kv, CcBuf *prm, CcBuf *ring_k_in, CcBuf *ring_k_out,
                                    CcBuf *ring_v_in, CcBuf *ring_v_out, CcBuf *kc_dst, CcBuf *vc_dst,
                                    int S, int KV, int CK, int vs_off, int wk_off, int wv_off, int rk_off, int rv_off,
                                    int pb, int cap, float fc, float qk_thr, float eps) {
    return cc_ink2_kv_sconv_prep_pf_h_(x_kv, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out, kc_dst, vc_dst, nullptr,
                                       S, KV, CK, vs_off, wk_off, wv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps);
}

static int cc_ink2_kv_dconv_prep_pf_h_(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                       CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                       CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kvs_dst, int S, int KV, int CK, int vs_off,
                                       int stk_off, int stv_off, int rk_off, int rv_off,
                                       int pb, int cap, float fc, float qk_thr, float eps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !x_kv || !dyn_k || !dyn_v || !prm || !ring_k_in || !ring_k_out || !ring_v_in || !ring_v_out ||
        ring_k_in == ring_k_out || ring_v_in == ring_v_out || !kc_dst || !vc_dst ||
        S < 0 || KV < 1 || CK < 1 || CK > 9 || cap < 1 || pb < 0) return 0;
    if (S == 0) return 1;
    const int cap_mask = cc_ink2_kv_cap_mask(pb, S, cap);
    if (g_cc_rel16 && !kvs_dst && CK == 4 && ink2_prefill_super_batch_on() && ink2_prefill_kv16_direct_on() && !ink2_gq_exact() &&
        ink2_prefill_gemm_tiles_on()) {
        dim3 gw((unsigned)((KV + 3) / 4), (unsigned)((S + 7) / 8), 2u);
        coli_launch(ccg_ink2_kv_dconv_prep_w4u_k, gw, 128, 0, c->stream,
                    fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    (__half *)fpw(kc_dst), (__half *)fpw(vc_dst),
                    S, KV, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        return launched(c, "ink2 kv dconv prep w4u");
    }
    if (g_cc_rel16 && !kvs_dst && CK == 4 && ink2_prefill_super_batch_on() && ink2_prefill_kv16_direct_on() && !ink2_gq_exact() &&
        !ink2_prefill_norm_fuse_on()) {
        const int bs = (S >= 256) ? 32 : 8;
        dim3 gw((unsigned)((KV + 3) / 4), (unsigned)((S + bs - 1) / bs), 2u);
        coli_launch(ccg_ink2_kv_dconv_prep_w4_k, gw, 128, 0, c->stream,
                    fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    (__half *)fpw(kc_dst), (__half *)fpw(vc_dst),
                    S, KV, bs, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        return launched(c, "ink2 kv dconv prep w4");
    }
    dim3 g((unsigned)((KV + 1) / 2), (unsigned)((S + 7) / 8), 2u);
    if (g_cc_rel16) {
        float *kvp = kvs_dst ? fpw(kvs_dst) : (float *)nullptr;
        if (CK == 4 && ink2_prefill_super_batch_on()) {
            coli_launch((ccg_ink2_kv_dconv_prep_pf_k<4, __half>), g, 256, 0, c->stream,
                        fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                        (__half *)fpw(kc_dst), (__half *)fpw(vc_dst), kvp,
                        S, KV, 4, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        } else {
            coli_launch((ccg_ink2_kv_dconv_prep_pf_k<0, __half>), g, 256, 0, c->stream,
                        fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                        (__half *)fpw(kc_dst), (__half *)fpw(vc_dst), kvp,
                        S, KV, CK, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
        }
    } else if (CK == 4 && ink2_prefill_super_batch_on()) {
        coli_launch((ccg_ink2_kv_dconv_prep_pf_k<4, float>), g, 256, 0, c->stream,
                    fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    fpw(kc_dst), fpw(vc_dst), kvs_dst ? fpw(kvs_dst) : (float *)nullptr,
                    S, KV, 4, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
    } else {
        coli_launch((ccg_ink2_kv_dconv_prep_pf_k<0, float>), g, 256, 0, c->stream,
                    fp(x_kv), fp(dyn_k), fp(dyn_v), fp(prm), fp(ring_k_in), fpw(ring_k_out), fp(ring_v_in), fpw(ring_v_out),
                    fpw(kc_dst), fpw(vc_dst), kvs_dst ? fpw(kvs_dst) : (float *)nullptr,
                    S, KV, CK, vs_off, stk_off, stv_off, rk_off, rv_off, pb, cap, fc, qk_thr, eps, cap_mask);
    }
    return launched(c, "ink2 kv dconv prep pf");
#else
    (void)x_kv; (void)dyn_k; (void)dyn_v; (void)prm; (void)ring_k_in; (void)ring_k_out;
    (void)ring_v_in; (void)ring_v_out; (void)kc_dst; (void)vc_dst; (void)kvs_dst; (void)S; (void)KV; (void)CK;
    (void)vs_off; (void)stk_off; (void)stv_off; (void)rk_off; (void)rv_off;
    (void)pb; (void)cap; (void)fc; (void)qk_thr; (void)eps;
    return 0;
#endif
}

static int cc_ink2_kv_dconv_prep_pf(CcBuf *x_kv, CcBuf *dyn_k, CcBuf *dyn_v, CcBuf *prm,
                                    CcBuf *ring_k_in, CcBuf *ring_k_out, CcBuf *ring_v_in, CcBuf *ring_v_out,
                                    CcBuf *kc_dst, CcBuf *vc_dst, int S, int KV, int CK, int vs_off,
                                    int stk_off, int stv_off, int rk_off, int rv_off,
                                    int pb, int cap, float fc, float qk_thr, float eps) {
    return cc_ink2_kv_dconv_prep_pf_h_(x_kv, dyn_k, dyn_v, prm, ring_k_in, ring_k_out, ring_v_in, ring_v_out,
                                       kc_dst, vc_dst, nullptr, S, KV, CK, vs_off, stk_off, stv_off, rk_off, rv_off,
                                       pb, cap, fc, qk_thr, eps);
}

static int cc_ink2_qr_clip_pf(CcBuf *q, CcBuf *r, CcBuf *prm, int S, int H, int qc_off, int rc_off,
                              float qk_thr, float rel_thr) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !q || !r || !prm || S < 0 || H < 1 || qc_off < 0 || rc_off < 0) return 0;
    if (S == 0) return 1;
    const int bQ = (S * H + 1) / 2, bR = (S * H + 15) / 16;
    coli_launch(ccg_ink2_qr_clip_pf_k, (unsigned)(bQ + bR), 256, 0, c->stream,
                fpw(q), fpw(r), fp(prm), S, H, qc_off, rc_off, qk_thr, rel_thr, bQ);
    return launched(c, "ink2 qr clip pf");
#else
    (void)q; (void)r; (void)prm; (void)S; (void)H; (void)qc_off; (void)rc_off; (void)qk_thr; (void)rel_thr; return 0;
#endif
}

static int cc_ink2_kv_ring_merge(CcBuf *kc_dst, CcBuf *vc_dst, CcBuf *kc_src, CcBuf *vc_src,
                                 int S, int KV, int pb, int cap) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !kc_dst || !vc_dst || !kc_src || !vc_src || S < 0 || KV < 1 || pb < 0 || cap < 1) return 0;
    if (S == 0) return 1;
    const int cap_mask = cc_ink2_kv_cap_mask(pb, S, cap);
    if (g_cc_rel16)
        coli_launch(ccg_ink2_kv_ring_merge_k<__half>, dim3((unsigned)KV, (unsigned)S), 32, 0, c->stream,
                    (__half *)fpw(kc_dst), (__half *)fpw(vc_dst), (const __half *)fp(kc_src), (const __half *)fp(vc_src), pb, cap, cap_mask);
    else
        coli_launch(ccg_ink2_kv_ring_merge_k<float>, dim3((unsigned)KV, (unsigned)S), 32, 0, c->stream,
                    fpw(kc_dst), fpw(vc_dst), fp(kc_src), fp(vc_src), pb, cap, cap_mask);
    return launched(c, "ink2 kv ring merge");
#else
    (void)kc_dst; (void)vc_dst; (void)kc_src; (void)vc_src; (void)S; (void)KV; (void)pb; (void)cap; return 0;
#endif
}

#undef ccg_shfl_down16
#undef ccg_shfl_src16
