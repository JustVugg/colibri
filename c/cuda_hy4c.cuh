/* cuda_hy4c.cuh -- Hy4-Flash's layer ops on the CUDA chain, included by cuda_chain.cu (its CcCtx,
 * live(), fp(), fpw(), launched()) after cuda_dsv4c.cuh (ccd_okey, ccd_wsum, ccd_wscan). They
 * grew out of #3231's standalone kernels (KairaCode's iHC, RoPE, KV write and sink attention, and
 * its graph manager's fixed device step) and the engine's own attention (coli_cuda_hy4_attention),
 * made into chain ops that read the step's positions on the device, so hy4_cuchain.h records a
 * layer's frame once and replays it as a CUDA graph at any position. Each follows hy4_flash.c's
 * CPU forward, which follows Tencent's reference (transformers' modeling_hy_v4_flash.py); the
 * norms' sums in double as the CPU's:
 *   cc_hy4_hc      the iHC mix of a row's streams (their RMSNorm, the mix matrix, the sigmoid
 *                  weights), the weighted collapse and, with a weight, its RMSNorm; mode 1 the
 *                  final head's (pre weights only);
 *   cc_hy4_engram  the Engram's value through its RMSNorm and each stream's gate, added in place;
 *                  a row the step masks (the pad token, a picture's) adds nothing;
 *   cc_hy4_rope    the interleaved 3D M-RoPE on a part of every segment of a row;
 *   cc_hy4_kv      a latent KV row's RMSNorm and RoPE, into its slot of the device's cache (a
 *                  window layer's ring) and a copy for the host;
 *   cc_hy4_put     rows into their slots (the index keys and gates, the RoPE positions);
 *   cc_hy4_pool    the compressed indexer's groups the step completes: their softmax pooling,
 *                  RMSNorm and RoPE at their first slot's positions;
 *   cc_hy4_sel     each row's attended positions: the pooled groups' scores, the keep best (the
 *                  earlier group on a tie) in group order, then the row's own group's rows;
 *   cc_hy4_attn    the absorbed MLA with the sink over a row's positions (its list, its window,
 *                  or all of them), in coli_cuda_hy4_attention's five steps, rows in groups of G.
 * The step buffer (ints): CC_HY4_ST_POS0 the first row's slot, CC_HY4_ST_P0 and CC_HY4_ST_NP the
 * indexer groups to pool, row s's three RoPE positions and Engram mask at CC_HY4_ST_ROW + 4 s. */
#ifndef CUDA_HY4C_CUH
#define CUDA_HY4C_CUH

#define HY4C_MAX_HC 16

__device__ __forceinline__ float hy4c_sig(float x) { return 1.f / (1.f + expf(-x)); }
/* a block's (256 threads) sum, every thread gets it */
__device__ __forceinline__ double hy4c_dsum(double v, double *red, int tid) {
    red[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const double t = red[0];
    __syncthreads();
    return t;
}
/* pair i of a rotated part turns by the height position when i % 3 == 1 and i < 3 sec1, by the
 * width one when i % 3 == 2 and i < 3 sec2, else by the temporal one (hy4_flash.c's rope_3d), at
 * the CPU's frequencies; the angle's cosine and sine in double, rounded once */
__device__ __forceinline__ void hy4c_turn(float *y, const float *x, const int *ps, const float *freq, int i, int sec1, int sec2) {
    const int pos = (i % 3 == 1 && i < 3 * sec1) ? ps[1] : (i % 3 == 2 && i < 3 * sec2) ? ps[2] : ps[0];
    const float ang = (float)pos * freq[i];
    double sd, cd;
    sincos((double)ang, &sd, &cd);
    const float c = (float)cd, sn = (float)sd, a = x[2 * i], b = x[2 * i + 1];
    y[2 * i] = a * c - b * sn;
    y[2 * i + 1] = a * sn + b * c;
}

/* ---- iHC -------------------------------------------------------------------------------- */
/* The layout the CUDA engines of GGUF files use for the iHC mix: 1. block (b, s) of HY4C_HC_SPLITS a row, 128
 * threads reading float4s: its slice of the row's streams, their squares and its share of every mix row's dot, into
 * part[(s HY4C_HC_SPLITS + b) (nm + 1)]: the dots, then the squares; 2. block s of 512 threads: a warp a value
 * summing the splits (a lane a split), the norm's factor times the dots, the sigmoid weights, the weighted collapse
 * kept in shared memory and, with a weight, its RMSNorm. */
#define HY4C_HC_SPLITS 32
__global__ void __launch_bounds__(128) hy4c_hc_part_k(const float *x, const float *prm, float *part, CcHy4Hc p) {
    COLI_PDL_WAIT();
    __shared__ float wsum[4][2 * HY4C_MAX_HC + 1];
    const int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, HD = p.H * p.D;
    const int nm = p.mode ? p.H : 2 * p.H;
    const float *xs = x + p.x_off + (size_t)s * p.x_row, *fn = prm + p.fn_off;
    float a = 0.f, t[2 * HY4C_MAX_HC];
    #pragma unroll
    for (int r = 0; r < 2 * HY4C_MAX_HC; r++) t[r] = 0.f;
    const bool vec = (HD & 3) == 0 && ((p.x_off | p.x_row | p.fn_off) & 3) == 0;
    if (vec) {
        const int n4 = HD >> 2, per = (n4 + HY4C_HC_SPLITS - 1) / HY4C_HC_SPLITS, i0 = b * per, i1 = i0 + per < n4 ? i0 + per : n4;
        const float4 *x4 = reinterpret_cast<const float4 *>(xs);
        for (int i = i0 + tid; i < i1; i += 128) {
            const float4 v = x4[i];
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            #pragma unroll
            for (int r = 0; r < 2 * HY4C_MAX_HC; r++) if (r < nm) {
                const float4 w = reinterpret_cast<const float4 *>(fn + (size_t)r * HD)[i];
                t[r] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
            }
        }
    } else {
        const int per = (HD + HY4C_HC_SPLITS - 1) / HY4C_HC_SPLITS, i0 = b * per, i1 = i0 + per < HD ? i0 + per : HD;
        for (int i = i0 + tid; i < i1; i += 128) {
            const float v = xs[i];
            a += v * v;
            #pragma unroll
            for (int r = 0; r < 2 * HY4C_MAX_HC; r++) if (r < nm) t[r] += v * fn[(size_t)r * HD + i];
        }
    }
    #pragma unroll
    for (int r = 0; r <= 2 * HY4C_MAX_HC; r++) if (r <= nm) {
        float v = r < nm ? t[r] : a;
        for (int o = 16; o; o >>= 1) v += cc_shfl_xor(v, o);
        if (!lane) wsum[warp][r] = v;
    }
    __syncthreads();
    if (tid <= nm) part[((size_t)s * HY4C_HC_SPLITS + b) * (nm + 1) + tid] = wsum[0][tid] + wsum[1][tid] + wsum[2][tid] + wsum[3][tid];
}
__global__ void __launch_bounds__(512) hy4c_hc_k(const float *x, const float *prm, const float *part, float *y, float *w, CcHy4Hc p) {
    COLI_PDL_WAIT();
    __shared__ float mx[2 * HY4C_MAX_HC + 1], pre[HY4C_MAX_HC], wsum[16];
    __shared__ float red[4096];
    const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, H = p.H, D = p.D, HD = H * D, nm = p.mode ? H : 2 * H;
    const float *xs = x + p.x_off + (size_t)s * p.x_row, *ps = part + (size_t)s * HY4C_HC_SPLITS * (nm + 1);
    for (int r = warp; r <= nm; r += 16) {
        float v = ps[(size_t)lane * (nm + 1) + r];
        for (int o = 16; o; o >>= 1) v += cc_shfl_xor(v, o);
        if (!lane) mx[r] = v;
    }
    __syncthreads();
    if (tid < H) {
        const float inv = 1.f / sqrtf(mx[nm] / (float)HD + p.eps);
        pre[tid] = hy4c_sig(mx[tid] * inv * prm[p.sc_off] + prm[p.b_off + tid]) + p.hc_eps;
        if (!p.mode) w[p.w_off + s * H + tid] = hy4c_sig(mx[H + tid] * inv * prm[p.sc_off + 1] + prm[p.b_off + H + tid]) * p.mag + p.hc_eps;
    }
    __syncthreads();
    float *ys = y + p.y_off + (size_t)s * p.y_row;
    const bool keep = D <= 4096;
    float b2 = 0.f;
    for (int d = tid; d < D; d += 512) {
        float acc = 0.f;
        for (int h = 0; h < H; h++) acc += xs[(size_t)h * D + d] * pre[h];
        if (keep) red[d] = acc; else ys[d] = acc;
        b2 += acc * acc;
    }
    if (p.nw_off < 0) {
        if (keep) for (int d = tid; d < D; d += 512) ys[d] = red[d];
        return;
    }
    for (int o = 16; o; o >>= 1) b2 += cc_shfl_xor(b2, o);
    if (!lane) wsum[warp] = b2;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; i++) tot += wsum[i];
    const float iv = 1.f / sqrtf(tot / (float)D + p.neps);
    for (int d = tid; d < D; d += 512) ys[d] = (keep ? red[d] : ys[d]) * iv * prm[p.nw_off + d];
}
static int cc_hy4_hc(CcBuf *x, CcBuf *prm, CcBuf *y, CcBuf *w, CcBuf *part, const CcHy4Hc *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || !part || (!p->mode && !w) || p->S < 1 || p->H < 1 || p->H > HY4C_MAX_HC || p->D < 1) return 0;
    const int nm = p->mode ? p->H : 2 * p->H;
    if ((size_t)p->S * HY4C_HC_SPLITS * (nm + 1) * sizeof(float) > part->bytes) return 0;
    coli_launch(hy4c_hc_part_k, dim3(HY4C_HC_SPLITS, (unsigned)p->S), 128, 0, c->stream, fp(x), fp(prm), fpw(part), *p);
    coli_launch(hy4c_hc_k, (unsigned)p->S, 512, 0, c->stream, fp(x), fp(prm), (const float *)fp(part), fpw(y), w ? fpw(w) : nullptr, *p);
    return launched(c, "hy4 hc");
}

/* ---- the Engram's gate ------------------------------------------------------------------ */
__global__ void __launch_bounds__(256) hy4c_engram_k(const float *kv, const float *prm, const int *st, float *x, CcHy4Engram p) {
    COLI_PDL_WAIT();
    extern __shared__ float sg[];   /* the signal, D floats */
    __shared__ double rd[256];
    const int s = blockIdx.x, tid = threadIdx.x, H = p.H, D = p.D;
    if (st[CC_HY4_ST_ROW + 4 * (p.rb + s) + 3]) return;
    const float *kr = kv + p.kv_off + (size_t)s * p.kv_row, *bias = prm + p.b_off;
    double a = 0.0;
    for (int d = tid; d < D; d += 256) { const float v = kr[(size_t)H * D + d] + bias[(size_t)H * D + d]; sg[d] = v; a += (double)v * v; }
    const float inv = (float)(1.0 / sqrt(hy4c_dsum(a, rd, tid) / (double)D + (double)p.eps));
    for (int d = tid; d < D; d += 256) sg[d] = sg[d] * inv * prm[p.pg_off + d];
    __syncthreads();
    const float isd = 1.0f / sqrtf((float)D);
    for (int h = 0; h < H; h++) {
        float *xh = x + p.x_off + (size_t)s * p.x_row + (size_t)h * D;
        const float *kh = kr + (size_t)h * D, *bh = bias + (size_t)h * D;
        double sx = 0.0, sk = 0.0;
        for (int d = tid; d < D; d += 256) { const double xv = xh[d]; const float kf = kh[d] + bh[d]; sx += xv * xv; sk += (double)kf * kf; }
        const float ix = (float)(1.0 / sqrt(hy4c_dsum(sx, rd, tid) / (double)D + (double)p.eps));
        const float ik = (float)(1.0 / sqrt(hy4c_dsum(sk, rd, tid) / (double)D + (double)p.eps));
        double dt = 0.0;
        for (int d = tid; d < D; d += 256)
            dt += (double)(xh[d] * ix) * (double)((kh[d] + bh[d]) * ik) * (double)prm[p.g_off + (size_t)h * D + d];
        const float fd = (float)hy4c_dsum(dt, rd, tid) * isd;
        const float mag = sqrtf(fabsf(fd) > 1e-6f ? fabsf(fd) : 1e-6f);
        const float gate = hy4c_sig(fd < 0.0f ? -mag : mag);
        for (int d = tid; d < D; d += 256) xh[d] += sg[d] * (gate + prm[p.hs_off + (size_t)h * D + d]);
        __syncthreads();
    }
}
static int cc_hy4_engram(CcBuf *kv, CcBuf *prm, CcBuf *st, CcBuf *x, const CcHy4Engram *p) {
    CcCtx *c = live();
    if (!c || !p || !kv || !prm || !st || !x || p->S < 1 || p->H < 1 || p->D < 1 || p->D > 12288) return 0;
    coli_launch(hy4c_engram_k, (unsigned)p->S, 256, (size_t)p->D * sizeof(float), c->stream, fp(kv), fp(prm),
                reinterpret_cast<const int *>(fp(st)), fpw(x), *p);
    return launched(c, "hy4 engram");
}

/* ---- RoPE on a part of each segment ----------------------------------------------------- */
__global__ void hy4c_rope_k(float *x, const float *prm, const int *st, CcHy4Rope p) {
    COLI_PDL_WAIT();
    const int j = blockIdx.x, s = blockIdx.y;
    const int *ps = st + CC_HY4_ST_ROW + 4 * (p.rb + s);
    float *v = x + p.x_off + (size_t)s * p.x_row + (size_t)j * p.x_seg + p.r_off;
    for (int i = threadIdx.x; i < p.R / 2; i += blockDim.x) hy4c_turn(v, v, ps, prm + p.f_off, i, p.sec1, p.sec2);
}
static int cc_hy4_rope(CcBuf *x, CcBuf *prm, CcBuf *st, const CcHy4Rope *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !st || p->S < 1 || p->nseg < 1 || p->R < 2) return 0;
    coli_launch(hy4c_rope_k, dim3((unsigned)p->nseg, (unsigned)p->S), 32, 0, c->stream, fpw(x), fp(prm),
                reinterpret_cast<const int *>(fp(st)), *p);
    return launched(c, "hy4 rope");
}

/* ---- a latent KV row into its slot ------------------------------------------------------ */
__global__ void __launch_bounds__(256) hy4c_kv_k(const float *x, const float *prm, const int *st, float *kv, float *down, CcHy4Kv p) {
    COLI_PDL_WAIT();
    __shared__ double rd[256];
    const int s = blockIdx.x, tid = threadIdx.x, K = p.K, R = p.R, KR = K + R;
    const float *xr = x + p.x_off + (size_t)s * p.x_row;
    const int pos = st[CC_HY4_ST_POS0] + p.rb + s, slot = p.cap ? pos % p.cap : pos;
    float *dst = kv + (size_t)slot * KR;
    double a = 0.0;
    for (int k = tid; k < K; k += 256) { const double v = xr[k]; a += v * v; }
    const float inv = (float)(1.0 / sqrt(hy4c_dsum(a, rd, tid) / (double)K + (double)p.eps));
    float *dn = down ? down + p.d_off + (size_t)s * p.d_row : nullptr;
    for (int k = tid; k < K; k += 256) {
        const float v = xr[k] * inv * prm[p.nw_off + k];
        dst[k] = v;
        if (dn) dn[k] = v;
    }
    const int *ps = st + CC_HY4_ST_ROW + 4 * (p.rb + s);
    for (int i = tid; i < R / 2; i += 256) {
        hy4c_turn(dst + K, xr + K, ps, prm + p.f_off, i, p.sec1, p.sec2);
        if (dn) { dn[K + 2 * i] = dst[K + 2 * i]; dn[K + 2 * i + 1] = dst[K + 2 * i + 1]; }
    }
}
static int cc_hy4_kv(CcBuf *x, CcBuf *prm, CcBuf *st, void *kv, CcBuf *down, const CcHy4Kv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !st || !kv || p->S < 1 || p->K < 1 || p->R < 0 || (p->R & 1)) return 0;
    coli_launch(hy4c_kv_k, (unsigned)p->S, 256, 0, c->stream, fp(x), fp(prm), reinterpret_cast<const int *>(fp(st)),
                (float *)kv, down ? fpw(down) : nullptr, *p);
    return launched(c, "hy4 kv");
}

/* ---- rows into their slots (32-bit words as they are) ------------------------------------ */
__global__ void hy4c_put_k(const unsigned *x, const int *st, unsigned *y, CcHy4Put p) {
    COLI_PDL_WAIT();
    const int s = blockIdx.x, pos = st[CC_HY4_ST_POS0] + p.rb + s, slot = p.cap ? pos % p.cap : pos;
    for (int i = threadIdx.x; i < p.W; i += blockDim.x)
        y[p.y_off + (size_t)slot * p.y_row + i] = x[p.x_off + (size_t)s * p.x_row + i];
}
static int cc_hy4_put(CcBuf *x, CcBuf *st, CcBuf *y, const CcHy4Put *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !st || !y || p->S < 1 || p->W < 1) return 0;
    coli_launch(hy4c_put_k, (unsigned)p->S, 128, 0, c->stream, reinterpret_cast<const unsigned *>(fp(x)),
                reinterpret_cast<const int *>(fp(st)), reinterpret_cast<unsigned *>(fpw(y)), *p);
    return launched(c, "hy4 put");
}

/* ---- the indexer's groups the step completes -------------------------------------------- */
__global__ void __launch_bounds__(256) hy4c_pool_k(const float *vg, const float *prm, const int *st, const int *rp, float *pk, CcHy4Pool p) {
    COLI_PDL_WAIT();
    __shared__ double rd[256];
    extern __shared__ float pv[];   /* the group's key, ID floats */
    const int tid = threadIdx.x, ID = p.ID, kp = p.kpool;
    if ((int)blockIdx.x >= st[CC_HY4_ST_NP]) return;
    const int g = st[CC_HY4_ST_P0] + (int)blockIdx.x;
    double a = 0.0;
    for (int d = tid; d < ID; d += 256) {
        float lg[16], lmax = -1e30f;
        for (int k = 0; k < kp; k++) {
            lg[k] = vg[(size_t)(g * kp + k) * p.vg_row + ID + d] + prm[p.ape_off + k * ID + d];
            if (lg[k] > lmax) lmax = lg[k];
        }
        float den = 0.f;
        for (int k = 0; k < kp; k++) { lg[k] = expf(lg[k] - lmax); den += lg[k]; }
        float acc = 0.f;
        for (int k = 0; k < kp; k++) acc += (lg[k] / den) * vg[(size_t)(g * kp + k) * p.vg_row + d];
        pv[d] = acc;
        a += (double)acc * acc;
    }
    const float inv = (float)(1.0 / sqrt(hy4c_dsum(a, rd, tid) / (double)ID + (double)p.eps));
    for (int d = tid; d < ID; d += 256) pv[d] = pv[d] * inv * prm[p.nw_off + d];
    __syncthreads();
    float *out = pk + (size_t)g * ID;
    const int *ps = rp + 4 * g * kp;
    for (int d = tid; d < ID - p.R; d += 256) out[d] = pv[d];
    for (int i = tid; i < p.R / 2; i += 256) hy4c_turn(out + ID - p.R, pv + ID - p.R, ps, prm + p.f_off, i, p.sec1, p.sec2);
}
static int cc_hy4_pool(CcBuf *vg, CcBuf *prm, CcBuf *st, CcBuf *rp, CcBuf *pk, const CcHy4Pool *p) {
    CcCtx *c = live();
    if (!c || !p || !vg || !prm || !st || !rp || !pk || p->maxg < 1 || p->ID < 2 || p->kpool < 1 || p->kpool > 16 || p->R > p->ID) return 0;
    coli_launch(hy4c_pool_k, (unsigned)p->maxg, 256, (size_t)p->ID * sizeof(float), c->stream, fp(vg), fp(prm),
                reinterpret_cast<const int *>(fp(st)), reinterpret_cast<const int *>(fp(rp)), fpw(pk), *p);
    return launched(c, "hy4 pool");
}

/* ---- each row's attended positions ------------------------------------------------------- */
#define HY4C_SEL_G 64   /* pooled groups a block scores */
__global__ void __launch_bounds__(256) hy4c_score_k(const float *q, const float *w, const float *pk, const int *st, float *sc, CcHy4Sel p) {
    COLI_PDL_WAIT();
    extern __shared__ float qs[];   /* the row's IH * ID query, then its IH weights */
    const int s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, IH = p.IH, ID = p.ID;
    const int pos = st[CC_HY4_ST_POS0] + p.rb + s, nh = pos / p.kpool, g0 = (int)blockIdx.x * HY4C_SEL_G;
    if (nh <= p.keep || g0 >= nh) return;
    float *wv = qs + IH * ID;
    for (int i = tid; i < IH * ID; i += 256) qs[i] = q[p.q_off + (size_t)s * p.q_row + i];
    for (int h = tid; h < IH; h += 256) wv[h] = w[p.w_off + (size_t)s * p.w_row + h] * p.wscale;
    __syncthreads();
    const int g1 = g0 + HY4C_SEL_G < nh ? g0 + HY4C_SEL_G : nh;
    for (int g = g0 + warp; g < g1; g += 8) {
        const float *k = pk + (size_t)g * ID;
        float tot = 0.f;
        for (int h = 0; h < IH; h++) {
            float dt = 0.f;
            for (int d = lane; d < ID; d += 32) dt += qs[h * ID + d] * k[d];
            for (int o = 16; o; o >>= 1) dt += cc_shfl_xor(dt, o);
            if (dt > 0.0f) tot += dt * wv[h];
        }
        if (!lane) sc[(size_t)s * p.sc_row + g] = tot;
    }
}
__global__ void __launch_bounds__(256) hy4c_pick_k(const float *sc, const int *st, int *list, CcHy4Sel p) {
    COLI_PDL_WAIT();
    __shared__ unsigned cnt[256];
    const int s = blockIdx.x, tid = threadIdx.x, kp = p.kpool;
    const int pos = st[CC_HY4_ST_POS0] + p.rb + s, cg = pos / kp, nh = cg, keep = p.keep;
    int *L = list + (size_t)(p.rb + s) * p.l_row;
    if (nh <= keep) {   /* every causal position fits */
        for (int t = tid; t <= pos; t += 256) L[1 + t] = t;
        if (!tid) L[0] = pos + 1;
        return;
    }
    const float *v = sc + (size_t)s * p.sc_row;
    unsigned K = 0u;   /* the keep-th largest key, bit by bit */
    for (int bit = 31; bit >= 0; bit--) {
        const unsigned cand = K | (1u << (unsigned)bit);
        unsigned cn = 0u;
        for (int j = tid; j < nh; j += 256) if (ccd_okey(v[j]) >= cand) cn++;
        if (ccd_wsum(cn, cnt, tid) >= (unsigned)keep) K = cand;
    }
    unsigned ab = 0u;
    for (int j = tid; j < nh; j += 256) if (ccd_okey(v[j]) > K) ab++;
    const int need = keep - (int)ccd_wsum(ab, cnt, tid);
    unsigned seen_eq = 0u, placed = 0u;
    for (int j0 = 0; j0 < nh; j0 += 256) {
        const int j = j0 + tid, ok = j < nh;
        const unsigned key = ok ? ccd_okey(v[j]) : 0u, eq = ok && key == K ? 1u : 0u;
        const unsigned eq_before = ccd_wscan(eq, cnt, tid) + seen_eq;
        const unsigned sel = ok && (key > K || (eq && eq_before < (unsigned)need)) ? 1u : 0u;
        const unsigned at = ccd_wscan(sel, cnt, tid) + placed;
        if (sel) for (int k = 0; k < kp; k++) L[1 + (int)at * kp + k] = j * kp + k;
        seen_eq += ccd_wsum(eq, cnt, tid);
        placed += ccd_wsum(sel, cnt, tid);
    }
    const int base = keep * kp, tn = p.tail ? pos - cg * kp + 1 : 0;
    for (int t = tid; t < tn; t += 256) L[1 + base + t] = cg * kp + t;
    if (!tid) L[0] = base + tn;
}
static int cc_hy4_sel(CcBuf *q, CcBuf *w, CcBuf *pk, CcBuf *st, CcBuf *sc, CcBuf *list, const CcHy4Sel *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !w || !pk || !st || !sc || !list || p->S < 1 || p->IH < 1 || p->ID < 1 || p->kpool < 1 ||
        p->keep < 0 || p->gmax < 1 || p->sc_row < p->gmax) return 0;
    const int *sp = reinterpret_cast<const int *>(fp(st));
    coli_launch(hy4c_score_k, dim3((unsigned)((p->gmax + HY4C_SEL_G - 1) / HY4C_SEL_G), (unsigned)p->S), 256,
                (size_t)(p->IH * p->ID + p->IH) * sizeof(float), c->stream, fp(q), fp(w), fp(pk), sp, fpw(sc), *p);
    if (!launched(c, "hy4 scores")) return 0;
    coli_launch(hy4c_pick_k, (unsigned)p->S, 256, 0, c->stream, fp(sc), sp, reinterpret_cast<int *>(fpw(list)), *p);
    return launched(c, "hy4 pick");
}

/* ---- the attention ----------------------------------------------------------------------- */
/* row r's positions: its list (win 0), its window (win > 0), or every one up to it (win < 0) */
__device__ __forceinline__ int hy4c_att_rows(const int *st, const int *list, const CcHy4Attn &p, int r, int *t0, const int **lst) {
    const int pos = st[CC_HY4_ST_POS0] + r;
    *lst = nullptr; *t0 = 0;
    if (p.win > 0) { const int a = pos - p.win + 1 > 0 ? pos - p.win + 1 : 0; *t0 = a; return pos - a + 1; }
    if (p.win < 0) return pos + 1;
    const int *L = list + (size_t)r * p.l_row;
    *lst = L + 1;
    return L[0];
}
__device__ __forceinline__ int hy4c_slot(const CcHy4Attn &p, int t) { return p.cap ? t % p.cap : t; }
#define HY4C_TILE 16
#define HY4C_PART 256
#define HY4C_PART_MIN 16
__device__ __forceinline__ float hy4c_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
/* 1. the absorbed query: qa[s][h] = q's nope part through head h's Q latent rows, then its rope part */
__global__ void __launch_bounds__(256) hy4c_absorb_k(float *qa, const float *q, const uint16_t *w, CcHy4Attn p, int r0) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, s = blockIdx.y, K = p.K, Q = p.Q, R = p.R, V = p.V, KR = K + R;
    const float *qh = q + p.q_off + (size_t)(r0 + s) * p.q_row + (size_t)h * (Q + R);
    const uint16_t *wk = w + (size_t)h * (Q + V) * K;
    float *out = qa + ((size_t)s * p.H + h) * KR;
    const int k = blockIdx.z * blockDim.x + threadIdx.x;   /* an output a thread, a block 256 of them */
    if (k < K) {
        float a = 0.f;
        for (int d = 0; d < Q; d++) a += qh[d] * hy4c_bf(wk[(size_t)d * K + k]);
        out[k] = a;
    }
    if (blockIdx.z == 0) for (int d = threadIdx.x; d < R; d += blockDim.x) out[K + d] = qh[Q + d];
}
/* 2. scores: block (tile, s) reads its 16 KV rows once and scores them for every head */
__global__ void __launch_bounds__(256) hy4c_ascore_k(float *sc, const float *qa, const int *st, const int *list, const float *kv, CcHy4Attn p, int r0) {
    COLI_PDL_WAIT();
    extern __shared__ float tile[];
    const int s = blockIdx.y, i0 = blockIdx.x * HY4C_TILE, KR = p.K + p.R, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int t0; const int *lst;
    const int n = hy4c_att_rows(st, list, p, r0 + s, &t0, &lst), nt = n - i0 < HY4C_TILE ? n - i0 : HY4C_TILE;
    if (nt <= 0) return;
    for (int i = threadIdx.x; i < nt * KR; i += blockDim.x) {
        const int j = i / KR, t = lst ? lst[i0 + j] : t0 + i0 + j;
        tile[i] = kv[(size_t)hy4c_slot(p, t) * KR + i % KR];
    }
    __syncthreads();
    const int h0 = blockIdx.z * 8, hn = p.H - h0 < 8 ? p.H - h0 : 8;   /* the block's eight heads */
    for (int q = warp; q < hn * nt; q += 8) {
        const int h = h0 + q / nt, t = q % nt;
        const float *a = qa + ((size_t)s * p.H + h) * KR, *r = tile + (size_t)t * KR;
        float v = 0.f;
        for (int k = lane; k < KR; k += 32) v += a[k] * r[k];
        for (int o = 16; o; o >>= 1) v += cc_shfl_xor(v, o);
        if (!lane) sc[((size_t)s * p.H + h) * p.lcap + i0 + t] = v * p.scale;
    }
}
/* 3. the softmax of head h of row s, its sink in the denominator */
__global__ void __launch_bounds__(256) hy4c_softmax_k(float *sc, const int *st, const int *list, const float *sinks, CcHy4Attn p, int r0) {
    COLI_PDL_WAIT();
    __shared__ float red[8];
    const int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int t0; const int *lst;
    const int n = hy4c_att_rows(st, list, p, r0 + s, &t0, &lst);
    float *pr = sc + ((size_t)s * p.H + h) * p.lcap;
    float m = -3.402823466e+38F;
    for (int t = threadIdx.x; t < n; t += 256) m = fmaxf(m, pr[t]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, cc_shfl_xor(m, o));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = sinks[h];
    for (int i = 0; i < 8; i++) m = fmaxf(m, red[i]);
    __syncthreads();
    float z = 0.f;
    for (int t = threadIdx.x; t < n; t += 256) { const float e = expf(pr[t] - m); pr[t] = e; z += e; }
    for (int o = 16; o; o >>= 1) z += cc_shfl_xor(z, o);
    if (!lane) red[warp] = z;
    __syncthreads();
    z = expf(sinks[h] - m);
    for (int i = 0; i < 8; i++) z += red[i];
    const float inv = 1.f / z;
    for (int t = threadIdx.x; t < n; t += 256) pr[t] *= inv;
}
/* 4. the attended latent in parts of pz positions, each KV row read once a 64 columns */
__global__ void __launch_bounds__(256) hy4c_latent_k(float *part, const float *sc, const int *st, const int *list, const float *kv, CcHy4Attn p, int r0, int gn, int pz) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, z = blockIdx.z, k = blockIdx.x * 64 + (threadIdx.x & 63), hg = threadIdx.x >> 6, KR = p.K + p.R, H = p.H, K = p.K;
    int t0; const int *lst;
    const int n = hy4c_att_rows(st, list, p, r0 + s, &t0, &lst), a = z * pz, b = n < a + pz ? n : a + pz;
    if (a >= n || k >= K) return;
    float *out = part + (size_t)z * gn * H * K;
    for (int h0 = hg * 16; h0 < H; h0 += 4 * 16) {
        const int nh = H - h0 < 16 ? H - h0 : 16;
        float acc[16];
        for (int j = 0; j < 16; j++) acc[j] = 0.f;
        for (int i = a; i < b; i++) {
            const int t = lst ? lst[i] : t0 + i;
            const float v = kv[(size_t)hy4c_slot(p, t) * KR + k];
            const float *pr = sc + ((size_t)s * H + h0) * p.lcap + i;
            for (int j = 0; j < nh; j++) acc[j] += pr[(size_t)j * p.lcap] * v;
        }
        for (int j = 0; j < nh; j++) out[((size_t)s * H + h0 + j) * K + k] = acc[j];
    }
}
/* 4b. a row's parts added in order */
__global__ void hy4c_latent_sum_k(float *cl, const float *part, const int *st, const int *list, CcHy4Attn p, int r0, int gn, int pz) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, H = p.H, K = p.K;
    if (i >= H * K) return;
    int t0; const int *lst;
    const int n = hy4c_att_rows(st, list, p, r0 + s, &t0, &lst), nz = (n + pz - 1) / pz;
    const size_t at = (size_t)s * H * K + i;
    float a = nz > 0 ? part[at] : 0.f;
    for (int z = 1; z < nz; z++) a += part[(size_t)z * gn * H * K + at];
    cl[at] = a;
}
/* 5. head h of row s through its V rows, a warp an output */
__global__ void __launch_bounds__(256) hy4c_out_k(float *o, const float *cl, const uint16_t *w, CcHy4Attn p, int r0) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, K = p.K, V = p.V;
    const uint16_t *wv = w + (size_t)h * (p.Q + V) * K + (size_t)p.Q * K;
    const float *c = cl + ((size_t)s * p.H + h) * K;
    const int v1 = (int)(blockIdx.z + 1) * 64 < V ? (int)(blockIdx.z + 1) * 64 : V;   /* the block's 64 outputs */
    for (int v = (int)blockIdx.z * 64 + warp; v < v1; v += 8) {
        const uint16_t *row = wv + (size_t)v * K;
        float a = 0.f;
        for (int k = lane; k < K; k += 32) a += c[k] * hy4c_bf(row[k]);
        for (int q = 16; q; q >>= 1) a += cc_shfl_xor(a, q);
        if (!lane) o[p.o_off + (size_t)(r0 + s) * p.o_row + (size_t)h * V + v] = a;
    }
}
static int cc_hy4_attn(CcBuf *q, const void *w, const void *kv, const void *sinks, CcBuf *st, CcBuf *list, CcBuf *scr, CcBuf *o, const CcHy4Attn *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !w || !kv || !sinks || !st || !scr || !o || (!p->win && !list) || p->S < 1 || p->G < 1 ||
        p->H < 1 || p->K < 1 || p->K > 1024 || p->Q < 1 || p->V < 1 || p->R < 0 || p->lcap < 1) return 0;
    if ((size_t)HY4C_TILE * (p->K + p->R) * sizeof(float) > 48 * 1024 || cc_hy4_attn_floats(p) * sizeof(float) > scr->bytes) return 0;
    const int KR = p->K + p->R, nz0 = (p->lcap + HY4C_PART - 1) / HY4C_PART;
    const int *sp = reinterpret_cast<const int *>(fp(st)), *lp = list ? reinterpret_cast<const int *>(fp(list)) : nullptr;
    const uint16_t *wp = (const uint16_t *)w;
    const float *kvp = (const float *)kv, *snk = (const float *)sinks, *qp = fp(q);
    float *op = fpw(o), *base = fpw(scr);
    for (int r0 = 0; r0 < p->S; r0 += p->G) {
        const int gn = p->S - r0 < p->G ? p->S - r0 : p->G;
        const size_t gh = (size_t)gn * p->H;
        /* the positions a part of the latent takes: split-K as the decode attention wants it, the fewest
         * (HY4C_PART_MIN, 16) whose parts the scratch's G rows of 256-position parts hold. One row of a
         * decode step had 8 blocks for the card's 70 SMs (97 us a layer on an RTX PRO 4000) */
        int pz = HY4C_PART_MIN;
        while (pz < HY4C_PART && (size_t)((p->lcap + pz - 1) / pz) * gn > (size_t)nz0 * p->G) pz *= 2;
        const int nz = (p->lcap + pz - 1) / pz;
        float *qa = base, *sc = qa + gh * KR, *cl = sc + gh * p->lcap, *part = cl + gh * p->K;
        coli_launch(hy4c_absorb_k, dim3((unsigned)p->H, (unsigned)gn, (unsigned)((p->K + 255) / 256)), 256, 0, c->stream, qa, qp, wp, *p, r0);
        coli_launch(hy4c_ascore_k, dim3((unsigned)((p->lcap + HY4C_TILE - 1) / HY4C_TILE), (unsigned)gn, (unsigned)((p->H + 7) / 8)), 256,
                    (size_t)HY4C_TILE * KR * sizeof(float), c->stream, sc, (const float *)qa, sp, lp, kvp, *p, r0);
        coli_launch(hy4c_softmax_k, dim3((unsigned)p->H, (unsigned)gn), 256, 0, c->stream, sc, sp, lp, snk, *p, r0);
        coli_launch(hy4c_latent_k, dim3((unsigned)((p->K + 63) / 64), (unsigned)gn, (unsigned)nz), 256, 0, c->stream,
                    part, (const float *)sc, sp, lp, kvp, *p, r0, gn, pz);
        coli_launch(hy4c_latent_sum_k, dim3((unsigned)((p->H * p->K + 255) / 256), (unsigned)gn), 256, 0, c->stream,
                    cl, (const float *)part, sp, lp, *p, r0, gn, pz);
        coli_launch(hy4c_out_k, dim3((unsigned)p->H, (unsigned)gn, (unsigned)((p->V + 63) / 64)), 256, 0, c->stream, op, (const float *)cl, wp, *p, r0);
        if (!launched(c, "hy4 attention")) return 0;
    }
    return 1;
}
#endif
