/* cuda_inkc.cuh -- Inkling's and Inkling-2's ops on the CUDA chain (cuda_chain.h's sconv, relattn,
 * ink2_mix, ink2_clip and ink2_dconv), included once by cuda_chain.cu after cuda_glm53c.cuh, whose
 * grid helper it uses. Each is the Vulkan chain's op of the same name (shaders/chain_sconv.comp,
 * chain_relattn.comp, chain_ink2.comp) with the same fields in the same order; vk_chain.h has
 * their contracts:
 *   sconv      mode 0 the depthwise causal short convolution with its ring (residual inside),
 *              mode 1 x *= fc, mode 2 x /= fc over n floats
 *   relattn    grouped attention with a relative-position bias bank, a per-row tau, a sliding
 *              window over a ring cache, the step's own rows from kvs, and with has_sink a sink
 *              logit per (row, head) in tau at sink_off that starts the online softmax
 *   ink2_mix   the attention residuals' mix of RMS-normalised block states and the stream
 *   ink2_clip  the L2 clip of each segment after an optional per-element scale
 *   ink2_dconv a global layer's dynamic short convolution with its state */

__global__ static void ccg_sconv_k(float *x, const float *w, float *ring, CcSconv p) {
    COLI_PDL_WAIT();
    const long c = (long)(blockIdx.x + blockIdx.y * gridDim.x) * 64 + threadIdx.x;
    if (p.mode != 0) {
        if (c >= p.n) return;
        const float v = x[p.x_off + c];
        x[p.x_off + c] = p.mode == 1 ? v * p.fc : v / p.fc;
        return;
    }
    if (c >= p.C) return;
    const int nh = p.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const float *wc = w + p.w_off + c * p.CK;
    const float wl = wc[p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        const long xi = p.x_off + (long)s * p.x_row + c;
        const float cur = x[xi];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        x[xi] = acc + cur;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

/* tile b0 (128 positions from b0) of a (head, row)'s attention into its running max m, sum l and
 * weighted V (acc0: dims tid, acc1: tid + 128): chain_relattn.comp's online softmax step */
__device__ __forceinline__ float ccg_ldf(float x) { return x; }
__device__ __forceinline__ float ccg_ldf(__half x) { return __half2float(x); }
template <typename KT = float>
__device__ __forceinline__ void ccg_relattn_tile(const KT *__restrict__ kc, const KT *__restrict__ vc, const float *__restrict__ kvs,
        const float *__restrict__ relp, const CcRelAttn &p, const float *qs, const float *rs, float *pe, float *red, int *pt,
        int kvh, int qpos, int t0, int n, float ts, int b0, int tid, float &m, float &l, float &acc0, float &acc1) {
    const int i = b0 + tid;
    float sv = -3.0e38f;
    if (i < n) {
        const int t = t0 + i;
        pt[tid] = t;
        float a = 0.f;
        if (t < p.pos_base) { const KT *kr = kc + p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd; for (int d = 0; d < p.hd; d++) a += qs[d] * ccg_ldf(kr[d]); }
        else { const float *kr = kvs + p.ks_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd; for (int d = 0; d < p.hd; d++) a += qs[d] * kr[d]; }
        const int dist = qpos - t;
        float bias = 0.f;
        if (dist < p.ext) for (int j = 0; j < p.d_rel; j++) bias += rs[j] * relp[p.relp_off + j * p.ext + dist];
        sv = ts * (a * p.scale + bias);
    }
    red[tid] = sv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) { if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]); __syncthreads(); }
    const float mn = fmaxf(m, red[0]);
    __syncthreads();
    const float e = i < n ? expf(sv - mn) : 0.f;
    pe[tid] = e; red[tid] = e;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid + off]; __syncthreads(); }
    const float corr = expf(m - mn);
    l = l * corr + red[0];
    acc0 *= corr; acc1 *= corr;
    const int cnt = min(128, n - b0), d0 = tid, d1 = tid + 128;
    for (int j = 0; j < cnt; j++) {
        const int t = pt[j];
        const float w = pe[j];
        if (t < p.pos_base) {
            const KT *vr = vc + p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd;
            if (d0 < p.hd) acc0 += w * ccg_ldf(vr[d0]);
            if (d1 < p.hd) acc1 += w * ccg_ldf(vr[d1]);
        } else {
            const float *vr = kvs + p.vs_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd;
            if (d0 < p.hd) acc0 += w * vr[d0];
            if (d1 < p.hd) acc1 += w * vr[d1];
        }
    }
    m = mn;
    __syncthreads();
}
/* one block of 128 per (head, row): chain_relattn.comp's online softmax over tiles of 128 positions.
 * part (the split, a decode step's rows): block z takes tile z alone, its max, sum and weighted V into
 * part (hd + 2 floats a (row, head, tile)), and ccg_relattn_join_k joins the tiles */
template <typename KT>
__device__ __forceinline__ void ccg_relattn_head(const float *q, const KT *kc, const KT *vc, float *o, const float *kvs,
                                                const float *r, const float *relp, const float *tau, const float *gate,
                                                CcRelAttn p, float *part) {
    const int h = (int)blockIdx.x, s = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int kvh = h / (p.H / p.KVH);
    __shared__ float qs[256], rs[64], pe[128], red[128];
    __shared__ int pt[128];
    const int qb = p.q_off + s * p.q_row + h * p.hd;
    for (int d = tid; d < p.hd; d += 128) qs[d] = q[qb + d];
    for (int j = tid; j < p.d_rel; j += 128) rs[j] = r[p.r_off + s * p.r_row + h * p.d_rel + j];
    const int qpos = p.pos_base + s;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const float ts = tau[p.tau_off + s];
    __syncthreads();
    float m = -3.0e38f, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    if (part) {
        const int z = (int)blockIdx.z, b0 = z * 128;
        if (b0 < n) ccg_relattn_tile(kc, vc, kvs, relp, p, qs, rs, pe, red, pt, kvh, qpos, t0, n, ts, b0, tid, m, l, acc0, acc1);
        float *pp = part + (((long)s * p.H + h) * gridDim.z + z) * (p.hd + 2);
        if (tid == 0) { pp[0] = m; pp[1] = l; }
        if (tid < p.hd) pp[2 + tid] = acc0;
        if (tid + 128 < p.hd) pp[2 + tid + 128] = acc1;
        return;
    }
    if (p.has_sink) { m = tau[p.sink_off + s * p.H + h]; l = 1.f; }
    for (int b0 = 0; b0 < n; b0 += 128)
        ccg_relattn_tile(kc, vc, kvs, relp, p, qs, rs, pe, red, pt, kvh, qpos, t0, n, ts, b0, tid, m, l, acc0, acc1);
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int ob = p.o_off + s * p.o_row + h * p.hd;
    if (tid < p.hd) {
        float v = acc0 * inv;
        if (gate) v = v * cc_sig(gate[ob + tid]);
        o[ob + tid] = v;
    }
    if (tid + 128 < p.hd) {
        float v = acc1 * inv;
        if (gate) v = v * cc_sig(gate[ob + tid + 128]);
        o[ob + tid + 128] = v;
    }
}
/* Single-conversation attention optionally gates the result. A public graph instead reads
 * its position on device. Keep their arguments distinct and share only the arithmetic. */
template <typename KT = float>
__global__ static void ccg_relattn_k(const float *q, const KT *kc, const KT *vc, float *o, const float *kvs,
                                     const float *r, const float *relp, const float *tau, const float *gate, CcRelAttn p, float *part) {
    COLI_PDL_WAIT();
    ccg_relattn_head(q, kc, vc, o, kvs, r, relp, tau, gate, p, part);
}
template <typename KT>
__global__ static void ccg_relattn_pb_k(const float *q, const KT *kc, const KT *vc, float *o, const float *kvs,
                                        const float *r, const float *relp, const float *tau, CcRelAttn p, float *part, const int *pb) {
    COLI_PDL_WAIT();
    if (pb) p.pos_base = *pb;
    ccg_relattn_head(q, kc, vc, o, kvs, r, relp, tau, nullptr, p, part);
}
/* the split's join: a (head, row)'s nc tiles (and its sink) in tile order into its output.
 * Batches expf(m_z - M) in shared memory (128 tiles/chunk) while preserving the exact
 * sequential z = 0..nc-1 FP32 accumulation order for L and acc and exact acc / L division. */
__global__ static void ccg_relattn_join_k(const float *__restrict__ part, const float *__restrict__ tau,
                                          float *__restrict__ o, const float *__restrict__ gate, CcRelAttn p, int nc) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, s = (int)blockIdx.y, tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int stride = p.hd + 2;
    const float *pp = part + ((long)s * p.H + h) * nc * stride;
    __shared__ float sl[128], sw[128], red[256];
    float m_loc = (tid == 0 && p.has_sink) ? tau[p.sink_off + s * p.H + h] : -3.0e38f;
    for (int z = tid; z < nc; z += nt) {
        const float *pz = pp + (long)z * stride;
        if (pz[1] > 0.f) m_loc = fmaxf(m_loc, pz[0]);
    }
    red[tid] = m_loc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float M = red[0];
    float L = p.has_sink ? expf(tau[p.sink_off + s * p.H + h] - M) : 0.f, acc = 0.f;
    for (int z0 = 0; z0 < nc; z0 += 128) {
        const int chunk = min(128, nc - z0);
        if (tid < chunk) {
            const float *pz = pp + (long)(z0 + tid) * stride;
            const float lv = pz[1];
            sl[tid] = lv;
            sw[tid] = lv > 0.f ? expf(pz[0] - M) : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < chunk; k++) {
            const float lv = sl[k];
            if (!(lv > 0.f)) continue;
            const float w = sw[k];
            L += lv * w;
            if (tid < p.hd) acc += pp[(long)(z0 + k) * stride + 2 + tid] * w;
        }
        __syncthreads();
    }
    if (tid < p.hd) {
        const long idx = p.o_off + (long)s * p.o_row + (long)h * p.hd + tid;
        float v = L > 0.f ? acc / L : 0.f;
        if (gate) v = v * cc_sig(gate[idx]);
        o[idx] = v;
    }
}

/* the split's join: a (head, row)'s nc tiles (and its sink) in tile order into its output */
__device__ static void ccg_relattn_join_row(const float *part, const float *tau, float *o, const CcRelAttn &p, int nc, int h, int s,
                                             int tid) {
    const float *pp = part + ((long)s * p.H + h) * nc * (p.hd + 2);
    float M = p.has_sink ? tau[p.sink_off + s * p.H + h] : -3.0e38f;
    for (int z = 0; z < nc; z++) if (pp[(long)z * (p.hd + 2) + 1] > 0.f) M = fmaxf(M, pp[(long)z * (p.hd + 2)]);
    float L = p.has_sink ? expf(tau[p.sink_off + s * p.H + h] - M) : 0.f, acc = 0.f;
    for (int z = 0; z < nc; z++) {
        const float *pz = pp + (long)z * (p.hd + 2);
        if (!(pz[1] > 0.f)) continue;
        const float w = expf(pz[0] - M);
        L += pz[1] * w;
        if (tid < p.hd) acc += pz[2 + tid] * w;
    }
    if (tid < p.hd) o[p.o_off + s * p.o_row + h * p.hd + tid] = L > 0.f ? acc / L : 0.f;
}
__global__ static void ccg_relattn_public_join_k(const float *part, const float *tau, float *o, CcRelAttn p, int nc) {
    COLI_PDL_WAIT();
    ccg_relattn_join_row(part, tau, o, p, nc, (int)blockIdx.x, (int)blockIdx.y, (int)threadIdx.x);
}

/* one block of 256 per row: every vector's sums in one pass, the warps' joined in order */
__global__ static void ccg_ink2_mix_k(const float *x, const float *blk, const float *prm, float *y, CcInk2Mix p) {
    COLI_PDL_WAIT();
    const int s = (int)(blockIdx.x + blockIdx.y * gridDim.x), tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    if (s >= p.S) return;
    __shared__ float pms[8 * 16], pdt[8 * 16], sc[16], rr[16];
    const float *xb = x + p.x_off + (long)s * p.x_row, *bb = blk ? blk + p.b_off + (long)s * p.b_row : xb;
    const float *q = prm + p.w_off;
    float ms[16], dt[16];
#pragma unroll
    for (int e = 0; e < 16; e++) { ms[e] = 0.f; dt[e] = 0.f; }
    for (int d = tid; d < p.D; d += 256) {
        const float qv = q[d];
#pragma unroll
        for (int e = 0; e < 16; e++) {
            if (e > p.nb) break;
            const float v = e < p.nb ? bb[(long)e * p.D + d] : xb[d];
            ms[e] += v * v; dt[e] += v * qv;
        }
    }
#pragma unroll
    for (int e = 0; e < 16; e++) {
        if (e > p.nb) break;
        float a = ms[e], b = dt[e];
        for (int off = 16; off > 0; off >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, off); b += __shfl_xor_sync(0xffffffffu, b, off); }
        if (ln == 0) { pms[wp * 16 + e] = a; pdt[wp * 16 + e] = b; }
    }
    __syncthreads();
    if (tid <= p.nb) {
        float a = 0.f, b = 0.f;
        for (int g = 0; g < 8; g++) { a += pms[g * 16 + tid]; b += pdt[g * 16 + tid]; }
        const float r = 1.f / sqrtf(a / (float)p.D + p.eps);
        rr[tid] = r; sc[tid] = (b * r) * p.scale;
    }
    __syncthreads();
    if (tid == 0) {
        float m = sc[0];
        for (int e = 1; e <= p.nb; e++) if (sc[e] > m) m = sc[e];
        float sum = 0.f;
        for (int e = 0; e <= p.nb; e++) { sc[e] = expf(sc[e] - m); sum += sc[e]; }
        for (int e = 0; e <= p.nb; e++) sc[e] /= sum;
    }
    __syncthreads();
    float *yb = y + p.y_off + (long)s * p.y_row;
    for (int d = tid; d < p.D; d += 256) {
        float a = 0.f;
        for (int e = 0; e < p.nb; e++) a += sc[e] * (bb[(long)e * p.D + d] * rr[e]);
        yb[d] = a + sc[p.nb] * (xb[d] * rr[p.nb]);
    }
}

/* one block of 256 per segment */
__global__ static void ccg_ink2_clip_k(float *x, const float *w, CcInk2Clip p) {
    COLI_PDL_WAIT();
    const int g = (int)(blockIdx.x + blockIdx.y * gridDim.x), tid = (int)threadIdx.x;
    if (g >= p.nseg) return;
    __shared__ float red[256];
    const int j = g % p.per_row;
    float *v = x + p.x_off + (long)(g / p.per_row) * p.x_row + (long)j * p.n;
    const float *sw = p.has_w ? w + p.w_off + (long)j * p.n : nullptr;
    float ss = 0.f;
    for (int i = tid; i < p.n; i += 256) { float a = v[i]; if (sw) a *= sw[i]; ss += a * a; }
    red[tid] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid + off]; __syncthreads(); }
    const float f = p.thr / (sqrtf(red[0]) + 1e-6f);
    for (int i = tid; i < p.n; i += 256) { float a = v[i]; if (sw) a *= sw[i]; v[i] = f < 1.f ? a * f : a; }
}

/* one thread per channel over the step's rows */
__global__ static void ccg_ink2_dconv_k(float *x, const float *dyn, const float *st, float *ring, CcInk2Dconv p) {
    COLI_PDL_WAIT();
    const long c = (long)(blockIdx.x + blockIdx.y * gridDim.x) * 256 + threadIdx.x;
    if (c >= p.C) return;
    const int K = p.K, nh = K - 1, h = (int)(c / p.hd);
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    for (int s = 0; s < p.S; s++) {
        const long xi = p.x_off + (long)s * p.x_row + c;
        const float cur = x[xi];
        const float *dw = dyn + p.d_off + (long)s * p.d_row + h * K;
        float acc = cur * (st[p.st_off + c] + dw[0]);
#pragma unroll
        for (int lag = 1; lag < 9; lag++) if (lag < K) acc += hist[nh - lag] * (st[p.st_off + (long)lag * p.C + c] + dw[lag]);
        x[xi] = (acc + cur) / p.fc;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

/* Inkling-2's own ops: after Inkling's kernels, which some of them launch, and before the launchers below, which
 * call cc_relattn_impl and cc_ink2_mix_2304_go; each file after the ones it uses */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#include "cuda_ink2c_common.cuh"    /* the backend's entry points, switches, helpers, the decode graph */
#include "cuda_ink2c_embed.cuh"     /* the embedding of Q8_0 rows */
#include "cuda_ink2c_conv.cuh"      /* convolutions and the K/V preparation */
#include "cuda_ink2c_proj.cuh"      /* projections and the loop gate */
#include "cuda_ink2c_attn.cuh"      /* attention */
#include "cuda_ink2c_norm.cuh"      /* mixes and norms */
#include "cuda_ink2c_moe.cuh"       /* routing and experts */
#include "cuda_ink2c_prewarm.cuh"   /* the warm-up at start */
#endif

static int cc_sconv(CcBuf *x, CcBuf *w, CcBuf *ring, const CcSconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || (p->mode == 0 && (p->CK < 1 || p->CK > 9 || !w || !ring))) return 0;
    const long n = p->mode == 0 ? p->C : p->n;
    if (n <= 0) return 1;
    dim3 g; cg_grid((n + 63) / 64, &g);
    coli_launch(ccg_sconv_k, g, 64, 0, c->stream, fpw(x), p->mode == 0 ? fp(w) : fp(x), p->mode == 0 ? fpw(ring) : fpw(x), *p);
    return launched(c, "sconv");
}
/* relattn_kv16: the rings relattn, relattn_pb and ink2_kv_put take (kc, vc) in float16, offsets in halves, for the
 * calls after; returns the one before (on < 0: asks) */
static int cc_relattn_kv16_set(int on) {
    const int was = g_cc_rel16;
    if (on >= 0) g_cc_rel16 = on != 0;
    return was;
}
/* chain_relattn_tile.comp on CUDA (its header has the contract and the layout): a block a KV head and rb consecutive
 * rows with that head's G query heads, each K and V row of a tile read once for the rb * G (row, head) pairs through
 * shared memory, each pair's arithmetic ccg_relattn_k's in its order: the same bits */
template <int G, int ND, typename KE>
__global__ static void __launch_bounds__(256) ccg_relattn_tile_k(const float *__restrict__ q, const KE *__restrict__ kc,
        const KE *__restrict__ vc, float *__restrict__ o, const float *__restrict__ kvs, const float *__restrict__ r,
        const float *__restrict__ relp, const float *__restrict__ tau, CcRelAttn p, int rb, int jc) {
    COLI_PDL_WAIT();
    constexpr int PM = 24, RBM = PM / G, NA = (RBM + 7) / 8, NB = (RBM + 1) / 2, DC = 16, KVN = 4096;
    __shared__ float kv[KVN], qsh[PM * DC], sc[PM * 128], sm[PM], sl[PM], sn[PM], scr[PM];
    const int kvh = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int sb = (int)blockIdx.y * rb, nrows = min(rb, p.S - sb);
    const int qb0 = p.pos_base + sb, qlast = qb0 + nrows - 1;
    auto row_t0 = [&](int qpos) { return p.window > 0 ? max(0, qpos - p.window + 1) : 0; };
    const int tb0 = row_t0(qb0), span = 128 + row_t0(qlast) - tb0;
    const int KT = (qlast - row_t0(qlast) + 1 + 127) / 128;
    auto k_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_ldf(kc[p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d])
                              : kvs[p.ks_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    auto v_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_ldf(vc[p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d])
                              : kvs[p.vs_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    if (tid < rb * G) {
        const int rr = tid / G, h = kvh * G + tid % G;
        const bool on = rr < nrows && p.has_sink;
        sm[tid] = on ? tau[p.sink_off + (sb + rr) * p.H + h] : -3.0e38f;
        sl[tid] = on ? 1.f : 0.f;
    }
    const int rg = tid >> 5, j = tid & 31, ph = tid >> 7, dg = tid & 127;
    float oacc[NB * G * ND];
#pragma unroll
    for (int i = 0; i < NB * G * ND; i++) oacc[i] = 0.f;
    for (int k = 0; k < KT; k++) {
        const int tb = tb0 + 128 * k, tend = min(tb + span, qlast + 1);
        float sa[NA * G * 4];
#pragma unroll
        for (int i = 0; i < NA * G * 4; i++) sa[i] = 0.f;
        for (int dc = 0; dc < p.hd; dc += DC) {
            __syncthreads();
            for (int idx = tid; idx < span * DC; idx += 256) {
                const int u = idx / DC, dd = idx - u * DC, t = tb + u, d = dc + dd;
                kv[u * (DC + 1) + dd] = t < tend && d < p.hd ? k_at(t, d) : 0.f;
            }
            for (int idx = tid; idx < rb * G * DC; idx += 256) {
                const int pp = idx / DC, dd = idx - pp * DC, rr = pp / G, d = dc + dd;
                qsh[pp * DC + dd] = rr < nrows && d < p.hd ? q[p.q_off + (long)(sb + rr) * p.q_row + (kvh * G + pp % G) * p.hd + d] : 0.f;
            }
            __syncthreads();
            const int dn = min(DC, p.hd - dc);
#pragma unroll
            for (int a = 0; a < NA; a++) {
                const int rr = rg + 8 * a;
                if (rr >= nrows) continue;
                const int ko = (row_t0(qb0 + rr) - tb0 + j) * (DC + 1);
                for (int dd = 0; dd < dn; dd++) {
                    const float k0 = kv[ko + dd], k1 = kv[ko + 32 * (DC + 1) + dd];
                    const float k2 = kv[ko + 64 * (DC + 1) + dd], k3 = kv[ko + 96 * (DC + 1) + dd];
#pragma unroll
                    for (int hh = 0; hh < G; hh++) {
                        const float qv = qsh[(rr * G + hh) * DC + dd];
                        const int b = (a * G + hh) * 4;
                        sa[b] += qv * k0; sa[b + 1] += qv * k1; sa[b + 2] += qv * k2; sa[b + 3] += qv * k3;
                    }
                }
            }
        }
        float sv[NA * G * 4];
        __syncthreads();
#pragma unroll
        for (int a = 0; a < NA; a++) {
            const int rr = rg + 8 * a, s = sb + rr, qpos = qb0 + rr;
            const int t0 = row_t0(qpos), n = qpos - t0 + 1;
            const bool live = rr < nrows && 128 * k < n;
            const float ts = live ? tau[p.tau_off + s] : 0.f;
#pragma unroll
            for (int hh = 0; hh < G; hh++) {
                const int b = (a * G + hh) * 4, h = kvh * G + hh;
                float mx = -3.0e38f;
#pragma unroll
                for (int li = 0; li < 4; li++) {
                    const int i = 128 * k + j + 32 * li;
                    float v = -3.0e38f;
                    if (live && i < n) {
                        const int dist = qpos - (t0 + i);
                        float bias = 0.f;
                        if (dist < p.ext)
                            for (int jj = 0; jj < p.d_rel; jj++)
                                bias += r[p.r_off + (long)s * p.r_row + h * p.d_rel + jj] * relp[p.relp_off + jj * p.ext + dist];
                        v = ts * (sa[b + li] * p.scale + bias);
                    }
                    sv[b + li] = v;
                    mx = fmaxf(mx, v);
                }
                if (rr < rb) kv[(rr * G + hh) * 32 + j] = mx;
            }
        }
        __syncthreads();
        if (tid < rb * G) {
            const int rr = tid / G, qpos = qb0 + rr;
            if (rr < nrows && 128 * k < qpos - row_t0(qpos) + 1) {
                float mx = -3.0e38f;
                for (int i = 0; i < 32; i++) mx = fmaxf(mx, kv[tid * 32 + i]);
                const float mn = fmaxf(sm[tid], mx);
                sn[tid] = mn;
                scr[tid] = expf(sm[tid] - mn);
            }
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < NA; a++) {
            const int rr = rg + 8 * a, qpos = qb0 + rr;
            if (rr >= nrows) continue;
            const int n = qpos - row_t0(qpos) + 1;
            const bool live = 128 * k < n;
#pragma unroll
            for (int hh = 0; hh < G; hh++) {
                const int b = (a * G + hh) * 4, pp = rr * G + hh;
                const float mn = live ? sn[pp] : 0.f;
                float e[4];
#pragma unroll
                for (int li = 0; li < 4; li++) {
                    const int i = 128 * k + j + 32 * li;
                    e[li] = live && i < n ? expf(sv[b + li] - mn) : 0.f;
                    sc[pp * 128 + j + 32 * li] = e[li];
                }
                kv[pp * 32 + j] = (e[0] + e[2]) + (e[1] + e[3]);
            }
        }
        __syncthreads();
        if (tid < rb * G) {
            const int rr = tid / G, qpos = qb0 + rr;
            if (rr < nrows && 128 * k < qpos - row_t0(qpos) + 1) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; i++) v[i] = kv[tid * 32 + i] + kv[tid * 32 + i + 16];
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] = v[i] + v[i + 8];
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] = v[i] + v[i + 4];
#pragma unroll
                for (int i = 0; i < 2; i++) v[i] = v[i] + v[i + 2];
                v[0] = v[0] + v[1];
                sl[tid] = sl[tid] * scr[tid] + v[0];
                sm[tid] = sn[tid];
            }
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const int rr = ph + 2 * b, qpos = qb0 + rr;
            if (rr >= nrows || 128 * k >= qpos - row_t0(qpos) + 1) continue;
#pragma unroll
            for (int hh = 0; hh < G; hh++) {
                const float c = scr[rr * G + hh];
#pragma unroll
                for (int e = 0; e < ND; e++) oacc[(b * G + hh) * ND + e] *= c;
            }
        }
        const int w = jc + rb - 1;
        for (int j0 = 0; j0 < 128; j0 += jc) {
            __syncthreads();
            for (int idx = tid; idx < w * p.hd; idx += 256) {
                const int u = idx / p.hd, d = idx - u * p.hd, t = tb + j0 + u;
                kv[idx] = t < tend ? v_at(t, d) : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const int rr = ph + 2 * b, qpos = qb0 + rr;
                if (rr >= nrows) continue;
                const int cnt = min(128, qpos - row_t0(qpos) + 1 - 128 * k) - j0, vo = row_t0(qpos) - tb0;
                const int un = min(jc, cnt);
                for (int u = 0; u < un; u++) {
#pragma unroll
                    for (int e = 0; e < ND; e++) {
                        const int d = dg + 128 * e;
                        if (d >= p.hd) continue;
                        const float vv = kv[(vo + u) * p.hd + d];
#pragma unroll
                        for (int hh = 0; hh < G; hh++) oacc[(b * G + hh) * ND + e] += sc[(rr * G + hh) * 128 + j0 + u] * vv;
                    }
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int rr = ph + 2 * b;
        if (rr >= nrows) continue;
#pragma unroll
        for (int hh = 0; hh < G; hh++) {
            const float l = sl[rr * G + hh], inv = l > 0.f ? 1.f / l : 0.f;
            const long ob = p.o_off + (long)(sb + rr) * p.o_row + (kvh * G + hh) * p.hd;
#pragma unroll
            for (int e = 0; e < ND; e++) {
                const int d = dg + 128 * e;
                if (d < p.hd) o[ob + d] = oacc[(b * G + hh) * ND + e] * inv;
            }
        }
    }
}
/* chain_relattn_tile.comp's SPLIT on CUDA: a decode step's partials (ccg_relattn_k's with part, the same bits), a block a
 * KV head, a block of rows and the tile blockIdx.z of nc, the KV head's query heads at once: each K and V row read once
 * for them; pb_ptr: pos_base from the device (the graphs) */
template <int G, int ND, typename KE>
__global__ static void __launch_bounds__(256) ccg_relattn_split_k(const float *__restrict__ q, const KE *__restrict__ kc,
        const KE *__restrict__ vc, const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
        const float *__restrict__ tau, CcRelAttn p, int rb, int jc, float *__restrict__ part, const int *pb_ptr) {
    COLI_PDL_WAIT();
    constexpr int PM = 24, NU = PM / 2, DC = 16, KVN = 4096;
    __shared__ float kv[KVN], qsh[PM * DC], sc[PM * 128];
    if (pb_ptr) p.pos_base = *pb_ptr;
    const int kvh = (int)blockIdx.x, tid = (int)threadIdx.x, c = (int)blockIdx.z, nc = (int)gridDim.z;
    const int sb = (int)blockIdx.y * rb, nrows = min(rb, p.S - sb), P = nrows * G;
    const int qb0 = p.pos_base + sb, qlast = qb0 + nrows - 1;
    auto row_t0 = [&](int qpos) { return p.window > 0 ? max(0, qpos - p.window + 1) : 0; };
    const int tb0 = row_t0(qb0), span = 128 + row_t0(qlast) - tb0;
    const int tb = tb0 + 128 * c, tend = min(tb + span, qlast + 1);
    auto k_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_ldf(kc[p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d])
                              : kvs[p.ks_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    auto v_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_ldf(vc[p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d])
                              : kvs[p.vs_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    const int i = tid & 127, hp = tid >> 7;
    float sa[NU];
#pragma unroll
    for (int u = 0; u < NU; u++) sa[u] = 0.f;
    for (int dc = 0; dc < p.hd; dc += DC) {
        __syncthreads();
        for (int idx = tid; idx < span * DC; idx += 256) {
            const int uu = idx / DC, dd = idx - uu * DC, t = tb + uu, d = dc + dd;
            kv[uu * (DC + 1) + dd] = t < tend && d < p.hd ? k_at(t, d) : 0.f;
        }
        for (int idx = tid; idx < P * DC; idx += 256) {
            const int pp = idx / DC, dd = idx - pp * DC, d = dc + dd;
            qsh[pp * DC + dd] = d < p.hd ? q[p.q_off + (long)(sb + pp / G) * p.q_row + (kvh * G + pp % G) * p.hd + d] : 0.f;
        }
        __syncthreads();
        const int dn = min(DC, p.hd - dc);
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int pp = hp + 2 * u;
            if (pp >= P) continue;
            const int ko = (row_t0(qb0 + pp / G) - tb0 + i) * (DC + 1);
            for (int dd = 0; dd < dn; dd++) sa[u] += qsh[pp * DC + dd] * kv[ko + dd];
        }
    }
    __syncthreads();
    float sv[NU];
#pragma unroll
    for (int u = 0; u < NU; u++) {
        const int pp = hp + 2 * u;
        sv[u] = -3.0e38f;
        if (pp >= P) continue;
        const int rr = pp / G, s = sb + rr, h = kvh * G + pp % G, qpos = qb0 + rr, t0 = row_t0(qpos), ii = 128 * c + i;
        if (ii < qpos - t0 + 1) {
            const int dist = qpos - (t0 + ii);
            float bias = 0.f;
            if (dist < p.ext)
                for (int jj = 0; jj < p.d_rel; jj++) bias += r[p.r_off + (long)s * p.r_row + h * p.d_rel + jj] * relp[p.relp_off + jj * p.ext + dist];
            sv[u] = tau[p.tau_off + s] * (sa[u] * p.scale + bias);
        }
        kv[pp * 128 + i] = sv[u];
    }
    for (int off = 64; off > 0; off >>= 1) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int pp = hp + 2 * u;
            if (pp < P && i < off) kv[pp * 128 + i] = fmaxf(kv[pp * 128 + i], kv[pp * 128 + i + off]);
        }
    }
    __syncthreads();
    float mn[NU];
#pragma unroll
    for (int u = 0; u < NU; u++) { const int pp = hp + 2 * u; mn[u] = pp < P ? fmaxf(-3.0e38f, kv[pp * 128]) : 0.f; }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NU; u++) {
        const int pp = hp + 2 * u;
        if (pp >= P) continue;
        const int qpos = qb0 + pp / G;
        const float e = 128 * c + i < qpos - row_t0(qpos) + 1 ? expf(sv[u] - mn[u]) : 0.f;
        sc[pp * 128 + i] = e; kv[pp * 128 + i] = e;
    }
    for (int off = 64; off > 0; off >>= 1) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int pp = hp + 2 * u;
            if (pp < P && i < off) kv[pp * 128 + i] += kv[pp * 128 + i + off];
        }
    }
    __syncthreads();
    if (i == 0) {
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int pp = hp + 2 * u;
            if (pp >= P) continue;
            float *pz = part + (((long)(sb + pp / G) * p.H + kvh * G + pp % G) * nc + c) * (p.hd + 2);
            pz[0] = mn[u]; pz[1] = kv[pp * 128];
        }
    }
    float oacc[NU * ND];
#pragma unroll
    for (int u = 0; u < NU * ND; u++) oacc[u] = 0.f;
    const int w = jc + rb - 1, dg = tid & 127;
    for (int j0 = 0; j0 < 128; j0 += jc) {
        __syncthreads();
        for (int idx = tid; idx < w * p.hd; idx += 256) {
            const int uu = idx / p.hd, d = idx - uu * p.hd, t = tb + j0 + uu;
            kv[idx] = t < tend ? v_at(t, d) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int pp = hp + 2 * u;
            if (pp >= P) continue;
            const int qpos = qb0 + pp / G, vo = row_t0(qpos) - tb0;
            const int cnt = min(min(128, qpos - row_t0(qpos) + 1 - 128 * c) - j0, jc);
            for (int uu = 0; uu < cnt; uu++) {
                const float wt = sc[pp * 128 + j0 + uu];
#pragma unroll
                for (int e = 0; e < ND; e++) {
                    const int d = dg + 128 * e;
                    if (d < p.hd) oacc[u * ND + e] += wt * kv[(vo + uu) * p.hd + d];
                }
            }
        }
    }
#pragma unroll
    for (int u = 0; u < NU; u++) {
        const int pp = hp + 2 * u;
        if (pp >= P) continue;
        float *pz = part + (((long)(sb + pp / G) * p.H + kvh * G + pp % G) * nc + c) * (p.hd + 2);
#pragma unroll
        for (int e = 0; e < ND; e++) { const int d = dg + 128 * e; if (d < p.hd) pz[2 + d] = oacc[u * ND + e]; }
    }
}
/* the rings' pointers as the kernels take them: float32, or float16 under relattn_kv16 (g_cc_rel16) */
#define CC_KF(b) ((const float *)fp(b))
#define CC_KH(b) ((const __half *)fp(b))
template <int G>
static void cc_relattn_split_launch(int nd, dim3 g, cudaStream_t st, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r,
                                    CcBuf *relp, CcBuf *tau, const CcRelAttn *p, int rb, int jc, float *part, const int *pb) {
    if (g_cc_rel16) {
        if (nd == 1) coli_launch(ccg_relattn_split_k<G, 1, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
        else coli_launch(ccg_relattn_split_k<G, 2, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
    } else if (nd == 1) coli_launch(ccg_relattn_split_k<G, 1, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
    else coli_launch(ccg_relattn_split_k<G, 2, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
}
/* a decode step's partials on the KV heads (0 when they do not apply: more than 4 heads a KV head, or switched off) */
static int cc_relattn_split_tiles(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                                  const CcRelAttn *p, int nc, float *part, const int *pb) {
    const int G = p->H / p->KVH;
    if (G < 1 || G > 4 || !cc_relattn_tile_dec()) return 0;
    int rb = 24 / G;
    while (rb > 1 && 4096 / p->hd - rb + 1 < 4) rb--;
    int jc = 4096 / p->hd - rb + 1;
    if (jc > 32) jc = 32;
    const int nd = p->hd > 128 ? 2 : 1;
    dim3 g((unsigned)p->KVH, (unsigned)((p->S + rb - 1) / rb), (unsigned)nc);
    switch (G) {
    case 1: cc_relattn_split_launch<1>(nd, g, c->stream, q, kc, vc, kvs, r, relp, tau, p, rb, jc, part, pb); break;
    case 2: cc_relattn_split_launch<2>(nd, g, c->stream, q, kc, vc, kvs, r, relp, tau, p, rb, jc, part, pb); break;
    case 3: cc_relattn_split_launch<3>(nd, g, c->stream, q, kc, vc, kvs, r, relp, tau, p, rb, jc, part, pb); break;
    default: cc_relattn_split_launch<4>(nd, g, c->stream, q, kc, vc, kvs, r, relp, tau, p, rb, jc, part, pb); break;
    }
    return 1;
}
template <int G>
static void cc_relattn_tile_launch(int nd, dim3 g, cudaStream_t st, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs,
                                   CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p, int rb, int jc) {
    if (g_cc_rel16) {
        if (nd == 1) coli_launch(ccg_relattn_tile_k<G, 1, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
        else coli_launch(ccg_relattn_tile_k<G, 2, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
    } else if (nd == 1) coli_launch(ccg_relattn_tile_k<G, 1, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
    else coli_launch(ccg_relattn_tile_k<G, 2, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
}
/* ccg_relattn_pb_k over the rings' type (g_cc_rel16): its grid and the arguments after the rings */
#define CC_RELATTN_K(grid, ...) do { \
        if (g_cc_rel16) coli_launch(ccg_relattn_pb_k<__half>, grid, 128, 0, c->stream, fp(q), CC_KH(kc), CC_KH(vc), __VA_ARGS__); \
        else coli_launch(ccg_relattn_pb_k<float>, grid, 128, 0, c->stream, fp(q), CC_KF(kc), CC_KF(vc), __VA_ARGS__); } while (0)
/* a prompt chunk's rows on the tiles: 0 when they do not apply (more than 4 heads a KV head) */
static int cc_relattn_tile(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                           const CcRelAttn *p) {
    const int G = p->H / p->KVH, rows = cc_relattn_tile_rows();
    if (rows <= 0 || p->S < rows || G < 1 || G > 4) return 0;
    int rb = 24 / G;
    while (rb > 1 && 4096 / p->hd - rb + 1 < 4) rb--;
    int jc = 4096 / p->hd - rb + 1;
    if (jc > 32) jc = 32;
    const int nd = p->hd > 128 ? 2 : 1;
    dim3 g((unsigned)p->KVH, (unsigned)((p->S + rb - 1) / rb));
    switch (G) {
    case 1: cc_relattn_tile_launch<1>(nd, g, c->stream, q, kc, vc, o, kvs, r, relp, tau, p, rb, jc); break;
    case 2: cc_relattn_tile_launch<2>(nd, g, c->stream, q, kc, vc, o, kvs, r, relp, tau, p, rb, jc); break;
    case 3: cc_relattn_tile_launch<3>(nd, g, c->stream, q, kc, vc, o, kvs, r, relp, tau, p, rb, jc); break;
    default: cc_relattn_tile_launch<4>(nd, g, c->stream, q, kc, vc, o, kvs, r, relp, tau, p, rb, jc); break;
    }
    return 1;
}
static int cc_relattn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
    CcCtx *c = live();
    if (!c || !p || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 || p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    if (cc_relattn_tile(c, q, kc, vc, o, kvs, r, relp, tau, p)) return launched(c, "relattn tiles");
    /* a decode step's rows (up to 8): each (head, row)'s positions split over blocks of a tile each, then joined
     * (COLI_CUDA_RELATTN_SPLIT=0: a block a (head, row) over every tile). Inkling-2-Mini Q4_K_XL at about 650
     * positions on an RTX PRO 4000: a block a head ran its tiles one after another */
    const int split = cc_relattn_split();
    const int nmax = p->window > 0 ? p->window : p->pos_base + p->S, nc = (nmax + 127) / 128;
    if (split && p->S <= 8 && nc >= 2) {
        float *part = NULL;
        const size_t pb = (size_t)p->S * p->H * nc * (p->hd + 2) * sizeof(float);
        if (cudaMallocAsync((void **)&part, pb, c->stream) == cudaSuccess) {
            if (!cc_relattn_split_tiles(c, q, kc, vc, kvs, r, relp, tau, p, nc, part, nullptr))
                CC_RELATTN_K(dim3((unsigned)p->H, (unsigned)p->S, (unsigned)nc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, part,
                             (const int *)nullptr);
            coli_launch(ccg_relattn_public_join_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, (const float *)part, fp(tau), fpw(o), *p, nc);
            (void)cudaFreeAsync(part, c->stream);
            return launched(c, "relattn split");
        }
        (void)cudaGetLastError();
    }
    CC_RELATTN_K(dim3((unsigned)p->H, (unsigned)p->S), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, (float *)nullptr, (const int *)nullptr);
    return launched(c, "relattn");
}
/* CUDA-Graph-safe relattn + KV scatter reading pos_base from a 1-int device buffer (no host-side pb dependency,
 * no cudaMallocAsync inside capture). */
__device__ __forceinline__ void ccg_stf(float *p, float x) { *p = x; }
__device__ __forceinline__ void ccg_stf(__half *p, float x) { *p = __float2half_rn(x); }
template <typename KT>
__global__ static void ccg_ink2_kv_put_k(KT *kc, KT *vc, const float *kvs, const int *pb_ptr,
                                         int S, int KV, int hd, int cap, int vs_off) {
    COLI_PDL_WAIT();
    const long idx = (long)(blockIdx.x + blockIdx.y * gridDim.x) * 256 + threadIdx.x;
    const long kvo = (long)KV * hd;
    const long total = (long)S * kvo;
    if (idx >= total) return;
    const int s = (int)(idx / kvo);
    const int rem = (int)(idx - (long)s * kvo);
    const int h = rem / hd;
    const int d = rem - h * hd;
    const int pb = *pb_ptr;
    const long dst = ((long)h * cap + (long)((pb + s) % cap)) * hd + d;
    ccg_stf(kc + dst, kvs[idx]);
    ccg_stf(vc + dst, kvs[(long)vs_off + idx]);
}
static int cc_relattn_pb(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                         CcBuf *pb_buf, CcBuf *part_buf, int nc, const CcRelAttn *p) {
    CcCtx *c = live();
    if (!c || !p || !pb_buf || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 || p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    if (part_buf && nc >= 2) {
        if (!cc_relattn_split_tiles(c, q, kc, vc, kvs, r, relp, tau, p, nc, fpw(part_buf), (const int *)fp(pb_buf)))
            CC_RELATTN_K(dim3((unsigned)p->H, (unsigned)p->S, (unsigned)nc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, fpw(part_buf),
                         (const int *)fp(pb_buf));
        coli_launch(ccg_relattn_public_join_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(part_buf), fp(tau), fpw(o), *p, nc);
        return launched(c, "relattn pb split");
    }
    CC_RELATTN_K(dim3((unsigned)p->H, (unsigned)p->S), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, (float *)nullptr, (const int *)fp(pb_buf));
    return launched(c, "relattn pb");
}
static int cc_ink2_kv_put(CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *pb_buf, int S, int KV, int hd, int cap, int vs_off) {
    CcCtx *c = live();
    if (!c || !kc || !vc || !kvs || !pb_buf || KV < 1 || hd < 1 || cap < 1) return 0;
    if (S <= 0) return 1;
    const long total = (long)S * KV * hd;
    dim3 g; cg_grid((total + 255) / 256, &g);
    if (g_cc_rel16) coli_launch(ccg_ink2_kv_put_k<__half>, g, 256, 0, c->stream, (__half *)fpw(kc), (__half *)fpw(vc), fp(kvs), (const int *)fp(pb_buf), S, KV, hd, cap, vs_off);
    else coli_launch(ccg_ink2_kv_put_k<float>, g, 256, 0, c->stream, fpw(kc), fpw(vc), fp(kvs), (const int *)fp(pb_buf), S, KV, hd, cap, vs_off);
    return launched(c, "ink2 kv put");
}
/* ---- a decode step's rows, each of its own conversation (inkling2_cuchain.h's KV_SLOTS places) --------------------
 * Row s's state lives where the table says (tab[s]: a device address, the place's buffer; pos[s] its position), and
 * row s's arithmetic is the one-row call's (S = 1, the offsets of row s): one dispatch over the rows instead of one a
 * row, and the tables are buffers the host fills before the launch, so a CUDA graph takes the step. */
__global__ static void ccg_sconv_rows_k(float *x, const float *w, const unsigned long long *rtab, CcSconv p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 64 + threadIdx.x;
    const int s = (int)blockIdx.y;
    if (c >= p.C) return;
    float *ring = (float *)rtab[s];
    const int nh = p.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const float *wc = w + p.w_off + c * p.CK;
    const float wl = wc[p.CK - 1];
    const long xi = p.x_off + (long)s * p.x_row + c;
    const float cur = x[xi];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
    acc += wl * cur;
    x[xi] = acc + cur;
#pragma unroll
    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}
__global__ static void ccg_ink2_dconv_rows_k(float *x, const float *dyn, const float *st, const unsigned long long *rtab, CcInk2Dconv p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    const int s = (int)blockIdx.y;
    if (c >= p.C) return;
    float *ring = (float *)rtab[s];
    const int K = p.K, nh = K - 1, h = (int)(c / p.hd);
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const long xi = p.x_off + (long)s * p.x_row + c;
    const float cur = x[xi];
    const float *dw = dyn + p.d_off + (long)s * p.d_row + h * K;
    float acc = cur * (st[p.st_off + c] + dw[0]);
#pragma unroll
    for (int lag = 1; lag < 9; lag++) if (lag < K) acc += hist[nh - lag] * (st[p.st_off + (long)lag * p.C + c] + dw[lag]);
    x[xi] = (acc + cur) / p.fc;
#pragma unroll
    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}
/* a block per (head, row) (and tile z with part: the split, joined by ccg_relattn_public_join_k): row s's K/V at ktab[s] and
 * vtab[s], its position pos[s], its own step row at row s of kvs */
template <typename KT>
__global__ static void ccg_relattn_rows_k(const float *q, const unsigned long long *ktab, const unsigned long long *vtab, float *o,
                                          const float *kvs, const float *r, const float *relp, const float *tau, CcRelAttn p,
                                          const int *pos, float *part, int whole1) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, s = (int)blockIdx.y, tid = (int)threadIdx.x;
    const KT *kc = (const KT *)ktab[s], *vc = (const KT *)vtab[s];
    CcRelAttn a = p;
    a.pos_base = pos[s]; a.ks_off = p.ks_off + s * p.kv_row; a.vs_off = p.vs_off + s * p.kv_row;
    const int kvh = h / (p.H / p.KVH);
    __shared__ float qs[256], rs[64], pe[128], red[128];
    __shared__ int pt[128];
    const int qb = p.q_off + s * p.q_row + h * p.hd;
    for (int d = tid; d < p.hd; d += 128) qs[d] = q[qb + d];
    for (int j = tid; j < p.d_rel; j += 128) rs[j] = r[p.r_off + s * p.r_row + h * p.d_rel + j];
    const int qpos = a.pos_base;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const float ts = tau[p.tau_off + s];
    __syncthreads();
    float m = -3.0e38f, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    if (part && whole1 && n <= 128 && blockIdx.z) return;   /* whole1: a row in one tile runs it whole, below */
    if (part && !(whole1 && n <= 128)) {
        const int z = (int)blockIdx.z, b0 = z * 128;
        if (b0 < n) ccg_relattn_tile(kc, vc, kvs, relp, a, qs, rs, pe, red, pt, kvh, qpos, t0, n, ts, b0, tid, m, l, acc0, acc1);
        float *pp = part + (((long)s * p.H + h) * gridDim.z + z) * (p.hd + 2);
        if (tid == 0) { pp[0] = m; pp[1] = l; }
        if (tid < p.hd) pp[2 + tid] = acc0;
        if (tid + 128 < p.hd) pp[2 + tid + 128] = acc1;
        return;
    }
    if (p.has_sink) { m = tau[p.sink_off + s * p.H + h]; l = 1.f; }
    for (int b0 = 0; b0 < n; b0 += 128)
        ccg_relattn_tile(kc, vc, kvs, relp, a, qs, rs, pe, red, pt, kvh, qpos, t0, n, ts, b0, tid, m, l, acc0, acc1);
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int ob = p.o_off + s * p.o_row + h * p.hd;
    if (tid < p.hd) o[ob + tid] = acc0 * inv;
    if (tid + 128 < p.hd) o[ob + tid + 128] = acc1 * inv;
}
/* the rows' join: a row whole1 ran whole (one tile) has its output already */
__global__ static void ccg_relattn_rows_join_k(const float *part, const float *tau, float *o, CcRelAttn p, int nc, const int *pos,
                                               int whole1) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.y, qpos = pos[s];
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    if (whole1 && qpos - t0 + 1 <= 128) return;
    ccg_relattn_join_row(part, tau, o, p, nc, (int)blockIdx.x, s, (int)threadIdx.x);
}
template <typename KT>
__global__ static void ccg_ink2_kv_put_rows_k(const unsigned long long *ktab, const unsigned long long *vtab, const float *kvs,
                                              const int *pos, int KV, int hd, int cap, int vs_off) {
    COLI_PDL_WAIT();
    const long kvo = (long)KV * hd, e = (long)blockIdx.x * 256 + threadIdx.x;
    const int s = (int)blockIdx.y;
    if (e >= kvo) return;
    KT *kc = (KT *)ktab[s], *vc = (KT *)vtab[s];
    const int h = (int)(e / hd), d = (int)(e - (long)h * hd);
    const long dst = ((long)h * cap + (long)(pos[s] % cap)) * hd + d, src = (long)s * kvo + e;
    ccg_stf(kc + dst, kvs[src]);
    ccg_stf(vc + dst, kvs[(long)vs_off + src]);
}
/* tab/tab_off: rows device addresses from entry tab_off of tab */
static const unsigned long long *cc_rows_tab(CcBuf *tab, int tab_off) { return (const unsigned long long *)fp(tab) + tab_off; }
static int cc_sconv_rows(CcBuf *x, CcBuf *w, CcBuf *tab, int tab_off, int rows, const CcSconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !w || !tab || p->mode != 0 || p->CK < 1 || p->CK > 9 || rows < 1) return 0;
    if (p->C <= 0) return 1;
    coli_launch(ccg_sconv_rows_k, dim3((unsigned)((p->C + 63) / 64), (unsigned)rows), 64, 0, c->stream, fpw(x), fp(w), cc_rows_tab(tab, tab_off), *p);
    return launched(c, "sconv rows");
}
static int cc_ink2_dconv_rows(CcBuf *x, CcBuf *dyn, CcBuf *st, CcBuf *tab, int tab_off, int rows, const CcInk2Dconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !dyn || !st || !tab || p->K < 1 || p->K > 9 || rows < 1) return 0;
    if (p->C <= 0) return 1;
    coli_launch(ccg_ink2_dconv_rows_k, dim3((unsigned)((p->C + 255) / 256), (unsigned)rows), 256, 0, c->stream, fpw(x), fp(dyn), fp(st),
                cc_rows_tab(tab, tab_off), *p);
    return launched(c, "ink2 dconv rows");
}
/* p->S rows; nc >= 2 with part: the split over nc tiles (each row's positions in at most nc tiles of 128); whole1: a
 * row whose positions fit one tile runs it in one block, the sink first (a lone decode's global layer, nc_glob 1) */
static int cc_relattn_rows(CcBuf *q, CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                           CcBuf *pos, CcBuf *part, int nc, int whole1, const CcRelAttn *p) {
    CcCtx *c = live();
    if (!c || !p || !ktab || !vtab || !pos || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 ||
        p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    const unsigned long long *kt = cc_rows_tab(ktab, tab_off), *vt = cc_rows_tab(vtab, tab_off);
    const int *ps = (const int *)fp(pos);
    float *pp = part && nc >= 2 ? fpw(part) : nullptr;
    const dim3 g((unsigned)p->H, (unsigned)p->S, (unsigned)(pp ? nc : 1));
    const int w1 = whole1 != 0;
    if (g_cc_rel16) coli_launch(ccg_relattn_rows_k<__half>, g, 128, 0, c->stream, fp(q), kt, vt, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, ps, pp, w1);
    else coli_launch(ccg_relattn_rows_k<float>, g, 128, 0, c->stream, fp(q), kt, vt, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, ps, pp, w1);
    if (pp) coli_launch(ccg_relattn_rows_join_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, (const float *)pp, fp(tau), fpw(o), *p, nc,
                        ps, w1);
    return launched(c, pp ? "relattn rows split" : "relattn rows");
}
static int cc_ink2_kv_put_rows(CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *kvs, CcBuf *pos, int rows, int KV, int hd, int cap, int vs_off) {
    CcCtx *c = live();
    if (!c || !ktab || !vtab || !kvs || !pos || KV < 1 || hd < 1 || cap < 1 || rows < 1) return 0;
    const dim3 g((unsigned)(((long)KV * hd + 255) / 256), (unsigned)rows);
    if (g_cc_rel16) coli_launch(ccg_ink2_kv_put_rows_k<__half>, g, 256, 0, c->stream, cc_rows_tab(ktab, tab_off), cc_rows_tab(vtab, tab_off), fp(kvs),
                                (const int *)fp(pos), KV, hd, cap, vs_off);
    else coli_launch(ccg_ink2_kv_put_rows_k<float>, g, 256, 0, c->stream, cc_rows_tab(ktab, tab_off), cc_rows_tab(vtab, tab_off), fp(kvs),
                     (const int *)fp(pos), KV, hd, cap, vs_off);
    return launched(c, "ink2 kv put rows");
}
static int cc_ink2_mix(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 || (p->nb > 0 && !blk) || y == x || y == blk) return 0;
    if (p->S == 0) return 1;
    dim3 g; cg_grid(p->S, &g);
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), fpw(y), *p);
    return launched(c, "ink2 mix");
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
static int cc_ink2_l4_relattn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
    return cc_relattn_impl(q, kc, vc, o, nullptr, kvs, r, relp, tau, nullptr, nullptr, p, -1, 0);
}
static int cc_ink2_l4_mix(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *y, const CcInk2Mix *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 || (p->nb > 0 && !blk) || y == x || y == blk) return 0;
    if (p->S == 0) return 1;
    if (cc_ink2_mix_fast_on() && p->D == 2304 && p->nb >= 1 && p->nb <= 4 && p->S <= 65535) {
        cc_ink2_mix_2304_go<false, false>(c, p->S, 1, p->nb, fp(x), fp(blk), fp(prm), fpw(y), nullptr, nullptr, nullptr, nullptr,
                                          p->x_off, p->x_row, p->b_off, p->b_row, p->w_off, p->y_off, p->y_row,
                                          p->eps, p->scale, 0, 0, 0, 0.f, 1.f);
        return launched(c, "ink2 mix 2304");
    }
    dim3 g; cg_grid(p->S, &g);
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), fpw(y), *p);
    return launched(c, "ink2 mix");
}
#endif
static int cc_ink2_clip(CcBuf *x, CcBuf *prm, const CcInk2Clip *p) {
    CcCtx *c = live();
    if (!c || !p || !x || p->nseg < 0 || p->n < 1 || p->per_row < 1 || (p->has_w && !prm)) return 0;
    if (p->nseg == 0) return 1;
    dim3 g; cg_grid(p->nseg, &g);
    coli_launch(ccg_ink2_clip_k, g, 256, 0, c->stream, fpw(x), p->has_w ? fp(prm) : nullptr, *p);
    return launched(c, "ink2 clip");
}
static int cc_ink2_dconv(CcBuf *x, CcBuf *dyn, CcBuf *prm, CcBuf *ring, const CcInk2Dconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !dyn || !prm || !ring || p->S < 0 || p->C < 1 || p->K < 1 || p->K > 9 || p->hd < 1 || p->C % p->hd) return 0;
    if (p->S == 0) return 1;
    dim3 g; cg_grid(((long)p->C + 255) / 256, &g);
    coli_launch(ccg_ink2_dconv_k, g, 256, 0, c->stream, fpw(x), fp(dyn), fp(prm), fpw(ring), *p);
    return launched(c, "ink2 dconv");
}
