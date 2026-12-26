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

/* ink2_sconv_add's kernel: ccg_sconv_k's mode 0 for one row, then its mode 2's division and ew's add, a thread a channel */
__global__ static void ccg_sconv_add_k(const float *x, const float *w, float *ring, const float *a, float *y, CcSconvAdd p) {
    COLI_PDL_WAIT();
    const long c = (long)blockIdx.x * 256 + threadIdx.x;
    if (c >= p.C) return;
    const int nh = p.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    const float *wc = w + p.w_off + c * p.CK;
    const float cur = x[p.x_off + c];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
    acc += wc[p.CK - 1] * cur;
    const float v = (acc + cur) / p.fc;
    y[p.y_off + c] = p.add ? a[p.a_off + c] + v : v;
#pragma unroll
    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}
/* ink2_moe_join's kernel: the backend's moe_sum_k for one row (eight slots a pass, the sum in the slots' order), then
 * ccg_sconv_add_k's convolution of that sum (down's scales outside the matrices as moe_sum_k takes them), a thread a channel (the reference engine's k_ink_moe_reduce8_sconv_m1) */
__global__ static void __launch_bounds__(256) ccg_ink2_moe_join_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ cw, float *__restrict__ ring,
        const float *__restrict__ a, float *__restrict__ y, CcMoe p, CcSconvAdd q) {
    COLI_PDL_WAIT();
    const int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (d >= p.D) return;
    const size_t dn = (size_t)p.K * p.I;
    float v = 0.f;
    for (int k0 = 0; k0 < p.K; k0 += 8) {
        int e[8];
        bool on[8];
        float wk[8], hk[8];
        /* the slots' rows, ids and weights first, all at once (none waits for another), then the table's entries:
         * two loads deep, not three (a decode step's join waited on ids, then the table, then the rows) */
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const bool in = k0 + j < p.K;
            e[j] = in ? ids[p.i_off + k0 + j] : -1;
            hk[j] = in ? hid[dn + (size_t)(k0 + j) * p.D + d] : 0.f;
            wk[j] = in ? w[p.w_off + k0 + j] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) on[j] = e[j] >= 0 && tab[p.t_off + e[j]].g;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (!on[j]) wk[j] = 0.f;
            if (p.esc_off > 0 && on[j])   /* down's scale outside its matrix (the backend's moe_esc) */
                wk[j] *= reinterpret_cast<const float2 *>(reinterpret_cast<const char *>(tab) + p.esc_off)[p.t_off + e[j]].y;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) if (on[j]) v += wk[j] * hk[j];
    }
    const long c = d;
    const int nh = q.CK - 1;
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[q.ring_off + c * nh + k] : 0.f;
    const float *wc = cw + q.w_off + c * q.CK;
    const float cur = v;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
    acc += wc[q.CK - 1] * cur;
    const float val = (acc + cur) / q.fc;
    y[q.y_off + c] = q.add ? a[q.a_off + c] + val : val;
#pragma unroll
    for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
    for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
#pragma unroll
    for (int k = 0; k < 8; k++) if (k < nh) ring[q.ring_off + c * nh + k] = hist[k];
}
static int cc_ink2_moe_join(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *cw, CcBuf *ring, CcBuf *a, CcBuf *y, const CcMoe *p,
                            const CcSconvAdd *q) {
    CcCtx *c = live();
    if (!c || !p || !q || !tab || !ids || !w || !hid || !cw || !ring || !y || (q->add && !a)) return 0;
    if (p->S != 1 || p->h_off >= 0 || p->esc_off < 0 || (p->esc_off && (p->esc_off % 8 || p->E < 1 ||
        (size_t)p->esc_off + (size_t)(p->t_off + p->E) * 8 > tab->bytes)) || p->lay_S > 1 || p->lay_s0 || p->K < 1 || p->K > 32 || p->D < 1 || q->C != p->D ||
        q->CK < 1 || q->CK > 9) return -1;
    if ((size_t)(p->t_off + p->E) * sizeof(CcExpert) > tab->bytes || (size_t)(p->i_off + p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + p->K) * 4 > w->bytes || ((size_t)p->K * p->I + (size_t)p->K * p->D) * 4 > hid->bytes) return -1;
    coli_launch(ccg_ink2_moe_join_k, dim3((unsigned)((p->D + 255) / 256)), 256, 0, c->stream, (const CcExpert *)tab->d,
                (const int *)fp(ids), fp(w), fp(hid), fp(cw), fpw(ring), q->add ? fp(a) : nullptr, fpw(y), *p, *q);
    return launched(c, "ink2 moe join");
}
static int cc_ink2_sconv_add(CcBuf *x, CcBuf *w, CcBuf *ring, CcBuf *a, CcBuf *y, const CcSconvAdd *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !w || !ring || !y || (p->add && !a) || p->CK < 1 || p->CK > 9 || p->C < 1) return 0;
    coli_launch(ccg_sconv_add_k, dim3((unsigned)((p->C + 255) / 256)), 256, 0, c->stream, fp(x), fp(w), fpw(ring),
                p->add ? fp(a) : nullptr, fpw(y), *p);
    return launched(c, "ink2 sconv add");
}

/* tile b0 (128 positions from b0) of a (head, row)'s attention into its running max m, sum l and
 * weighted V (acc0: dims tid, acc1: tid + 128): chain_relattn.comp's online softmax step */
__device__ __forceinline__ float ccg_ldf(float x) { return x; }
__device__ __forceinline__ float ccg_ldf(__half x) { return __half2float(x); }
/* fp8 rings (relattn_kv8), as the reference engine's default K/V cache (ink_kv_store_128's kv_fmt 1): a (KV head,
 * position) row of 128 e4m3 codes of val / sc and its scale sc = amax / 448 (1 for a row of zeros), the float at byte
 * 128 of a 144-byte row. An element index i (128 a row, as the other rings') is row i >> 7, code i & 127 */
struct CcKv8 { unsigned char b; };
#define CC_KV8_ROW 144
__device__ __forceinline__ float ccg_kv8_dec(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
    return (b & 0x80u) ? -v : v;
}
__device__ __forceinline__ float ccg_kvf(const float *k, long i) { return k[i]; }
__device__ __forceinline__ float ccg_kvf(const __half *k, long i) { return __half2float(k[i]); }
__device__ __forceinline__ float ccg_kvf(const CcKv8 *k, long i) {
    const unsigned char *r = reinterpret_cast<const unsigned char *>(k) + (i >> 7) * CC_KV8_ROW;
    return ccg_kv8_dec(r[i & 127]) * *reinterpret_cast<const float *>(r + 128);
}
/* e4m3 nearest v (|v| <= 448: the writer clamps), ties to the even code: __nv_fp8_e4m3's rounding, from the bits */
__device__ __forceinline__ unsigned char ccg_kv8_enc(float v) {
    unsigned u = __float_as_uint(v);
    const unsigned char sg = (u >> 31) ? 0x80 : 0;
    u &= 0x7FFFFFFFu;
    const float a = __uint_as_float(u);
    if (a >= 448.f) return sg | 0x7E;
    if (a < 0.015625f) return sg | (unsigned char)__float2int_rn(a * 512.f);
    int E = (int)(u >> 23) - 120;
    unsigned mm = (u & 0x7FFFFFu) >> 20, rem = u & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mm & 1u))) mm++;
    if (mm == 8u) { mm = 0; E++; }
    return sg | (unsigned char)((E << 3) | (int)mm);
}
/* a ring row's 128 values from a block of 128 (thread d the value d): amax over them, the codes and the scale */
__device__ __forceinline__ void ccg_kv8_row(unsigned char *row, float val, int d, float *sh) {
    float mv = fabsf(val);
    for (int o = 16; o; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, o));
    __syncthreads();
    if ((d & 31) == 0) sh[d >> 5] = mv;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float sc = am > 0.f ? am * (1.0f / 448.0f) : 1.0f;
    row[d] = ccg_kv8_enc(fminf(fmaxf(val / sc, -448.0f), 448.0f));
    if (d == 0) *reinterpret_cast<float *>(row + 128) = sc;
}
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
        if (t < p.pos_base) { const long kr = p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd; for (int d = 0; d < p.hd; d++) a += qs[d] * ccg_kvf(kc, kr + d); }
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
            const long vr = p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd;
            if (d0 < p.hd) acc0 += w * ccg_kvf(vc, vr + d0);
            if (d1 < p.hd) acc1 += w * ccg_kvf(vc, vr + d1);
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
/* ink2_attn_ep's join (a lone row, heads of 128, the output at o_off 0): the join's value, then ew's CC_EW_SIGMUL with the
 * gate (a * cc_sig(b)) and the halves ink2_f8mv's ccg_f2h2_k would write (__floats2half2_rn of a channel pair), as the
 * reference engine's k_ink_flash_gqa_merge_h2: the same bits as the join, the ew and the conversion one after another */
__global__ static void ccg_relattn_join_ep_k(const float *part, const float *tau, float *o, CcRelAttn p, int nc, const float *g,
                                             __half2 *oh) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid >= 128) return;   /* whole warps: hd is 128 */
    ccg_relattn_join_row(part, tau, o, p, nc, h, 0, tid);
    const int j = h * 128 + tid;
    const float v = o[j] * cc_sig(g[j]);
    o[j] = v;
    const float w = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    if (!(tid & 1)) oh[j >> 1] = __floats2half2_rn(v, w);
}
/* ink2_attn_ep's state: the epilogue the next relattn_pb and ink2_kv_put take, what they took, and the output whose halves
 * the join wrote (h_src, at h_dst: the next ink2_f8mv on it skips its conversion) */
static CcInk2Ep g_ink2_ep;
static int g_ink2_ep_on, g_ink2_ep_done;
static const float *g_ink2_h_src;
static const void *g_ink2_h_dst;
static int cc_ink2_attn_ep(const CcInk2Ep *e) {
    if (e) { g_ink2_ep = *e; g_ink2_ep_on = 1; g_ink2_ep_done = 0; return 1; }
    const int d = g_ink2_ep_done;
    g_ink2_ep_on = 0; g_ink2_ep_done = 0; g_ink2_ep = CcInk2Ep{};
    return d;
}

/* one block of 256 per row: every vector's sums in one pass, the warps' joined in order */
/* the outputs of up to four queries (ink2_mix_n): query z's at y[z], its weights qs floats on from the one before; cat:
 * each output's RMS norm (no weight, cat_eps) also into half cat_half of the gates' concatenated rows, slot cat_z0 + z
 * ([slot][S][2 D]), as the reference engine's residual mix with its controllers' input (k_ink_attn_res_3x_cat_rms) */
/* nw: each output RMS-normalised with its weight (prm at nw_off[z], nw_eps) in place of the mix, as the reference engine's
 * residual mix with its norm weights (k_ink_attn_res_mix's nw) */
typedef struct { float *y[4]; float *cat; int qs, cat_z0, cat_half; float cat_eps; int nw, nw_off[4]; float nw_eps; } CcMixY;
__global__ static void ccg_ink2_mix_k(const float *x, const float *blk, const float *prm, CcMixY ys, CcInk2Mix p) {
    COLI_PDL_WAIT();
    const int s = (int)(blockIdx.x + blockIdx.y * gridDim.x), tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    if (s >= p.S) return;
    float *y = ys.y[blockIdx.z];
    __shared__ float pms[8 * 16], pdt[8 * 16], sc[16], rr[16];
    const float *xb = x + p.x_off + (long)s * p.x_row, *bb = blk ? blk + p.b_off + (long)s * p.b_row : xb;
    const float *q = prm + p.w_off + (long)blockIdx.z * ys.qs;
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
    float ss = 0.f;
    for (int d = tid; d < p.D; d += 256) {
        float a = 0.f;
        for (int e = 0; e < p.nb; e++) a += sc[e] * (bb[(long)e * p.D + d] * rr[e]);
        const float v = a + sc[p.nb] * (xb[d] * rr[p.nb]);
        yb[d] = v;
        ss += v * v;
    }
    if (!ys.cat && !ys.nw) return;
    ss = cc_wsum(ss);
    __syncthreads();
    if (ln == 0) pms[wp] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int g = 0; g < 8; g++) tot += pms[g];
    if (ys.nw) {
        const float inv = rsqrtf(tot / (float)p.D + ys.nw_eps);
        const float *w = prm + ys.nw_off[blockIdx.z];
        for (int d = tid; d < p.D; d += 256) yb[d] = yb[d] * inv * w[d];
        return;
    }
    const float inv = rsqrtf(tot / (float)p.D + ys.cat_eps);
    float *cb = ys.cat + ((long)(ys.cat_z0 + blockIdx.z) * p.S + s) * 2 * p.D + (long)ys.cat_half * p.D;
    for (int d = tid; d < p.D; d += 256) cb[d] = yb[d] * inv;
}

/* ccg_ink2_mix_k in the reference engine's form (k_ink_attn_res_mix): a block a row with all nq queries, the states read
 * as float4, each state's sum of squares and its dots with the queries in one pass and one barrier, the softmax in one
 * thread, then each query's output (its norm beside it or in place, as there). Each query's sums in the same order
 * whatever nq: the bits of its own launch. D, the offsets, the rows and qs in fours; nb + 1 states up to 16 */
__device__ __forceinline__ void ccg_ink2_mix4_row(const float *x, const float *blk, const float *prm, const CcMixY &ys,
                                                  const CcInk2Mix &p, int nq, int s) {
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float s_wred[16][5][8], s_prob[4][16], s_rr[16], sh[8];
    const float *xb = x + p.x_off + (long)s * p.x_row, *bb = blk ? blk + p.b_off + (long)s * p.b_row : xb;
    const int D4 = p.D >> 2, ns = p.nb + 1;
    for (int e = 0; e < ns; e++) {
        const float4 *sp = reinterpret_cast<const float4 *>(e < p.nb ? bb + (long)e * p.D : xb);
        float ss = 0.f, dt[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = tid; i < D4; i += 256) {
            const float4 v = sp[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
            for (int q = 0; q < 4; q++) if (q < nq) {
                const float4 w = reinterpret_cast<const float4 *>(prm + p.w_off + (long)q * ys.qs)[i];
                dt[q] += v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
            }
        }
        ss = cc_wsum(ss);
        if (ln == 0) s_wred[e][0][wp] = ss;
#pragma unroll
        for (int q = 0; q < 4; q++) if (q < nq) { const float d = cc_wsum(dt[q]); if (ln == 0) s_wred[e][1 + q][wp] = d; }
    }
    __syncthreads();
    if (wp == 0) {   /* the first warp, a lane a state (ns <= 16): each state's norm, scores and probability side by side,
                      * the exponentials' sum taken in the states' order on every lane: the same values as one thread's */
        const int e = ln;
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        if (e < ns) {
            float a = 0.f;
            for (int g = 0; g < 8; g++) a += s_wred[e][0][g];
            const float r = 1.f / sqrtf(a / (float)p.D + p.eps);
            s_rr[e] = r;
#pragma unroll
            for (int q = 0; q < 4; q++) if (q < nq) {
                float b = 0.f;
                for (int g = 0; g < 8; g++) b += s_wred[e][1 + q][g];
                sc[q] = (b * r) * p.scale;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) if (q < nq) {
            float m = __shfl_sync(0xffffffffu, sc[q], 0, 32);
            for (int k = 1; k < ns; k++) { const float o = __shfl_sync(0xffffffffu, sc[q], k, 32); if (o > m) m = o; }
            const float x = e < ns ? expf(sc[q] - m) : 0.f;
            float sum = 0.f;
            for (int k = 0; k < ns; k++) sum += __shfl_sync(0xffffffffu, x, k, 32);
            if (e < ns) s_prob[q][e] = x / sum;
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; q++) {
        float4 *yb = reinterpret_cast<float4 *>(ys.y[q] + p.y_off + (long)s * p.y_row);
        float ss = 0.f;
        for (int i = tid; i < D4; i += 256) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int e = 0; e < ns; e++) {
                const float4 v = reinterpret_cast<const float4 *>(e < p.nb ? bb + (long)e * p.D : xb)[i];
                const float w = s_prob[q][e], r = s_rr[e];
                a.x += w * (v.x * r); a.y += w * (v.y * r); a.z += w * (v.z * r); a.w += w * (v.w * r);
            }
            yb[i] = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        if (!ys.cat && !ys.nw) continue;
        ss = cc_wsum(ss);
        __syncthreads();
        if (ln == 0) sh[wp] = ss;
        __syncthreads();
        float tot = 0.f;
        for (int g = 0; g < 8; g++) tot += sh[g];
        if (ys.nw) {
            const float inv = rsqrtf(tot / (float)p.D + ys.nw_eps);
            const float4 *w4 = reinterpret_cast<const float4 *>(prm + ys.nw_off[q]);
            for (int i = tid; i < D4; i += 256) {
                const float4 v = yb[i], w = w4[i];
                yb[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
            }
        } else {
            const float inv = rsqrtf(tot / (float)p.D + ys.cat_eps);
            float4 *cb = reinterpret_cast<float4 *>(ys.cat + ((long)(ys.cat_z0 + q) * p.S + s) * 2 * p.D + (long)ys.cat_half * p.D);
            for (int i = tid; i < D4; i += 256) { const float4 v = yb[i]; cb[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv); }
        }
    }
}
__global__ static void __launch_bounds__(256) ccg_ink2_mix4_k(const float *x, const float *blk, const float *prm, CcMixY ys,
                                                              CcInk2Mix p, int nq) {
    COLI_PDL_WAIT();
    const int s = (int)(blockIdx.x + blockIdx.y * gridDim.x);
    if (s >= p.S) return;
    ccg_ink2_mix4_row(x, blk, prm, ys, p, nq, s);
}
/* ink2_mix_pre's kernel, the reference engine's k_ink_attn_res_3x_cat_rms: a block a (row, c), mix c of a (its query
 * c, written to a's y[c] and its norm to cat slot c's half 1) then, c under b's nq, mix c of b (half 0): each one ccg_ink2_mix4_row with
 * one query, the bits of the mixes' own launches (a query's sums do not depend on the others) */
struct CcMixPre { const float *xa, *ba, *xb, *bb; CcMixY ya, yb; CcInk2Mix pa, pb; int nqa, nqb; };
__device__ __forceinline__ CcMixY ccg_mix_one(const CcMixY &y, int c) {
    CcMixY o = y;
    o.y[0] = y.y[c]; o.cat_z0 = y.cat_z0 + c;
    o.nw_off[0] = y.nw_off[c];
    return o;
}
__global__ static void __launch_bounds__(256) ccg_ink2_mix_pre_k(const float *prm, CcMixPre a) {
    COLI_PDL_WAIT();
    const int s = (int)blockIdx.x, c = (int)blockIdx.y;
    if (s >= a.pa.S || c >= a.nqa) return;
    CcInk2Mix p = a.pa;
    p.w_off += c * a.ya.qs;
    ccg_ink2_mix4_row(a.xa, a.ba, prm, ccg_mix_one(a.ya, c), p, 1, s);
    if (c >= a.nqb) return;
    __syncthreads();
    p = a.pb;
    p.w_off += c * a.yb.qs;
    ccg_ink2_mix4_row(a.xb, a.bb, prm, ccg_mix_one(a.yb, c), p, 1, s);
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#include "inkling2_switches.h"
#include "cuda_ink2c_shared_mix.cuh"
#endif
/* the mix's launch in the reference engine's form where it applies (COLI_INK2_MIX4=0: a block a query, scalar) */
static int cc_ink2_mix4_go(CcCtx *c, CcBuf *x, CcBuf *blk, CcBuf *prm, const CcMixY &ys, const CcInk2Mix *p, int nq) {
    if (!cc_ink2_mix4_on() || p->nb > 15 || (p->D | p->x_off | p->x_row | p->b_off | p->b_row | p->w_off | p->y_off | p->y_row | ys.qs) % 4) return 0;
    for (int q = 0; q < nq; q++) if ((ys.nw && ys.nw_off[q] % 4) || ((uintptr_t)ys.y[q] & 15)) return 0;
    if (ys.cat && (((uintptr_t)ys.cat & 15) || p->D % 4)) return 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (c->ink2_shared_scratch && p->S > CC_MOE_FRAME_ROWS && ink2_prefill_norm_fuse_on() &&
        cc_ink2_mix_shared(c, x, blk, prm, ys, p, nq)) return 1;
#endif
    dim3 g; cg_grid(p->S, &g);
    coli_launch(ccg_ink2_mix4_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), ys, *p, nq);
    return 1;
}

/* ink2_norm_n's kernel: the reference engine's k_ink_rms_norm_3x, a block a (row, norm), float4 */
typedef struct { const float *x[3]; float *y[3]; int w_off[3]; } CcNormN;
__global__ static void __launch_bounds__(256) ccg_ink2_norm_n_k(CcNormN a, const float *w, int D, float eps) {
    COLI_PDL_WAIT();
    const int m = (int)blockIdx.x, c = (int)blockIdx.y, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    __shared__ float sh[8];
    const float4 *x4 = reinterpret_cast<const float4 *>(a.x[c] + (long)m * D);
    float4 *y4 = reinterpret_cast<float4 *>(a.y[c] + (long)m * D);
    const float4 *w4 = reinterpret_cast<const float4 *>(w + a.w_off[c]);
    const int D4 = D >> 2;
    float ss = 0.f;
    for (int i = tid; i < D4; i += 256) { const float4 v = x4[i]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    ss = cc_wsum(ss);
    if (ln == 0) sh[wp] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int g = 0; g < 8; g++) tot += sh[g];
    const float inv = rsqrtf(tot / (float)D + eps);
    for (int i = tid; i < D4; i += 256) {
        const float4 v = x4[i], g = w4[i];
        y4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
    }
}
static int cc_ink2_norm_n(CcBuf *const *x, CcBuf *const *y, CcBuf *w, const int *w_off, int nn, int S, int D, float eps) {
    CcCtx *c = live();
    if (!c || !x || !y || !w || !w_off || nn < 1 || nn > 3 || S < 0 || D < 1) return 0;
    if (D % 4) return -1;
    CcNormN a = {};
    for (int k = 0; k < nn; k++) {
        if (!x[k] || !y[k] || w_off[k] < 0 || w_off[k] % 4 || (size_t)(w_off[k] + D) * 4 > w->bytes || (size_t)S * D * 4 > x[k]->bytes ||
            (size_t)S * D * 4 > y[k]->bytes) return 0;
        a.x[k] = fp(x[k]); a.y[k] = fpw(y[k]); a.w_off[k] = w_off[k];
    }
    if (S == 0) return 1;
    coli_launch(ccg_ink2_norm_n_k, dim3((unsigned)S, (unsigned)nn), 256, 0, c->stream, a, fp(w), D, eps);
    return launched(c, "ink2 norm n");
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

/* a prompt chunk's convolution on (channels, 16-row tiles) as the reference engine's k_ink_sconv4_seq_par: the rows
 * read from a copy (xs, [S][C]), the ring only read, then ccg_sconv_hist_k's new history: ccg_sconv_k's arithmetic in
 * its order, the same bits */
__global__ static void ccg_sconv_cp_k(const float *x, float *xs, CcSconv p) {
    COLI_PDL_WAIT();
    const int c = (int)(blockIdx.x * 256 + threadIdx.x), s = (int)blockIdx.y;
    if (c < p.C) xs[(long)s * p.C + c] = x[p.x_off + (long)s * p.x_row + c];
}
__global__ static void ccg_sconv_par_k(float *x, const float *xs, const float *w, const float *ring, CcSconv p) {
    COLI_PDL_WAIT();
    const int c = (int)(blockIdx.x * 256 + threadIdx.x), m0 = (int)blockIdx.y * 16;
    if (c >= p.C || m0 >= p.S) return;
    const int nh = p.CK - 1, m_end = min(p.S, m0 + 16);
    float hist[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int idx = m0 - nh + k;
        hist[k] = k < nh ? (idx >= 0 ? xs[(long)idx * p.C + c] : ring[p.ring_off + (long)c * nh + (nh + idx)]) : 0.f;
    }
    const float *wc = w + p.w_off + (long)c * p.CK;
    const float wl = wc[p.CK - 1];
    for (int s = m0; s < m_end; s++) {
        const float cur = xs[(long)s * p.C + c];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
        acc += wl * cur;
        x[p.x_off + (long)s * p.x_row + c] = acc + cur;
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
    }
}
__global__ static void ccg_sconv_hist_k(const float *xs, float *ring, CcSconv p) {   /* S >= nh */
    COLI_PDL_WAIT();
    const int c = (int)(blockIdx.x * 256 + threadIdx.x), nh = p.CK - 1;
    if (c >= p.C) return;
    for (int k = 0; k < nh; k++) ring[p.ring_off + (long)c * nh + k] = xs[(long)(p.S - nh + k) * p.C + c];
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
#include "cuda_ink2c_shared.cuh"    /* shared-arithmetic FP8 loop gates */
#include "cuda_ink2c_prewarm.cuh"   /* the warm-up at start */
#endif

static int cc_sconv(CcBuf *x, CcBuf *w, CcBuf *ring, const CcSconv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || (p->mode == 0 && (p->CK < 1 || p->CK > 9 || !w || !ring))) return 0;
    const long n = p->mode == 0 ? p->C : p->n;
    if (n <= 0) return 1;
    float *xs = nullptr;
    if (p->mode == 0 && p->S > 16 && p->S >= p->CK - 1 && cc_ink2_sconv_par() &&
        cudaMallocAsync((void **)&xs, (size_t)p->S * p->C * sizeof(float), c->stream) == cudaSuccess) {
        const unsigned gc = (unsigned)((p->C + 255) / 256);
        coli_launch(ccg_sconv_cp_k, dim3(gc, (unsigned)p->S), 256, 0, c->stream, fp(x), xs, *p);
        coli_launch(ccg_sconv_par_k, dim3(gc, (unsigned)((p->S + 15) / 16)), 256, 0, c->stream, fpw(x), (const float *)xs, fp(w), fp(ring), *p);
        if (p->CK > 1) coli_launch(ccg_sconv_hist_k, dim3(gc), 256, 0, c->stream, (const float *)xs, fpw(ring), *p);
        (void)cudaFreeAsync(xs, c->stream);
        return launched(c, "sconv rows");
    }
    (void)cudaGetLastError();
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
        return t < p.pos_base ? ccg_kvf(kc, p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d)
                              : kvs[p.ks_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    auto v_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_kvf(vc, p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d)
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
        return t < p.pos_base ? ccg_kvf(kc, p.k_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d)
                              : kvs[p.ks_off + (long)(t - p.pos_base) * p.kv_row + kvh * p.hd + d];
    };
    auto v_at = [&](int t, int d) {
        return t < p.pos_base ? ccg_kvf(vc, p.v_off + ((long)kvh * p.cap + t % p.cap) * p.hd + d)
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
/* A decode step's partials as the flash-decoding split over the KV heads: a block of four warps a (KV head, tile, row),
 * tile z the row's positions z * 128 on (ccg_relattn_k's tiles, whatever the tile count: the same bits on every path),
 * each warp a position at a time with its G query heads, a lane four of the 128 dims (K and V read once, whole lines,
 * for the G heads), the tile's relative bias in shared memory first. The partials as ccg_relattn_k's (max, sum,
 * weighted V), ccg_relattn_join_k joins them. ktab: the rows' rings and positions from the tables (relattn_rows), row
 * s's own K/V at s; whole1, a row whose positions fit one tile left to ccg_relattn_rows_k. A block a (head, row, tile)
 * with a thread a position walking its K row alone took 70 us a call on Inkling-2-Mini's decode. */
__device__ __forceinline__ void ccg_ld4(const float *p, float4 &v) { v = *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ void ccg_ld4(const __half *p, float4 &v) {
    const __half2 a = reinterpret_cast<const __half2 *>(p)[0], b = reinterpret_cast<const __half2 *>(p)[1];
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    v = make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ void ccg_kv4(const float *k, long i, float4 &v) { ccg_ld4(k + i, v); }
__device__ __forceinline__ void ccg_kv4(const __half *k, long i, float4 &v) { ccg_ld4(k + i, v); }
__device__ __forceinline__ void ccg_kv4(const CcKv8 *k, long i, float4 &v) {   /* i a multiple of 4: the row's codes i..i+3 */
    const unsigned char *r = reinterpret_cast<const unsigned char *>(k) + (i >> 7) * CC_KV8_ROW;
    const unsigned w = *reinterpret_cast<const unsigned *>(r + (i & 127));
    const float s = *reinterpret_cast<const float *>(r + 128);
    v = make_float4(ccg_kv8_dec(w & 255u) * s, ccg_kv8_dec((w >> 8) & 255u) * s, ccg_kv8_dec((w >> 16) & 255u) * s, ccg_kv8_dec(w >> 24) * s);
}
template <typename KT, int G>
__global__ static void __launch_bounds__(128) ccg_relattn_gqa_k(const float *__restrict__ q, const KT *kc, const KT *vc,
        const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp, const float *__restrict__ tau,
        CcRelAttn p, float *__restrict__ part, const int *__restrict__ pb_ptr, const unsigned long long *ktab,
        const unsigned long long *vtab, int whole1) {
    COLI_PDL_WAIT();
    const int kvh = (int)blockIdx.x, z = (int)blockIdx.y, s = (int)blockIdx.z, nc = (int)gridDim.y;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qpos;
    if (ktab) {
        kc = (const KT *)ktab[s]; vc = (const KT *)vtab[s];
        p.pos_base = pb_ptr[s]; p.ks_off += s * p.kv_row; p.vs_off += s * p.kv_row; qpos = p.pos_base;
    } else {
        if (pb_ptr) p.pos_base = *pb_ptr;
        qpos = p.pos_base + s;
    }
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    /* the positions in nc even parts, split z the z-th (the reference engine's split-K: its count fixed, each part's
     * length from the row's own positions), its bias a 128-position chunk at a time */
    const int n = qpos - t0 + 1, per = (n + nc - 1) / nc, b = min(n, z * per), e = min(n, b + per);
    if (ktab && whole1 && n <= 128) return;
    const float ts = tau[p.tau_off + s];
    __shared__ float rs_s[G][64], bias_s[G][128];
    __shared__ float sm_m[4], sm_l[4], sm_a[4][128];
    float4 qv[G];
#pragma unroll
    for (int g = 0; g < G; g++) qv[g] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)s * p.q_row + (kvh * G + g) * 128 + lane * 4);
    for (int j = tid; j < G * p.d_rel; j += 128) {
        const int g = j / p.d_rel, c = j - g * p.d_rel;
        rs_s[g][c] = r[p.r_off + (long)s * p.r_row + (kvh * G + g) * p.d_rel + c];
    }
    float m[G], l[G], a[G][4];
#pragma unroll
    for (int g = 0; g < G; g++) { m[g] = -3.0e38f; l[g] = 0.f; a[g][0] = a[g][1] = a[g][2] = a[g][3] = 0.f; }
    for (int b0 = b; b0 < e; b0 += 128) {
    __syncthreads();
    const int cn = min(128, e - b0);
    for (int j = tid; j < G * cn; j += 128) {
        const int g = j / cn, i = j - g * cn, dist = qpos - (t0 + b0 + i);
        float bs = 0.f;
        if (dist < p.ext) for (int c = 0; c < p.d_rel; c++) bs += rs_s[g][c] * relp[p.relp_off + c * p.ext + dist];
        bias_s[g][i] = bs;
    }
    __syncthreads();
    for (int i = warp; i < cn; i += 4) {
        const int t = t0 + b0 + i;
        float4 k4, v4;
        if (t < p.pos_base) {
            const long o = ((long)kvh * p.cap + t % p.cap) * 128 + lane * 4;
            ccg_kv4(kc, p.k_off + o, k4); ccg_kv4(vc, p.v_off + o, v4);
        } else {
            const long o = (long)(t - p.pos_base) * p.kv_row + kvh * 128 + lane * 4;
            ccg_ld4(kvs + p.ks_off + o, k4); ccg_ld4(kvs + p.vs_off + o, v4);
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float d = cc_wsum(qv[g].x * k4.x + qv[g].y * k4.y + qv[g].z * k4.z + qv[g].w * k4.w);
            const float sc = ts * (d * p.scale + bias_s[g][i]);
            const float mn = fmaxf(m[g], sc), al = expf(m[g] - mn), pe = expf(sc - mn);
            l[g] = l[g] * al + pe;
            a[g][0] = a[g][0] * al + pe * v4.x; a[g][1] = a[g][1] * al + pe * v4.y;
            a[g][2] = a[g][2] * al + pe * v4.z; a[g][3] = a[g][3] * al + pe * v4.w;
            m[g] = mn;
        }
    }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
        __syncthreads();
        if (lane == 0) { sm_m[warp] = m[g]; sm_l[warp] = l[g]; }
        sm_a[warp][lane * 4 + 0] = a[g][0]; sm_a[warp][lane * 4 + 1] = a[g][1];
        sm_a[warp][lane * 4 + 2] = a[g][2]; sm_a[warp][lane * 4 + 3] = a[g][3];
        __syncthreads();
        float mg = -3.0e38f;
        for (int w = 0; w < 4; w++) if (sm_l[w] > 0.f) mg = fmaxf(mg, sm_m[w]);
        float wt[4], lt = 0.f;
        for (int w = 0; w < 4; w++) { wt[w] = sm_l[w] > 0.f ? expf(sm_m[w] - mg) : 0.f; lt += sm_l[w] * wt[w]; }
        float *pp = part + (((long)s * p.H + kvh * G + g) * nc + z) * (128 + 2);
        if (tid == 0) { pp[0] = mg; pp[1] = lt; }
        pp[2 + tid] = sm_a[0][tid] * wt[0] + sm_a[1][tid] * wt[1] + sm_a[2][tid] * wt[2] + sm_a[3][tid] * wt[3];
    }
}
/* the split's parts on ccg_relattn_gqa_k: a decode step's a sliding layer's 16, a global layer's 32 (the reference engine's
 * split-K counts for one row), where the kernel applies and the partials' room (part_bytes) holds them; else nc. The
 * callers that must give the same bits (relattn_pb's lone row and relattn_rows' rows) give room for 32 parts a row */
static int cc_relattn_gqa_ok(const CcRelAttn *p) {
    const int G = p->H / p->KVH;
    return G >= 1 && G <= 4 && p->hd == 128 && p->d_rel <= 64 && cc_relattn_gqa_on() && !((p->q_off | p->q_row | p->k_off | p->v_off |
           p->ks_off | p->vs_off | p->kv_row) % 4);
}
static int cc_relattn_gqa_nsp(const CcRelAttn *p, int nc, size_t part_bytes) {
    if (nc < 2 || !cc_relattn_gqa_ok(p)) return nc;
    const int want = p->window > 0 ? 16 : 32;
    return (size_t)p->S * p->H * want * (p->hd + 2) * sizeof(float) <= part_bytes ? want : nc;
}
/* ---- a prompt chunk's attention on the fp16 tensor cores over the fp8 rings: the reference engine's prefill
 * FlashAttention-2 (k_ink_flash_gqa_pf_sm120) ---- a block a query head and 64 rows (4 warps of 16), K/V tiles of BN
 * positions (64 a global layer's, 32 a window's) into XOR-swizzled fp16 shared rows, S = Q K^T and P V on m16n8k16
 * with fp16 sums; the next K tile's fp8 bytes read into registers while the scores are taken, decoded as theirs (e4m3
 * to float, times the row's scale, rounded to fp16). Ours: the ring rows head-major (144 bytes), this chunk's own K/V
 * from kvs (float32), tau on the row's score (scale q.k + the relative term), the relative projection transposed to
 * fp16 pairs (relT, ccg_pf_relT_k). BN 64 keeps the output sum across the tiles in float32, as theirs */
__global__ static void ccg_pf_relT_k(const float *relp, __half2 *relT, int ext) {   /* relp [16][ext] -> relT [ext][8] */
    COLI_PDL_WAIT();
    const int d = (int)(blockIdx.x * 256 + threadIdx.x);
    if (d >= ext) return;
#pragma unroll
    for (int j = 0; j < 8; j++) relT[(size_t)d * 8 + j] = __floats2half2_rn(relp[(size_t)(2 * j) * ext + d], relp[(size_t)(2 * j + 1) * ext + d]);
}
__device__ __forceinline__ __half2 ccg_e4m3x2_h2(unsigned p);   /* below, with the loop gates */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CCG_PF_BODY 1
__device__ __forceinline__ void ccg_pf_mma16(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ccg_pf_ldm(uint32_t (&r)[4], const void *p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ccg_pf_ldmt(uint32_t (&r)[4], const void *p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ uint32_t ccg_pf_pack(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}
__device__ __forceinline__ float ccg_pf_rel(const __half2 (&rv)[8], const __half2 *__restrict__ rT, int dist, int ext) {
    if (dist >= ext) return 0.0f;
    const uint4 p0 = __ldg(reinterpret_cast<const uint4 *>(rT + (size_t)dist * 8));
    const uint4 p1 = __ldg(reinterpret_cast<const uint4 *>(rT + (size_t)dist * 8 + 4));
    __half2 a0 = __hmul2(rv[0], *reinterpret_cast<const __half2 *>(&p0.x));
    __half2 a1 = __hmul2(rv[1], *reinterpret_cast<const __half2 *>(&p0.y));
    a0 = __hfma2(rv[2], *reinterpret_cast<const __half2 *>(&p0.z), a0);
    a1 = __hfma2(rv[3], *reinterpret_cast<const __half2 *>(&p0.w), a1);
    a0 = __hfma2(rv[4], *reinterpret_cast<const __half2 *>(&p1.x), a0);
    a1 = __hfma2(rv[5], *reinterpret_cast<const __half2 *>(&p1.y), a1);
    a0 = __hfma2(rv[6], *reinterpret_cast<const __half2 *>(&p1.z), a0);
    a1 = __hfma2(rv[7], *reinterpret_cast<const __half2 *>(&p1.w), a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}
#else
#define CCG_PF_BODY 0
#endif
/* ---- a decode step's global layer on the fp16 tensor cores over the fp8 rings: the reference engine's split-K
 * decode attention (k_ink_attn_tc, kv_fmt 1, two tile buffers, two tiles in flight) ---- a block a (KV head, slice of
 * the positions): 32-position tiles of the ring's codes into fp16 shared rows (the scales apart: K's on the score,
 * V's folded into the probabilities x 2^15 that feed P V), warp 0's slab of 16 rows the KV head's query heads (the rest
 * of the warps load and convert). Ours: the slices our join takes (part, nc of them; a slice's length as theirs: a
 * multiple of 32, at least 128), the step's own row from kvs, tau on the score, the bias of a tile within ext from r and
 * relp (bias_s), the sink in the join */
#define CCG_TC_TILE 32
#define CCG_TC_LD 136
#define CCG_TC_PS 32768.0f
template <int G>
__global__ static void __launch_bounds__(128, 2) ccg_relattn_tc_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const unsigned char *__restrict__ vc, const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
        const float *__restrict__ tau, CcRelAttn p, float *__restrict__ part, const int *__restrict__ pb_ptr) {
    COLI_PDL_WAIT();
#if CCG_PF_BODY
    __shared__ __align__(16) __half sk[2][CCG_TC_TILE][CCG_TC_LD];
    __shared__ __align__(16) __half sv[2][CCG_TC_TILE][CCG_TC_LD];
    __shared__ float sks[2][CCG_TC_TILE], svs[2][CCG_TC_TILE], sb[2][G][CCG_TC_TILE], rs[G][16];
    const int kvh = (int)blockIdx.x, sp = (int)blockIdx.y, nsp = (int)gridDim.y;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3;
    if (pb_ptr) p.pos_base = *pb_ptr;
    const int qpos = p.pos_base, nk = qpos + 1;
    int per = (nk + nsp - 1) / nsp;
    per = (per + CCG_TC_TILE - 1) / CCG_TC_TILE * CCG_TC_TILE;
    if (per < 128) per = 128;
    const int lo = sp * per, hi = min(nk, lo + per);
    const int qrA = lane >> 2;
    const bool vA = warp == 0 && qrA < G;
    const int hA = kvh * G + (vA ? qrA : 0);
    float *pp = part + ((long)hA * nsp + sp) * (128 + 2);
    if (lo >= hi) {
        if (vA && c == 0) { pp[0] = -3.0e38f; pp[1] = 0.f; }
        return;
    }
    for (int j = tid; j < G * 16; j += 128) rs[j / 16][j % 16] = r[p.r_off + (kvh * G + j / 16) * 16 + (j % 16)];
    uint32_t qf[8][4] = {};
    if (vA) {
        const float *qa = q + p.q_off + hA * 128;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 f0 = *reinterpret_cast<const float2 *>(qa + d * 16 + 2 * c), f1 = *reinterpret_cast<const float2 *>(qa + d * 16 + 8 + 2 * c);
            qf[d][0] = ccg_pf_pack(f0.x, f0.y); qf[d][2] = ccg_pf_pack(f1.x, f1.y);
        }
    }
    const float ts = tau[p.tau_off], ksc0 = p.scale;
    float mrA = -INFINITY, lrA = 0.f, acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    const long kr0 = (long)(p.k_off >> 7) + (long)kvh * p.cap, vr0 = (long)(p.v_off >> 7) + (long)kvh * p.cap;
    const int piece = tid & 7;
    struct Raw { uint4 k[2], v[2]; float ks[2], vs[2]; };
    auto load_tile = [&](Raw &t, int tile) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int key = tile + (tid >> 3) + 16 * i;
            t.k[i] = t.v[i] = make_uint4(0u, 0u, 0u, 0u); t.ks[i] = t.vs[i] = 0.f;
            if (key < hi && key < p.pos_base) {
                const unsigned char *rk = kc + (kr0 + key % p.cap) * CC_KV8_ROW, *rv = vc + (vr0 + key % p.cap) * CC_KV8_ROW;
                t.k[i] = __ldcs(reinterpret_cast<const uint4 *>(rk) + piece);
                t.v[i] = __ldcs(reinterpret_cast<const uint4 *>(rv) + piece);
                t.ks[i] = __ldg(reinterpret_cast<const float *>(rk + 128));
                t.vs[i] = __ldg(reinterpret_cast<const float *>(rv + 128));
            }
        }
    };
    auto store_tile = [&](const Raw &t, int b, int tile) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = (tid >> 3) + 16 * i, key = tile + j;
            uint32_t ko[8], vo[8];
            float ks = t.ks[i], vs = t.vs[i];
            if (key < hi && key >= p.pos_base) {   /* the step's own row: its floats to fp16, scales 1 */
                const float4 *k4 = reinterpret_cast<const float4 *>(kvs + p.ks_off + (long)(key - p.pos_base) * p.kv_row + kvh * 128 + piece * 16);
                const float4 *v4 = reinterpret_cast<const float4 *>(kvs + p.vs_off + (long)(key - p.pos_base) * p.kv_row + kvh * 128 + piece * 16);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 a = k4[w], bb = v4[w];
                    ko[2 * w] = ccg_pf_pack(a.x, a.y); ko[2 * w + 1] = ccg_pf_pack(a.z, a.w);
                    vo[2 * w] = ccg_pf_pack(bb.x, bb.y); vo[2 * w + 1] = ccg_pf_pack(bb.z, bb.w);
                }
                ks = vs = 1.f;
            } else {
                const uint32_t kw[4] = {t.k[i].x, t.k[i].y, t.k[i].z, t.k[i].w}, vw[4] = {t.v[i].x, t.v[i].y, t.v[i].z, t.v[i].w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    __half2 h;
                    h = ccg_e4m3x2_h2(kw[w] & 0xFFFFu); ko[2 * w] = *reinterpret_cast<uint32_t *>(&h);
                    h = ccg_e4m3x2_h2(kw[w] >> 16); ko[2 * w + 1] = *reinterpret_cast<uint32_t *>(&h);
                    h = ccg_e4m3x2_h2(vw[w] & 0xFFFFu); vo[2 * w] = *reinterpret_cast<uint32_t *>(&h);
                    h = ccg_e4m3x2_h2(vw[w] >> 16); vo[2 * w + 1] = *reinterpret_cast<uint32_t *>(&h);
                }
            }
            *reinterpret_cast<uint4 *>(&sk[b][j][piece * 16]) = make_uint4(ko[0], ko[1], ko[2], ko[3]);
            *reinterpret_cast<uint4 *>(&sk[b][j][piece * 16 + 8]) = make_uint4(ko[4], ko[5], ko[6], ko[7]);
            *reinterpret_cast<uint4 *>(&sv[b][j][piece * 16]) = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            *reinterpret_cast<uint4 *>(&sv[b][j][piece * 16 + 8]) = make_uint4(vo[4], vo[5], vo[6], vo[7]);
            if (piece == 0) { sks[b][j] = ks; svs[b][j] = vs; }
        }
        /* the tile's bias where a position is within ext of the row (the rest 0) */
        if (qpos - tile < p.ext + CCG_TC_TILE)
            for (int j = tid; j < G * CCG_TC_TILE; j += 128) {
                const int g = j / CCG_TC_TILE, kk = j - g * CCG_TC_TILE, dist = qpos - (tile + kk);
                float bs = 0.f;
                if (dist >= 0 && dist < p.ext) {
#pragma unroll
                    for (int cc = 0; cc < 16; cc++) bs += rs[g][cc] * relp[p.relp_off + cc * p.ext + dist];
                }
                sb[b][g][kk] = bs;
            }
    };
    int buf = 0;
    __syncthreads();   /* rs */
    auto step = [&](Raw &raw, int tile) {
        store_tile(raw, buf, tile);
        load_tile(raw, tile + 2 * CCG_TC_TILE);
        __syncthreads();
        if (warp == 0) {
            float sc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ccg_pf_ldm(b, &sk[buf][8 * (2 * np + (lane >> 4)) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                    float *s0 = sc[2 * np], *s1 = sc[2 * np + 1];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3]) : "r"(qf[d][0]), "r"(qf[d][1]), "r"(qf[d][2]), "r"(qf[d][3]), "r"(b[0]), "r"(b[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3]) : "r"(qf[d][0]), "r"(qf[d][1]), "r"(qf[d][2]), "r"(qf[d][3]), "r"(b[2]), "r"(b[3]));
                }
            }
            const bool near = qpos - tile < p.ext + CCG_TC_TILE;
            float sA[4][2];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = 8 * n + 2 * c + e, key = tile + j;
                    float a = sc[n][e] * (sks[buf][j] * ksc0);
                    if (near && vA) a += sb[buf][qrA][j];
                    sA[n][e] = vA && key < hi ? ts * a : -INFINITY;
                }
            float mxA = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) mxA = fmaxf(mxA, fmaxf(sA[n][0], sA[n][1]));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            const float mnA = fmaxf(mrA, mxA), corA = mnA == -INFINITY ? 1.0f : __expf(mrA - mnA);
            mrA = mnA;
            float pA[4][2], suA = 0.f;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) { pA[n][e] = sA[n][e] == -INFINITY ? 0.f : __expf(sA[n][e] - mnA); suA += pA[n][e]; }
            lrA = lrA * corA + suA;
#pragma unroll
            for (int n = 0; n < 16; ++n) { acc[n][0] *= corA; acc[n][1] *= corA; }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const float v0 = svs[buf][16 * kk + 2 * c] * CCG_TC_PS, v1 = svs[buf][16 * kk + 2 * c + 1] * CCG_TC_PS;
                const float v2 = svs[buf][16 * kk + 8 + 2 * c] * CCG_TC_PS, v3 = svs[buf][16 * kk + 8 + 2 * c + 1] * CCG_TC_PS;
                const uint32_t a0 = ccg_pf_pack(fminf(pA[2 * kk][0] * v0, 65504.f), fminf(pA[2 * kk][1] * v1, 65504.f));
                const uint32_t a2 = ccg_pf_pack(fminf(pA[2 * kk + 1][0] * v2, 65504.f), fminf(pA[2 * kk + 1][1] * v3, 65504.f));
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ccg_pf_ldmt(b, &sv[buf][16 * kk + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                    float *c0 = acc[2 * np], *c1 = acc[2 * np + 1];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b[0]), "r"(b[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b[2]), "r"(b[3]));
                }
            }
        }
        buf ^= 1;
    };
    Raw r0t, r1t;
    load_tile(r0t, lo);
    load_tile(r1t, lo + CCG_TC_TILE);
    for (int tile = lo; tile < hi; tile += 2 * CCG_TC_TILE) {
        step(r0t, tile);
        if (tile + CCG_TC_TILE < hi) step(r1t, tile + CCG_TC_TILE);
    }
    if (warp == 0) {
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
        if (vA) {
            if (c == 0) { pp[0] = mrA; pp[1] = lrA; }
#pragma unroll
            for (int n = 0; n < 16; ++n) *reinterpret_cast<float2 *>(pp + 2 + 8 * n + 2 * c) = make_float2(acc[n][0] / CCG_TC_PS, acc[n][1] / CCG_TC_PS);
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)kvs; (void)r; (void)relp; (void)tau; (void)p; (void)part; (void)pb_ptr;
#endif
}
/* COLI_INK2_TC_ATTN (on): a decode step's global layer (one row, 3 query heads a KV head, fp8 rings) on ccg_relattn_tc_k */
static int cc_relattn_tc(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p,
                         int nc, float *part, const int *pb) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)c; (void)q; (void)kc; (void)vc; (void)kvs; (void)r; (void)relp; (void)tau; (void)p; (void)nc; (void)part; (void)pb;
    return 0;
#else
    if (!cc_ink2_tc_attn() || !g_cc_rel8 || c->major < 8 || p->S != 1 || p->window > 0 || p->hd != 128 || p->d_rel != 16 || p->H != 3 * p->KVH ||
        nc < 2 || (p->k_off | p->v_off) & 127 || (p->q_off | p->ks_off | p->vs_off | p->kv_row) & 3 || !kc || !vc) return 0;
    coli_launch(ccg_relattn_tc_k<3>, dim3((unsigned)p->KVH, (unsigned)nc), 128, 0, c->stream, fp(q), (const unsigned char *)fp(kc),
                (const unsigned char *)fp(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, part, pb);
    return 1;
#endif
}
/* the split on ccg_relattn_gqa_k when it applies (heads of 128, up to 4 query heads a KV head, float4 offsets) */
static int cc_relattn_gqa(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                          const CcRelAttn *p, int nc, float *part, const int *pb, const unsigned long long *kt,
                          const unsigned long long *vt, int whole1) {
    const int G = p->H / p->KVH;
    if (!cc_relattn_gqa_ok(p)) return 0;
    if (!kt && cc_relattn_tc(c, q, kc, vc, kvs, r, relp, tau, p, nc, part, pb)) return 1;
    const dim3 gg((unsigned)p->KVH, (unsigned)nc, (unsigned)p->S);
    const float *kf = kt ? nullptr : fp(kc), *vf = kt ? nullptr : fp(vc);
#define CC_RGQA(G_) do { \
        if (g_cc_rel8) coli_launch(ccg_relattn_gqa_k<CcKv8, G_>, gg, 128, 0, c->stream, fp(q), (const CcKv8 *)kf, (const CcKv8 *)vf, \
                                   fp(kvs), fp(r), fp(relp), fp(tau), *p, part, pb, kt, vt, whole1); \
        else if (g_cc_rel16) coli_launch(ccg_relattn_gqa_k<__half, G_>, gg, 128, 0, c->stream, fp(q), (const __half *)kf, (const __half *)vf, \
                                    fp(kvs), fp(r), fp(relp), fp(tau), *p, part, pb, kt, vt, whole1); \
        else coli_launch(ccg_relattn_gqa_k<float, G_>, gg, 128, 0, c->stream, fp(q), kf, vf, fp(kvs), fp(r), fp(relp), fp(tau), *p, \
                         part, pb, kt, vt, whole1); } while (0)
    switch (G) { case 1: CC_RGQA(1); break; case 2: CC_RGQA(2); break; case 3: CC_RGQA(3); break; default: CC_RGQA(4); break; }
#undef CC_RGQA
    return 1;
}
/* the rings' pointers as the kernels take them: float32, or float16 under relattn_kv16 (g_cc_rel16) */
#define CC_KF(b) ((const float *)fp(b))
#define CC_KH(b) ((const __half *)fp(b))
#define CC_K8(b) ((const CcKv8 *)fp(b))
template <int G>
static void cc_relattn_split_launch(int nd, dim3 g, cudaStream_t st, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r,
                                    CcBuf *relp, CcBuf *tau, const CcRelAttn *p, int rb, int jc, float *part, const int *pb) {
    if (g_cc_rel8) {
        if (nd == 1) coli_launch(ccg_relattn_split_k<G, 1, CcKv8>, g, 256, 0, st, fp(q), CC_K8(kc), CC_K8(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
        else coli_launch(ccg_relattn_split_k<G, 2, CcKv8>, g, 256, 0, st, fp(q), CC_K8(kc), CC_K8(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
    } else if (g_cc_rel16) {
        if (nd == 1) coli_launch(ccg_relattn_split_k<G, 1, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
        else coli_launch(ccg_relattn_split_k<G, 2, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
    } else if (nd == 1) coli_launch(ccg_relattn_split_k<G, 1, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
    else coli_launch(ccg_relattn_split_k<G, 2, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc, part, pb);
}
/* a decode step's partials on the KV heads (0 when they do not apply: more than 4 heads a KV head, or switched off) */
static int cc_relattn_split_tiles(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                                  const CcRelAttn *p, int nc, float *part, const int *pb) {
    const int G = p->H / p->KVH;
    if (cc_relattn_gqa(c, q, kc, vc, kvs, r, relp, tau, p, nc, part, pb, nullptr, nullptr, 0)) return 1;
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
    if (g_cc_rel8) {
        if (nd == 1) coli_launch(ccg_relattn_tile_k<G, 1, CcKv8>, g, 256, 0, st, fp(q), CC_K8(kc), CC_K8(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
        else coli_launch(ccg_relattn_tile_k<G, 2, CcKv8>, g, 256, 0, st, fp(q), CC_K8(kc), CC_K8(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
    } else if (g_cc_rel16) {
        if (nd == 1) coli_launch(ccg_relattn_tile_k<G, 1, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
        else coli_launch(ccg_relattn_tile_k<G, 2, __half>, g, 256, 0, st, fp(q), CC_KH(kc), CC_KH(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
    } else if (nd == 1) coli_launch(ccg_relattn_tile_k<G, 1, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
    else coli_launch(ccg_relattn_tile_k<G, 2, float>, g, 256, 0, st, fp(q), CC_KF(kc), CC_KF(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, rb, jc);
}
/* ccg_relattn_pb_k over the rings' type (g_cc_rel16): its grid and the arguments after the rings */
#define CC_RELATTN_K(grid, ...) do { \
        if (g_cc_rel8) coli_launch(ccg_relattn_pb_k<CcKv8>, grid, 128, 0, c->stream, fp(q), CC_K8(kc), CC_K8(vc), __VA_ARGS__); \
        else if (g_cc_rel16) coli_launch(ccg_relattn_pb_k<__half>, grid, 128, 0, c->stream, fp(q), CC_KH(kc), CC_KH(vc), __VA_ARGS__); \
        else coli_launch(ccg_relattn_pb_k<float>, grid, 128, 0, c->stream, fp(q), CC_KF(kc), CC_KF(vc), __VA_ARGS__); } while (0)
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#include "cuda_ink2c_shared_attn.cuh"
#endif
/* a prompt chunk's rows on the tiles: 0 when they do not apply (more than 4 heads a KV head) */
static int cc_relattn_tile(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                           const CcRelAttn *p) {
    const int G = p->H / p->KVH, rows = cc_relattn_tile_rows();
    if (rows <= 0 || p->S < rows || G < 1 || G > 4) return 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (c->ink2_shared_scratch && p->S > CC_MOE_FRAME_ROWS && p->S < 128 && p->pos_base == 0 &&
        (!p->window || p->window >= p->S) && G == 3 && p->hd == 128 && p->d_rel == 16 &&
        p->has_sink && tau && kvs && r && relp && p->KVH == 8 &&
        !((p->q_off | p->q_row | p->ks_off | p->vs_off | p->kv_row | p->o_off | p->o_row) & 3)) {
        const dim3 grid(p->KVH, (p->S + 3) / 4);
        coli_launch(ccg_ink2_short_attn_k, grid, 128, 0, c->stream, fp(q), fpw(o), fp(kvs),
                    fp(r), fp(relp), fp(tau), *p);
        return 1;
    }
#endif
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
template <int BN>
__global__ static void __launch_bounds__(128) ccg_relattn_pf_k(const float *__restrict__ q, const unsigned char *__restrict__ kc,
        const unsigned char *__restrict__ vc, float *__restrict__ o, const float *__restrict__ kvs, const float *__restrict__ r,
        const __half2 *__restrict__ relT, const float *__restrict__ tau, CcRelAttn p) {
    COLI_PDL_WAIT();
#if CCG_PF_BODY
    constexpr int BM = 64, D = 128, NK8 = BN / 8, NK16 = BN / 16, NP8 = BN / 16;
    constexpr bool ACC32 = BN == 64;
    const int h = (int)blockIdx.x, q_base = (int)blockIdx.y * BM, M = p.S;
    if (q_base >= M) return;
    const int kvh = h / (p.H / p.KVH), tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int qr0 = q_base + warp * 16 + g, qr1 = qr0 + 8;
    const bool vq0 = qr0 < M, vq1 = qr1 < M;
    const int p0 = p.pos_base, qp0 = p0 + qr0, qp1 = p0 + qr1;
    const int win = p.window;
    __shared__ __align__(16) uint16_t s_q[BM][D];
    __shared__ __align__(16) uint16_t s_k[BN][D];
    __shared__ __align__(16) uint16_t s_v[BN][D];
    auto swiz = [](int rr, int c8) -> int { return (c8 ^ (rr & 7)) * 8; };
    for (int rr = 0; rr < 16; ++rr) {   /* Q's 64 rows to fp16, each warp its 16 */
        const int sr = warp * 16 + rr, qr = q_base + sr, c8 = lane >> 1, sub4 = lane & 1;
        uint32_t *dst = reinterpret_cast<uint32_t *>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < M) {
            const float4 qv = *reinterpret_cast<const float4 *>(q + p.q_off + (long)qr * p.q_row + h * D + lane * 4);
            dst[0] = ccg_pf_pack(qv.x, qv.y); dst[1] = ccg_pf_pack(qv.z, qv.w);
        } else { dst[0] = 0u; dst[1] = 0u; }
    }
    __half2 r0_h2[8], r1_h2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        r0_h2[j] = vq0 ? __floats2half2_rn(r[p.r_off + (long)qr0 * p.r_row + h * 16 + 2 * j], r[p.r_off + (long)qr0 * p.r_row + h * 16 + 2 * j + 1]) : __float2half2_rn(0.f);
        r1_h2[j] = vq1 ? __floats2half2_rn(r[p.r_off + (long)qr1 * p.r_row + h * 16 + 2 * j], r[p.r_off + (long)qr1 * p.r_row + h * 16 + 2 * j + 1]) : __float2half2_rn(0.f);
    }
    const float ts0 = vq0 ? tau[p.tau_off + qr0] : 0.f, ts1 = vq1 ? tau[p.tau_off + qr1] : 0.f, kScale = p.scale;
    float m_row0 = p.has_sink && vq0 ? tau[p.sink_off + qr0 * p.H + h] : -1e30f;
    float m_row1 = p.has_sink && vq1 ? tau[p.sink_off + qr1 * p.H + h] : -1e30f;
    float l_row0 = p.has_sink ? 1.0f : 0.0f, l_row1 = l_row0;
    uint32_t acc_o[16][2];
    float acc_f[16][4];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = acc_o[jd][1] = 0u; acc_f[jd][0] = acc_f[jd][1] = acc_f[jd][2] = acc_f[jd][3] = 0.f; }
    const int q_end = min(M, q_base + BM);
    const int k_beg = win > 0 ? max(0, p0 + q_base - win + 1) : 0, k_end = p0 + q_end;
    const long kr0 = (long)(p.k_off >> 7) + (long)kvh * p.cap, vr0 = (long)(p.v_off >> 7) + (long)kvh * p.cap;
    uint4 raw_k8[NP8], raw_v8[NP8];
    float sc_k8[NP8], sc_v8[NP8];
    /* the ring's fp8 rows of a tile into registers, 8 threads a row of 128 codes (16 a thread); this chunk's rows wait */
    auto fp8_issue = [&](uint4 (&rr)[NP8], float (&rs)[NP8], bool is_k, int kt, int n_k) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3), kp = kt + ki;
            rr[ps] = make_uint4(0u, 0u, 0u, 0u); rs[ps] = 0.0f;
            if (ki < n_k && kp < p0) {
                const unsigned char *row = (is_k ? kc : vc) + ((is_k ? kr0 : vr0) + kp % p.cap) * CC_KV8_ROW;
                rr[ps] = __ldcs(reinterpret_cast<const uint4 *>(row) + piece);
                rs[ps] = __ldg(reinterpret_cast<const float *>(row + 128));
            }
        }
    };
    auto fp8_store = [&](uint16_t (&s_dst)[BN][D], const uint4 (&rr)[NP8], const float (&rs)[NP8], bool is_k, int kt, int n_k) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3), kp = kt + ki;
            uint32_t w[8];
            if (ki < n_k && kp >= p0) {   /* this chunk's row: its floats rounded to fp16 */
                const float4 *src = reinterpret_cast<const float4 *>(kvs + (is_k ? p.ks_off : p.vs_off) + (long)(kp - p0) * p.kv_row + kvh * D + piece * 16);
#pragma unroll
                for (int i = 0; i < 4; ++i) { const float4 f = src[i]; w[2 * i] = ccg_pf_pack(f.x, f.y); w[2 * i + 1] = ccg_pf_pack(f.z, f.w); }
            } else {
                const float sc = rs[ps];
                const uint32_t u[4] = {rr[ps].x, rr[ps].y, rr[ps].z, rr[ps].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __half22float2(ccg_e4m3x2_h2(u[i] & 0xFFFFu)), f1 = __half22float2(ccg_e4m3x2_h2(u[i] >> 16));
                    w[2 * i] = ccg_pf_pack(f0.x * sc, f0.y * sc); w[2 * i + 1] = ccg_pf_pack(f1.x * sc, f1.y * sc);
                }
            }
            *reinterpret_cast<uint4 *>(&s_dst[ki][swiz(ki, 2 * piece)]) = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4 *>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };
    if (k_beg < k_end) { const int n0 = min(BN, k_end - k_beg); fp8_issue(raw_k8, sc_k8, true, k_beg, n0); fp8_store(s_k, raw_k8, sc_k8, true, k_beg, n0); }
    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        __syncthreads();
        fp8_issue(raw_v8, sc_v8, false, kt, n_k);
        if (kt + BN < k_end) fp8_issue(raw_k8, sc_k8, true, kt + BN, min(BN, k_end - (kt + BN)));
        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
        const int q_ld_r = warp * 16 + (lane & 15), q_ld_c = (lane >> 4) & 1;
        const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7), k_ld_c_in = (lane >> 3) & 1;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ccg_pf_ldm(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ccg_pf_ldm(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                ccg_pf_mma16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                ccg_pf_mma16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y; s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }
        const bool all_far = win <= 0 && n_k == BN && (p0 + q_base - (kt + BN - 1)) >= p.ext;
        float tm0 = -1e30f, tm1 = -1e30f;
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const int ki0 = kn * 8 + 2 * tig, kp_a = kt + ki0, kp_b = kp_a + 1;
            const bool in_a = ki0 < n_k, in_b = ki0 + 1 < n_k;
            if (vq0) {
                const int da = qp0 - kp_a, db = qp0 - kp_b;
                const bool oka = all_far || (in_a && da >= 0 && (win <= 0 || da < win)), okb = all_far || (in_b && db >= 0 && (win <= 0 || db < win));
                const float va = oka ? ts0 * (s_reg[kn][0] * kScale + (all_far ? 0.f : ccg_pf_rel(r0_h2, relT, da, p.ext))) : -1e30f;
                const float vb = okb ? ts0 * (s_reg[kn][1] * kScale + (all_far ? 0.f : ccg_pf_rel(r0_h2, relT, db, p.ext))) : -1e30f;
                s_reg[kn][0] = va; s_reg[kn][1] = vb; tm0 = fmaxf(tm0, fmaxf(va, vb));
            } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
            if (vq1) {
                const int da = qp1 - kp_a, db = qp1 - kp_b;
                const bool oka = all_far || (in_a && da >= 0 && (win <= 0 || da < win)), okb = all_far || (in_b && db >= 0 && (win <= 0 || db < win));
                const float va = oka ? ts1 * (s_reg[kn][2] * kScale + (all_far ? 0.f : ccg_pf_rel(r1_h2, relT, da, p.ext))) : -1e30f;
                const float vb = okb ? ts1 * (s_reg[kn][3] * kScale + (all_far ? 0.f : ccg_pf_rel(r1_h2, relT, db, p.ext))) : -1e30f;
                s_reg[kn][2] = va; s_reg[kn][3] = vb; tm1 = fmaxf(tm1, fmaxf(va, vb));
            } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float mn0 = fmaxf(m_row0, tm0), mn1 = fmaxf(m_row1, tm1);
        const float al0 = m_row0 > -1e29f ? __expf(m_row0 - mn0) : 0.0f, al1 = m_row1 > -1e29f ? __expf(m_row1 - mn1) : 0.0f;
        l_row0 *= al0; l_row1 *= al1;
        if constexpr (ACC32) {
            if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
                for (int jd = 0; jd < 16; ++jd) { acc_f[jd][0] *= al0; acc_f[jd][1] *= al0; acc_f[jd][2] *= al1; acc_f[jd][3] *= al1; }
            }
        } else {
            const __half2 h_al0 = __float2half2_rn(al0), h_al1 = __float2half2_rn(al1);
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                __half2 o0 = __hmul2(*reinterpret_cast<const __half2 *>(&acc_o[jd][0]), h_al0);
                __half2 o1 = __hmul2(*reinterpret_cast<const __half2 *>(&acc_o[jd][1]), h_al1);
                acc_o[jd][0] = *reinterpret_cast<const uint32_t *>(&o0); acc_o[jd][1] = *reinterpret_cast<const uint32_t *>(&o1);
            }
        }
        m_row0 = mn0; m_row1 = mn1;
        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const float p00 = s_reg[2 * kk][0] > -1e29f ? __expf(s_reg[2 * kk][0] - mn0) : 0.0f;
            const float p01 = s_reg[2 * kk][1] > -1e29f ? __expf(s_reg[2 * kk][1] - mn0) : 0.0f;
            const float p02 = s_reg[2 * kk + 1][0] > -1e29f ? __expf(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
            const float p03 = s_reg[2 * kk + 1][1] > -1e29f ? __expf(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
            tl0 += (p00 + p01) + (p02 + p03);
            const float p10 = s_reg[2 * kk][2] > -1e29f ? __expf(s_reg[2 * kk][2] - mn1) : 0.0f;
            const float p11 = s_reg[2 * kk][3] > -1e29f ? __expf(s_reg[2 * kk][3] - mn1) : 0.0f;
            const float p12 = s_reg[2 * kk + 1][2] > -1e29f ? __expf(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
            const float p13 = s_reg[2 * kk + 1][3] > -1e29f ? __expf(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
            tl1 += (p10 + p11) + (p12 + p13);
            rp[kk][0] = ccg_pf_pack(p00, p01); rp[kk][1] = ccg_pf_pack(p10, p11);
            rp[kk][2] = ccg_pf_pack(p02, p03); rp[kk][3] = ccg_pf_pack(p12, p13);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1); tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1); tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l_row0 += tl0; l_row1 += tl1;
        fp8_store(s_v, raw_v8, sc_v8, false, kt, n_k);
        __syncthreads();
        if (kt + BN < k_end) fp8_store(s_k, raw_k8, sc_k8, true, kt + BN, min(BN, k_end - (kt + BN)));
        const int v_ld_r_in = lane & 15, v_ld_c_in = (lane >> 4) & 1;
        if constexpr (ACC32) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = 0u; acc_o[jd][1] = 0u; }
        }
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ccg_pf_ldmt(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                ccg_pf_mma16(acc_o[2 * j2 + 0], rp[kk][0], rp[kk][1], rp[kk][2], rp[kk][3], v[0], v[1]);
                ccg_pf_mma16(acc_o[2 * j2 + 1], rp[kk][0], rp[kk][1], rp[kk][2], rp[kk][3], v[2], v[3]);
            }
        }
        if constexpr (ACC32) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const float2 t0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_o[jd][0]));
                const float2 t1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_o[jd][1]));
                acc_f[jd][0] += t0.x; acc_f[jd][1] += t0.y; acc_f[jd][2] += t1.x; acc_f[jd][3] += t1.y;
            }
        }
    }
    const float inv0 = l_row0 > 0.0f ? 1.0f / l_row0 : 0.0f, inv1 = l_row1 > 0.0f ? 1.0f / l_row1 : 0.0f;
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) {
        const int c0 = jd * 8 + 2 * tig;
        if (vq0) {
            const float2 f = ACC32 ? make_float2(acc_f[jd][0], acc_f[jd][1]) : __half22float2(*reinterpret_cast<const __half2 *>(&acc_o[jd][0]));
            float *ob = o + p.o_off + (long)qr0 * p.o_row + h * D + c0;
            ob[0] = f.x * inv0; ob[1] = f.y * inv0;
        }
        if (vq1) {
            const float2 f = ACC32 ? make_float2(acc_f[jd][2], acc_f[jd][3]) : __half22float2(*reinterpret_cast<const __half2 *>(&acc_o[jd][1]));
            float *ob = o + p.o_off + (long)qr1 * p.o_row + h * D + c0;
            ob[0] = f.x * inv1; ob[1] = f.y * inv1;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)kvs; (void)r; (void)relT; (void)tau; (void)p;
#endif
}
/* COLI_INK2_PF_ATTN (on): a prompt chunk of 128 rows and more over the fp8 rings on ccg_relattn_pf_k, as the reference
 * engine's prefill (heads of 128, 16 relative features, every alignment the kernel's vector loads take) */
static int cc_relattn_pf(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)c; (void)q; (void)kc; (void)vc; (void)o; (void)kvs; (void)r; (void)relp; (void)tau; (void)p;
    return 0;
#else
    if (!cc_ink2_pf_attn() || !g_cc_rel8 || c->major < 8 || p->S < 128 || p->hd != 128 || p->d_rel != 16 || p->ext < 1 || p->H % p->KVH ||
        (p->k_off | p->v_off) & 127 || (p->q_off | p->q_row | p->kv_row | p->ks_off | p->vs_off) & 3 || (p->o_off | p->o_row) & 1 ||
        !kc || !vc || !kvs || !r || !relp || !tau) return 0;
    /* On the shared single-slot chain the previous expert sum has already
     * joined the residual on this stream. Reuse its scratch until attention
     * finishes, before the next router. */
    const size_t bytes = (size_t)p->ext * 8 * sizeof(__half2);
    const bool borrow = c->ink2_shared_scratch && bytes <= c->ink2_shared_scratch->bytes;
    __half2 *rT = borrow ? reinterpret_cast<__half2 *>(fpw(c->ink2_shared_scratch)) : nullptr;
    if (!borrow && cudaMallocAsync((void **)&rT, bytes, c->stream) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    coli_launch(ccg_pf_relT_k, dim3((unsigned)((p->ext + 255) / 256)), 256, 0, c->stream, fp(relp) + p->relp_off, rT, p->ext);
    const dim3 g((unsigned)p->H, (unsigned)((p->S + 63) / 64));
    if (p->window > 0) coli_launch(ccg_relattn_pf_k<32>, g, 128, 0, c->stream, fp(q), (const unsigned char *)fp(kc), (const unsigned char *)fp(vc), fpw(o), fp(kvs), fp(r), (const __half2 *)rT, fp(tau), *p);
    else coli_launch(ccg_relattn_pf_k<64>, g, 128, 0, c->stream, fp(q), (const unsigned char *)fp(kc), (const unsigned char *)fp(vc), fpw(o), fp(kvs), fp(r), (const __half2 *)rT, fp(tau), *p);
    if (!borrow) (void)cudaFreeAsync(rT, c->stream);
    return 1;
#endif
}
static int cc_relattn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, const CcRelAttn *p) {
    g_ink2_h_src = nullptr;
    CcCtx *c = live();
    if (!c || !p || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 || p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    if (cc_relattn_pf(c, q, kc, vc, o, kvs, r, relp, tau, p)) return launched(c, "relattn prefill tensor cores");
    if (cc_relattn_tile(c, q, kc, vc, o, kvs, r, relp, tau, p)) return launched(c, "relattn tiles");
    /* a decode step's rows (up to 8): each (head, row)'s positions split over blocks of a tile each, then joined
     * (COLI_CUDA_RELATTN_SPLIT=0: a block a (head, row) over every tile). Inkling-2-Mini Q4_K_XL at about 650
     * positions on an RTX PRO 4000: a block a head ran its tiles one after another */
    const int split = cc_relattn_split();
    const int nmax = p->window > 0 ? p->window : p->pos_base + p->S, nc = cc_relattn_gqa_nsp(p, (nmax + 127) / 128, (size_t)-1);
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
/* the fp8 rings' writer: a block of 128 a (KV head, row s0 + y), K and V of row s at slot (pb + s) % cap (pb from pb_ptr
 * when given), from kvs (row s at s * kvo, V vs_off on), as the reference engine's k_ink_kv_write */
/* kd (ink2_attn_ep): the K and V rows also as floats to kd at kd_k and kd_v (row s at s * kvo), the copy
 * ink2cc_attn_post makes for the host's cache */
__global__ static void __launch_bounds__(128) ccg_kv8_put_k(unsigned char *kc, unsigned char *vc, const float *kvs, const int *pb_ptr,
                                                            int pbh, int s0, int cap, int vs_off, int kvo, float *kd, long kd_k, long kd_v) {
    COLI_PDL_WAIT();
    __shared__ float sk[4], sv[4];
    const int h = (int)blockIdx.x, s = s0 + (int)blockIdx.y, d = (int)threadIdx.x;
    const int pb = pb_ptr ? *pb_ptr : pbh;
    const long row = (long)h * cap + (long)((pb + s) % cap), src = (long)s * kvo + h * 128 + d;
    const float kv = kvs[src], vv = kvs[(long)vs_off + src];
    ccg_kv8_row(kc + row * CC_KV8_ROW, kv, d, sk);
    ccg_kv8_row(vc + row * CC_KV8_ROW, vv, d, sv);
    if (kd) { kd[kd_k + src] = kv; kd[kd_v + src] = vv; }
}
__global__ static void __launch_bounds__(128) ccg_kv8_put_rows_k(const unsigned long long *ktab, const unsigned long long *vtab,
                                                                 const float *kvs, const int *pos, int cap, int vs_off, int kvo) {
    COLI_PDL_WAIT();
    __shared__ float sk[4], sv[4];
    const int h = (int)blockIdx.x, s = (int)blockIdx.y, d = (int)threadIdx.x;
    const long row = (long)h * cap + (long)(pos[s] % cap), src = (long)s * kvo + h * 128 + d;
    ccg_kv8_row((unsigned char *)ktab[s] + row * CC_KV8_ROW, kvs[src], d, sk);
    ccg_kv8_row((unsigned char *)vtab[s] + row * CC_KV8_ROW, kvs[(long)vs_off + src], d, sv);
}
/* ink2_kv8_put: rows s0..S-1 of kvs into fp8 rings at slots (pb + s) % cap (a prompt chunk's, a multiplexed row's) */
static int cc_ink2_kv8_put(CcBuf *kc, CcBuf *vc, CcBuf *kvs, int pb, int s0, int S, int KV, int hd, int cap, int vs_off) {
    CcCtx *c = live();
    if (!c || !kc || !vc || !kvs || hd != 128 || KV < 1 || cap < 1 || s0 < 0 || pb + s0 < 0 ||
        (size_t)KV * cap * CC_KV8_ROW > kc->bytes || (size_t)KV * cap * CC_KV8_ROW > vc->bytes) return 0;
    if (S <= s0) return 1;
    coli_launch(ccg_kv8_put_k, dim3((unsigned)KV, (unsigned)(S - s0)), 128, 0, c->stream, (unsigned char *)fpw(kc), (unsigned char *)fpw(vc),
                fp(kvs), (const int *)nullptr, pb, s0, cap, vs_off, KV * hd, (float *)nullptr, 0L, 0L);
    return launched(c, "ink2 kv8 put");
}
/* relattn_kv8: the rings in fp8 for the calls after (relattn, relattn_pb, relattn_rows, ink2_kv_put, ink2_kv_put_rows);
 * returns the one before (on < 0: asks) */
static int cc_relattn_kv8_set(int on) {
    const int was = g_cc_rel8;
    if (on >= 0) g_cc_rel8 = on != 0;
    return was;
}
static int cc_relattn_pb(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau,
                         CcBuf *pb_buf, CcBuf *part_buf, int nc, const CcRelAttn *p) {
    g_ink2_h_src = nullptr;
    CcCtx *c = live();
    if (!c || !p || !pb_buf || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 || p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    if (part_buf) nc = cc_relattn_gqa_nsp(p, nc, part_buf->bytes);
    if (part_buf && nc >= 2) {
        if (!cc_relattn_split_tiles(c, q, kc, vc, kvs, r, relp, tau, p, nc, fpw(part_buf), (const int *)fp(pb_buf)))
            CC_RELATTN_K(dim3((unsigned)p->H, (unsigned)p->S, (unsigned)nc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, fpw(part_buf),
                         (const int *)fp(pb_buf));
        const CcInk2Ep &e = g_ink2_ep;
        if (g_ink2_ep_on && p->S == 1 && p->hd == 128 && p->o_off == 0 && e.gate && e.oh && e.gate->bytes >= (size_t)p->H * 128 * 4 &&
            e.oh->bytes >= (size_t)p->H * 128 * 2 && o->bytes >= (size_t)p->H * 128 * 4) {
            coli_launch(ccg_relattn_join_ep_k, dim3((unsigned)p->H, 1u), 256, 0, c->stream, fp(part_buf), fp(tau), fpw(o), *p, nc, fp(e.gate),
                        reinterpret_cast<__half2 *>(fpw(e.oh)));
            g_ink2_ep_done |= 1;
            g_ink2_h_src = fp(o); g_ink2_h_dst = fp(e.oh);
        } else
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
    if (g_cc_rel8) {
        if (hd != 128) return 0;
        const CcInk2Ep &e = g_ink2_ep;
        const size_t kvn = (size_t)S * KV * hd;
        const int cp = g_ink2_ep_on && e.kd && (e.kd_k + kvn) * 4 <= e.kd->bytes && (e.kd_v + kvn) * 4 <= e.kd->bytes;
        coli_launch(ccg_kv8_put_k, dim3((unsigned)KV, (unsigned)S), 128, 0, c->stream, (unsigned char *)fpw(kc), (unsigned char *)fpw(vc), fp(kvs),
                    (const int *)fp(pb_buf), 0, 0, cap, vs_off, KV * hd, cp ? fpw(e.kd) : (float *)nullptr, cp ? (long)e.kd_k : 0L,
                    cp ? (long)e.kd_v : 0L);
        if (cp) g_ink2_ep_done |= 2;
        return launched(c, "ink2 kv8 put");
    }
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
                                          const int *pos, float *part, int whole1, int gqa) {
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
    if (part && gqa && !(whole1 && n <= 128)) return;      /* gqa: ccg_relattn_gqa_k took the split rows */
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
    if (part) nc = cc_relattn_gqa_nsp(p, nc, part->bytes);
    float *pp = part && nc >= 2 ? fpw(part) : nullptr;
    const int w1 = whole1 != 0;
    /* the split rows on ccg_relattn_gqa_k (the lone decode's kernel, its tiles: the same bits); the rest a row whole1
     * runs whole here, one block a (head, row) */
    const int gqa = pp && cc_relattn_gqa(c, q, nullptr, nullptr, kvs, r, relp, tau, p, nc, pp, ps, kt, vt, w1);
    const dim3 g((unsigned)p->H, (unsigned)p->S, (unsigned)(pp && !gqa ? nc : 1));
    if (!gqa || w1) {
        if (g_cc_rel8) coli_launch(ccg_relattn_rows_k<CcKv8>, g, 128, 0, c->stream, fp(q), kt, vt, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, ps, pp, w1, gqa);
        else if (g_cc_rel16) coli_launch(ccg_relattn_rows_k<__half>, g, 128, 0, c->stream, fp(q), kt, vt, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, ps, pp, w1, gqa);
        else coli_launch(ccg_relattn_rows_k<float>, g, 128, 0, c->stream, fp(q), kt, vt, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), *p, ps, pp, w1, gqa);
    }
    if (pp) coli_launch(ccg_relattn_rows_join_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, (const float *)pp, fp(tau), fpw(o), *p, nc,
                        ps, w1);
    return launched(c, pp ? "relattn rows split" : "relattn rows");
}
static int cc_ink2_kv_put_rows(CcBuf *ktab, CcBuf *vtab, int tab_off, CcBuf *kvs, CcBuf *pos, int rows, int KV, int hd, int cap, int vs_off) {
    CcCtx *c = live();
    if (!c || !ktab || !vtab || !kvs || !pos || KV < 1 || hd < 1 || cap < 1 || rows < 1) return 0;
    if (g_cc_rel8) {
        if (hd != 128) return 0;
        coli_launch(ccg_kv8_put_rows_k, dim3((unsigned)KV, (unsigned)rows), 128, 0, c->stream, cc_rows_tab(ktab, tab_off), cc_rows_tab(vtab, tab_off),
                    fp(kvs), (const int *)fp(pos), cap, vs_off, KV * hd);
        return launched(c, "ink2 kv8 put rows");
    }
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
    CcMixY ys = {{fpw(y), nullptr, nullptr, nullptr}, nullptr, 0, 0, 0, 0.f, 0, {0, 0, 0, 0}, 0.f};
    if (cc_ink2_mix4_go(c, x, blk, prm, ys, p, 1)) return launched(c, "ink2 mix");
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), ys, *p);
    return launched(c, "ink2 mix");
}
/* nq (up to 4) mixes of the same states in one launch, query j's weights at w_off + j qs into y[j], a block a (row, query):
 * each the bits of its own ink2_mix; cat (or none): the outputs' RMS norms into the gates' concatenated rows too */
static int cc_ink2_mix_n(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, CcBuf *cat, int cat_z0, int cat_half,
                         float cat_eps, const CcInk2Mix *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || nq < 1 || nq > 4 || qs < 0 || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 || (p->nb > 0 && !blk) ||
        (cat && (cat_z0 < 0 || cat_half < 0 || cat_half > 1 || (size_t)(cat_z0 + nq) * p->S * 2 * p->D * 4 > cat->bytes))) return 0;
    CcMixY ys = {{nullptr, nullptr, nullptr, nullptr}, cat ? fpw(cat) : nullptr, qs, cat_z0, cat_half, cat_eps, 0, {0, 0, 0, 0}, 0.f};
    for (int j = 0; j < nq; j++) {
        if (!y[j] || y[j] == x || y[j] == blk) return 0;
        ys.y[j] = fpw(y[j]);
    }
    if (p->S == 0) return 1;
    if (cc_ink2_mix4_go(c, x, blk, prm, ys, p, nq)) return launched(c, "ink2 mix n");
    dim3 g; cg_grid(p->S, &g);
    if (g.y > 1) return -1;   /* the row count past one grid row: the query's place is z */
    g.z = (unsigned)nq;
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), ys, *p);
    return launched(c, "ink2 mix n");
}
/* ink2_f8mv: a decode row's projections through fp8 matrices of one scale each (fmt 8 tensors whose block scales are
 * all one value), up to 5 in a launch, as the reference engine's k_ink_gemv_multi_fp8_m1_l1: a warp a row, its 16-byte
 * steps loaded before the wait on the kernel in front (up to six a lane), each two weights to half2 against two of the
 * row's inputs as halves, two half2 sums, the scale at the end. y[pi][row] = scale * sum */
__device__ __forceinline__ __half2 ccg_e4m3x2_h2(unsigned p);   /* below, with the loop gates */
struct CcF8Mv { const unsigned char *W[5]; const float *sc[5]; const __half2 *X[5]; float *Y[5]; int cumN[6]; int count; };
__device__ __forceinline__ void ccg_f8mv_acc(const uint4 &wv, const uint4 *__restrict__ x4, int i16, __half2 &acc0, __half2 &acc1) {
    const uint4 xa = __ldg(x4 + i16 * 2 + 0), xb = __ldg(x4 + i16 * 2 + 1);
    acc0 = __hfma2(ccg_e4m3x2_h2(wv.x & 0xFFFFu), *reinterpret_cast<const __half2 *>(&xa.x), acc0);
    acc1 = __hfma2(ccg_e4m3x2_h2(wv.x >> 16), *reinterpret_cast<const __half2 *>(&xa.y), acc1);
    acc0 = __hfma2(ccg_e4m3x2_h2(wv.y & 0xFFFFu), *reinterpret_cast<const __half2 *>(&xa.z), acc0);
    acc1 = __hfma2(ccg_e4m3x2_h2(wv.y >> 16), *reinterpret_cast<const __half2 *>(&xa.w), acc1);
    acc0 = __hfma2(ccg_e4m3x2_h2(wv.z & 0xFFFFu), *reinterpret_cast<const __half2 *>(&xb.x), acc0);
    acc1 = __hfma2(ccg_e4m3x2_h2(wv.z >> 16), *reinterpret_cast<const __half2 *>(&xb.y), acc1);
    acc0 = __hfma2(ccg_e4m3x2_h2(wv.w & 0xFFFFu), *reinterpret_cast<const __half2 *>(&xb.z), acc0);
    acc1 = __hfma2(ccg_e4m3x2_h2(wv.w >> 16), *reinterpret_cast<const __half2 *>(&xb.w), acc1);
}
/* the inputs as halves (the reference engine's k_ink_f32_to_h2), up to three of them, one a grid row */
struct CcF2H { const float *x[3]; __half2 *y[3]; };
__global__ static void __launch_bounds__(256) ccg_f2h2_k(CcF2H p, int K2) {
    COLI_PDL_WAIT();
    const int i = (int)(blockIdx.x * 256 + threadIdx.x), j = (int)blockIdx.y;
    if (i < K2) { const float2 v = reinterpret_cast<const float2 *>(p.x[j])[i]; p.y[j][i] = __floats2half2_rn(v.x, v.y); }
}
__global__ static void __launch_bounds__(256) ccg_ink2_f8mv_k(CcF8Mv mp, int K) {
    const int lane = (int)threadIdx.x & 31, grow = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    if (grow >= mp.cumN[mp.count]) { COLI_PDL_WAIT(); return; }
    int pi = 0;
    while (pi + 1 < mp.count && grow >= mp.cumN[pi + 1]) ++pi;
    const int lrow = grow - mp.cumN[pi], k16 = K >> 4;
    const uint4 *wr = reinterpret_cast<const uint4 *>(mp.W[pi] + (size_t)lrow * K);
    /* the row's weights are constants: their loads before the wait (programmatic dependent launch), as theirs */
    uint4 w[6];
#pragma unroll
    for (int j = 0; j < 6; j++) w[j] = lane + 32 * j < k16 ? __ldg(wr + lane + 32 * j) : make_uint4(0u, 0u, 0u, 0u);
    COLI_PDL_WAIT();
    const uint4 *x4 = reinterpret_cast<const uint4 *>(mp.X[pi]);
    __half2 acc0 = __float2half2_rn(0.f), acc1 = __float2half2_rn(0.f);
#pragma unroll
    for (int j = 0; j < 6; j++) if (lane + 32 * j < k16) ccg_f8mv_acc(w[j], x4, lane + 32 * j, acc0, acc1);
    for (int i = lane + 192; i < k16; i += 32) ccg_f8mv_acc(__ldg(wr + i), x4, i, acc0, acc1);
    const float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
    float s = (f0.x + f0.y) + (f1.x + f1.y);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (lane == 0) mp.Y[pi][lrow] = s * *mp.sc[pi];
}
/* -1: not these tensors (other than fmt 8, inputs of other widths or not a multiple of 16): the caller's matmuls */
static int cc_ink2_f8mv(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo,
                        CcBuf *xh) {
    CcCtx *c = live();
    const float *hsrc = g_ink2_h_src;   /* the halves the join wrote count for this call alone */
    const void *hdst = g_ink2_h_dst;
    g_ink2_h_src = nullptr;
    if (!c || !t || n < 1 || n > 5 || !xh) return 0;
    CcF8Mv mp = {};
    CcF2H cv = {};
    int K = -1, nx = 0;
    const float *xs[5];
    mp.cumN[0] = 0;
    for (int i = 0; i < n; i++) {
        int f, I, O;
        const void *w;
        const float *sc;
        if (!t[i] || !coli_cuda_tensor_shape(t[i], &f, &I, &O) || f != 8 || !coli_cuda_tensor_dev(t[i], &w, &sc, nullptr) || !w || !sc ||
            (K >= 0 && I != K) || I % 16 || ((uintptr_t)w & 15))
            return -1;
        K = I;
        if (!x[i] || !y[i] || (xo[i] + (size_t)I) * 4 > x[i]->bytes || (yo[i] + (size_t)O) * 4 > y[i]->bytes || xo[i] % 4) return 0;
        mp.W[i] = (const unsigned char *)w; mp.sc[i] = sc; mp.Y[i] = fpw(y[i]) + yo[i];
        xs[i] = fp(x[i]) + xo[i];
        mp.cumN[i + 1] = mp.cumN[i] + O;
    }
    if (xh->bytes < (size_t)3 * K * 2) return 0;
    for (int i = 0; i < n; i++) {   /* each distinct input once to halves in xh */
        int j = 0;
        while (j < nx && cv.x[j] != xs[i]) j++;
        if (j == nx) {
            if (nx == 3) return -1;
            cv.x[nx] = xs[i]; cv.y[nx] = reinterpret_cast<__half2 *>(reinterpret_cast<char *>(fpw(xh)) + (size_t)nx * K * 2); nx++;
        }
        mp.X[i] = cv.y[j];
    }
    mp.count = n;
    /* the attention's output whose halves its join wrote (ink2_attn_ep): already in xh */
    const int ready = nx == 1 && hsrc && cv.x[0] == hsrc && (const void *)cv.y[0] == hdst;
    if (!ready) coli_launch(ccg_f2h2_k, dim3((unsigned)((K / 2 + 255) / 256), (unsigned)nx), 256, 0, c->stream, cv, K / 2);
    coli_launch(ccg_ink2_f8mv_k, dim3((unsigned)((mp.cumN[n] + 7) / 8)), 256, 0, c->stream, mp, K);
    return launched(c, "ink2 f8mv");
}
/* ink2_f8mm: a prompt chunk's rows through fp8 matrices of one scale each, as the reference engine's prefill
 * (gemm_fp8_tn): the rows quantized to e4m3 with one scale over all of them (k_fp8_absmax_f32, then
 * k_fp8_quant_f32_padded: amax / 448, the rows padded to 32 with zeros), then cuBLASLt's FP8 GEMM (W transposed,
 * fast accumulation, f32 out, the matrix's and the rows' scales by pointer), the library loaded at run time as theirs
 * (dlopen: no link dependency). A projection whose input is the one before's reuses its codes */
#ifdef CC_LT
__global__ static void __launch_bounds__(256) ccg_f8_absmax_k(const float *__restrict__ src, size_t n, float *__restrict__ amax) {
    COLI_PDL_WAIT();
    float mx = 0.f;
    const size_t n4 = n >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(src);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n4; i += (size_t)gridDim.x * 256) {
        const float4 v = s4[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float g = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])), fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
        atomicMax(reinterpret_cast<unsigned *>(amax), __float_as_uint(g));
    }
}
__global__ static void __launch_bounds__(256) ccg_f8_quant_k(const float *__restrict__ src, size_t nv, size_t np, float *__restrict__ amax,
                                                             float *__restrict__ xsc, unsigned char *__restrict__ dst) {
    COLI_PDL_WAIT();
    const float sc = fmaxf(*amax * (1.0f / 448.0f), 1e-12f), inv = 1.0f / sc;
    const size_t np4 = np >> 2, nv4 = nv >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(src);
    unsigned *d4 = reinterpret_cast<unsigned *>(dst);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < np4; i += (size_t)gridDim.x * 256) {
        if (i < nv4) {
            const float4 v = s4[i];
            const unsigned lo = (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
            const unsigned hi = (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
            d4[i] = lo | (hi << 16);
        } else d4[i] = 0u;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *xsc = sc;   /* the GEMM's scale of the rows */
}
static CcLtPlan g_f8p[128];   /* ink2_f8mm's plans (cc_lt_plan); cuBLASLt itself is cuda_lt.cuh's g_lt */
static int g_f8n;
/* the plan of W [N x K] (transposed) times M rows of K codes into f32 [M x N]: one a shape, as theirs (get_plan) */
static const CcLtPlan *cc_lt_plan(int M, int N, int K, const float *dummy_a, const float *dummy_b, size_t wsb, bool priming) {
    /* Startup must not consume one of the public chain's 128 shapes.
     * Otherwise the last shape in a long-lived server could fall back. */
    static CcLtPlan warm = {};
    CcLtPlan *p = nullptr;
    if (priming) {
        if (warm.M) return warm.ok && warm.M == M && warm.N == N && warm.K == K ? &warm : nullptr;
        p = &warm;
    } else {
        for (int i = 0; i < g_f8n; i++)
            if (g_f8p[i].M == M && g_f8p[i].N == N && g_f8p[i].K == K) return g_f8p[i].ok ? &g_f8p[i] : nullptr;
        if (g_f8n == 128) return nullptr;
        p = &g_f8p[g_f8n++];
    }
    *p = CcLtPlan{M, N, K, 0, nullptr, nullptr, nullptr, nullptr, {}};
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    const int8_t fast = 1;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t res = {};
    int found = 0;
    if (g_lt.md_create(&p->md, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof fast) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_a, sizeof dummy_a) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_b, sizeof dummy_b) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->la, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lb, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lc, CUDA_R_32F, (uint64_t)N, (uint64_t)M, N) != CUBLAS_STATUS_SUCCESS ||
        g_lt.pr_create(&pref) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    const int hs = g_lt.pr_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb) == CUBLAS_STATUS_SUCCESS &&
                   g_lt.heur(g_lt.lt, p->md, p->la, p->lb, p->lc, p->lc, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
    g_lt.pr_destroy(pref);
    if (!hs) return nullptr;
    p->algo = res.algo;
    p->ok = 1;
    return p;
}
#endif
/* n 0: load the library and nothing else (before any frame: its handle is not made inside a capture). scr: 256 bytes
 * then the rows' codes (32-padded rows x K); ws: cuBLASLt's workspace. -1: not taken (nothing launched) */
static int cc_ink2_f8mm_impl(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, int S, CcBuf *const *y,
                             const size_t *yo, CcBuf *scr, CcBuf *ws, bool priming) {
#ifdef CC_LT
    CcCtx *c = live();
    if (!c) return 0;
    if (!cc_lt_load()) return -1;
    if (n == 0) return 1;
    if (n < 0 || n > 5 || S < 1 || !scr || !ws) return -1;
    const int Mp = S <= 32 ? 32 : (S + 31) & ~31;
    const void *W[5];
    const float *wsc[5];
    const CcLtPlan *pl[5];
    float *amax = fpw(scr), *xsc = amax + 1;
    unsigned char *xq = reinterpret_cast<unsigned char *>(fpw(scr)) + 256;
    for (int i = 0; i < n; i++) {
        int f, I, O;
        if (!t[i] || !coli_cuda_tensor_shape(t[i], &f, &I, &O) || f != 8 || !coli_cuda_tensor_dev(t[i], &W[i], &wsc[i], nullptr) || !wsc[i] ||
            I % 16 || O % 16 || !x[i] || !y[i] || (xo[i] + (size_t)S * I) * 4 > x[i]->bytes || (yo[i] + (size_t)Mp * O) * 4 > y[i]->bytes ||
            ((uintptr_t)(fp(x[i]) + xo[i]) & 15) || 256 + (size_t)Mp * I > scr->bytes ||
            !(pl[i] = cc_lt_plan(Mp, O, I, wsc[i], xsc, ws->bytes, priming)))
            return -1;
    }
    const float one = 1.f, zero = 0.f;
    const float *last = nullptr;
    for (int i = 0; i < n; i++) {
        int f, I, O;
        coli_cuda_tensor_shape(t[i], &f, &I, &O);
        const float *xs = fp(x[i]) + xo[i];
        if (xs != last) {   /* the rows' codes and their scale (theirs: reuse_x for the projections of one input) */
            const size_t nv = (size_t)S * I, np = (size_t)Mp * I;
            const unsigned g1 = (unsigned)(nv / 4 + 255) / 256 < 512 ? (unsigned)((nv / 4 + 255) / 256) : 512u;
            const unsigned g2 = (unsigned)(np / 4 + 255) / 256 < 512 ? (unsigned)((np / 4 + 255) / 256) : 512u;
            if (cudaMemsetAsync(amax, 0, 4, c->stream) != cudaSuccess) return 0;
            coli_launch(ccg_f8_absmax_k, dim3(g1 ? g1 : 1), 256, 0, c->stream, xs, nv, amax);
            coli_launch(ccg_f8_quant_k, dim3(g2 ? g2 : 1), 256, 0, c->stream, xs, nv, np, amax, xsc, xq);
            last = xs;
        }
        const void *pa = wsc[i], *pb = xsc;
        float *yp = fpw(y[i]) + yo[i];
        if (g_lt.md_set(pl[i]->md, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof pa) != CUBLAS_STATUS_SUCCESS ||
            g_lt.md_set(pl[i]->md, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof pb) != CUBLAS_STATUS_SUCCESS ||
            g_lt.matmul(g_lt.lt, pl[i]->md, &one, W[i], pl[i]->la, xq, pl[i]->lb, &zero, yp, pl[i]->lc, yp, pl[i]->lc, &pl[i]->algo,
                        fpw(ws), ws->bytes, c->stream) != CUBLAS_STATUS_SUCCESS)
            return 0;
    }
    return launched(c, "ink2 f8mm");
#else
    (void)t; (void)n; (void)x; (void)xo; (void)S; (void)y; (void)yo; (void)scr; (void)ws; (void)priming;
    return -1;
#endif
}
static int cc_ink2_f8mm(ColiCudaTensor *const *t, int n, CcBuf *const *x, const size_t *xo, int S, CcBuf *const *y,
                        const size_t *yo, CcBuf *scr, CcBuf *ws) {
    return cc_ink2_f8mm_impl(t, n, x, xo, S, y, yo, scr, ws, false);
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
/* The first FP8 product loads the cuBLASLt kernels. Use a single small tile
 * of zero rows and the frame's buffers, without growing any prompt output. */
static int cc_ink2_prime_f8mm_(ColiCudaTensor *q, CcBuf *x, CcBuf *y, CcBuf *scr, CcBuf *ws) {
    constexpr int rows = 64;
    const size_t z[1] = {0};
    int fmt, I, O;
    if (!q || !x || !y || !scr || !ws || !coli_cuda_tensor_shape(q, &fmt, &I, &O) ||
        fmt != 8 || I != 2304 || O != 3072 || x->bytes < rows * 2304 * sizeof(float)) return -1;
    if (!cc_zero(x, 0, rows * 2304)) return 0;
    return cc_ink2_f8mm_impl(&q, 1, &x, z, rows, &y, z, scr, ws, true);
}
#endif
/* ink2_topk: the exact top CC_TOPK_K of n floats (a row of logits) as the reference engine's head gives its sampler its
 * candidates (k_ink_hs_threshold, k_ink_hs_cand, k_ink_hs_sort): the floats' order as unsigned keys, a histogram of the
 * top 12 bits and of the next 12 in the bin the K-th falls in, the floats at or past that threshold gathered, then sorted
 * in one block, the larger first, of two equal the lower index (the host's argmax's first). out: int n_out, int over
 * (more than CC_TOPK_CAP gathered: none written), then n_out (float value, int index) pairs. scr: 2 x 4096 counts, 4
 * ints, CC_TOPK_CAP keys; the counts zero before (cudaMemset at its allocation) and after (the sort clears them) */
#define CC_TOPK_K 128
#define CC_TOPK_CAP 4096
__device__ __forceinline__ unsigned ccg_fkey(float v) {
    if (v != v) return 0u;
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ static void __launch_bounds__(256) ccg_topk_hist_k(const float *__restrict__ x, long n, int *scr, int lvl) {
    COLI_PDL_WAIT();
    __shared__ int h[4096];
    for (int i = threadIdx.x; i < 4096; i += 256) h[i] = 0;
    __syncthreads();
    int *g = scr + lvl * 4096, *misc = scr + 8192;
    const unsigned hb = lvl ? (unsigned)misc[0] : 0u;
    for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long)gridDim.x * 256) {
        const unsigned k = ccg_fkey(x[i]);
        if (!lvl) atomicAdd(&h[k >> 20], 1);
        else if ((k >> 20) == hb) atomicAdd(&h[(k >> 8) & 4095u], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += 256) if (h[i]) atomicAdd(&g[i], h[i]);
}
/* the bin, from the top, where the count reaches the K-th (lvl 1: K less what the bins above level 0's held) */
__global__ static void __launch_bounds__(1024) ccg_topk_sel_k(int *scr, int lvl, long n) {
    COLI_PDL_WAIT();
    __shared__ int part[1024];
    const int t = (int)threadIdx.x, *g = scr + lvl * 4096;
    int *misc = scr + 8192;
    long want = lvl ? (long)CC_TOPK_K - misc[1] : (long)CC_TOPK_K;
    if (want > n) want = n;
    if (want < 1) want = 1;
    int s = 0;   /* thread t: bins 4095 - 4t .. 4092 - 4t, from the top */
    for (int j = 0; j < 4; j++) s += g[4095 - 4 * t - j];
    part[t] = s;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) { const int v = t >= o ? part[t - o] : 0; __syncthreads(); part[t] += v; __syncthreads(); }
    const int incl = part[t], excl = incl - s;
    if (excl < want && incl >= want) {
        int c = excl, b = 4095 - 4 * t;
        for (int j = 0; j < 4; j++, b--) { if (c + g[b] >= want) break; c += g[b]; }
        if (!lvl) { misc[0] = b; misc[1] = c; }
        else misc[2] = (int)(((unsigned)misc[0] << 20) | ((unsigned)b << 8));
    }
}
__global__ static void __launch_bounds__(256) ccg_topk_gather_k(const float *__restrict__ x, long n, int *scr) {
    COLI_PDL_WAIT();
    int *misc = scr + 8192;
    unsigned long long *keys = reinterpret_cast<unsigned long long *>(scr + 8192 + 4);
    const unsigned T = (unsigned)misc[2];
    for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long)gridDim.x * 256) {
        const unsigned k = ccg_fkey(x[i]);
        if (k < T) continue;
        const int at = atomicAdd(&misc[3], 1);
        if (at < CC_TOPK_CAP) keys[at] = ((unsigned long long)k << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)i);
    }
}
__global__ static void __launch_bounds__(1024) ccg_topk_sort_k(int *scr, int *out) {
    COLI_PDL_WAIT();
    __shared__ unsigned long long sk[CC_TOPK_CAP];
    int *misc = scr + 8192;
    const unsigned long long *keys = reinterpret_cast<const unsigned long long *>(scr + 8192 + 4);
    const int t = (int)threadIdx.x, cnt = misc[3], over = cnt > CC_TOPK_CAP, m = over ? 0 : cnt;
    int P = 1;
    while (P < m) P <<= 1;
    for (int i = t; i < P; i += 1024) sk[i] = i < m ? keys[i] : 0ull;
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1)   /* bitonic, the larger first */
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < P; i += 1024) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = sk[i], b = sk[l];
                    const bool desc = (i & k) == 0;
                    if (desc ? a < b : a > b) { sk[i] = b; sk[l] = a; }
                }
            }
            __syncthreads();
        }
    const int no = m < CC_TOPK_K ? m : CC_TOPK_K;
    for (int i = t; i < no; i += 1024) {
        const unsigned k = (unsigned)(sk[i] >> 32), u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
        out[2 + 2 * i] = (int)u;
        out[3 + 2 * i] = (int)(0xFFFFFFFFu - (unsigned)(sk[i] & 0xFFFFFFFFull));
    }
    if (t == 0) { out[0] = no; out[1] = over; }
    for (int i = t; i < 8192; i += 1024) scr[i] = 0;   /* the counts for the next row */
    __syncthreads();
    if (t < 4) misc[t] = 0;
}
static int cc_ink2_topk(CcBuf *x, long n, CcBuf *scr, CcBuf *out) {
    CcCtx *c = live();
    if (!c || !x || !scr || !out || n < 1 || (size_t)n * 4 > x->bytes ||
        scr->bytes < (size_t)(8192 + 4) * 4 + (size_t)CC_TOPK_CAP * 8 || out->bytes < (size_t)(2 + 2 * CC_TOPK_K) * 4) return 0;
    int *s = (int *)fpw(scr);
    const unsigned gb = (unsigned)(((n + 255) / 256) < 128 ? (n + 255) / 256 : 128);
    coli_launch(ccg_topk_hist_k, dim3(gb), 256, 0, c->stream, fp(x), n, s, 0);
    coli_launch(ccg_topk_sel_k, dim3(1), 1024, 0, c->stream, s, 0, n);
    coli_launch(ccg_topk_hist_k, dim3(gb), 256, 0, c->stream, fp(x), n, s, 1);
    coli_launch(ccg_topk_sel_k, dim3(1), 1024, 0, c->stream, s, 1, n);
    coli_launch(ccg_topk_gather_k, dim3(gb), 256, 0, c->stream, fp(x), n, s);
    coli_launch(ccg_topk_sort_k, dim3(1), 1024, 0, c->stream, s, (int *)fpw(out));
    return launched(c, "ink2 topk");
}
/* ink2_softcap: x[off..off+n) = tanh(x / cap) * cap in place (Inkling-2's logits, ink2_head_post's line) */
__global__ static void __launch_bounds__(256) ccg_ink2_softcap_k(float *x, long n, float cap) {
    COLI_PDL_WAIT();
    const long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}
static int cc_ink2_softcap(CcBuf *x, size_t off, long n, float cap) {
    CcCtx *c = live();
    if (!c || !x || n < 1 || !(cap > 0.f) || (off + (size_t)n) * 4 > x->bytes) return 0;
    coli_launch(ccg_ink2_softcap_k, dim3((unsigned)((n + 255) / 256)), 256, 0, c->stream, fpw(x) + off, n, cap);
    return launched(c, "ink2 softcap");
}
/* ink2_mix_pre: a loop step's two mixes with their norms into the gates' rows in one launch (ccg_ink2_mix_pre_k) */
static int cc_ink2_mix_pre(CcBuf *xa, CcBuf *ba, CcBuf *const *ya, int nqa, int qsa, const CcInk2Mix *pa, CcBuf *xb, CcBuf *bb,
                           CcBuf *const *yb, int nqb, int qsb, const CcInk2Mix *pb, CcBuf *prm, CcBuf *cat, float cat_eps) {
    CcCtx *c = live();
    if (!c || !pa || !pb || !xa || !xb || !prm || !ya || !yb || !cat) return 0;
    if (!cc_ink2_mix4_on() || nqa < 1 || nqa > 4 || nqb < 0 || nqb > nqa || qsa < 0 || qsb < 0 || pa->S != pb->S || pa->D != pb->D ||
        pa->S < 1 || pa->S > 65535 || pa->nb < 0 || pa->nb > 15 || pb->nb < 0 || pb->nb > 15 || (pa->nb > 0 && !ba) || (pb->nb > 0 && !bb) ||
        (size_t)nqa * pa->S * 2 * pa->D * 4 > cat->bytes || ((uintptr_t)fpw(cat) & 15)) return -1;
    const CcInk2Mix *ps[2] = {pa, pb};
    const int qss[2] = {qsa, qsb};
    for (int k = 0; k < 2; k++) {
        const CcInk2Mix *p = ps[k];
        if ((p->D | p->x_off | p->x_row | p->b_off | p->b_row | p->w_off | p->y_off | p->y_row | qss[k]) % 4) return -1;
    }
    CcMixPre a;
    memset(&a, 0, sizeof a);
    a.xa = fp(xa); a.ba = pa->nb > 0 ? fp(ba) : nullptr; a.xb = fp(xb); a.bb = pb->nb > 0 ? fp(bb) : nullptr;
    a.pa = *pa; a.pb = *pb; a.nqa = nqa; a.nqb = nqb;
    a.ya.cat = a.yb.cat = fpw(cat); a.ya.cat_eps = a.yb.cat_eps = cat_eps;
    a.ya.qs = qsa; a.yb.qs = qsb; a.ya.cat_half = 1; a.yb.cat_half = 0;
    for (int j = 0; j < nqa; j++) {
        if (!ya[j] || ya[j] == xa || ya[j] == ba || ((uintptr_t)fpw(ya[j]) & 15)) return 0;
        a.ya.y[j] = fpw(ya[j]);
    }
    for (int j = 0; j < nqb; j++) {
        if (!yb[j] || yb[j] == xb || yb[j] == bb || ((uintptr_t)fpw(yb[j]) & 15)) return 0;
        a.yb.y[j] = fpw(yb[j]);
    }
    coli_launch(ccg_ink2_mix_pre_k, dim3((unsigned)pa->S, (unsigned)nqa), 256, 0, c->stream, fp(prm), a);
    return launched(c, "ink2 mix pre");
}
/* ink2_mix_nw: ink2_mix_n's mixes, each output RMS-normalised with its weight (prm at nw_off[j], eps) where the mix was */
static int cc_ink2_mix_nw(CcBuf *x, CcBuf *blk, CcBuf *prm, CcBuf *const *y, int nq, int qs, const int *nw_off, float eps,
                          const CcInk2Mix *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || !nw_off || nq < 1 || nq > 4 || qs < 0 || p->S < 0 || p->D < 1 || p->nb < 0 || p->nb > 15 ||
        (p->nb > 0 && !blk)) return 0;
    CcMixY ys = {{nullptr, nullptr, nullptr, nullptr}, nullptr, qs, 0, 0, 0.f, 1, {0, 0, 0, 0}, eps};
    for (int j = 0; j < nq; j++) {
        if (!y[j] || y[j] == x || y[j] == blk || nw_off[j] < 0 || (size_t)(nw_off[j] + p->D) * 4 > prm->bytes) return 0;
        ys.y[j] = fpw(y[j]); ys.nw_off[j] = nw_off[j];
    }
    if (p->S == 0) return 1;
    if (cc_ink2_mix4_go(c, x, blk, prm, ys, p, nq)) return launched(c, "ink2 mix nw");
    dim3 g; cg_grid(p->S, &g);
    if (g.y > 1) return -1;
    g.z = (unsigned)nq;
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), ys, *p);
    return launched(c, "ink2 mix nw");
}
/* The loop's gates of a decode step (up to CC_CTRL_ROWS rows), G of them at once, as the reference engine's controllers
 * (k_ink_ctrl_3x_down, k_ink_ctrl_3x_apply) on the f32 matrices: gate c's concatenated norms (cat slot z0 + c, ink2_mix_n's)
 * down to its rank, a block a (rank row, gate), each thread 16 inputs a step into four sums, a warp's then the block's;
 * then its forget and gain rows, 16 lanes an output, a lane four of the 64 ranks, and out = (1 - tanh(forget)) cur +
 * tanh(gain) msg. Our gates ran two norms, three matrix products and the blend apiece. */
#define CC_CTRL_ROWS 8
/* F8: the matrices in fp8 as the reference engine's controllers (fmt 8 tensors, e4m3 bytes b*, their scale s*[0]: one a
 * matrix, forget's and gain's the same) */
typedef struct { const float *wd[4], *wf[4], *wg[4]; const float *cur[4], *msg[4]; float *out[4];
                 const unsigned char *bd[4], *bf[4], *bg[4]; const float *sd[4], *sf[4], *sg[4]; } CcCtrl;
__device__ __forceinline__ float ccg_e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
    return (b & 0x80u) ? -v : v;
}
/* two e4m3 bytes (the low one x) to half2: sm_89's cvt.rn.f16x2.e4m3x2, as the reference engine's fp8x2_to_h2; elsewhere
 * the bytes one at a time (every e4m3 value is a float16's: the same halves) */
__device__ __forceinline__ __half2 ccg_e4m3x2_h2(unsigned p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    unsigned r;
    const unsigned short s = (unsigned short)p;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(s));
    return *reinterpret_cast<const __half2 *>(&r);
#else
    return __floats2half2_rn(ccg_e4m3(p & 255u), ccg_e4m3((p >> 8) & 255u));
#endif
}
__device__ __forceinline__ float4 ccg_e4m3x4(unsigned w, float s) {
    return make_float4(ccg_e4m3(w & 255u) * s, ccg_e4m3((w >> 8) & 255u) * s, ccg_e4m3((w >> 16) & 255u) * s, ccg_e4m3(w >> 24) * s);
}
template <bool F8>
__global__ static void __launch_bounds__(256) ccg_ink2_ctrl_down_k(CcCtrl k, const float *__restrict__ cat, int z0,
                                                                   float *__restrict__ gate, int M, int D, int R) {
    COLI_PDL_WAIT();
    const int r = (int)blockIdx.x, c = (int)blockIdx.y, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int D2 = 2 * D, D2_16 = D2 / 16;
    const float4 *wr = F8 ? nullptr : reinterpret_cast<const float4 *>(k.wd[c] + (long)r * D2);
    const uint4 *br = F8 ? reinterpret_cast<const uint4 *>(k.bd[c] + (long)r * D2) : nullptr;
    const float *srow = F8 ? k.sd[c] : nullptr;
    const float *ct = cat + (long)(z0 + c) * M * D2;
    float acc[CC_CTRL_ROWS][4];
#pragma unroll
    for (int m = 0; m < CC_CTRL_ROWS; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
    if (F8) {   /* the reference engine's k_ink_ctrl_3x_down_fp8: half2 sums in two accumulators, the scale at the end */
        __half2 a0[CC_CTRL_ROWS], a1[CC_CTRL_ROWS];
#pragma unroll
        for (int m = 0; m < CC_CTRL_ROWS; m++) { a0[m] = __float2half2_rn(0.f); a1[m] = __float2half2_rn(0.f); }
        for (int i = tid; i < D2_16; i += 256) {
            const uint4 b = br[i];
            __half2 w[8];
            const unsigned ws[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 4; j++) { w[2 * j] = ccg_e4m3x2_h2(ws[j] & 0xFFFFu); w[2 * j + 1] = ccg_e4m3x2_h2(ws[j] >> 16); }
#pragma unroll
            for (int m = 0; m < CC_CTRL_ROWS; m++) {
                if (m < M) {
                    const float4 *xp = reinterpret_cast<const float4 *>(ct + (long)m * D2 + i * 16);
                    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    a0[m] = __hfma2(w[0], __floats2half2_rn(x0.x, x0.y), a0[m]); a1[m] = __hfma2(w[1], __floats2half2_rn(x0.z, x0.w), a1[m]);
                    a0[m] = __hfma2(w[2], __floats2half2_rn(x1.x, x1.y), a0[m]); a1[m] = __hfma2(w[3], __floats2half2_rn(x1.z, x1.w), a1[m]);
                    a0[m] = __hfma2(w[4], __floats2half2_rn(x2.x, x2.y), a0[m]); a1[m] = __hfma2(w[5], __floats2half2_rn(x2.z, x2.w), a1[m]);
                    a0[m] = __hfma2(w[6], __floats2half2_rn(x3.x, x3.y), a0[m]); a1[m] = __hfma2(w[7], __floats2half2_rn(x3.z, x3.w), a1[m]);
                }
            }
        }
        __shared__ float s_w8[CC_CTRL_ROWS][8];
#pragma unroll
        for (int m = 0; m < CC_CTRL_ROWS; m++) {
            if (m < M) {
                const float2 f0 = __half22float2(a0[m]), f1 = __half22float2(a1[m]);
                const float sm = cc_wsum((f0.x + f0.y) + (f1.x + f1.y));
                if (lane == 0) s_w8[m][warp] = sm;
            }
        }
        __syncthreads();
        if (tid < M) {
            const float sm = s_w8[tid][0] + s_w8[tid][1] + s_w8[tid][2] + s_w8[tid][3] + s_w8[tid][4] + s_w8[tid][5] + s_w8[tid][6] + s_w8[tid][7];
            gate[((long)c * M + tid) * R + r] = sm * srow[0];
        }
        return;
    }
    for (int i = tid; i < D2_16; i += 256) {
        const float4 w0 = wr[4 * i], w1 = wr[4 * i + 1], w2 = wr[4 * i + 2], w3 = wr[4 * i + 3];
#pragma unroll
        for (int m = 0; m < CC_CTRL_ROWS; m++) {
            if (m < M) {
                const float4 *xp = reinterpret_cast<const float4 *>(ct + (long)m * D2 + i * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                acc[m][0] = fmaf(w0.x, x0.x, acc[m][0]); acc[m][1] = fmaf(w0.y, x0.y, acc[m][1]);
                acc[m][2] = fmaf(w0.z, x0.z, acc[m][2]); acc[m][3] = fmaf(w0.w, x0.w, acc[m][3]);
                acc[m][0] = fmaf(w1.x, x1.x, acc[m][0]); acc[m][1] = fmaf(w1.y, x1.y, acc[m][1]);
                acc[m][2] = fmaf(w1.z, x1.z, acc[m][2]); acc[m][3] = fmaf(w1.w, x1.w, acc[m][3]);
                acc[m][0] = fmaf(w2.x, x2.x, acc[m][0]); acc[m][1] = fmaf(w2.y, x2.y, acc[m][1]);
                acc[m][2] = fmaf(w2.z, x2.z, acc[m][2]); acc[m][3] = fmaf(w2.w, x2.w, acc[m][3]);
                acc[m][0] = fmaf(w3.x, x3.x, acc[m][0]); acc[m][1] = fmaf(w3.y, x3.y, acc[m][1]);
                acc[m][2] = fmaf(w3.z, x3.z, acc[m][2]); acc[m][3] = fmaf(w3.w, x3.w, acc[m][3]);
            }
        }
    }
    __shared__ float s_wr[CC_CTRL_ROWS][8];
#pragma unroll
    for (int m = 0; m < CC_CTRL_ROWS; m++) {
        if (m < M) {
            const float sm = cc_wsum((acc[m][0] + acc[m][1]) + (acc[m][2] + acc[m][3]));
            if (lane == 0) s_wr[m][warp] = sm;
        }
    }
    __syncthreads();
    if (tid < M) {
        const float sm = s_wr[tid][0] + s_wr[tid][1] + s_wr[tid][2] + s_wr[tid][3] + s_wr[tid][4] + s_wr[tid][5] + s_wr[tid][6] + s_wr[tid][7];
        gate[((long)c * M + tid) * R + r] = sm;
    }
}
template <bool F8>
__global__ static void __launch_bounds__(256) ccg_ink2_ctrl_apply_k(CcCtrl k, const float *__restrict__ gate, int M, int D) {
    COLI_PDL_WAIT();
    const int c = (int)blockIdx.y, tid = (int)threadIdx.x;
    __shared__ float s_gate[CC_CTRL_ROWS][64];
    const float *gp = gate + (long)c * M * 64;
    for (int i = tid; i < M * 64; i += 256) s_gate[i >> 6][i & 63] = gp[i];
    __syncthreads();
    const int sub = tid >> 4, lg = tid & 15, d = (int)blockIdx.x * 16 + sub;
    if (d >= D) return;
    /* F8: the reference engine's k_ink_ctrl_3x_apply_fp8, the dots of the bytes' values and the scale inside tanh */
    float4 g4, f4;
    float wsc = 1.f;
    if (F8) {   /* the reference engine's: the bytes to half2, then to floats */
        const unsigned wg = reinterpret_cast<const unsigned *>(k.bg[c] + (long)d * 64)[lg];
        const unsigned wf = reinterpret_cast<const unsigned *>(k.bf[c] + (long)d * 64)[lg];
        const float2 g0 = __half22float2(ccg_e4m3x2_h2(wg & 0xFFFFu)), g1 = __half22float2(ccg_e4m3x2_h2(wg >> 16));
        const float2 f0 = __half22float2(ccg_e4m3x2_h2(wf & 0xFFFFu)), f1 = __half22float2(ccg_e4m3x2_h2(wf >> 16));
        g4 = make_float4(g0.x, g0.y, g1.x, g1.y);
        f4 = make_float4(f0.x, f0.y, f1.x, f1.y);
        wsc = k.sg[c][0];
    } else {
        g4 = reinterpret_cast<const float4 *>(k.wg[c] + (long)d * 64)[lg];
        f4 = reinterpret_cast<const float4 *>(k.wf[c] + (long)d * 64)[lg];
    }
    for (int m = 0; m < M; m++) {
        const float4 gv = reinterpret_cast<const float4 *>(s_gate[m])[lg];
        float ag = g4.x * gv.x + g4.y * gv.y + g4.z * gv.z + g4.w * gv.w;
        float af = f4.x * gv.x + f4.y * gv.y + f4.z * gv.z + f4.w * gv.w;
#pragma unroll
        for (int o = 8; o >= 1; o >>= 1) { ag += cc_shfl_xor(ag, o); af += cc_shfl_xor(af, o); }
        if (lg == 0) {
            const long idx = (long)m * D + d;
            k.out[c][idx] = F8 ? (1.f - tanhf(af * wsc)) * k.cur[c][idx] + tanhf(ag * wsc) * k.msg[c][idx]
                               : (1.f - tanhf(af)) * k.cur[c][idx] + tanhf(ag) * k.msg[c][idx];
        }
    }
}
/* ink2_post's kernel: a block of 128 (a lane a dim) a head: q's H, K's KV, V's KV, r's H (the reference engine's 64
 * blocks of k_ink_post_qkv_fused for 24 + 8 + 8 + 24 heads) */
__device__ __forceinline__ float ccg_bsum128(float v, float *sh) {
    v = cc_wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return (sh[0] + sh[1]) + (sh[2] + sh[3]);
}
__global__ static void __launch_bounds__(128) ccg_ink2_post_k(float *q, float *r, float *kvs, const float *dyn, const float *prm,
                                                               float *rings, CcInk2Post p) {
    COLI_PDL_WAIT();
    __shared__ float sh[4];
    const int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (blk < p.H) {
        float *qp = q + (long)blk * p.hd;
        const float val = qp[tid] * prm[p.qw_off + blk * p.hd + tid];
        const float ss = ccg_bsum128(val * val, sh);
        qp[tid] = val * fminf(1.f, p.qk_clip / (sqrtf(ss) + 1e-6f));
    } else if (blk < p.H + 2 * p.KV) {
        const int isv = blk >= p.H + p.KV, kh = blk - p.H - (isv ? p.KV : 0), C = p.KV * p.hd, c = kh * p.hd + tid, nh = p.K - 1;
        float *x = kvs + (isv ? p.vs : 0) + c;
        float *ring = rings + (isv ? p.ring_v : p.ring_k) + (long)c * nh;
        float hist[8];
#pragma unroll
        for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[k] : 0.f;
        const float cur = *x;
        float val;
        if (p.local) {
            const float *wc = prm + (isv ? p.cw_v : p.cw_k) + (long)c * p.K;
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) if (k < nh) acc += wc[k] * hist[k];
            acc += wc[p.K - 1] * cur;
            val = (acc + cur) / p.fc;
        } else {
            const float *st = prm + (isv ? p.cw_v : p.cw_k), *dw = dyn + (isv ? p.dv : p.dk) + kh * p.K;
            float acc = cur * (st[c] + dw[0]);
#pragma unroll
            for (int lag = 1; lag < 9; lag++) if (lag < p.K) acc += hist[nh - lag] * (st[(long)lag * C + c] + dw[lag]);
            val = (acc + cur) / p.fc;
        }
#pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k < nh) ring[k] = hist[k];
        const float ss = ccg_bsum128(val * val, sh);
        *x = isv ? val * rsqrtf(ss / (float)p.hd + p.eps) : val * fminf(1.f, p.qk_clip / (sqrtf(ss) + 1e-6f));
    } else {
        const int h = blk - p.H - 2 * p.KV;
        float *rp = r + (long)h * p.dr;
        const float val = tid < p.dr ? rp[tid] * prm[p.rw_off + h * p.dr + tid] : 0.f;
        const float ss = ccg_bsum128(val * val, sh);
        if (tid < p.dr) rp[tid] = val * fminf(1.f, p.rel_clip / (sqrtf(ss) + 1e-6f));
    }
}
static int cc_ink2_post(CcBuf *q, CcBuf *r, CcBuf *kvs, CcBuf *dyn, CcBuf *prm, CcBuf *rings, const CcInk2Post *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !r || !kvs || !prm || !rings || (!p->local && !dyn)) return 0;
    if (p->hd != 128 || p->dr < 1 || p->dr > 128 || p->K < 1 || p->K > 9 || p->H < 1 || p->KV < 1) return -1;
    coli_launch(ccg_ink2_post_k, dim3((unsigned)(2 * p->H + 2 * p->KV)), 128, 0, c->stream, fpw(q), fpw(r), fpw(kvs),
                p->local ? nullptr : fp(dyn), fp(prm), fpw(rings), *p);
    return launched(c, "ink2 post");
}
/* t: G gates' [down (2 D -> R), forget (R -> D), gain (R -> D)] f32 matrices; gate: G S R floats of scratch.
 * 1 done, 0 failed, -1 not taken (more than CC_CTRL_ROWS rows, a rank other than 64, D not a multiple of 16) */
static int cc_ink2_ctrl(ColiCudaTensor *const *t, int G, CcBuf *cat, int z0, CcBuf *gate, CcBuf *const *cur, CcBuf *const *msg,
                        CcBuf *const *out, int S, int D) {
    CcCtx *c = live();
    if (!c || !t || !cat || !gate || !cur || !msg || !out || G < 1 || G > 4 || z0 < 0 || S < 1) return 0;
    if (S > CC_CTRL_ROWS || D % 16) return -1;
    CcCtrl k = {};
    int R = 0, f8 = -1;
    for (int g = 0; g < G; g++) {
        int f[3], I[3], O[3];
        const void *w[3];
        const float *sc[3];
        for (int j = 0; j < 3; j++)
            if (!t[3 * g + j] || !coli_cuda_tensor_shape(t[3 * g + j], &f[j], &I[j], &O[j]) || (f[j] != 0 && f[j] != 8) ||
                !coli_cuda_tensor_dev(t[3 * g + j], &w[j], &sc[j], nullptr) || !w[j] || (f[j] == 8 && !sc[j])) return -1;
        if (I[0] != 2 * D || O[0] != 64 || I[1] != 64 || O[1] != D || I[2] != 64 || O[2] != D) return -1;
        if (f[1] != f[0] || f[2] != f[0] || (f8 >= 0 && f8 != (f[0] == 8))) return -1;
        f8 = f[0] == 8;
        R = O[0];
        if (!cur[g] || !msg[g] || !out[g]) return 0;
        if (f8) {
            k.bd[g] = (const unsigned char *)w[0]; k.bf[g] = (const unsigned char *)w[1]; k.bg[g] = (const unsigned char *)w[2];
            k.sd[g] = sc[0]; k.sf[g] = sc[1]; k.sg[g] = sc[2];
        } else { k.wd[g] = (const float *)w[0]; k.wf[g] = (const float *)w[1]; k.wg[g] = (const float *)w[2]; }
        k.cur[g] = fp(cur[g]); k.msg[g] = fp(msg[g]); k.out[g] = fpw(out[g]);
    }
    if ((size_t)(z0 + G) * S * 2 * D * 4 > cat->bytes || (size_t)G * S * R * 4 > gate->bytes) return 0;
    if (f8) {
        coli_launch(ccg_ink2_ctrl_down_k<true>, dim3((unsigned)R, (unsigned)G), 256, 0, c->stream, k, fp(cat), z0, fpw(gate), S, D, R);
        coli_launch(ccg_ink2_ctrl_apply_k<true>, dim3((unsigned)(D / 16), (unsigned)G), 256, 0, c->stream, k, fp(gate), S, D);
    } else {
        coli_launch(ccg_ink2_ctrl_down_k<false>, dim3((unsigned)R, (unsigned)G), 256, 0, c->stream, k, fp(cat), z0, fpw(gate), S, D, R);
        coli_launch(ccg_ink2_ctrl_apply_k<false>, dim3((unsigned)(D / 16), (unsigned)G), 256, 0, c->stream, k, fp(gate), S, D);
    }
    return launched(c, "ink2 loop gates");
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
    CcMixY ys = {}; ys.y[0] = fpw(y);
    coli_launch(ccg_ink2_mix_k, g, 256, 0, c->stream, fp(x), p->nb > 0 ? fp(blk) : nullptr, fp(prm), ys, *p);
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
