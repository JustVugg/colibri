/* cuda_glm53c.cuh -- GLM-5.3 Flash's layer ops on the CUDA chain, included by cuda_chain.cu (its
 * CcCtx, live(), fp(), fpw(), launched()) after cuda_dsv4c.cuh (ccd_sig). The CUDA twins of the
 * Vulkan chain's shaders/chain_kda.comp (and chain_kda_rows.spv), the same arithmetic in the same
 * order, so delta_attention.h's coli_kda_step holds them within the bounds tests/test_vk_chain.c
 * holds the shaders to:
 *   cc_kda_conv  the short convolution: a thread a channel, the rows in order, the window
 *                ([C][K], oldest first) carried across calls;
 *   cc_kda_rec   the recurrence and the output norm: a block a head, a thread a column of the
 *                state in registers (KD 16, 32, 64 or 128, VD <= 128); from CC_KDA_ROWS rows a block
 *                of rows at a time with every value the row by row kernel makes;
 * and of chain_mla.comp and chain_dsa.comp's k-pooling (with chain_hgemv.comp on float rows):
 *   cc_mla_core  the attention core over the latent and rope caches, a block a (head, row), the
 *                softmax online over tiles of 64 positions, a causal range or a row's list;
 *   cc_mla_rope, cc_mla_lnorm  RoPE and LayerNorm over segments of rows;
 *   cc_mla_hgemv the per-head block matmuls of a float matrix, rows (with a sigmoid gate) or
 *                transposed;
 *   cc_dsa_pool_keys, cc_dsa_pool_select  the k-pooled indexer: each complete pool's key as the
 *                per-channel softmax mixture of its members', then each row's top pools in rank
 *                order (the scores on a grid first from CC_DSA_GRID pools, the same bits). */
#ifndef CUDA_GLM53C_CUH
#define CUDA_GLM53C_CUH

/* ---- KDA ------------------------------------------------------------------------------ */
/* products and sums nvcc never contracts into an FMA: the row and the rows kernels (and the
 * shader) round the same steps, so the two kernels give the same bits */
#define CG_MUL(a, b) __fmul_rn((a), (b))
#define CG_ADD(a, b) __fadd_rn((a), (b))
#define CG_SUB(a, b) __fsub_rn((a), (b))
__global__ void __launch_bounds__(128) ccg_kda_conv_k(const float *in, const float *w, float *win, float *out, CcKdaConv p) {
    COLI_PDL_WAIT();
    const int c = (int)(blockIdx.x * 128u + threadIdx.x);
    if (c >= p.C) return;
    const int part = c / p.P, j = c - part * p.P;
    float hist[8];
    const int wb = p.win_off + c * p.K, tb = p.w_off + c * p.K;
    #pragma unroll
    for (int k = 0; k < 8; k++) hist[k] = k < p.K ? win[wb + k] : 0.f;
    for (int s = 0; s < p.S; s++) {
        #pragma unroll
        for (int k = 0; k < 7; k++) if (k + 1 < p.K) hist[k] = hist[k + 1];
        const float cur = in[p.in_off + part * p.in_part + s * p.in_row + j];
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k == p.K - 1) hist[k] = cur;
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) if (k < p.K) sum = CG_ADD(sum, CG_MUL(w[tb + k], hist[k]));
        out[p.out_off + s * p.out_row + c] = sum / (1.f + expf(-sum));
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) if (k < p.K) win[wb + k] = hist[k];
}

/* chain_kda.comp's rec(): a row at a time */
template <int KD>
__global__ void __launch_bounds__(128) ccg_kda_rec_k(const float *m, const float *fr, const float *br, const float *gr,
                                                     const float *w, float *st, float *o, CcKdaRec p, int flags) {
    COLI_PDL_WAIT();
    __shared__ float sq[KD], sk[KD], al[KD], ov[128], scal[2];
    const int h = blockIdx.x, v = threadIdx.x, Pw = p.P;
    const bool own = v < p.VD;
    float col[KD];
    const int sb = p.st_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * p.VD + v] : 0.f;
    const float ea = (flags & 1) ? w[p.prm_off + h] : expf(w[p.prm_off + h]);
    const float nw = own ? w[p.prm_off + p.H + Pw + v] : 0.f;
    const float rkd = 1.f / sqrtf((float)KD);
    for (int s = 0; s < p.S; s++) {
        const int mb = p.m_off + s * p.m_row;
        for (int k = v; k < KD; k += 128) {
            sq[k] = m[mb + h * KD + k];
            sk[k] = m[mb + Pw + h * KD + k];
            const float f = fr[p.f_off + s * p.f_row + h * KD + k] + w[p.prm_off + p.H + h * KD + k];
            al[k] = expf(p.lb * ccd_sig(ea * f));
        }
        __syncthreads();
        if (v == 0) {   /* the l2 sums, in order */
            if (flags & 2) {
                float qs = 0.f, ks = 0.f;
                for (int k = 0; k < KD; k++) { qs = CG_ADD(qs, CG_MUL(sq[k], sq[k])); ks = CG_ADD(ks, CG_MUL(sk[k], sk[k])); }
                scal[0] = 1.f / sqrtf(qs + p.neps);
                scal[1] = 1.f / sqrtf(ks + p.neps);
            } else {
                float qs = p.neps, ks = p.neps;
                for (int k = 0; k < KD; k++) { qs = CG_ADD(qs, CG_MUL(sq[k], sq[k])); ks = CG_ADD(ks, CG_MUL(sk[k], sk[k])); }
                scal[0] = rkd / sqrtf(qs);
                scal[1] = 1.f / sqrtf(ks);
            }
        }
        __syncthreads();
        const float qn = scal[0], kn = scal[1];
        const float beta = ccd_sig(br[p.b_off + s * p.b_row + h]);
        const float val = own ? m[mb + 2 * Pw + h * p.VD + v] : 0.f;
        float mem = 0.f, res = 0.f;
        if (flags & 2) {
            for (int k = v; k < KD; k += 128) { sq[k] = CG_MUL(CG_MUL(sq[k], qn), rkd); sk[k] = CG_MUL(sk[k], kn); }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] = CG_MUL(col[k], al[k]); mem = CG_ADD(mem, CG_MUL(sk[k], col[k])); }
            const float vt = CG_MUL(CG_SUB(val, mem), beta);
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] = CG_ADD(col[k], CG_MUL(sk[k], vt)); res = CG_ADD(res, CG_MUL(sq[k], col[k])); }
        } else {
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] = CG_MUL(col[k], al[k]); mem = CG_ADD(mem, CG_MUL(CG_MUL(sk[k], kn), col[k])); }
            #pragma unroll
            for (int k = 0; k < KD; k++) {
                col[k] = CG_ADD(col[k], CG_MUL(CG_MUL(CG_MUL(sk[k], kn), CG_SUB(val, mem)), beta));
                res = CG_ADD(res, CG_MUL(CG_MUL(sq[k], qn), col[k]));
            }
        }
        ov[v] = own ? res : 0.f;
        __syncthreads();
        if (v == 0) {
            float sum = 0.f;
            for (int d = 0; d < p.VD; d++) sum = CG_ADD(sum, CG_MUL(ov[d], ov[d]));
            scal[0] = 1.f / sqrtf(CG_ADD(sum / (float)p.VD, p.eps));
        }
        __syncthreads();
        if (own) o[p.y_off + s * p.y_row + h * p.VD + v] = res * scal[0] * nw * ccd_sig(gr[p.g_off + s * p.g_row + h * p.VD + v]);
        __syncthreads();
    }
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * p.VD + v] = col[k];
    }
}

/* chain_kda.comp's rec_rows(): R rows a block, every value as the row kernel makes it */
#define CC_KDA_R 8
template <int KD>
__global__ void __launch_bounds__(128) ccg_kda_rows_k(const float *m, const float *fr, const float *br, const float *gr,
                                                      const float *w, float *st, float *o, CcKdaRec p, int flags) {
    COLI_PDL_WAIT();
    __shared__ float bq[CC_KDA_R * KD], bk[CC_KDA_R * KD], ba[CC_KDA_R * KD], bv[CC_KDA_R * 128], bo[CC_KDA_R * 128];
    __shared__ float bqn[CC_KDA_R], bkn[CC_KDA_R], bbeta[CC_KDA_R], bon[CC_KDA_R];
    const int h = blockIdx.x, v = threadIdx.x, Pw = p.P;
    const bool own = v < p.VD;
    float col[KD];
    const int sb = p.st_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * p.VD + v] : 0.f;
    const float ea = (flags & 1) ? w[p.prm_off + h] : expf(w[p.prm_off + h]);
    const float rkd = 1.f / sqrtf((float)KD);
    for (int s0 = 0; s0 < p.S; s0 += CC_KDA_R) {
        const int nr = p.S - s0 < CC_KDA_R ? p.S - s0 : CC_KDA_R;
        for (int i = v; i < nr * KD; i += 128) {
            const int r = i / KD, k = i - r * KD, mb = p.m_off + (s0 + r) * p.m_row;
            bq[i] = m[mb + h * KD + k];
            bk[i] = m[mb + Pw + h * KD + k];
            const float f = fr[p.f_off + (s0 + r) * p.f_row + h * KD + k] + w[p.prm_off + p.H + h * KD + k];
            ba[i] = expf(p.lb * ccd_sig(ea * f));
        }
        for (int i = v; i < nr * 128; i += 128) {
            const int r = i >> 7, d = i & 127;
            bv[i] = d < p.VD ? m[p.m_off + (s0 + r) * p.m_row + 2 * Pw + h * p.VD + d] : 0.f;
        }
        __syncthreads();
        if (v < nr) {   /* row v's l2 sums, in order */
            const int r = v;
            if (flags & 2) {
                float qs = 0.f, ks = 0.f;
                for (int k = 0; k < KD; k++) { qs = CG_ADD(qs, CG_MUL(bq[r * KD + k], bq[r * KD + k])); ks = CG_ADD(ks, CG_MUL(bk[r * KD + k], bk[r * KD + k])); }
                bqn[r] = 1.f / sqrtf(qs + p.neps);
                bkn[r] = 1.f / sqrtf(ks + p.neps);
            } else {
                float qs = p.neps, ks = p.neps;
                for (int k = 0; k < KD; k++) { qs = CG_ADD(qs, CG_MUL(bq[r * KD + k], bq[r * KD + k])); ks = CG_ADD(ks, CG_MUL(bk[r * KD + k], bk[r * KD + k])); }
                bqn[r] = rkd / sqrtf(qs);
                bkn[r] = 1.f / sqrtf(ks);
            }
            bbeta[r] = ccd_sig(br[p.b_off + (s0 + r) * p.b_row + h]);
        }
        __syncthreads();
        if (flags & 2) {
            for (int i = v; i < nr * KD; i += 128) { const int r = i / KD; bq[i] = CG_MUL(CG_MUL(bq[i], bqn[r]), rkd); bk[i] = CG_MUL(bk[i], bkn[r]); }
            __syncthreads();
        }
        for (int r = 0; r < nr; r++) {   /* the rows in order, each column in its own registers */
            const float qn = bqn[r], kn = bkn[r], beta = bbeta[r];
            const float val = own ? bv[r * 128 + v] : 0.f;
            float mem = 0.f, res = 0.f;
            if (flags & 2) {
                #pragma unroll
                for (int k = 0; k < KD; k++) { col[k] = CG_MUL(col[k], ba[r * KD + k]); mem = CG_ADD(mem, CG_MUL(bk[r * KD + k], col[k])); }
                const float vt = CG_MUL(CG_SUB(val, mem), beta);
                #pragma unroll
                for (int k = 0; k < KD; k++) { col[k] = CG_ADD(col[k], CG_MUL(bk[r * KD + k], vt)); res = CG_ADD(res, CG_MUL(bq[r * KD + k], col[k])); }
            } else {
                #pragma unroll
                for (int k = 0; k < KD; k++) { col[k] = CG_MUL(col[k], ba[r * KD + k]); mem = CG_ADD(mem, CG_MUL(CG_MUL(bk[r * KD + k], kn), col[k])); }
                #pragma unroll
                for (int k = 0; k < KD; k++) {
                    col[k] = CG_ADD(col[k], CG_MUL(CG_MUL(CG_MUL(bk[r * KD + k], kn), CG_SUB(val, mem)), beta));
                    res = CG_ADD(res, CG_MUL(CG_MUL(bq[r * KD + k], qn), col[k]));
                }
            }
            bo[r * 128 + v] = own ? res : 0.f;
        }
        __syncthreads();
        if (v < nr) {   /* row v's output norm, its sum in order */
            float sum = 0.f;
            for (int d = 0; d < p.VD; d++) sum = CG_ADD(sum, CG_MUL(bo[v * 128 + d], bo[v * 128 + d]));
            bon[v] = 1.f / sqrtf(CG_ADD(sum / (float)p.VD, p.eps));
        }
        __syncthreads();
        for (int i = v; i < nr * 128; i += 128) {
            const int r = i >> 7, d = i & 127, s = s0 + r;
            if (d < p.VD)
                o[p.y_off + s * p.y_row + h * p.VD + d] = bo[i] * bon[r] * w[p.prm_off + p.H + Pw + d] * ccd_sig(gr[p.g_off + s * p.g_row + h * p.VD + d]);
        }
        __syncthreads();
    }
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * p.VD + v] = col[k];
    }
}

static int cc_kda_conv(CcBuf *in, CcBuf *w, CcBuf *win, CcBuf *out, const CcKdaConv *p) {
    CcCtx *c = live();
    if (!c || !p || !in || !w || !win || !out || p->S < 1 || p->C < 1 || p->K < 1 || p->K > 8 || p->P < 1) return 0;
    coli_launch(ccg_kda_conv_k, dim3((unsigned)((p->C + 127) / 128)), 128, 0, c->stream, fp(in), fp(w), fpw(win), fpw(out), *p);
    return launched(c, "kda conv");
}
/* the rows kernel from CC_KDA_ROWS rows (COLI_CUDA_KDA_ROWS=0: the row by row kernel) */
static int cc_kda_rows_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_KDA_ROWS"); on = !(e && *e == '0'); }
    return on;
}
static int cc_kda_rec(int KD, CcBuf *m, CcBuf *f, CcBuf *b, CcBuf *g, CcBuf *prm, CcBuf *st, CcBuf *y, const CcKdaRec *p, int flags) {
    CcCtx *c = live();
    if (!c || !p || !m || !f || !b || !g || !prm || !st || !y || p->S < 1 || p->H < 1 || p->VD < 1 || p->VD > 128 ||
        (KD != 16 && KD != 32 && KD != 64 && KD != 128)) return 0;
    const int rows = p->S >= CC_KDA_ROWS && cc_kda_rows_on();
    const dim3 grid((unsigned)p->H);
#define CG_KDA(KD_) if (KD == KD_) { \
        if (rows) coli_launch(ccg_kda_rows_k<KD_>, grid, 128, 0, c->stream, fp(m), fp(f), fp(b), fp(g), fp(prm), fpw(st), fpw(y), *p, flags); \
        else coli_launch(ccg_kda_rec_k<KD_>, grid, 128, 0, c->stream, fp(m), fp(f), fp(b), fp(g), fp(prm), fpw(st), fpw(y), *p, flags); }
    CG_KDA(128) CG_KDA(64) CG_KDA(32) CG_KDA(16)
#undef CG_KDA
    return launched(c, "kda rec");
}
/* ---- MLA (chain_mla.comp, chain_hgemv.comp's float rows) --------------------------------- */
static int g_cc_mla16;   /* mla_lat16: the caches cc_mla_core reads in float16 */
__device__ __forceinline__ float cg_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += cc_shfl_xor(v, o);   /* cuda_chain.cu's: HIP has no __shfl_xor_sync */
    return v;
}
/* mode 0, the core: a block a (head, row), the softmax online over tiles of 64 positions; LT the latent and rope
 * caches' element (float16: mla_lat16, offsets in halves) */
__device__ __forceinline__ float ccg_mla_ld(const float *p) { return *p; }
__device__ __forceinline__ float ccg_mla_ld(const __half *p) { return __half2float(*p); }
__device__ __forceinline__ float2 ccg_mla_ld2(const float *p) { return *reinterpret_cast<const float2 *>(p); }
__device__ __forceinline__ float2 ccg_mla_ld2(const __half *p) { return __half22float2(*reinterpret_cast<const __half2 *>(p)); }
template <typename LT>
__global__ void __launch_bounds__(256) ccg_mla_core_k(const float *qa, const float *qr, const LT *lc, const LT *rc, const int *sel,
                                                      float *ob, CcMlaCore p) {
    COLI_PDL_WAIT();
    __shared__ float qs[1024], qrs[128], sc[64], red[256];
    __shared__ int tp[64];
    const int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, nsg = 8;
    const int qb = p.qa_off + s * p.qa_row + h * p.qa_seg, rb = p.qr_off + s * p.qr_row + h * p.qr_seg;
    for (int i = tid; i < p.K; i += 256) qs[i] = qa[qb + i];
    for (int i = tid; i < p.R; i += 256) qrs[i] = qr[rb + i];
    int n = p.pos_base + s + 1 - p.kv_start, lb = 0;
    bool list = false;
    if (p.sel_row > 0) {
        lb = p.sel_off + s * p.sel_row;
        const int c = sel[lb];
        if (c >= 0) { n = c; list = true; }
    }
    __syncthreads();
    float m = -3.0e38f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t0 = 0; t0 < n; t0 += 64) {
        const int cnt = n - t0 < 64 ? n - t0 : 64;
        if (tid < 64) {
            int t = -1;
            if (tid < cnt) t = list ? sel[lb + 1 + t0 + tid] : p.kv_start + t0 + tid;
            tp[tid] = t;
        }
        __syncthreads();
        for (int j = sg; j < cnt; j += nsg) {   /* a warp a position, its lanes split the dot */
            const int t = tp[j];
            float a = 0.f;
            if (t >= 0) {
                const int lo = p.lat_off + t * p.lat_row, ro = p.rope_off + t * p.rope_row;
                for (int i = lane; i < p.K; i += 32) a += qs[i] * ccg_mla_ld(lc + lo + i);
                for (int i = lane; i < p.R; i += 32) a += qrs[i] * ccg_mla_ld(rc + ro + i);
            }
            const float tot = cg_warp_sum(a);
            if (lane == 0) sc[j] = t >= 0 ? tot * p.scale : -3.0e38f;
        }
        __syncthreads();
        red[tid] = tid < cnt ? sc[tid] : -3.0e38f;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
            __syncthreads();
        }
        const float mt = red[0];
        __syncthreads();
        if (mt > -1.0e38f) {   /* a tile with a live position */
            const float mn = fmaxf(m, mt), corr = m > -1.0e38f ? expf(m - mn) : 0.f;
            if (tid < 64) sc[tid] = tid < cnt && tp[tid] >= 0 ? expf(sc[tid] - mn) : 0.f;
            __syncthreads();
            red[tid] = tid < 64 ? sc[tid] : 0.f;
            __syncthreads();
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) red[tid] += red[tid + off];
                __syncthreads();
            }
            l = l * corr + red[0];
            for (int k = 0; k < 4; k++) {
                const int i = tid + 256 * k;
                if (i >= p.K) break;
                float a = acc[k] * corr;
                for (int j = 0; j < cnt; j++) {
                    const int t = tp[j];
                    if (t >= 0) a += sc[j] * ccg_mla_ld(lc + p.lat_off + t * p.lat_row + i);
                }
                acc[k] = a;
            }
            m = mn;
        }
        __syncthreads();
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int o0 = p.o_off + s * p.o_row + h * p.o_seg;
    for (int k = 0; k < 4; k++) {
        const int i = tid + 256 * k;
        if (i >= p.K) break;
        ob[o0 + i] = acc[k] * inv;
    }
}
/* the core for HG heads of a row a block (COLI_CUDA_MLA_HG, on): ccg_mla_core_k's steps for each head in
 * its order, so the same bits, with a position's latent read once for the HG heads instead of once a head
 * (a block a (head, row) read every selected key's latent twice for each of the 64 heads: a GLM-5.3 prompt
 * chunk of 1024 rows took ~400 ms a layer). A warp a position: its lanes' strided partials of each head's
 * dot in order, the same butterfly; each head's tile max, exponents and the same sum tree (red's halving
 * from 64 values: the steps past 64 add zeros); each thread's dims of every head, positions in order. */
template <int HG, int PQ, bool V2, typename LT>
__global__ void __launch_bounds__(256) ccg_mla_core_hg_k(const float *qa, const float *qr, const LT *lc, const LT *rc, const int *sel,
                                                         float *ob, CcMlaCore p) {
    COLI_PDL_WAIT();
    extern __shared__ float hs_[];
    __shared__ int tp[64];
    __shared__ float mm[HG], ll[HG], cr[HG], mx[HG];
    __shared__ int live[HG];
    const int hg = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int K = p.K, R = p.R;
    float *qs = hs_, *qrs = qs + HG * K, *sc = qrs + HG * R, *rd = sc + HG * 64;
    /* V2, GLM-5.3's latent (512; the launch checks it): the values' loop on pairs of dims and fours of weights (sc aligned
     * to 16 bytes then); PQ 4: a warp scores four positions at once, each query value read once for them */
    constexpr int DPT = V2 ? 2 : 4;
    for (int x = tid; x < HG * K; x += 256) {
        const int h = x / K, i = x - h * K;
        qs[x] = qa[p.qa_off + s * p.qa_row + (hg * HG + h) * p.qa_seg + i];
    }
    for (int x = tid; x < HG * R; x += 256) {
        const int h = x / R, i = x - h * R;
        qrs[x] = qr[p.qr_off + s * p.qr_row + (hg * HG + h) * p.qr_seg + i];
    }
    if (tid < HG) { mm[tid] = -3.0e38f; ll[tid] = 0.f; }
    int n = p.pos_base + s + 1 - p.kv_start, lb = 0;
    bool list = false;
    if (p.sel_row > 0) {
        lb = p.sel_off + s * p.sel_row;
        const int c = sel[lb];
        if (c >= 0) { n = c; list = true; }
    }
    __syncthreads();
    float acc[HG][DPT];
    #pragma unroll
    for (int h = 0; h < HG; h++) {
        #pragma unroll
        for (int k = 0; k < DPT; k++) acc[h][k] = 0.f;
    }
    for (int t0 = 0; t0 < n; t0 += 64) {
        const int cnt = n - t0 < 64 ? n - t0 : 64;
        if (tid < 64) {
            int t = -1;
            if (tid < cnt) t = list ? sel[lb + 1 + t0 + tid] : p.kv_start + t0 + tid;
            tp[tid] = t;
        }
        __syncthreads();
        if (PQ == 1) {
        for (int j = warp; j < cnt; j += 8) {   /* a warp a position: its latent once, every head's dot */
            const int t = tp[j];
            float a[HG];
            #pragma unroll
            for (int h = 0; h < HG; h++) a[h] = 0.f;
            if (t >= 0) {
                const int lo = p.lat_off + t * p.lat_row, ro = p.rope_off + t * p.rope_row;
                for (int i = lane; i < K; i += 32) {
                    const float v = ccg_mla_ld(lc + lo + i);
                    #pragma unroll
                    for (int h = 0; h < HG; h++) a[h] += qs[h * K + i] * v;
                }
                for (int i = lane; i < R; i += 32) {
                    const float v = ccg_mla_ld(rc + ro + i);
                    #pragma unroll
                    for (int h = 0; h < HG; h++) a[h] += qrs[h * R + i] * v;
                }
            }
            #pragma unroll
            for (int h = 0; h < HG; h++) {
                const float tot = cg_warp_sum(a[h]);
                if (lane == 0) sc[h * 64 + j] = t >= 0 ? tot * p.scale : -3.0e38f;
            }
        }
        } else {
        for (int g0 = warp; g0 < cnt; g0 += 8 * PQ) {   /* a warp PQ positions (g0, +8, ...): each query value read once for them */
            int tq[PQ], lo[PQ], ro[PQ];
            #pragma unroll
            for (int q = 0; q < PQ; q++) {
                const int j = g0 + 8 * q;
                tq[q] = j < cnt ? tp[j] : -1;
                const int t = tq[q] >= 0 ? tq[q] : 0;
                lo[q] = p.lat_off + t * p.lat_row; ro[q] = p.rope_off + t * p.rope_row;
            }
            float a[PQ][HG];
            #pragma unroll
            for (int q = 0; q < PQ; q++) {
                #pragma unroll
                for (int h = 0; h < HG; h++) a[q][h] = 0.f;
            }
            for (int i = lane; i < K; i += 32) {   /* each (position, head)'s dot: the lane's columns in order */
                float v[PQ];
                #pragma unroll
                for (int q = 0; q < PQ; q++) v[q] = tq[q] >= 0 ? ccg_mla_ld(lc + lo[q] + i) : 0.f;
                #pragma unroll
                for (int h = 0; h < HG; h++) {
                    const float qv = qs[h * K + i];
                    #pragma unroll
                    for (int q = 0; q < PQ; q++) a[q][h] += qv * v[q];
                }
            }
            for (int i = lane; i < R; i += 32) {
                float v[PQ];
                #pragma unroll
                for (int q = 0; q < PQ; q++) v[q] = tq[q] >= 0 ? ccg_mla_ld(rc + ro[q] + i) : 0.f;
                #pragma unroll
                for (int h = 0; h < HG; h++) {
                    const float qv = qrs[h * R + i];
                    #pragma unroll
                    for (int q = 0; q < PQ; q++) a[q][h] += qv * v[q];
                }
            }
            #pragma unroll
            for (int q = 0; q < PQ; q++) {
                const int j = g0 + 8 * q;
                #pragma unroll
                for (int h = 0; h < HG; h++) {
                    const float tot = cg_warp_sum(a[q][h]);
                    if (lane == 0 && j < cnt) sc[h * 64 + j] = tq[q] >= 0 ? tot * p.scale : -3.0e38f;
                }
            }
        }
        }
        __syncthreads();
        for (int h = warp; h < HG; h += 8) {   /* each head's tile max (exact in any order) and exponents */
            const float v0 = lane < cnt ? sc[h * 64 + lane] : -3.0e38f, v1 = lane + 32 < cnt ? sc[h * 64 + lane + 32] : -3.0e38f;
            float mt = fmaxf(v0, v1);
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, cc_shfl_xor(mt, o));
            const int on = mt > -1.0e38f;
            if (lane == 0) live[h] = on;
            if (on) {
                const float mo = mm[h], mn = fmaxf(mo, mt);
                const float e0 = lane < cnt && tp[lane] >= 0 ? expf(sc[h * 64 + lane] - mn) : 0.f;
                const float e1 = lane + 32 < cnt && tp[lane + 32] >= 0 ? expf(sc[h * 64 + lane + 32] - mn) : 0.f;
                sc[h * 64 + lane] = e0; sc[h * 64 + lane + 32] = e1;
                rd[h * 64 + lane] = e0; rd[h * 64 + lane + 32] = e1;
                if (lane == 0) { cr[h] = mo > -1.0e38f ? expf(mo - mn) : 0.f; mx[h] = mn; }   /* mm[h] after the barrier */
            }
        }
        __syncthreads();
        if (tid < HG && live[tid]) mm[tid] = mx[tid];
        for (int off = 32; off > 0; off >>= 1) {   /* each live head's sum: ccg_mla_core_k's tree */
            for (int x = tid; x < HG * off; x += 256) {
                const int h = x / off, i = x - h * off;
                if (live[h]) rd[h * 64 + i] += rd[h * 64 + i + off];
            }
            __syncthreads();
        }
        if (tid < HG && live[tid]) ll[tid] = ll[tid] * cr[tid] + rd[tid * 64];
        if (V2) {   /* a latent of 512: a thread's two adjacent dims, a position's pair in one load, four positions' weights in one */
            #pragma unroll
            for (int h = 0; h < HG; h++) if (live[h]) { acc[h][0] *= cr[h]; acc[h][1] *= cr[h]; }
            for (int j0 = 0; j0 < cnt; j0 += 4) {
                int tq[4]; float2 v[4];
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    tq[q] = j0 + q < cnt ? tp[j0 + q] : -1;
                    v[q] = tq[q] >= 0 ? ccg_mla_ld2(lc + p.lat_off + tq[q] * p.lat_row + 2 * tid) : make_float2(0.f, 0.f);
                }
                #pragma unroll
                for (int h = 0; h < HG; h++) {
                    if (!live[h]) continue;
                    const float4 w4 = *reinterpret_cast<const float4 *>(sc + h * 64 + j0);
                    const float w[4] = {w4.x, w4.y, w4.z, w4.w};
                    #pragma unroll
                    for (int q = 0; q < 4; q++)   /* the positions in order, each dim's chain as before */
                        if (tq[q] >= 0) { acc[h][0] += w[q] * v[q].x; acc[h][1] += w[q] * v[q].y; }
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < DPT; k++) {   /* each live head's dims, the positions in order */
                const int i = tid + 256 * k;
                if (i >= K) break;
                #pragma unroll
                for (int h = 0; h < HG; h++) if (live[h]) acc[h][k] *= cr[h];
                for (int j = 0; j < cnt; j++) {
                    const int t = tp[j];
                    if (t < 0) continue;
                    const float v = ccg_mla_ld(lc + p.lat_off + t * p.lat_row + i);
                    #pragma unroll
                    for (int h = 0; h < HG; h++) if (live[h]) acc[h][k] += sc[h * 64 + j] * v;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < HG; h++) {
        const float inv = ll[h] > 0.f ? 1.f / ll[h] : 0.f;
        const int o0 = p.o_off + s * p.o_row + (hg * HG + h) * p.o_seg;
        if (V2) { ob[o0 + 2 * tid] = acc[h][0] * inv; ob[o0 + 2 * tid + 1] = acc[h][DPT - 1] * inv; continue; }
        #pragma unroll
        for (int k = 0; k < DPT; k++) {
            const int i = tid + 256 * k;
            if (i >= K) break;
            ob[o0 + i] = acc[h][k] * inv;
        }
    }
}
/* modes 1 and 2: a block a segment (g = blockIdx.x + blockIdx.y * gridDim.x) */
__global__ void __launch_bounds__(256) ccg_mla_rope_k(const float *x, const float *cs, float *y, CcMlaRow p, int copy_rest) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int g = (int)(blockIdx.x + blockIdx.y * gridDim.x);
    if (g >= p.nseg) return;
    const int row = g / p.per_row, j = g - row * p.per_row, tid = threadIdx.x, half = p.rd / 2;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
    for (int i = tid; i < p.rd; i += 256) red[i] = x[xb + i];
    __syncthreads();
    const int cb = p.cs_off + row * p.cs_row;
    for (int i = tid; i < half; i += 256) {
        const float c = cs[cb + 2 * i], sn = cs[cb + 2 * i + 1];
        const float a = p.style == 1 ? red[2 * i] : red[i], b = p.style == 1 ? red[2 * i + 1] : red[i + half];
        y[yb + i] = CG_SUB(CG_MUL(a, c), CG_MUL(b, sn));
        y[yb + i + half] = CG_ADD(CG_MUL(b, c), CG_MUL(a, sn));
    }
    if (copy_rest) for (int i = p.rd + tid; i < p.seg_len; i += 256) y[yb + i] = x[xb + i];
}
/* ccg_mla_rope_k's arithmetic with spb segments a block (spb * rd <= 512): a block of 256 threads on one segment of
 * rd 128 left half of them idle and paid a barrier a segment, 98304 of them a Qwen-Image step's q at 1024x1024 (10.7
 * ms a call, a third of the step on an RTX PRO 4000); the segments read whole before any is written (y may be x) */
__global__ void __launch_bounds__(256) ccg_mla_rope_pk(const float *x, const float *cs, float *y, CcMlaRow p, int copy_rest, int spb) {
    COLI_PDL_WAIT();
    __shared__ float red[512];
    const int g0 = (int)(blockIdx.x + blockIdx.y * gridDim.x) * spb, tid = threadIdx.x, half = p.rd / 2;
    for (int e = tid; e < spb * p.rd; e += 256) {
        const int s = e / p.rd, i = e - s * p.rd, g = g0 + s;
        if (g >= p.nseg) continue;
        const int row = g / p.per_row, j = g - row * p.per_row;
        red[e] = x[p.x_off + row * p.x_row + j * p.x_seg + i];
    }
    __syncthreads();
    for (int e = tid; e < spb * half; e += 256) {
        const int s = e / half, i = e - s * half, g = g0 + s;
        if (g >= p.nseg) continue;
        const int row = g / p.per_row, j = g - row * p.per_row, yb = p.y_off + row * p.y_row + j * p.y_seg, cb = p.cs_off + row * p.cs_row;
        const float *r = red + s * p.rd;
        const float c = cs[cb + 2 * i], sn = cs[cb + 2 * i + 1];
        const float a = p.style == 1 ? r[2 * i] : r[i], b = p.style == 1 ? r[2 * i + 1] : r[i + half];
        y[yb + i] = CG_SUB(CG_MUL(a, c), CG_MUL(b, sn));
        y[yb + i + half] = CG_ADD(CG_MUL(b, c), CG_MUL(a, sn));
    }
    if (copy_rest) {
        const int rest = p.seg_len - p.rd;
        for (int e = tid; e < spb * rest; e += 256) {
            const int s = e / rest, i = p.rd + (e - s * rest), g = g0 + s;
            if (g >= p.nseg) continue;
            const int row = g / p.per_row, j = g - row * p.per_row;
            y[p.y_off + row * p.y_row + j * p.y_seg + i] = x[p.x_off + row * p.x_row + j * p.x_seg + i];
        }
    }
}
__global__ void __launch_bounds__(256) ccg_mla_lnorm_k(const float *x, const float *prm, float *y, CcMlaRow p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int g = (int)(blockIdx.x + blockIdx.y * gridDim.x);
    if (g >= p.nseg) return;
    const int row = g / p.per_row, j = g - row * p.per_row, tid = threadIdx.x, D = p.seg_len;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
    float a = 0.f;
    for (int i = tid; i < D; i += 256) a += x[xb + i];
    red[tid] = a;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)D;
    __syncthreads();
    a = 0.f;
    for (int i = tid; i < D; i += 256) { const float d = x[xb + i] - mean; a += d * d; }
    red[tid] = a;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float rr = 1.f / sqrtf(red[0] / (float)D + p.eps);
    __syncthreads();
    for (int i = tid; i < D; i += 256) {
        const float v = (x[xb + i] - mean) * rr * prm[p.w_off + i];
        y[yb + i] = p.has_b ? v + prm[p.b_off + i] : v;
    }
}
/* chain_hgemv.comp on float rows: mode 0 a warp an output row (grid stride), mode 1 a block a
 * (head, row) with x's slice in shared memory and a thread a column */
__global__ void __launch_bounds__(256) ccg_hgemv_rows_k(const float *x, const float *w, float *y, const float *g, CcHgemv p) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, lane = threadIdx.x & 31, nsg = 8, total = p.H * p.n, stride = (int)gridDim.x * nsg;
    for (int og = (int)blockIdx.x * nsg + (int)(threadIdx.x >> 5); og < total; og += stride) {
        const int h = og / p.n, o = og - h * p.n;
        const long row = (long)h * p.hstride + p.hoff + o;
        const int xb = p.x_off + s * p.x_row + h * p.x_seg;
        const float *wr = w + p.w_off + row * p.I;
        float a = 0.f;
        for (int i = lane; i < p.I; i += 32) a += wr[i] * x[xb + i];
        float tot = cg_warp_sum(a);
        if (lane == 0) {
            if (p.has_gate) tot *= 1.f / (1.f + expf(-g[p.g_off + s * p.g_row + h * p.n + o]));
            y[p.y_off + s * p.y_row + h * p.y_seg + o] = tot;
        }
    }
}
/* ccg_hgemv_rows_k for NS rows (2 to 4: a speculative verify's) in one pass, each warp's output row of w read once for
 * all of them, each row's sum in ccg_hgemv_rows_k's order (lane, lane + 32, ..., the same butterfly): the same bits
 * (COLI_CUDA_MLA_HGN=0: a row at a time). GLM-5.3-Flash's MTP verify on a GB10 read k_b's and v_b's 33 MB twice a
 * layer for its two rows: 280 us a call against 145 for one row. */
template <int NS>
__global__ void __launch_bounds__(256) ccg_hgemv_rowsn_k(const float *x, const float *w, float *y, const float *g, CcHgemv p) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, nsg = 8, total = p.H * p.n, stride = (int)gridDim.x * nsg;
    for (int og = (int)blockIdx.x * nsg + (int)(threadIdx.x >> 5); og < total; og += stride) {
        const int h = og / p.n, o = og - h * p.n;
        const long row = (long)h * p.hstride + p.hoff + o;
        const float *wr = w + p.w_off + row * p.I;
        float a[NS];
        #pragma unroll
        for (int s = 0; s < NS; s++) a[s] = 0.f;
        for (int i = lane; i < p.I; i += 32) {
            const float wv = wr[i];
            #pragma unroll
            for (int s = 0; s < NS; s++) a[s] += wv * x[p.x_off + s * p.x_row + h * p.x_seg + i];
        }
        #pragma unroll
        for (int s = 0; s < NS; s++) {
            float tot = cg_warp_sum(a[s]);
            if (lane == 0) {
                if (p.has_gate) tot *= 1.f / (1.f + expf(-g[p.g_off + s * p.g_row + h * p.n + o]));
                y[p.y_off + s * p.y_row + h * p.y_seg + o] = tot;
            }
        }
    }
}
/* mode 0 for a prompt chunk's rows (COLI_CUDA_MLA_HGT, on): a block 8 rows by 32 outputs of a head, the head's
 * rows of w and the rows of x in shared memory 256 columns at a time, a warp 4 rows by 8 outputs. Each output's
 * lanes take ccg_hgemv_rows_k's columns in its order (lane, lane + 32, ...: 256 is a multiple of 32) into the
 * same butterfly: the same bits, with w read once for 8 rows instead of once a row (a GLM-5.3 prompt chunk of
 * 1024 rows read the 25 and 33 MB of k_b and v_b a thousand times a layer). */
#define HGT_R 8
#define HGT_O 32
#define HGT_C 256
__global__ void __launch_bounds__(256) ccg_hgemv_tile_k(const float *x, const float *w, float *y, const float *g, CcHgemv p) {
    COLI_PDL_WAIT();
    __shared__ float xs[HGT_R][HGT_C], ws[HGT_O][HGT_C];
    const int h = blockIdx.z, s0 = (int)blockIdx.y * HGT_R, o0 = (int)blockIdx.x * HGT_O, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int rg = (wp >> 2) * 4, og = (wp & 3) * 8;   /* the warp's 4 rows and 8 outputs */
    const long xh = (long)p.x_off + (long)h * p.x_seg, wh = (long)p.w_off + ((long)h * p.hstride + p.hoff) * p.I;
    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int o = 0; o < 8; o++) acc[r][o] = 0.f;
    }
    for (int c0 = 0; c0 < p.I; c0 += HGT_C) {
        const int cn = p.I - c0 < HGT_C ? p.I - c0 : HGT_C;
        for (int t = tid; t < HGT_R * HGT_C; t += 256) {
            const int r = t / HGT_C, i = t - r * HGT_C, s = s0 + r;
            xs[r][i] = s < p.S && i < cn ? x[xh + (long)s * p.x_row + c0 + i] : 0.f;
        }
        for (int t = tid; t < HGT_O * HGT_C; t += 256) {
            const int o = t / HGT_C, i = t - o * HGT_C;
            ws[o][i] = o0 + o < p.n && i < cn ? w[wh + (long)(o0 + o) * p.I + c0 + i] : 0.f;
        }
        __syncthreads();
        for (int i = lane; i < cn; i += 32) {
            float xv[4], wv[8];
            #pragma unroll
            for (int r = 0; r < 4; r++) xv[r] = xs[rg + r][i];
            #pragma unroll
            for (int o = 0; o < 8; o++) wv[o] = ws[og + o][i];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                #pragma unroll
                for (int o = 0; o < 8; o++) acc[r][o] += wv[o] * xv[r];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int s = s0 + rg + r;
        #pragma unroll
        for (int o = 0; o < 8; o++) {
            const int oo = o0 + og + o;
            float tot = cg_warp_sum(acc[r][o]);
            if (lane == 0 && s < p.S && oo < p.n) {
                if (p.has_gate) tot *= 1.f / (1.f + expf(-g[p.g_off + s * p.g_row + h * p.n + oo]));
                y[p.y_off + s * p.y_row + h * p.y_seg + oo] = tot;
            }
        }
    }
}
__global__ void __launch_bounds__(256) ccg_hgemv_trans_k(const float *x, const float *w, float *y, CcHgemv p) {
    COLI_PDL_WAIT();
    __shared__ float xs[1024];
    const int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int xb = p.x_off + s * p.x_row + h * p.x_seg;
    for (int d = tid; d < p.n; d += 256) xs[d] = x[xb + d];
    __syncthreads();
    const long r0 = (long)h * p.hstride + p.hoff;
    const int yb = p.y_off + s * p.y_row + h * p.y_seg;
    for (int i = tid; i < p.I; i += 256) {
        float a = 0.f;
        for (int d = 0; d < p.n; d++) a += xs[d] * w[p.w_off + (r0 + d) * p.I + i];
        y[yb + i] = a;
    }
}

/* ---- the k-pooled indexer (chain_dsa.comp modes 1, 2 and 4) ------------------------------- */
__global__ void __launch_bounds__(256) ccg_dsa_pool_keys_k(const float *kc, const float *gt, const float *prm, float *pk, CcDsaPool p) {
    COLI_PDL_WAIT();
    const int pp = p.p0 + (int)blockIdx.x, start = pp * p.pool;
    for (int d = threadIdx.x; d < p.ID; d += 256) {
        float mxv = -3.402823466e38f;
        for (int j = 0; j < p.pool; j++) {
            const float lg = gt[p.g_off + (start + j) * p.g_row + d] + prm[p.ape_off + j * p.ID + d];
            if (lg > mxv) mxv = lg;
        }
        float total = 0.f;
        for (int j = 0; j < p.pool; j++) total = CG_ADD(total, expf(gt[p.g_off + (start + j) * p.g_row + d] + prm[p.ape_off + j * p.ID + d] - mxv));
        float mixed = 0.f;
        for (int j = 0; j < p.pool; j++) {
            const float wgt = expf(gt[p.g_off + (start + j) * p.g_row + d] + prm[p.ape_off + j * p.ID + d] - mxv) / total;
            mixed = CG_ADD(mixed, CG_MUL(wgt, kc[p.k_off + (start + j) * p.k_row + d]));
        }
        pk[p.pk_off + pp * p.ID + d] = mixed;
    }
}
/* mode 4: a thread a (pool, head) for the head's dot, then a thread a pool joining the heads in
 * mode 2's order: the same bits as the selection's own scoring. The dots and the scores, as the
 * pooled keys, round sparse_index.h's steps in its order with nothing contracted into an FMA. */
/* CC_DSA_PT tiles of P pools a block, the row's queries in shared memory once for them, each head's column d at d * IH
 * + h (a warp, one pool's heads, on consecutive banks: as h * ID + d they shared one bank, 32 ways); each dot the same
 * steps in the same order */
#define CC_DSA_PT 8
__global__ void __launch_bounds__(256) ccg_dsa_pool_scores_k(const float *iq, const float *hw, const float *pk, float *sc, CcDsaPick p) {
    COLI_PDL_WAIT();
    __shared__ float qs[4096], ws[64], dh[256];
    const int s = blockIdx.y, tid = threadIdx.x;
    const int P = 256 / p.IH > 0 ? 256 / p.IH : 1, nvis = (p.pos_base + s + 1) / p.pool, pb0 = (int)blockIdx.x * P * CC_DSA_PT;
    if (pb0 >= nvis) return;
    const int nq = p.IH * p.ID, qb = p.q_off + s * p.q_row;
    for (int i = tid; i < nq; i += 256) { const int hh = i / p.ID, d = i - hh * p.ID; qs[d * p.IH + hh] = iq[qb + i]; }
    for (int h = tid; h < p.IH; h += 256) ws[h] = hw[p.w_off + s * p.w_row + h] / p.wdiv;
    __syncthreads();
    const int j = tid / p.IH, h = tid - j * p.IH;
    for (int t = 0; t < CC_DSA_PT; t++) {
        const int p0 = pb0 + t * P, pp = p0 + j;
        if (p0 >= nvis) break;   /* the same for the whole block */
        if (j < P && pp < nvis) {
            float dot = 0.f;
            for (int d = 0; d < p.ID; d++) dot = CG_ADD(dot, CG_MUL(qs[d * p.IH + h], pk[p.pk_off + pp * p.ID + d]));
            dh[tid] = dot;
        }
        __syncthreads();
        if (tid < P && p0 + tid < nvis) {
            float score = 0.f;
            for (int gg = 0; gg < p.IH; gg++) { const float dot = dh[tid * p.IH + gg]; if (dot > 0.f) score = CG_ADD(score, CG_MUL(CG_MUL(ws[gg], dot), p.scale)); }
            sc[s * p.sc_row + p0 + tid] = score;
        }
        __syncthreads();
    }
}
__device__ float cg_pool_score(const float *qs, const float *ws, const float *pk, int pp, const CcDsaPick &p) {
    float score = 0.f;
    for (int h = 0; h < p.IH; h++) {
        float dot = 0.f;
        for (int d = 0; d < p.ID; d++) dot = CG_ADD(dot, CG_MUL(qs[h * p.ID + d], pk[p.pk_off + pp * p.ID + d]));
        if (dot > 0.f) score = CG_ADD(score, CG_MUL(CG_MUL(ws[h], dot), p.scale));
    }
    return score;
}
/* mode 2: a block a row; the keep-th largest key bit by bit, then the pools above it and those
 * equal to it in pool order, ranked by score and then the lower pool */
__global__ void __launch_bounds__(256) ccg_dsa_pool_select_k(const float *iq, const float *hw, const float *pk, float *sc, int *sel,
                                                             CcDsaPick p, int scored) {
    COLI_PDL_WAIT();
    __shared__ float qs[4096], ws[64];
    __shared__ unsigned cnt[256], pkey[1024];
    __shared__ int plist[1024];
    const int s = blockIdx.x, tid = threadIdx.x, q = p.pos_base + s, pool = p.pool;
    const int nvis = (q + 1) / pool, wanted = p.topk / pool, keep = wanted < nvis ? wanted : nvis;
    const int width = p.tail ? p.topk + pool - 1 : p.topk;
    const int lb = s * p.sel_row, sb = s * p.sc_row;
    for (int i = tid; i < width; i += 256) sel[lb + 1 + i] = -1;
    if (!scored) {
        const int nq = p.IH * p.ID, qb = p.q_off + s * p.q_row;
        for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
        for (int h = tid; h < p.IH; h += 256) ws[h] = hw[p.w_off + s * p.w_row + h] / p.wdiv;
        __syncthreads();
        for (int pp = tid; pp < nvis; pp += 256) sc[sb + pp] = cg_pool_score(qs, ws, pk, pp, p);
        __syncthreads();
    }
    if (keep > 0) {
        unsigned K = 0u;
        for (int b = 31; b >= 0; b--) {
            const unsigned cand = K | (1u << (unsigned)b);
            unsigned c = 0u;
            for (int t = tid; t < nvis; t += 256) if (ccd_okey(sc[sb + t]) >= cand) c++;
            if (ccd_wsum(c, cnt, tid) >= (unsigned)keep) K = cand;
        }
        const int chunk = (nvis + 255) / 256, c0 = tid * chunk, c1 = nvis < c0 + chunk ? nvis : c0 + chunk;
        unsigned above = 0u, at = 0u;
        for (int t = c0; t < c1; t++) { const unsigned k = ccd_okey(sc[sb + t]); above += k > K ? 1u : 0u; at += k == K ? 1u : 0u; }
        const unsigned n1 = ccd_wsum(above, cnt, tid);
        unsigned o = ccd_wscan(above, cnt, tid);
        for (int t = c0; t < c1; t++) { const unsigned k = ccd_okey(sc[sb + t]); if (k > K) { plist[o] = t; pkey[o] = k; o++; } }
        o = n1 + ccd_wscan(at, cnt, tid);
        for (int t = c0; t < c1 && o < (unsigned)keep; t++) { const unsigned k = ccd_okey(sc[sb + t]); if (k == K) { plist[o] = t; pkey[o] = k; o++; } }
        __syncthreads();
        for (int i = tid; i < keep; i += 256) {   /* rank order: the higher score first, then the lower pool */
            const unsigned ki = pkey[i]; const int pi = plist[i];
            int r = 0;
            for (int jj = 0; jj < keep; jj++) { const unsigned kj = pkey[jj]; if (kj > ki || (kj == ki && plist[jj] < pi)) r++; }
            for (int jj = 0; jj < pool; jj++) sel[lb + 1 + r * pool + jj] = pi * pool + jj;
        }
    }
    if (p.tail && tid == 0) {
        const int visible = q + 1, tail = visible % pool, ts = visible - tail;
        for (int jj = 0; jj < tail && jj < pool - 1; jj++) sel[lb + 1 + p.topk + jj] = ts + jj;
    }
    if (tid == 0) sel[lb] = width;
}

static void cg_grid(long n, dim3 *g) {
    const long gx = n < 65535 ? n : 65535;
    *g = dim3((unsigned)(gx > 0 ? gx : 1), (unsigned)((n + gx - 1) / (gx > 0 ? gx : 1)));
}
static int cc_mla_core(CcBuf *qabs, CcBuf *qr, CcBuf *lat, CcBuf *rope, CcBuf *sel, CcBuf *clat, const CcMlaCore *p) {
    CcCtx *c = live();
    if (!c || !p || !qabs || !lat || !clat || p->S < 1 || p->H < 1 || p->K < 1 || p->K > 1024 || p->R < 0 || p->R > 128 ||
        (p->R > 0 && (!rope || !qr)) || p->pos_base < 0 || p->kv_start < 0 || p->kv_start > p->pos_base || p->S > 65535) return 0;
    CcMlaCore b = *p;
    if (!sel) b.sel_row = 0;
    const char *hge = getenv("COLI_CUDA_MLA_HG");   /* each call: the test runs both kernels */
    const int hg_on = !(hge && *hge == '0');
    /* a prompt chunk's rows' heads in groups (ccg_mla_core_hg_k): 16 or 8 of them where H divides and their queries
     * fit; fewer than 16 rows (a decode step, a verify) keep a block a head, which spreads them over the device */
    const size_t s16 = (size_t)(16 * (p->K + p->R) + 2 * 16 * 64) * sizeof(float), s8 = (size_t)(8 * (p->K + p->R) + 2 * 8 * 64) * sizeof(float);
    const int want8 = hge && atoi(hge) == 8;   /* COLI_CUDA_MLA_HG=8: groups of 8 */
    const int HG = !hg_on || p->S < 16 ? 0 : !want8 && p->H % 16 == 0 && s16 <= 48 * 1024 ? 16 : p->H % 8 == 0 && s8 <= 48 * 1024 ? 8 : 0;
    /* a warp scores four positions at once (COLI_CUDA_MLA_PQ, 4; 1: one): bench_glm_attn, a GLM-5.3 chunk of 1024 rows at
     * positions 8192 on with 2048 selected, 16 heads a block 68.2 ms with one, 55.1 with four (8 heads 78.5 and 65.4) */
    const char *pqe = getenv("COLI_CUDA_MLA_PQ");
    const int PQ = pqe && atoi(pqe) == 1 ? 1 : pqe && atoi(pqe) == 8 ? 8 : pqe && atoi(pqe) == 2 ? 2 : 4;
    const bool V2 = p->K == 512 && (p->R & 3) == 0 && !(p->lat_off & 1) && !(p->lat_row & 1);
    const float *q2 = p->R > 0 ? fp(qr) : fp(qabs), *r2 = p->R > 0 ? fp(rope) : fp(lat);
    const int *sl = b.sel_row > 0 ? (const int *)fp(sel) : (const int *)nullptr;
    /* the caches in float16 (mla_lat16): offsets and rows in halves, two a word */
    if (g_cc_mla16 && ((p->K | p->R | p->lat_off | p->lat_row | p->rope_off | p->rope_row) & 1)) return 0;
    const __half *lh = (const __half *)fp(lat), *rh = p->R > 0 ? (const __half *)fp(rope) : lh;
#define CG_MLA_HG(HG_, PQ_, V2_, SM_) do { \
        if (g_cc_mla16) coli_launch(ccg_mla_core_hg_k<HG_, PQ_, V2_, __half>, dim3((unsigned)(p->H / HG_), (unsigned)p->S), 256, SM_, \
                                    c->stream, fp(qabs), q2, lh, rh, sl, fpw(clat), b); \
        else coli_launch(ccg_mla_core_hg_k<HG_, PQ_, V2_, float>, dim3((unsigned)(p->H / HG_), (unsigned)p->S), 256, SM_, \
                         c->stream, fp(qabs), q2, fp(lat), r2, sl, fpw(clat), b); } while (0)
    if (HG == 16 && V2) {
        if (PQ == 4) CG_MLA_HG(16, 4, true, s16); else if (PQ == 8) CG_MLA_HG(16, 8, true, s16);
        else if (PQ == 2) CG_MLA_HG(16, 2, true, s16); else CG_MLA_HG(16, 1, true, s16);
    } else if (HG == 8 && V2) {
        if (PQ == 4) CG_MLA_HG(8, 4, true, s8); else if (PQ == 8) CG_MLA_HG(8, 8, true, s8);
        else if (PQ == 2) CG_MLA_HG(8, 2, true, s8); else CG_MLA_HG(8, 1, true, s8);
    }
    else if (HG == 16) CG_MLA_HG(16, 1, false, s16);
    else if (HG == 8) CG_MLA_HG(8, 1, false, s8);
#undef CG_MLA_HG
    else if (g_cc_mla16) coli_launch(ccg_mla_core_k<__half>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(qabs), q2, lh, rh, sl, fpw(clat), b);
    else coli_launch(ccg_mla_core_k<float>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(qabs), q2, fp(lat), r2, sl, fpw(clat), b);
    return launched(c, "mla core");
}
/* mla_lat16: the latent and rope caches mla_core reads in float16 for the calls after; returns the one before
 * (on < 0: asks) */
static int cc_mla_lat16_set(int on) {
    const int was = g_cc_mla16;
    if (on >= 0) g_cc_mla16 = on != 0;
    return was;
}
static int cc_mla_rope(CcBuf *x, CcBuf *cs, CcBuf *y, const CcMlaRow *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !cs || !y || p->nseg < 0 || p->rd < 2 || p->rd > 256 || (p->rd & 1) || p->rd > p->seg_len || p->per_row < 1) return 0;
    if (p->nseg == 0) return 1;
    /* several segments a block (ccg_mla_rope_pk), the same bits; one a block where a segment's rotation fills it */
    const int spb = p->rd <= 128 ? 512 / p->rd < 8 ? 512 / p->rd : 8 : 1;
    dim3 g;
    if (spb > 1) {
        cg_grid((p->nseg + spb - 1) / spb, &g);
        coli_launch(ccg_mla_rope_pk, g, 256, 0, c->stream, (const float *)fp(x), fp(cs), fpw(y), *p, x != y, spb);
    } else {
        cg_grid(p->nseg, &g);
        coli_launch(ccg_mla_rope_k, g, 256, 0, c->stream, (const float *)fp(x), fp(cs), fpw(y), *p, x != y);
    }
    return launched(c, "mla rope");
}
static int cc_mla_lnorm(CcBuf *x, CcBuf *prm, CcBuf *y, const CcMlaRow *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !y || p->nseg < 0 || p->seg_len < 1 || p->per_row < 1) return 0;
    if (p->nseg == 0) return 1;
    dim3 g; cg_grid(p->nseg, &g);
    coli_launch(ccg_mla_lnorm_k, g, 256, 0, c->stream, (const float *)fp(x), fp(prm), fpw(y), *p);
    return launched(c, "mla lnorm");
}
static int cc_mla_hgemv(CcBuf *w, CcBuf *x, CcBuf *y, CcBuf *gate, const CcHgemv *p) {
    CcCtx *c = live();
    if (!c || !p || !w || !x || !y || p->S < 1 || p->S > 65535 || p->H < 1 || p->H > 65535 || p->n < 1 || p->I < 1 ||
        (p->trans && p->n > 1024) || (p->has_gate && !gate && !p->trans)) return 0;
    const char *te = getenv("COLI_CUDA_MLA_HGT");   /* each call: the test runs both kernels */
    if (p->trans) coli_launch(ccg_hgemv_trans_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p);
    else if (p->S >= HGT_R && !(te && *te == '0'))   /* a prompt chunk's rows: w read once for 8 of them */
        coli_launch(ccg_hgemv_tile_k, dim3((unsigned)((p->n + HGT_O - 1) / HGT_O), (unsigned)((p->S + HGT_R - 1) / HGT_R), (unsigned)p->H), 256, 0,
                    c->stream, fp(x), fp(w), fpw(y), p->has_gate ? fp(gate) : fp(x), *p);
    else {
        long rows = (long)p->H * p->n, wg = (rows + 7) / 8;
        if (wg > 4096) wg = 4096;
        const char *tn = getenv("COLI_CUDA_MLA_HGN");   /* each call: the test runs both kernels */
        const float *gp = p->has_gate ? fp(gate) : fp(x);
        if (p->S >= 2 && p->S <= 4 && !(tn && *tn == '0')) {   /* a verify's rows: w read once for them */
            if (p->S == 2) coli_launch(ccg_hgemv_rowsn_k<2>, dim3((unsigned)wg), 256, 0, c->stream, fp(x), fp(w), fpw(y), gp, *p);
            else if (p->S == 3) coli_launch(ccg_hgemv_rowsn_k<3>, dim3((unsigned)wg), 256, 0, c->stream, fp(x), fp(w), fpw(y), gp, *p);
            else coli_launch(ccg_hgemv_rowsn_k<4>, dim3((unsigned)wg), 256, 0, c->stream, fp(x), fp(w), fpw(y), gp, *p);
        } else coli_launch(ccg_hgemv_rows_k, dim3((unsigned)wg, (unsigned)p->S), 256, 0, c->stream, fp(x), fp(w), fpw(y), gp, *p);
    }
    return launched(c, "mla hgemv");
}
#define CC_DSA_GRID 32   /* pools from which the scores go on a grid first */
static int cc_dsa_pool_keys(CcBuf *keys, CcBuf *gates, CcBuf *prm, CcBuf *pk, const CcDsaPool *p) {
    CcCtx *c = live();
    if (!c || !p || p->np < 0 || p->pool < 1 || p->p0 < 0 || p->ID < 1) return 0;
    if (p->np == 0) return 1;
    if (!keys || !gates || !prm || !pk) return 0;
    coli_launch(ccg_dsa_pool_keys_k, dim3((unsigned)p->np), 256, 0, c->stream, fp(keys), fp(gates), fp(prm), fpw(pk), *p);
    return launched(c, "dsa pool keys");
}
static int cc_dsa_pool_select(CcBuf *iq, CcBuf *hw, CcBuf *pk, CcBuf *sc, CcBuf *sel, const CcDsaPick *p) {
    CcCtx *c = live();
    if (!c || !p || !iq || !hw || !pk || !sc || !sel || p->S < 1 || p->S > 65535 || p->IH < 1 || p->IH > 64 || p->ID < 1 ||
        p->IH * p->ID > 4096 || p->pool < 1 || p->topk < p->pool || p->topk % p->pool || p->topk / p->pool > 1024 || p->pos_base < 0 ||
        p->sc_row < (p->pos_base + p->S) / p->pool || p->sel_row < 1 + p->topk + (p->tail ? p->pool - 1 : 0)) return 0;
    const int np = (p->pos_base + p->S) / p->pool;
    int scored = 0;
    if (np >= CC_DSA_GRID) {
        const int P = (256 / p->IH > 0 ? 256 / p->IH : 1) * CC_DSA_PT;
        coli_launch(ccg_dsa_pool_scores_k, dim3((unsigned)((np + P - 1) / P), (unsigned)p->S), 256, 0, c->stream, fp(iq), fp(hw), fp(pk),
                    fpw(sc), *p);
        if (!launched(c, "dsa pool scores")) return 0;
        scored = 1;
    }
    coli_launch(ccg_dsa_pool_select_k, dim3((unsigned)p->S), 256, 0, c->stream, fp(iq), fp(hw), fp(pk), fpw(sc), (int *)fpw(sel), *p, scored);
    return launched(c, "dsa pool select");
}

/* ---- the plain DSA indexer (GLM-5.2 / GLM-5.3: no pooling) ------------------------------- */
/* each row's score of every visible index key, colibri.c's steps in its order with nothing
 * contracted into an FMA: per head the dot over the key, scaled by 1/sqrt(ID), its ReLU times
 * the head's weight summed over the heads in order, the sum scaled by 1/sqrt(IH). A thread a
 * (position, head) for the dots, then a thread a position joining the heads. */
__global__ void __launch_bounds__(256) ccg_dsa_scores_k(const float *iq, const float *hw, const float *kc, float *sc, CcDsaSel p) {
    COLI_PDL_WAIT();
    __shared__ float qs[4096], ws[64], dh[256];
    const int s = blockIdx.y, tid = threadIdx.x, P = 256 / p.IH > 0 ? 256 / p.IH : 1;
    const int nk = p.pos_base + s + 1, t0 = (int)blockIdx.x * P;
    if (t0 >= nk) return;
    const int nq = p.IH * p.ID, qb = p.q_off + s * p.q_row;
    for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
    for (int h = tid; h < p.IH; h += 256) ws[h] = hw[p.w_off + s * p.w_row + h];
    __syncthreads();
    const int j = tid / p.IH, h = tid - j * p.IH, t = t0 + j;
    if (j < P && t < nk) {
        float dot = 0.f;
        for (int d = 0; d < p.ID; d++) dot = CG_ADD(dot, CG_MUL(qs[h * p.ID + d], kc[p.k_off + t * p.ID + d]));
        dh[tid] = CG_MUL(dot, p.rs);
    }
    __syncthreads();
    if (tid < P && t0 + tid < nk) {
        float a = 0.f;
        for (int g = 0; g < p.IH; g++) { const float d0 = dh[tid * p.IH + g]; if (d0 > 0.f) a = CG_ADD(a, CG_MUL(ws[g], d0)); }
        sc[s * p.sc_row + t0 + tid] = CG_MUL(a, p.wsc);
    }
}
/* a block a row: the keep-th largest score bit by bit, then the positions above it and those
 * equal to it, each in position order, as colibri.c's partial select and its two scans leave
 * them; a row whose context is not past topk (and no force) reads every position (-1) */
__global__ void __launch_bounds__(256) ccg_dsa_select_k(const float *sc, int *sel, CcDsaSel p) {
    COLI_PDL_WAIT();
    __shared__ unsigned cnt[256];
    const int s = blockIdx.x, tid = threadIdx.x, nk = p.pos_base + s + 1;
    const int lb = s * p.sel_row, sb = s * p.sc_row;
    if (nk <= p.topk && !p.force) { if (tid == 0) sel[lb] = -1; return; }
    const int keep = nk < p.topk ? nk : p.topk;
    unsigned K = 0u;
    for (int b = 31; b >= 0; b--) {
        const unsigned cand = K | (1u << (unsigned)b);
        unsigned c = 0u;
        for (int t = tid; t < nk; t += 256) if (ccd_okey(sc[sb + t]) >= cand) c++;
        if (ccd_wsum(c, cnt, tid) >= (unsigned)keep) K = cand;
    }
    const int chunk = (nk + 255) / 256, c0 = tid * chunk, c1 = nk < c0 + chunk ? nk : c0 + chunk;
    unsigned above = 0u, at = 0u;
    for (int t = c0; t < c1; t++) { const unsigned k = ccd_okey(sc[sb + t]); above += k > K ? 1u : 0u; at += k == K ? 1u : 0u; }
    const unsigned n1 = ccd_wsum(above, cnt, tid);
    unsigned o = ccd_wscan(above, cnt, tid);
    for (int t = c0; t < c1; t++) if (ccd_okey(sc[sb + t]) > K) sel[lb + 1 + o++] = t;
    o = n1 + ccd_wscan(at, cnt, tid);
    for (int t = c0; t < c1 && o < (unsigned)keep; t++) if (ccd_okey(sc[sb + t]) == K) sel[lb + 1 + o++] = t;
    if (tid == 0) sel[lb] = keep;
}
static int cc_dsa_select(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *sc, CcBuf *sel, const CcDsaSel *p) {
    CcCtx *c = live();
    if (!c || !p || !iq || !hw || !keys || !sc || !sel || p->S < 1 || p->S > 65535 || p->IH < 1 || p->IH > 64 || p->ID < 1 ||
        p->IH * p->ID > 4096 || p->topk < 1 || p->pos_base < 0 || p->sc_row < p->pos_base + p->S || p->sel_row < 1 + p->topk) return 0;
    const int nk = p->pos_base + p->S, P = 256 / p->IH > 0 ? 256 / p->IH : 1;
    if (nk > p->topk || p->force) {
        coli_launch(ccg_dsa_scores_k, dim3((unsigned)((nk + P - 1) / P), (unsigned)p->S), 256, 0, c->stream, fp(iq), fp(hw), fp(keys),
                    fpw(sc), *p);
        if (!launched(c, "dsa scores")) return 0;
    }
    coli_launch(ccg_dsa_select_k, dim3((unsigned)p->S), 256, 0, c->stream, (const float *)fp(sc), (int *)fpw(sel), *p);
    return launched(c, "dsa select");
}

/* chain_hgemv's rows mode on a GGUF's Q8_0 rows as the file has them (k_b and v_b in unsloth's GLM files): each
 * value d * q in f32, then the products and the warp's sum as ccg_hgemv_rows_k's on the dequantized floats: the
 * same bits from a quarter of the bytes. w_off in bytes, a row I / 32 blocks of 34 (an f16 scale, 32 int8). */
/* an IEEE half's bits as the float they are, exactly (ggml_quants.h's gq_f16): no half type, which HIP maps to
 * rocWMMA's (backend_gpu_compat.h) */
__device__ __forceinline__ float cg_f16(unsigned h) {
    const unsigned s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));
    if (e) return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
    const float v = (float)m * 5.9604644775390625e-08f;   /* a subnormal: m * 2^-24, exact */
    return s ? -v : v;
}
__global__ void __launch_bounds__(256) ccg_hgemv_q8_k(const float *x, const unsigned char *w, float *y, CcHgemv p) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, lane = threadIdx.x & 31, nsg = 8, total = p.H * p.n, stride = (int)gridDim.x * nsg;
    const long rb = (long)(p.I / 32) * 34;
    for (int og = (int)blockIdx.x * nsg + (int)(threadIdx.x >> 5); og < total; og += stride) {
        const int h = og / p.n, o = og - h * p.n;
        const long row = (long)h * p.hstride + p.hoff + o;
        const int xb = p.x_off + s * p.x_row + h * p.x_seg;
        const unsigned char *wr = w + p.w_off + row * rb;
        float a = 0.f;
        for (int i = lane; i < p.I; i += 32) {
            const unsigned char *blk = wr + (long)(i >> 5) * 34;
            const float d = cg_f16((unsigned)blk[0] | ((unsigned)blk[1] << 8));
            const float v = __fmul_rn(d, (float)(signed char)blk[2 + (i & 31)]);
            a += v * x[xb + i];
        }
        const float tot = cg_warp_sum(a);
        if (lane == 0) y[p.y_off + s * p.y_row + h * p.y_seg + o] = tot;
    }
}
static int cc_mla_hgemv_q8(CcBuf *w, CcBuf *x, CcBuf *y, const CcHgemv *p) {
    CcCtx *c = live();
    if (!c || !p || !w || !x || !y || p->trans || p->has_gate || p->S < 1 || p->S > 65535 || p->H < 1 || p->n < 1 || p->I < 32 ||
        p->I % 32 || p->w_off < 0) return 0;
    long rows = (long)p->H * p->n, wg = (rows + 7) / 8;
    if (wg > 4096) wg = 4096;
    coli_launch(ccg_hgemv_q8_k, dim3((unsigned)wg, (unsigned)p->S), 256, 0, c->stream, fp(x), (const unsigned char *)fp(w), fpw(y), *p);
    return launched(c, "mla hgemv q8");
}
#endif
