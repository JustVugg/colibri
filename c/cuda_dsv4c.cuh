/* cuda_dsv4c.cuh -- DeepSeek V4.1 Flash's (and V4's) layer ops on the CUDA chain, included by
 * cuda_chain.cu (its CcCtx, live(), fp(), fpw(), grid1(), launched()). The CUDA twins of the
 * Vulkan chain's shaders/chain_mhc.comp and shaders/chain_dsv4.comp (with chain_dsv4_pa.comp
 * for a prompt chunk's attention), the same arithmetic in the same order, so the CPU's
 * reference (hyper_connections.h, sparse_attn.h, deepseek_v41.c) holds them within the same
 * bounds tests/test_vk_chain.c holds the shaders to:
 *   cc_mhc          the hyper-connections' split (Sinkhorn), collapse, write back, mean, and
 *                   the clamped SwiGLU (CcMhc, modes CC_MHC_*);
 *   cc_ds_attn      sparse attention with a sink over a per-row list: a decode row's (head,
 *                   row) a block, a prompt chunk's rows from CC_DS_PA_MIN in three passes
 *                   over slices of rows (scores on tiles of the listed rows, the weights and
 *                   the denominator in list order, the output on tiles), the same sums;
 *   cc_ds_rope      RoPE on interleaved pairs, inverse and bf16 flags;
 *   cc_ds_compress  the compressor's rolling group and its softmax pooling;
 *   cc_ds_score     the indexer's scores, a thread a (column, head) on a grid, the heads
 *                   joined in their order;
 *   cc_ds_cand      the candidate blocks;
 *   cc_ds_topk      the top-k of each row's scores, ties to the lower column;
 *   cc_ds_engram    the engram gate into each stream;
 *   cc_ds_round     DeepSeek V4's roundings (bf16, E4M3 or E2M1 per block, the Hadamard transform);
 *   cc_ds_swiglu    DeepSeek V4's SwiGLU between the shared expert's roundings. */
#ifndef CUDA_DSV4C_CUH
#define CUDA_DSV4C_CUH

#define CC_DS_NEG_INF (-__int_as_float(0x7f800000))
#define CC_DS_POS_INF (__int_as_float(0x7f800000))

__device__ __forceinline__ float ccd_bf16r(float f) {   /* round to nearest even, as coli_bf16_round */
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float ccd_sig(float v) {
    if (v >= 0.f) { float d = expf(-v); return 1.f / (1.f + d); }
    float g = expf(v);
    return g / (1.f + g);
}
__device__ __forceinline__ unsigned ccd_okey(float f) {
    unsigned u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
/* a block's sum of v (256 threads), every thread gets it */
__device__ __forceinline__ unsigned ccd_wsum(unsigned v, unsigned *cnt, int tid) {
    cnt[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) cnt[tid] += cnt[tid + off];
        __syncthreads();
    }
    unsigned t = cnt[0];
    __syncthreads();
    return t;
}
/* exclusive scan in thread order */
__device__ __forceinline__ unsigned ccd_wscan(unsigned v, unsigned *cnt, int tid) {
    cnt[tid] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        unsigned a = tid >= off ? cnt[tid - off] : 0u;
        __syncthreads();
        cnt[tid] += a;
        __syncthreads();
    }
    unsigned incl = cnt[tid];
    __syncthreads();
    return incl - v;
}

/* ---- mHC ------------------------------------------------------------------------------ */
/* the split's Sinkhorn steps (H = 4: comb's 16 elements) on one warp's registers: lane l holds element l, a row's or a
 * column's sum taken by shuffles in the order ccd_mhc_split_k's loops took (col 0.., row 0..), the same operations on
 * the same values: the same bits, without a store, a load and a barrier between steps (its 20 iterations were most of
 * the split's 15 us). Every lane of the warp calls it; lanes past H H carry lane 0's work */
template <int H>
__device__ __forceinline__ float ccd_sink_reg(float e, int lane, int iters, float hc_eps) {
    const unsigned all = 0xffffffffu;
    const int r = lane / H, cl = lane % H;
    float mxv = -3.0e38f;
#pragma unroll
    for (int col = 0; col < H; col++) { const float v = __shfl_sync(all, e, r * H + col); if (v > mxv) mxv = v; }
    e = expf(e - mxv);
    float sum = 0.f;
#pragma unroll
    for (int col = 0; col < H; col++) sum += __shfl_sync(all, e, r * H + col);
    e = e / sum + hc_eps;
    float sm = 0.f;
#pragma unroll
    for (int row = 0; row < H; row++) sm += __shfl_sync(all, e, row * H + cl);
    e /= sm + hc_eps;
    for (int it = 1; it < iters; it++) {
        float a = 0.f;
#pragma unroll
        for (int col = 0; col < H; col++) a += __shfl_sync(all, e, r * H + col);
        e /= a + hc_eps;
        float b = 0.f;
#pragma unroll
        for (int row = 0; row < H; row++) b += __shfl_sync(all, e, row * H + cl);
        e /= b + hc_eps;
    }
    return e;
}
/* the split of row s from its scaled mixes ms (shared): pre, post, then comb by Sinkhorn, into hp. Warp 0's 32 lanes
 * call it (H = 4: comb in registers, ccd_sink_reg; H < 4: steps in shared memory ordered by __syncwarp), each step
 * the operations ccd_mhc_split_k's block took, in its order */
__device__ __forceinline__ void ccd_split_tail(const float *ms, const float *prm, float *hp, const CcMhc &p, int s, int tid) {
    __shared__ float hl[32], rv[8], cv[8];
    const int H = p.H, hb = p.hp_off + s * p.hp_row, pb = p.prm_off, cb = 2 * H, mo = 2 * H, HH = H * H;
    if (tid < H) {
        hl[tid] = ccd_sig(ms[tid] * prm[pb] + prm[pb + 3 + tid]) + p.hc_eps;
        hl[H + tid] = 2.f * ccd_sig(ms[H + tid] * prm[pb + 1] + prm[pb + 3 + H + tid]);
    }
    if (H == 4) {
        float e = tid < HH ? ms[mo + tid] * prm[pb + 2] + prm[pb + 3 + mo + tid] : 0.f;
        e = ccd_sink_reg<4>(e, tid < HH ? tid : 0, p.iters, p.hc_eps);
        if (tid < HH) hl[cb + tid] = e;
        __syncwarp();
        if (tid < 2 * H + HH) hp[hb + tid] = hl[tid];
        return;
    }
    if (tid < HH) hl[cb + tid] = ms[mo + tid] * prm[pb + 2] + prm[pb + 3 + mo + tid];
    __syncwarp();
    if (tid < H) {
        float mxv = -3.0e38f;
        for (int col = 0; col < H; col++) { const float v = hl[cb + tid * H + col]; if (v > mxv) mxv = v; }
        rv[tid] = mxv;
    }
    __syncwarp();
    if (tid < HH) hl[cb + tid] = expf(hl[cb + tid] - rv[tid / H]);
    __syncwarp();
    if (tid < H) { float sum = 0.f; for (int col = 0; col < H; col++) sum += hl[cb + tid * H + col]; cv[tid] = sum; }
    __syncwarp();
    if (tid < HH) hl[cb + tid] = hl[cb + tid] / cv[tid / H] + p.hc_eps;
    __syncwarp();
    if (tid < H) { float sm = 0.f; for (int row = 0; row < H; row++) sm += hl[cb + row * H + tid]; rv[tid] = sm; }
    __syncwarp();
    if (tid < HH) hl[cb + tid] /= rv[tid % H] + p.hc_eps;
    __syncwarp();
    for (int it = 1; it < p.iters; it++) {
        if (tid < H) { float sm = 0.f; for (int col = 0; col < H; col++) sm += hl[cb + tid * H + col]; rv[tid] = sm; }
        __syncwarp();
        if (tid < HH) hl[cb + tid] /= rv[tid / H] + p.hc_eps;
        __syncwarp();
        if (tid < H) { float sm = 0.f; for (int row = 0; row < H; row++) sm += hl[cb + row * H + tid]; cv[tid] = sm; }
        __syncwarp();
        if (tid < HH) hl[cb + tid] /= cv[tid % H] + p.hc_eps;
        __syncwarp();
    }
    if (tid < 2 * H + HH) hp[hb + tid] = hl[tid];
}
/* a thread's share of the split's sum of squares: v * v over i, i + 256, .. (eight loads in flight, the order kept) */
__device__ __forceinline__ float ccd_ss_part(const float *xr, int i, int n) {
    float a = 0.f;
    for (; i + 7 * 256 < n; i += 8 * 256) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) v[k] = xr[i + k * 256];
#pragma unroll
        for (int k = 0; k < 8; k++) a += v[k] * v[k];
    }
    for (; i < n; i += 256) { float v = xr[i]; a += v * v; }
    return a;
}
__global__ void __launch_bounds__(256) ccd_mhc_split_k(const float *x, const float *mx, float *hp, const float *prm, CcMhc p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    __shared__ float ms[96];
    const int s = blockIdx.x, tid = threadIdx.x, H = p.H, HD = H * p.D, nm = (2 + H) * H;
    const int xb = p.x_off + s * p.x_row;
    red[tid] = ccd_ss_part(x + xb, tid, HD);
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float r = 1.f / sqrtf(red[0] / (float)HD + p.eps);
    for (int i = tid; i < nm; i += 256) ms[i] = mx[p.m_off + s * p.m_row + i] * r;
    __syncthreads();
    if (2 * H + H * H <= 32) {   /* warp 0 alone (ccd_split_tail): no barrier of the block's eight warps a step */
        if (tid < 32) ccd_split_tail(ms, prm, hp, p, s, tid);
        return;
    }
    /* the split and the Sinkhorn steps in shared memory (red's room: its sum was read above), a
     * thread an element, a row's or a column's sum one thread's in the order a single thread took:
     * the same operations in the same order, so the same bits, without one thread running every
     * step's dependent divisions */
    __shared__ float rv[8], cv[8];
    float *hl = red;
    const int hb = p.hp_off + s * p.hp_row, pb = p.prm_off, cb = 2 * H, mo = 2 * H, HH = H * H;
    if (tid < H) {
        hl[tid] = ccd_sig(ms[tid] * prm[pb] + prm[pb + 3 + tid]) + p.hc_eps;
        hl[H + tid] = 2.f * ccd_sig(ms[H + tid] * prm[pb + 1] + prm[pb + 3 + H + tid]);
    }
    if (tid < HH) hl[cb + tid] = ms[mo + tid] * prm[pb + 2] + prm[pb + 3 + mo + tid];
    __syncthreads();
    if (tid < H) {
        float mxv = -3.0e38f;
        for (int col = 0; col < H; col++) { const float v = hl[cb + tid * H + col]; if (v > mxv) mxv = v; }
        rv[tid] = mxv;
    }
    __syncthreads();
    if (tid < HH) hl[cb + tid] = expf(hl[cb + tid] - rv[tid / H]);
    __syncthreads();
    if (tid < H) { float sum = 0.f; for (int col = 0; col < H; col++) sum += hl[cb + tid * H + col]; cv[tid] = sum; }
    __syncthreads();
    if (tid < HH) hl[cb + tid] = hl[cb + tid] / cv[tid / H] + p.hc_eps;
    __syncthreads();
    if (tid < H) { float sm = 0.f; for (int row = 0; row < H; row++) sm += hl[cb + row * H + tid]; rv[tid] = sm; }
    __syncthreads();
    if (tid < HH) hl[cb + tid] /= rv[tid % H] + p.hc_eps;
    __syncthreads();
    for (int it = 1; it < p.iters; it++) {
        if (tid < H) { float sm = 0.f; for (int col = 0; col < H; col++) sm += hl[cb + tid * H + col]; rv[tid] = sm; }
        __syncthreads();
        if (tid < HH) hl[cb + tid] /= rv[tid / H] + p.hc_eps;
        __syncthreads();
        if (tid < H) { float sm = 0.f; for (int row = 0; row < H; row++) sm += hl[cb + row * H + tid]; cv[tid] = sm; }
        __syncthreads();
        if (tid < HH) hl[cb + tid] /= cv[tid % H] + p.hc_eps;
        __syncthreads();
    }
    if (tid < 2 * H + HH) hp[hb + tid] = hl[tid];
}
/* a decode step's mix and split in one launch (cc_mhc_mix_split): block o < (2 + H) H of row s output o of the mix of the
 * f32 matrix fn (O x HD) as matmul's f32_gemv_k computes it (thread i's fused multiply-adds over i, i + 256, .. in order,
 * then its tree), block O the split's sum of squares as ccd_mhc_split_k's block (ccd_ss_part, the same tree); the block
 * that finishes last (count, set back to 0 by it) runs the split on warp 0 (ccd_split_tail). The bits of the two
 * launches, and the mix and the sum side by side instead of one after the other */
__global__ void __launch_bounds__(256) ccd_mhc_mix_split_k(const float *__restrict__ fn, const float *x, float *mx, float *hp,
                                                            const float *prm, float *part, unsigned *count, CcMhc p) {
    COLI_PDL_WAIT();
    const int H = p.H, HD = H * p.D, nm = (2 + H) * H, s = blockIdx.y, tid = threadIdx.x, o = blockIdx.x;
    const float *xr = x + p.x_off + (size_t)s * p.x_row;
    __shared__ float partial[256];
    float v;
    if (o < nm) {   /* f32_gemv_k's */
        const float *wr = fn + (size_t)o * HD;
        float sum = 0.f;
        int i = tid;
        for (; i + 7 * 256 < HD; i += 8 * 256) {
            float a[8], b[8];
#pragma unroll
            for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = wr[i + k * 256]; }
#pragma unroll
            for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
        }
        for (; i < HD; i += 256) sum = fmaf(xr[i], wr[i], sum);
        v = sum;
    } else v = ccd_ss_part(xr, tid, HD);
    partial[tid] = v;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (tid < n) partial[tid] += partial[tid + n];
        __syncthreads();
    }
    __shared__ unsigned last;
    if (!tid) {
        part[s * 32 + o] = partial[0];
        if (o < nm) mx[p.m_off + s * p.m_row + o] = partial[0];
        __threadfence();
        last = atomicAdd(count + s, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || tid >= 32) return;
    __threadfence();
    __shared__ float ms[32];
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define CCD_LDCG(q) (*(const volatile float *)(q))   /* HIP's __ldcg takes no float *: a read past the caches */
#else
#define CCD_LDCG(q) __ldcg(q)   /* through the L2: the other blocks' partial sums */
#endif
    const float r = 1.f / sqrtf(CCD_LDCG(part + s * 32 + nm) / (float)HD + p.eps);
    if (tid < nm) ms[tid] = CCD_LDCG(part + s * 32 + tid) * r;
#undef CCD_LDCG
    if (!tid) count[s] = 0u;
    __syncwarp();
    ccd_split_tail(ms, prm, hp, p, s, tid);
}
__global__ void ccd_mhc_ew_k(int mode, const float *x, const float *mx, const float *hp, float *y, CcMhc p) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (mode == CC_SWIGLU_CLAMP) {
        if (i >= p.n) return;
        float g = x[p.x_off + i], u = mx[p.m_off + i];
        g = g > p.lim ? p.lim : g;
        u = u < -p.lim ? -p.lim : (u > p.lim ? p.lim : u);
        y[p.y_off + i] = (g / (1.f + expf(-g))) * u;
        return;
    }
    const int H = p.H, D = p.D;
    if (mode == CC_MHC_POST) {
        if (i >= (long long)p.S * H * D) return;
        const int s = (int)(i / (H * D)), r = (int)(i - (long long)s * H * D), j = r / D, d = r - j * D;
        const int xb = p.x_off + s * p.x_row, hb = p.hp_off + s * p.hp_row;
        float v = 0.f;
        for (int k = 0; k < H; k++) v += hp[hb + 2 * H + k * H + j] * x[xb + k * D + d];
        v += hp[hb + H + j] * mx[p.m_off + s * p.m_row + d];
        y[p.y_off + s * p.y_row + j * D + d] = v;
        return;
    }
    if (i >= (long long)p.S * D) return;
    const int s = (int)(i / D), d = (int)(i - (long long)s * D);
    const int xb = p.x_off + s * p.x_row, hb = p.hp_off + s * p.hp_row;
    float v = 0.f;
    if (mode == CC_MHC_COLLAPSE) { for (int k = 0; k < H; k++) v += hp[hb + k] * x[xb + k * D + d]; }
    else { for (int k = 0; k < H; k++) v += x[xb + k * D + d]; v = v / (float)H; }
    y[p.y_off + s * p.y_row + d] = v;
}
static int cc_mhc(int mode, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, CcBuf *y, const CcMhc *p) {
    CcCtx *c = live();
    if (!c || !p || !x) return 0;
    if (mode == CC_MHC_SPLIT) {
        if (!m || !hp || !prm || p->S < 1 || p->H < 1 || p->H > 8 || (2 + p->H) * p->H > 96) return 0;
        coli_launch(ccd_mhc_split_k, (unsigned)p->S, 256, 0, c->stream, fp(x), fp(m), fpw(hp), fp(prm), *p);
        return launched(c, "mhc split");
    }
    size_t n;
    if (mode == CC_SWIGLU_CLAMP) { if (!m || !y || p->n < 1) return 0; n = (size_t)p->n; }
    else if (mode == CC_MHC_POST) { if (!m || !hp || !y || p->S < 1) return 0; n = (size_t)p->S * p->H * p->D; }
    else if (mode == CC_MHC_COLLAPSE || mode == CC_MHC_MEAN) { if (!y || (mode == CC_MHC_COLLAPSE && !hp) || p->S < 1) return 0; n = (size_t)p->S * p->D; }
    else return 0;
    coli_launch(ccd_mhc_ew_k, grid1(n, 256), 256, 0, c->stream, mode, fp(x), fp(m), fp(hp), fpw(y), *p);
    return launched(c, "mhc");
}
/* mhc_mix_split: a decode step's mix (fn, f32, (2 + H) H x H D, as matmul) and split in one launch, the bits of the two
 * (ccd_mhc_mix_split_k); -1 where it does not take them (more than 8 rows, H past 4, rows under 1024 - matmul's f32_gemv_k takes
 * 8 rows of 1024 and more -, fn not an f32 matrix of that shape on this device): the caller runs matmul and mhc then */
static CcBuf *g_mms_part, *g_mms_cnt;
static int cc_mhc_mix_split(ColiCudaTensor *fn, CcBuf *x, CcBuf *m, CcBuf *hp, CcBuf *prm, const CcMhc *p) {
    CcCtx *c = live();
    if (!c) return 0;
    if (!p || !fn || !x || !m || !hp || !prm) return -1;
    const int H = p->H, nm = (2 + H) * H;
    int fmt, I, O, gs = 0;
    const void *w = nullptr; const float *sc = nullptr;
    if (p->S < 1 || p->S > 8 || H < 1 || 2 * H + H * H > 32 || !coli_cuda_tensor_shape(fn, &fmt, &I, &O) || fmt != 0 || O != nm ||
        I != H * p->D || I < 1024 || coli_cuda_tensor_device(fn) != c->device || !coli_cuda_tensor_dev(fn, &w, &sc, &gs) || !w) return -1;
    const CcBuf *had = g_mms_cnt;
    if (!cc_reserve(&g_mms_part, (size_t)8 * 32 * sizeof(float), CC_DEV) || !cc_reserve(&g_mms_cnt, 8 * sizeof(unsigned), CC_DEV))
        return 0;
    if (g_mms_cnt != had && !cc_ok(c, cudaMemsetAsync(fpw(g_mms_cnt), 0, 8 * sizeof(unsigned), c->stream), "mhc mix split count"))
        return 0;
    coli_launch(ccd_mhc_mix_split_k, dim3((unsigned)(nm + 1), (unsigned)p->S), 256, 0, c->stream, (const float *)w, fp(x), fpw(m),
                fpw(hp), fp(prm), fpw(g_mms_part), reinterpret_cast<unsigned *>(fpw(g_mms_cnt)), *p);
    return launched(c, "mhc mix split") ? 1 : 0;
}

/* ---- sparse attention ------------------------------------------------------------------- */
__device__ __forceinline__ float ccd_kv(const float *win, const float *cmp, int e, int nwin, int woff, int coff, int hd, int i) {
    return e < nwin ? win[woff + e * hd + i] : cmp[coff + (e - nwin) * hd + i];
}
/* a (head, row) a block: chain_dsv4.comp's mode 0 */
__global__ void __launch_bounds__(256) ccd_attn_k(const float *q, const float *win, const float *cmp, const int *list,
                                                  const float *prm, float *out, CcDsAttn p) {
    COLI_PDL_WAIT();
    extern __shared__ float sm[];   /* hd queries, then cnt scores */
    __shared__ float red[256];
    const int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    if (s >= p.S || h >= p.H) return;
    const int hd = p.hd, n = p.cnt, lb = p.l_off + s * p.l_row;
    const int qb = p.q_off + s * p.q_row + h * hd, ob = p.o_off + s * p.o_row + h * hd;
    float *sc = sm + hd;
    for (int i = tid; i < hd; i += 256) sm[i] = q[qb + i];
    __syncthreads();
    float best = -1.0e30f;
    for (int j = tid; j < n; j += 256) {
        const int e = list[lb + j];
        float v = CC_DS_NEG_INF;
        if (e >= 0) {
            float d = 0.f;
            if (e < p.nwin) { const int kb = p.w_off + e * hd; for (int i = 0; i < hd; i++) d += sm[i] * win[kb + i]; }
            else { const int kb = p.c_off + (e - p.nwin) * hd; for (int i = 0; i < hd; i++) d += sm[i] * cmp[kb + i]; }
            v = d * p.scale;
            if (v > best) best = v;
        }
        sc[j] = v;
    }
    red[tid] = best;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && red[tid + off] > red[tid]) red[tid] = red[tid + off];
        __syncthreads();
    }
    best = red[0];
    __syncthreads();
    for (int j = tid; j < n; j += 256) { const float v = sc[j]; sc[j] = v > CC_DS_NEG_INF ? expf(v - best) : 0.f; }
    __syncthreads();
    if (tid == 0) {                       /* the denominator in list order, from the sink */
        float den = expf(prm[p.sink_off + h] - best);
        for (int j = 0; j < n; j++) if (list[lb + j] >= 0) den += sc[j];
        red[0] = den;
    }
    __syncthreads();
    const float den = red[0];
    for (int i = tid; i < hd; i += 256) {
        float acc = 0.f;
        for (int j = 0; j < n; j++) {
            const int e = list[lb + j];
            if (e < 0) continue;
            float w = sc[j];
            if (p.flags & 1) w = ccd_bf16r(w);
            acc += w * ccd_kv(win, cmp, e, p.nwin, p.w_off, p.c_off, hd, i);
        }
        const float o = acc / den;
        out[ob + i] = (p.flags & 1) ? ccd_bf16r(o) : o;
    }
}
/* a prompt chunk's rows (chain_dsv4_pa.comp): the scores of 64 heads a block on tiles of 64
 * listed rows, in chunks of 32 floats */
__global__ void __launch_bounds__(256) ccd_pa_scores_k(const float *q, const float *win, const float *cmp, const int *list,
                                                       float *scr, CcDsAttn p, int na) {
    COLI_PDL_WAIT();
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 33];
    __shared__ int se[64];
    /* na groups of 16 heads a block (4: 64 heads; 1: 16, for a few rows' more blocks) */
    const int s = blockIdx.x, hg = blockIdx.y * 16 * na, tid = threadIdx.x, H = p.H, hd = p.hd, n = p.cnt, nh = 16 * na;
    const int lb = p.l_off + s * p.l_row, qb = p.q_off + s * p.q_row;
    const int hb = tid >> 4, jb = tid & 15;
    /* the tiles of 64 listed rows over gridDim.z blocks (a few rows: decode's one): each (head, row)'s
     * score is still one thread's, in the same order */
    for (int t0 = (int)blockIdx.z * 64; t0 < n; t0 += 64 * (int)gridDim.z) {
        __syncthreads();
        if (tid < 64) se[tid] = t0 + tid < n ? list[lb + t0 + tid] : -1;
        float acc[4][4];
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = 0.f;
        for (int c0 = 0; c0 < hd; c0 += 32) {
            __syncthreads();
            for (int k = tid; k < 64 * 32; k += 256) {
                const int hh = k >> 5, ii = k & 31, h = hg + hh;
                sq[k] = hh < nh && h < H ? q[qb + h * hd + c0 + ii] : 0.f;
                const int e = se[hh];
                sk[hh * 33 + ii] = e >= 0 ? ccd_kv(win, cmp, e, p.nwin, p.w_off, p.c_off, hd, c0 + ii) : 0.f;
            }
            __syncthreads();
            for (int ii = 0; ii < 32; ii++) {
                float kk[4];
                for (int b = 0; b < 4; b++) kk[b] = sk[(jb + 16 * b) * 33 + ii];
#pragma unroll
                for (int a = 0; a < 4; a++) {
                    if (a >= na) break;
                    const float qa = sq[(hb + 16 * a) * 32 + ii];
                    for (int b = 0; b < 4; b++) acc[a][b] += qa * kk[b];
                }
            }
        }
        for (int a = 0; a < na; a++) {
            const int h = hg + hb + 16 * a;
            if (h >= H) continue;
            for (int b = 0; b < 4; b++) {
                const int j = t0 + jb + 16 * b;
                if (j >= n) continue;
                scr[((size_t)s * H + h) * n + j] = se[jb + 16 * b] >= 0 ? acc[a][b] * p.scale : CC_DS_NEG_INF;
            }
        }
    }
}
/* the weights in place and each (row, head)'s denominator in list order */
__global__ void __launch_bounds__(256) ccd_pa_weights_k(const int *list, const float *prm, float *scr, float *den, CcDsAttn p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    __shared__ float sw[3072];
    const int s = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, H = p.H, n = p.cnt;
    const int lb = p.l_off + s * p.l_row;
    float *row = scr + ((size_t)s * H + h) * n;
    float best = -1.0e30f;
    for (int j = tid; j < n; j += 256) { const float v = row[j]; if (v > best) best = v; }
    red[tid] = best;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && red[tid + off] > red[tid]) red[tid] = red[tid + off];
        __syncthreads();
    }
    best = red[0];
    __syncthreads();
    for (int j = tid; j < n; j += 256) { const float v = row[j], w = v > CC_DS_NEG_INF ? expf(v - best) : 0.f; row[j] = w; sw[j] = w; }
    __syncthreads();
    if (tid == 0) {   /* a row the list leaves out (-1) has its weight 0 (its score -inf): d + 0 is d, so no
                       * check on the list, which went to global memory every step of the serial sum */
        float d = expf(prm[p.sink_off + h] - best);
#pragma unroll 8
        for (int j = 0; j < n; j++) d += sw[j];
        den[(size_t)s * H + h] = d;
    }
}
/* the output: 64 heads by 64 dims a block, the entries in list order on tiles of 32 */
__global__ void __launch_bounds__(256) ccd_pa_out_k(const float *win, const float *cmp, const int *list, const float *scr,
                                                    const float *den, float *out, CcDsAttn p, int na) {
    COLI_PDL_WAIT();
    __shared__ float sk[32 * 65];
    __shared__ float sw[64 * 33];
    __shared__ int se[32];
    const int s = blockIdx.x, d0 = blockIdx.y * 64, hg = blockIdx.z * 16 * na, tid = threadIdx.x, H = p.H, hd = p.hd, n = p.cnt, nh = 16 * na;
    const int lb = p.l_off + s * p.l_row;
    const int hb = tid >> 4, ib = tid & 15;
    float acc[4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = 0.f;
    for (int t0 = 0; t0 < n; t0 += 32) {
        __syncthreads();
        if (tid < 32) se[tid] = t0 + tid < n ? list[lb + t0 + tid] : -1;
        __syncthreads();
        for (int k = tid; k < 32 * 64; k += 256) {
            const int jj = k >> 6, ii = k & 63, e = se[jj];
            sk[jj * 65 + ii] = e >= 0 ? ccd_kv(win, cmp, e, p.nwin, p.w_off, p.c_off, hd, d0 + ii) : 0.f;
            const int hh = k >> 5, j2 = k & 31, h = hg + hh;
            const float w = hh < nh && h < H && t0 + j2 < n ? scr[((size_t)s * H + h) * n + t0 + j2] : 0.f;
            sw[hh * 33 + j2] = (p.flags & 1) ? ccd_bf16r(w) : w;
        }
        __syncthreads();
        const int m = n - t0 < 32 ? n - t0 : 32;
        for (int jj = 0; jj < m; jj++) {
            if (se[jj] < 0) continue;
            float kk[4];
            for (int b = 0; b < 4; b++) kk[b] = sk[jj * 65 + ib + 16 * b];
#pragma unroll
            for (int a = 0; a < 4; a++) {
                if (a >= na) break;
                const float w = sw[(hb + 16 * a) * 33 + jj];
                for (int b = 0; b < 4; b++) acc[a][b] += w * kk[b];
            }
        }
    }
    for (int a = 0; a < na; a++) {
        const int h = hg + hb + 16 * a;
        if (h >= H) continue;
        const float dn = den[(size_t)s * H + h];
        const int ob = p.o_off + s * p.o_row + h * hd + d0;
        for (int b = 0; b < 4; b++) {
            const float o = acc[a][b] / dn;
            out[ob + ib + 16 * b] = (p.flags & 1) ? ccd_bf16r(o) : o;
        }
    }
}
/* a decode step's rows (below CC_DS_PA_MIN): the scores of 16 heads by 16 listed rows a block, each
 * (head, row) one thread's sum over the head's dims in order, as ccd_pa_scores_k's; chunks of 256
 * dims of q and of the 16 rows in shared memory, loaded by every thread at once (the tiled kernel's
 * loads went one after the other, 87 us for 128 rows) */
#define CCD_P1_C 256
__global__ void __launch_bounds__(256) ccd_pa1_scores_k(const float *q, const float *win, const float *cmp, const int *list,
                                                        float *scr, CcDsAttn p) {
    COLI_PDL_WAIT();
    __shared__ float sq[16 * CCD_P1_C];
    __shared__ float sk[16 * (CCD_P1_C + 1)];
    __shared__ int se[16];
    const int s = blockIdx.x, hg = blockIdx.y * 16, j0 = blockIdx.z * 16, tid = threadIdx.x, H = p.H, hd = p.hd, n = p.cnt;
    const int lb = p.l_off + s * p.l_row, qb = p.q_off + s * p.q_row;
    const int hb = tid >> 4, jb = tid & 15, h = hg + hb, j = j0 + jb;
    if (tid < 16) se[tid] = j0 + tid < n ? list[lb + j0 + tid] : -1;
    float acc = 0.f;
    for (int c0 = 0; c0 < hd; c0 += CCD_P1_C) {
        const int cw = hd - c0 < CCD_P1_C ? hd - c0 : CCD_P1_C;
        __syncthreads();
#pragma unroll 4
        for (int k = tid; k < 16 * CCD_P1_C; k += 256) {
            const int r = k / CCD_P1_C, ii = k % CCD_P1_C, hh = hg + r, e = se[r];
            sq[k] = hh < H && ii < cw ? q[qb + hh * hd + c0 + ii] : 0.f;
            sk[r * (CCD_P1_C + 1) + ii] = e >= 0 && ii < cw ? ccd_kv(win, cmp, e, p.nwin, p.w_off, p.c_off, hd, c0 + ii) : 0.f;
        }
        __syncthreads();
        const float *a = sq + hb * CCD_P1_C, *b = sk + jb * (CCD_P1_C + 1);
        for (int ii = 0; ii < cw; ii++) acc += a[ii] * b[ii];
    }
    if (h < H && j < n) scr[((size_t)s * H + h) * n + j] = se[jb] >= 0 ? acc * p.scale : CC_DS_NEG_INF;
}
/* the output of a decode step's rows: 16 heads by 16 dims a block, each (head, dim) one thread's sum
 * over the list in order, as ccd_pa_out_k's; tiles of 64 listed rows' 16 dims and their weights */
#define CCD_P1_T 256   /* listed rows a tile (33.5 KiB of shared memory): fewer rounds of loads and barriers */
__global__ void __launch_bounds__(256) ccd_pa1_out_k(const float *win, const float *cmp, const int *list, const float *scr,
                                                     const float *den, float *out, CcDsAttn p) {
    COLI_PDL_WAIT();
    __shared__ float sk[CCD_P1_T * 17];
    __shared__ float sw[16 * (CCD_P1_T + 1)];
    __shared__ int se[CCD_P1_T];
    const int s = blockIdx.x, d0 = blockIdx.y * 16, hg = blockIdx.z * 16, tid = threadIdx.x, H = p.H, hd = p.hd, n = p.cnt;
    const int lb = p.l_off + s * p.l_row;
    const int hb = tid >> 4, ib = tid & 15, h = hg + hb;
    float acc = 0.f;
    for (int t0 = 0; t0 < n; t0 += CCD_P1_T) {
        __syncthreads();
        for (int k = tid; k < CCD_P1_T; k += 256) se[k] = t0 + k < n ? list[lb + t0 + k] : -1;
        __syncthreads();
#pragma unroll 8
        for (int k = tid; k < CCD_P1_T * 16; k += 256) {
            const int jj = k >> 4, ii = k & 15, e = se[jj];
            sk[jj * 17 + ii] = e >= 0 && d0 + ii < hd ? ccd_kv(win, cmp, e, p.nwin, p.w_off, p.c_off, hd, d0 + ii) : 0.f;
            const int hh = k / CCD_P1_T, j2 = k % CCD_P1_T, h2 = hg + hh;
            const float w = h2 < H && t0 + j2 < n ? scr[((size_t)s * H + h2) * n + t0 + j2] : 0.f;
            sw[hh * (CCD_P1_T + 1) + j2] = (p.flags & 1) ? ccd_bf16r(w) : w;
        }
        __syncthreads();
        const int m = n - t0 < CCD_P1_T ? n - t0 : CCD_P1_T;
        for (int jj = 0; jj < m; jj++) {
            if (se[jj] < 0) continue;
            acc += sw[hb * (CCD_P1_T + 1) + jj] * sk[jj * 17 + ib];
        }
    }
    if (h < H && d0 + ib < hd) {
        const float o = acc / den[(size_t)s * H + h];
        out[p.o_off + s * p.o_row + h * hd + d0 + ib] = (p.flags & 1) ? ccd_bf16r(o) : o;
    }
}
/* a decode step's rows at hd 512, split over the list (the reference engine's split-KV decode attention, attn_part
 * and attn_merge, on colibri's f32 rows): a block (8 heads, a chunk of 32 listed rows, a row of the step) stages its
 * rows in shared memory once for its heads (a warp a row, a lane 16 values, every load before the dots), the heads'
 * scores, a softmax a head over the chunk, the partial output (a thread 2 values of every head) with the chunk's max
 * and sum; then a block a (head, row) merges the chunks and the sink. The sums run in another order than the three
 * kernels above (the same values to a few 1e-7). A -1 in the list weighs 0 (its score -inf, its row not read). */
#define CCD_PS_G 8
#define CCD_PS_R 32
__global__ void __launch_bounds__(256) ccd_ps_part_k(const float *__restrict__ q, const float *__restrict__ win,
                                                     const float *__restrict__ cmp, const int *__restrict__ list,
                                                     float *__restrict__ part, float *__restrict__ ml, int nsplit, CcDsAttn p) {
    COLI_PDL_WAIT();
    extern __shared__ __align__(16) float ps_rows[];   /* [CCD_PS_R][512] */
    __shared__ float sc[CCD_PS_G][CCD_PS_R];
    __shared__ float mloc[CCD_PS_G], lloc[CCD_PS_G];
    __shared__ int ok[CCD_PS_R];
    const int hg = blockIdx.x, chunk = blockIdx.y, s = blockIdx.z, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int j0 = chunk * CCD_PS_R, n = p.cnt;
    if (j0 >= n) return;
    const int nr = n - j0 < CCD_PS_R ? n - j0 : CCD_PS_R, lb = p.l_off + s * p.l_row;
    float4 qv[CCD_PS_G][4];
#pragma unroll
    for (int g = 0; g < CCD_PS_G; g++) {
        const float4 *qp = (const float4 *)(q + p.q_off + s * p.q_row + (hg * CCD_PS_G + g) * 512 + lane * 16);
#pragma unroll
        for (int x = 0; x < 4; x++) qv[g][x] = qp[x];
    }
    constexpr int RPW = CCD_PS_R / 8;
    float4 ra[RPW][4];
    const float *src[RPW];
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int jj = wp + 8 * i;
        src[i] = nullptr;
        if (jj < nr) {
            const int e = list[lb + j0 + jj];
            src[i] = e < 0 ? nullptr : e < p.nwin ? win + p.w_off + (size_t)e * 512 : cmp + p.c_off + (size_t)(e - p.nwin) * 512;
            if (lane == 0) ok[jj] = e >= 0;
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; i++)
        if (src[i]) {
#pragma unroll
            for (int x = 0; x < 4; x++) ra[i][x] = *(const float4 *)(src[i] + lane * 16 + 4 * x);
        }
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int jj = wp + 8 * i;
        if (jj >= nr) continue;
        float4 *dst = (float4 *)(ps_rows + jj * 512 + lane * 16);
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int x = 0; x < 4; x++) dst[x] = src[i] ? ra[i][x] : z;
#pragma unroll
        for (int g = 0; g < CCD_PS_G; g++) {
            float d = 0.f;
#pragma unroll
            for (int x = 0; x < 4; x++) d += qv[g][x].x * ra[i][x].x + qv[g][x].y * ra[i][x].y + qv[g][x].z * ra[i][x].z + qv[g][x].w * ra[i][x].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o, 32);
            if (lane == 0) sc[g][jj] = src[i] ? d * p.scale : CC_DS_NEG_INF;
        }
    }
    __syncthreads();
    for (int g = wp; g < CCD_PS_G; g += 8) {
        float m = CC_DS_NEG_INF;
        for (int j = lane; j < nr; j += 32) m = fmaxf(m, sc[g][j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o, 32));
        if (m == CC_DS_NEG_INF) m = -1.0e30f;   /* a chunk of -1 only: its weights 0 */
        float l = 0.f;
        for (int j = lane; j < nr; j += 32) { const float w = expf(sc[g][j] - m); sc[g][j] = w; l += w; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o, 32);
        if (lane == 0) { mloc[g] = m; lloc[g] = l; }
    }
    __syncthreads();
    float o0[CCD_PS_G], o1[CCD_PS_G];
#pragma unroll
    for (int g = 0; g < CCD_PS_G; g++) o0[g] = o1[g] = 0.f;
    const int c = tid * 2;
    for (int j = 0; j < nr; j++) {
        if (!ok[j]) continue;
        const float2 v = *(const float2 *)(ps_rows + j * 512 + c);
#pragma unroll
        for (int g = 0; g < CCD_PS_G; g++) { const float w = sc[g][j]; o0[g] += w * v.x; o1[g] += w * v.y; }
    }
#pragma unroll
    for (int g = 0; g < CCD_PS_G; g++) {
        const size_t bi = ((size_t)s * p.H + hg * CCD_PS_G + g) * nsplit + chunk;
        *(float2 *)(part + bi * 512 + c) = make_float2(o0[g], o1[g]);
        if (tid == 0) { ml[bi * 2] = mloc[g]; ml[bi * 2 + 1] = lloc[g]; }
    }
}
__global__ void __launch_bounds__(256) ccd_ps_merge_k(const float *__restrict__ part, const float *__restrict__ ml,
                                                      const float *__restrict__ prm, float *__restrict__ out, int nsplit, CcDsAttn p) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, s = blockIdx.y, ns = (p.cnt + CCD_PS_R - 1) / CCD_PS_R;
    const size_t base = ((size_t)s * p.H + h) * nsplit;
    const float sink = prm[p.sink_off + h];
    float M = sink;
    for (int k = 0; k < ns; k++) M = fmaxf(M, ml[(base + k) * 2]);
    float den = expf(sink - M);
    for (int k = 0; k < ns; k++) den += ml[(base + k) * 2 + 1] * expf(ml[(base + k) * 2] - M);
    const int c = threadIdx.x * 2;
    float a0 = 0.f, a1 = 0.f;
    for (int k = 0; k < ns; k++) {
        const float w = expf(ml[(base + k) * 2] - M);
        const float2 v = *(const float2 *)(part + (base + k) * 512 + c);
        a0 += w * v.x; a1 += w * v.y;
    }
    float *ov = out + p.o_off + s * p.o_row + h * 512;
    ov[c] = a0 / den; ov[c + 1] = a1 / den;
}
#define CC_DS_PA_MIN 8
#define CC_DS_PA_MB 64
static CcBuf *g_ccd_scr, *g_ccd_den;
static int cc_ds_attn(CcBuf *q, CcBuf *win, CcBuf *cmp, CcBuf *list, CcBuf *prm, CcBuf *out, const CcDsAttn *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !win || !list || !prm || !out || p->S < 1 || p->H < 1 || p->hd < 1 || p->hd > 1024 ||
        p->cnt < 1 || p->cnt > 3072) return 0;
    const float *cm = fp(cmp ? cmp : win);
    const int *ls = reinterpret_cast<const int *>(fp(list));
    const char *e = getenv("COLI_CUDA_DSV4_PA");   /* 0: a block a (head, row) for every row */
    /* below CC_DS_PA_MIN rows too (decode), its scores' tiles spread over blocks: the same bits as
     * ccd_attn_k's, 64 heads reading a listed row once (COLI_CUDA_DSV4_PA_SMALL=0: ccd_attn_k) */
    const char *f = getenv("COLI_CUDA_DSV4_PA_SMALL");   /* 2: the prompt's tiled kernels; read each call, as e (the tests) */
    const int small = f && *f ? atoi(f) : 1;
    if ((p->S >= CC_DS_PA_MIN || small) && p->hd % 64 == 0 && !(e && *e == '0')) {
        const size_t per = (size_t)p->H * p->cnt * sizeof(float);
        int R = (int)(((size_t)CC_DS_PA_MB << 20) / per);
        if (R < 1) R = 1;
        if (R > p->S) R = p->S;
        if (!cc_reserve(&g_ccd_scr, (size_t)R * per, CC_DEV) || !cc_reserve(&g_ccd_den, (size_t)R * p->H * sizeof(float), CC_DEV))
            return 0;
        /* a few rows at hd 512 (decode): split over the list (ccd_ps_part_k; COLI_CUDA_DSV4_PS=0: the three kernels
         * below; their bf16 weights, flags 1, too). Off on HIP until measured there (COLI_CUDA_DSV4_PS=1). */
        const char *g = getenv("COLI_CUDA_DSV4_PS");   /* read each call, as e and f (the tests) */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
        const int ps = g && *g == '1';
#else
        const int ps = !(g && *g == '0');
#endif
        const int ns = (p->cnt + CCD_PS_R - 1) / CCD_PS_R;
        const size_t pbytes = (size_t)p->S * p->H * ns * 512 * sizeof(float), smem = (size_t)CCD_PS_R * 512 * sizeof(float);
        /* the shared memory past 48 KiB, asked once a device (a card that has not 64 KiB more for a block: the three kernels) */
        static unsigned asked = 0u, can = 0u;
        const unsigned bit = c->device >= 0 && c->device < 32 ? 1u << c->device : 0u;
        if (ps && bit && !(asked & bit)) {
            asked |= bit;
            if (cudaFuncSetAttribute(ccd_ps_part_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess) can |= bit;
            else (void)cudaGetLastError();
        }
        if (ps && (can & bit) && p->S < CC_DS_PA_MIN && small == 1 && !(p->flags & 1) && p->hd == 512 && p->H % CCD_PS_G == 0 &&
            pbytes <= ((size_t)CC_DS_PA_MB << 20) && !(p->w_off % 4) && !(p->c_off % 4) && !(p->q_off % 4) && !(p->q_row % 4)) {
            if (!cc_reserve(&g_ccd_scr, pbytes, CC_DEV) || !cc_reserve(&g_ccd_den, (size_t)p->S * p->H * ns * 2 * sizeof(float), CC_DEV))
                return 0;
            coli_launch(ccd_ps_part_k, dim3((unsigned)(p->H / CCD_PS_G), (unsigned)ns, (unsigned)p->S), 256, smem, c->stream, fp(q), fp(win),
                        cm, ls, fpw(g_ccd_scr), fpw(g_ccd_den), ns, *p);
            coli_launch(ccd_ps_merge_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(g_ccd_scr), fp(g_ccd_den), fp(prm),
                        fpw(out), ns, *p);
            return launched(c, "ds attn (split)");
        }
        /* a few rows: 16 heads a block and the score tiles over blocks, for enough blocks */
        const int na = p->S >= CC_DS_PA_MIN ? 4 : 1;
        const unsigned hgs = (unsigned)((p->H + 16 * na - 1) / (16 * na));
        for (int r0 = 0; r0 < p->S; r0 += R) {
            CcDsAttn x = *p;
            x.S = p->S - r0 < R ? p->S - r0 : R;
            x.l_off += r0 * p->l_row; x.q_off += r0 * p->q_row; x.o_off += r0 * p->o_row;
            if (x.S < CC_DS_PA_MIN && small == 1) {   /* 16 heads by 16 rows, then by 16 dims, a block */
                const unsigned h16 = (unsigned)((p->H + 15) / 16);
                coli_launch(ccd_pa1_scores_k, dim3((unsigned)x.S, h16, (unsigned)((p->cnt + 15) / 16)), 256, 0, c->stream, fp(q), fp(win), cm, ls,
                            fpw(g_ccd_scr), x);
                coli_launch(ccd_pa_weights_k, dim3((unsigned)x.S, (unsigned)p->H), 256, 0, c->stream, ls, fp(prm), fpw(g_ccd_scr), fpw(g_ccd_den), x);
                coli_launch(ccd_pa1_out_k, dim3((unsigned)x.S, (unsigned)((p->hd + 15) / 16), h16), 256, 0, c->stream, fp(win), cm, ls,
                            fp(g_ccd_scr), fp(g_ccd_den), fpw(out), x);
                continue;
            }
            const unsigned tz = x.S >= CC_DS_PA_MIN ? 1u : (unsigned)((p->cnt + 63) / 64);
            coli_launch(ccd_pa_scores_k, dim3((unsigned)x.S, hgs, tz), 256, 0, c->stream, fp(q), fp(win), cm, ls, fpw(g_ccd_scr), x, na);
            coli_launch(ccd_pa_weights_k, dim3((unsigned)x.S, (unsigned)p->H), 256, 0, c->stream, ls, fp(prm), fpw(g_ccd_scr), fpw(g_ccd_den), x);
            coli_launch(ccd_pa_out_k, dim3((unsigned)x.S, (unsigned)(p->hd / 64), hgs), 256, 0, c->stream, fp(win), cm, ls,
                        fp(g_ccd_scr), fp(g_ccd_den), fpw(out), x, na);
        }
        return launched(c, "ds attn (prompt)");
    }
    const size_t smem = ((size_t)p->hd + p->cnt) * sizeof(float);
    if (smem > 48 * 1024) return 0;
    coli_launch(ccd_attn_k, dim3((unsigned)p->H, (unsigned)p->S), 256, smem, c->stream, fp(q), fp(win), cm, ls, fp(prm), fpw(out), *p);
    return launched(c, "ds attn");
}

/* ---- RoPE on interleaved pairs ---------------------------------------------------------- */
__global__ void ccd_rope_k(float *x, const float *cs, CcDsRope p) {
    COLI_PDL_WAIT();
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int half_ = p.rd / 2;
    if (t >= (long long)p.nseg * half_) return;
    const int g = (int)(t / half_), i = (int)(t - (long long)g * half_);
    const int row = g / p.per_row, j = g - row * p.per_row;
    const long long xb = (long long)p.x_off + (long long)row * p.x_row + (long long)j * p.x_seg + 2 * i;
    const long long cb = (long long)p.cs_off + (long long)row * p.cs_row + 2 * i;
    const float c = cs[cb];
    float sn = cs[cb + 1];
    if (p.inverse) sn = -sn;
    const float a = x[xb], b = x[xb + 1];
    float x0 = a * c - b * sn, x1 = a * sn + b * c;
    if (p.flags & 1) { x0 = ccd_bf16r(x0); x1 = ccd_bf16r(x1); }
    x[xb] = x0; x[xb + 1] = x1;
}
static int cc_ds_rope(CcBuf *x, CcBuf *cs, const CcDsRope *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !cs || p->nseg < 0 || p->per_row < 1 || p->rd < 2 || (p->rd & 1)) return 0;
    if (p->nseg == 0) return 1;
    coli_launch(ccd_rope_k, grid1((size_t)p->nseg * (p->rd / 2), 256), 256, 0, c->stream, fpw(x), fp(cs), *p);
    return launched(c, "ds rope");
}

/* ---- the compressor's rolling group (one block, the rows in order) --------------------- */
__global__ void __launch_bounds__(256) ccd_compress_k(const float *kv, const float *sc, float *ring, const float *ape, float *out,
                                                      CcDsComp p) {
    COLI_PDL_WAIT();
    const int tid = threadIdx.x, R = p.ratio, P = p.P, D = p.D, ov = p.overlap;
    const int rows = ov ? 2 * R : R, ro = p.ring_off, so = ro + rows * P;
    for (int s = 0; s < p.S; s++) {
        const int pos = p.pos_base + s, slot = pos % R, srow = ov ? R + slot : slot;
        for (int c = tid; c < P; c += 256) {
            ring[ro + srow * P + c] = kv[p.kv_off + s * p.kv_row + c];
            float v = sc[p.sc_off + s * p.sc_row + c];
            if (p.ape_off >= 0) v = v + ape[p.ape_off + slot * P + c];
            ring[so + srow * P + c] = v;
        }
        __syncthreads();
        if ((pos + 1) % R != 0) continue;
        const int g = pos / R;
        for (int d = tid; d < D; d += 256) {
            float best = CC_DS_NEG_INF;
            for (int k = 0; k < rows; k++) {
                const int col = (ov && k >= R) ? D + d : d;
                const float v = ring[so + k * P + col];
                if (v > best) best = v;
            }
            float tot = 0.f, mix = 0.f;
            for (int k = 0; k < rows; k++) {
                const int col = (ov && k >= R) ? D + d : d;
                const float w = expf(ring[so + k * P + col] - best);
                tot += w;
                mix += w * ring[ro + k * P + col];
            }
            out[p.out_off + g * p.out_row + d] = mix / tot;
        }
        __syncthreads();
        if (ov) {
            for (int c = tid; c < R * P; c += 256) {
                ring[ro + c] = ring[ro + R * P + c];
                ring[so + c] = ring[so + R * P + c];
            }
            __syncthreads();
        }
    }
}
static int cc_ds_compress(CcBuf *kv, CcBuf *sc, CcBuf *ring, CcBuf *prm, CcBuf *out, const CcDsComp *p) {
    CcCtx *c = live();
    if (!c || !p || p->S < 0 || p->ratio < 1 || p->P < 1 || p->D < 1 || p->D > p->P || (p->overlap && p->P < 2 * p->D)) return 0;
    if (p->S == 0) return 1;
    if (!kv || !sc || !ring || !out || (p->ape_off >= 0 && !prm)) return 0;
    coli_launch(ccd_compress_k, 1, 256, 0, c->stream, fp(kv), fp(sc), fpw(ring), fp(prm), fpw(out), *p);
    return launched(c, "ds compress");
}

/* ---- the indexer's scores: a thread a (column, head), the heads joined in their order --- */
__global__ void __launch_bounds__(256) ccd_score_k(const float *iq, const float *hw, const float *keys, const unsigned char *mask, float *scs,
                                                   CcDsScore p) {
    COLI_PDL_WAIT();
    extern __shared__ float sm[];   /* the queries (IH*ID when they fit), then IH weights */
    __shared__ float red[256];
    const int s = blockIdx.y, tid = threadIdx.x, IH = p.IH, ID = p.ID, width = p.width;
    const int pos = p.pos_base + s, lens = (pos + 1) / p.ratio;
    const int qb = p.q_off + s * p.q_row, wb = p.w_off + s * p.w_row, sb = p.sc_off + s * p.sc_row, mb = p.mask_off + s * p.mask_row;
    const int P = 256 / IH > 0 ? 256 / IH : 1, j0 = blockIdx.x * P;
    if (j0 >= width) return;
    const int sh = IH <= 64 && IH * ID <= 4096, wo = sh ? IH * ID : 0;
    if (sh) for (int i = tid; i < IH * ID; i += 256) sm[i] = iq[qb + i];
    for (int h = tid; h < IH; h += 256) sm[wo + h] = hw[wb + h] * p.wscale;
    __syncthreads();
    const int jj = tid / IH, h = tid - jj * IH, j = j0 + jj;
    if (jj < P && j < width && j < lens && (p.mask_row <= 0 || mask[mb + j] != 0)) {
        const int kb = p.k_off + j * p.k_row;
        float d = 0.f;
        if (sh) for (int i = 0; i < ID; i++) d += sm[h * ID + i] * keys[kb + i];
        else for (int i = 0; i < ID; i++) d += iq[qb + h * ID + i] * keys[kb + i];
        red[tid] = d;
    }
    __syncthreads();
    const int jt = j0 + tid;
    if (tid < P && jt < width) {
        float v = CC_DS_NEG_INF;
        if (jt < lens && (p.mask_row <= 0 || mask[mb + jt] != 0)) {
            float tot = 0.f;
            for (int g = 0; g < IH; g++) { const float d = red[tid * IH + g]; if (d > 0.f) tot += d * sm[wo + g]; }
            v = tot;
        }
        scs[sb + jt] = v;
    }
}
/* ccd_score_k for a prompt chunk's rows (COLI_CUDA_DS_SCORE_TILE, on): a block one row's IH heads (64 at most) by 64
 * columns, the queries and the columns' keys through shared memory 32 values of ID at a time, a thread 4 heads by 4
 * columns; each (head, column)'s dot in ccd_score_k's order (i = 0, 1, ...: the same FMAs from 0), then the heads
 * joined in their order with the same weights: the same bits. ccd_score_k loaded a row's 64 x 128 queries for 4
 * columns a block: 45 ms a call of DeepSeek V4 Flash's 2048-row chunks on a GB10, a quarter of a long prompt. */
#define DSS_N 64
#define DSS_K 32
__global__ void __launch_bounds__(256) ccd_score_tile_k(const float *iq, const float *hw, const float *keys, const unsigned char *mask,
                                                        float *scs, CcDsScore p) {
    COLI_PDL_WAIT();
    __shared__ float qs[64][DSS_K + 1], ks[DSS_N][DSS_K + 1], dsum[64][DSS_N + 1], ws[64];
    const int s = blockIdx.y, tid = threadIdx.x, IH = p.IH, ID = p.ID, width = p.width;
    const int pos = p.pos_base + s, lens = (pos + 1) / p.ratio;
    const int qb = p.q_off + s * p.q_row, wb = p.w_off + s * p.w_row, sb = p.sc_off + s * p.sc_row, mb = p.mask_off + s * p.mask_row;
    const int j0 = blockIdx.x * DSS_N;
    if (j0 >= width) return;
    const int tr = tid >> 4, tc = tid & 15;   /* heads tr*4.., columns tc*4.. */
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < 4; c++) acc[r][c] = 0.f;
    for (int k0 = 0; k0 < ID; k0 += DSS_K) {
        for (int e = tid; e < 64 * DSS_K; e += 256) {
            const int h = e / DSS_K, kk = e - h * DSS_K;
            qs[h][kk] = h < IH ? iq[qb + h * ID + k0 + kk] : 0.f;
        }
        for (int e = tid; e < DSS_N * DSS_K; e += 256) {
            const int jj = e / DSS_K, kk = e - jj * DSS_K, j = j0 + jj;
            ks[jj][kk] = j < width ? keys[p.k_off + j * p.k_row + k0 + kk] : 0.f;
        }
        __syncthreads();
        #pragma unroll 4
        for (int kk = 0; kk < DSS_K; kk++) {
            float a[4], b[4];
            #pragma unroll
            for (int r = 0; r < 4; r++) a[r] = qs[tr * 4 + r][kk];
            #pragma unroll
            for (int c = 0; c < 4; c++) b[c] = ks[tc * 4 + c][kk];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int c = 0; c < 4; c++) acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < 4; c++) dsum[tr * 4 + r][tc * 4 + c] = acc[r][c];
    if (tid < IH) ws[tid] = hw[wb + tid] * p.wscale;
    __syncthreads();
    const int jt = j0 + tid;
    if (tid < DSS_N && jt < width) {
        float v = CC_DS_NEG_INF;
        if (jt < lens && (p.mask_row <= 0 || mask[mb + jt] != 0)) {
            float tot = 0.f;
            for (int g = 0; g < IH; g++) { const float d = dsum[g][tid]; if (d > 0.f) tot += d * ws[g]; }
            v = tot;
        }
        scs[sb + jt] = v;
    }
}
static int cc_ds_score(CcBuf *iq, CcBuf *hw, CcBuf *keys, CcBuf *mask, CcBuf *sc, const CcDsScore *p) {
    CcCtx *c = live();
    if (!c || !p || p->S < 1 || p->IH < 1 || p->IH > 256 || p->ID < 1 || p->ratio < 1 || p->width < 0 ||
        p->sc_row < p->width || (p->mask_row > 0 && !mask) || !iq || !hw || !keys || !sc) return 0;
    if (p->mask_row > 0 && (size_t)p->mask_off + (size_t)(p->S - 1) * p->mask_row + (size_t)p->width > mask->bytes) return 0;   /* bytes */
    if (p->width == 0) return 1;
    const char *te = getenv("COLI_CUDA_DS_SCORE_TILE");   /* each call: the test runs both kernels */
    if (p->S >= 8 && p->IH <= 64 && p->ID % DSS_K == 0 && !(te && *te == '0')) {
        coli_launch(ccd_score_tile_k, dim3((unsigned)((p->width + DSS_N - 1) / DSS_N), (unsigned)p->S), 256, 0, c->stream, fp(iq), fp(hw),
                    fp(keys), reinterpret_cast<const unsigned char *>(fp(mask)), fpw(sc), *p);
        return launched(c, "ds score");
    }
    const int P = 256 / p->IH, sh = p->IH <= 64 && p->IH * p->ID <= 4096;
    const size_t smem = ((sh ? (size_t)p->IH * p->ID : 0) + (size_t)p->IH) * sizeof(float);
    if (smem > 48 * 1024) return 0;
    coli_launch(ccd_score_k, dim3((unsigned)((p->width + P - 1) / P), (unsigned)p->S), 256, smem, c->stream, fp(iq), fp(hw), fp(keys),
                reinterpret_cast<const unsigned char *>(fp(mask)), fpw(sc), *p);
    return launched(c, "ds score");
}

/* ---- the candidate blocks ------------------------------------------------------------------ */
__global__ void __launch_bounds__(256) ccd_cand_k(const float *scs, unsigned char *mask, CcDsCand p) {
    COLI_PDL_WAIT();
    __shared__ float bm[4096];
    __shared__ float red[256];
    __shared__ unsigned cnt[256];
    const int s = blockIdx.x, tid = threadIdx.x;
    const int pos = p.pos_base + s, lens = (pos + 1) / p.ratio;
    const int width = p.width, blk = p.block, topb = p.topb, sb = s * p.sc_row, mb = p.mask_off + s * p.mask_row;
    const int blocks = (width + blk - 1) / blk;
    for (int b = tid; b < blocks; b += 256) {
        float top = CC_DS_NEG_INF;
        for (int i = b * blk; i < (b + 1) * blk && i < width; i++) { const float v = scs[sb + i]; if (v > top) top = v; }
        bm[b] = top;
    }
    for (int i = tid; i < width; i += 256) mask[mb + i] = 0;
    __syncthreads();
    const int last = lens >= 1 ? (lens - 1) / blk : (blk == 1 ? -1 : 0);   /* C's (lens - 1) / block */
    if (tid == 0 && last >= 0 && last < blocks) bm[last] = CC_DS_POS_INF;
    __syncthreads();
    const int wanted = topb < blocks ? topb : blocks;
    for (int pick = 0; pick < wanted; pick++) {   /* the best block above -inf, the lower on a tie */
        float bv = CC_DS_NEG_INF; int bi = -1;
        for (int b = tid; b < blocks; b += 256) {
            const float v = bm[b];
            if (v > CC_DS_NEG_INF && (bi < 0 || v > bv)) { bv = v; bi = b; }
        }
        red[tid] = bv; cnt[tid] = (unsigned)(bi < 0 ? 0x7fffffff : bi);
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                const float ov = red[tid + off]; const unsigned oi = cnt[tid + off];
                if (oi != 0x7fffffffu && (cnt[tid] == 0x7fffffffu || ov > red[tid] || (ov == red[tid] && oi < cnt[tid]))) {
                    red[tid] = ov; cnt[tid] = oi;
                }
            }
            __syncthreads();
        }
        const unsigned chosen = cnt[0];
        __syncthreads();
        if (chosen == 0x7fffffffu) break;
        const int cb = (int)chosen;
        for (int i = cb * blk + tid; i < (cb + 1) * blk && i < width; i += 256) mask[mb + i] = 1;
        if (tid == 0) bm[cb] = CC_DS_NEG_INF;
        __syncthreads();
    }
}
static int cc_ds_cand(CcBuf *sc, CcBuf *mask, const CcDsCand *p) {
    CcCtx *c = live();
    if (!c || !p || !sc || !mask || p->S < 1 || p->block < 1 || p->ratio < 1 || p->width < 0 ||
        (p->width + p->block - 1) / p->block > 4096 || p->mask_row < p->width || p->mask_off < 0 ||
        (size_t)p->mask_off + (size_t)(p->S - 1) * p->mask_row + (size_t)p->width > mask->bytes) return 0;
    coli_launch(ccd_cand_k, (unsigned)p->S, 256, 0, c->stream, fp(sc), reinterpret_cast<unsigned char *>(fpw(mask)), *p);
    return launched(c, "ds cand");
}

/* ---- the top-k: the keep-th largest key bit by bit, then the columns in order ---------- */
__global__ void __launch_bounds__(256) ccd_topk_k(const float *scs, int *list, CcDsTopk p) {
    COLI_PDL_WAIT();
    __shared__ unsigned cnt[256];
    extern __shared__ float rank[];   /* order 1: the selected columns */
    const int s = blockIdx.x, tid = threadIdx.x;
    const int width = p.width, topk = p.topk, sb = s * p.sc_row, lb = p.l_off + s * p.l_row;
    unsigned nv = 0u;
    for (int j = tid; j < width; j += 256) if (scs[sb + j] > CC_DS_NEG_INF) nv++;
    const int valid = (int)ccd_wsum(nv, cnt, tid);
    const int keep = topk < valid ? topk : valid;
    for (int k = keep + tid; k < topk; k += 256) list[lb + k] = -1;
    if (keep == 0) return;
    /* every valid column kept (a context of fewer compressed rows than the top-k: the reference engine's topk_kernel
     * copies them, k >= n): no key to search, the columns in order - the same list */
    const int all = keep == valid;
    unsigned K = 0u;
    int need = 0;
    if (!all) {
        for (int bit = 31; bit >= 0; bit--) {
            const unsigned cand = K | (1u << (unsigned)bit);
            unsigned cn = 0u;
            for (int j = tid; j < width; j += 256) { const float v = scs[sb + j]; if (v > CC_DS_NEG_INF && ccd_okey(v) >= cand) cn++; }
            if (ccd_wsum(cn, cnt, tid) >= (unsigned)keep) K = cand;
        }
        unsigned ab = 0u;
        for (int j = tid; j < width; j += 256) { const float v = scs[sb + j]; if (v > CC_DS_NEG_INF && ccd_okey(v) > K) ab++; }
        need = keep - (int)ccd_wsum(ab, cnt, tid);
    }
    unsigned seen_eq = 0u, placed = 0u;
    for (int j0 = 0; j0 < width; j0 += 256) {
        const int j = j0 + tid;
        const float v = j < width ? scs[sb + j] : CC_DS_NEG_INF;
        const int ok = v > CC_DS_NEG_INF;
        const unsigned key = ok ? ccd_okey(v) : 0u;
        const unsigned eq = ok && key == K ? 1u : 0u;
        const unsigned eq_before = ccd_wscan(eq, cnt, tid) + seen_eq;
        const int sel = ok && (all || key > K || (eq == 1u && eq_before < (unsigned)need));
        const unsigned sv = sel ? 1u : 0u;
        const unsigned at = ccd_wscan(sv, cnt, tid) + placed;
        if (sel) {
            if (p.order == 0) list[lb + (int)at] = p.base + j;
            else rank[(int)at] = (float)j;
        }
        seen_eq += ccd_wsum(eq, cnt, tid);
        placed += ccd_wsum(sv, cnt, tid);
    }
    if (p.order == 0) return;
    __syncthreads();
    for (int a = tid; a < keep; a += 256) {   /* rank order: the score, then the lower column */
        const int ja = (int)rank[a]; const float va = scs[sb + ja];
        int r = 0;
        for (int b = 0; b < keep; b++) {
            const int jb = (int)rank[b]; const float vb = scs[sb + jb];
            if (vb > va || (vb == va && jb < ja)) r++;
        }
        list[lb + r] = p.base + ja;
    }
}
static int cc_ds_topk(CcBuf *sc, CcBuf *list, const CcDsTopk *p) {
    CcCtx *c = live();
    if (!c || !p || !sc || !list || p->S < 1 || p->width < 0 || p->topk < 1 || p->sc_row < p->width || (p->order && p->topk > 4096)) return 0;
    const size_t smem = p->order ? (size_t)p->topk * sizeof(float) : 0;
    coli_launch(ccd_topk_k, (unsigned)p->S, 256, smem, c->stream, fp(sc), reinterpret_cast<int *>(fpw(list)), *p);
    return launched(c, "ds topk");
}

/* ---- the engram gate ------------------------------------------------------------------------ */
__global__ void __launch_bounds__(256) ccd_engram_k(const float *kv, const float *prm, float *x, CcDsEngram p) {
    COLI_PDL_WAIT();
    __shared__ float sm[768];
    const int cs = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, H = p.H, D = p.D;
    if (s >= p.S || cs >= H) return;
    const int kb = p.kv_off + s * p.kv_row, xb = p.x_off + s * p.x_row + cs * D;
    const int qw = p.qw_off + cs * D, kw = p.kw_off + cs * D;
    float xs = 0.f, ks = 0.f, dt = 0.f;
    for (int i = tid; i < D; i += 256) {
        const float xv = x[xb + i], kvv = kv[kb + cs * D + i];
        xs += xv * xv; ks += kvv * kvv; dt += xv * prm[qw + i] * prm[kw + i] * kvv;
    }
    sm[tid] = xs; sm[256 + tid] = ks; sm[512 + tid] = dt;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { sm[tid] += sm[tid + off]; sm[256 + tid] += sm[256 + tid + off]; sm[512 + tid] += sm[512 + tid + off]; }
        __syncthreads();
    }
    const float r = (1.f / sqrtf(sm[0] / (float)D + p.eps)) * (1.f / sqrtf(sm[256] / (float)D + p.eps));
    const float t = sm[512] * r / sqrtf((float)D);
    float mag = fabsf(t);
    if (mag < 1.0e-6f) mag = 1.0e-6f;
    float sr = sqrtf(mag);
    if (t < 0.f) sr = -sr;
    const float g = ccd_sig(sr);
    __syncthreads();
    const int vb = kb + H * D;
    for (int i = tid; i < D; i += 256) x[xb + i] = x[xb + i] + g * kv[vb + i];
}
static int cc_ds_engram(CcBuf *kv, CcBuf *prm, CcBuf *x, const CcDsEngram *p) {
    CcCtx *c = live();
    if (!c || !p || !kv || !prm || !x || p->S < 1 || p->H < 1 || p->D < 1) return 0;
    coli_launch(ccd_engram_k, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(kv), fp(prm), fpw(x), *p);
    return launched(c, "ds engram");
}

/* ---- DeepSeek V4's roundings (chain_dsv4.comp's mode 7, the same steps) --------------------------
 * Segment g (row g / per_row, index j = g % per_row) is len floats at x_off + row*x_row + j*x_seg,
 * written to y at y_off + row*y_row + j*y_seg (in place when x is y), as the engine's C rounds them:
 * kind 0 bf16 (coli_bf16_round), a thread a value; kinds 1 and 2 E4M3 and E2M1 per block of `block`
 * values (coli_fp8_activation_qdq_ref, coli_fp4_activation_qdq_ref: the scale 2^e the smallest that
 * holds the block's largest magnitude), a block of threads a (segment, block); kind 3 the Hadamard
 * transform in the CPU's butterfly order, then times hscale to bf16 (coli_hadamard_bf16_ref), a block
 * of threads a segment. flags 1: an E4M3 or E2M1 result to bf16 after. Every step is exact in f32 or
 * rounds once as the CPU does. */
__device__ __forceinline__ float ccd_pow2(int k) { return __uint_as_float((unsigned)(k + 127) << 23); }   /* 2^k, -126..127 */
/* |x| <= 448: the nearest E4M3 value, ties to even (coli_e4m3fn_encode, then _decode) */
__device__ __forceinline__ float ccd_e4m3r(float x) {
    const float a = fabsf(x);
    float r;
    if (a == 0.f) return x;
    if (a >= 448.f) r = 448.f;
    else if (a < 0.015625f) {   /* below 2^-6: the subnormal codes, steps of 2^-9 */
        float f = floorf(a * 512.f);
        const float fr = a * 512.f - f;
        if (fr > 0.5f || (fr == 0.5f && ((int)f & 1))) f += 1.f;
        r = f * 0.001953125f;
    } else {                    /* 1.mmm x 2^E: three mantissa bits */
        const unsigned b = __float_as_uint(a);
        const int E = (int)((b >> 23) & 0xffu) - 127;
        unsigned q = (0x800000u | (b & 0x7fffffu)) >> 20;
        const unsigned rem = b & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) q++;
        r = (float)q * ccd_pow2(E - 3);
    }
    return x < 0.f ? -r : r;
}
/* |x| <= 6: the nearest E2M1 value, a tie to the smaller magnitude, zero as +0 (the CPU keeps the
 * first of two equal distances in code order) */
__device__ __forceinline__ float ccd_e2m1r(float x) {
    const float a = fabsf(x);
    float r;
    if (a <= 0.25f) return 0.f;
    if (a <= 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.f;
    else if (a <= 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.f;
    else if (a <= 3.5f) r = 3.f;
    else if (a <= 5.f) r = 4.f;
    else r = 6.f;
    return x < 0.f ? -r : r;
}
__global__ void __launch_bounds__(256) ccd_round_k(const float *x, float *y, CcDsRound p) {
    COLI_PDL_WAIT();
    __shared__ float sm[4096];
    __shared__ float red[256];
    const int g = blockIdx.x, tid = threadIdx.x, kind = p.kind, per = p.per_row, len = p.len;
    if (kind == 0) {
        const long long t = (long long)g * 256 + tid;
        if (t >= (long long)p.nseg * len) return;
        const int sg = (int)(t / len), i = (int)(t - (long long)sg * len), row = sg / per, j = sg - row * per;
        y[p.y_off + row * p.y_row + j * p.y_seg + i] = ccd_bf16r(x[p.x_off + row * p.x_row + j * p.x_seg + i]);
        return;
    }
    if (kind == 3) {
        if (g >= p.nseg) return;
        const int row = g / per, j = g - row * per;
        const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
        for (int i = tid; i < len; i += 256) sm[i] = x[xb + i];
        __syncthreads();
        for (int w = 1; w < len; w *= 2) {
            for (int k = tid; k < len / 2; k += 256) {
                const int base = (k / w) * 2 * w, i = k - (k / w) * w;
                const float l = sm[base + i], r = sm[base + w + i];
                sm[base + i] = l + r;
                sm[base + w + i] = l - r;
            }
            __syncthreads();
        }
        for (int i = tid; i < len; i += 256) y[yb + i] = ccd_bf16r(sm[i] * p.hscale);
        return;
    }
    const int nblk = (len + p.block - 1) / p.block, sg = g / nblk, bk = g - sg * nblk;
    if (sg >= p.nseg) return;
    const int row = sg / per, j = sg - row * per, i = bk * p.block + tid;
    const int live = tid < p.block && i < len;
    const int xa = p.x_off + row * p.x_row + j * p.x_seg + i, ya = p.y_off + row * p.y_row + j * p.y_seg + i;
    const float v = live ? x[xa] : 0.f;
    red[tid] = fabsf(v);
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    /* m = (1 + man / 2^23) * 2^E. E4M3: 448 = 1.75 * 2^8, so m <= 448 * 2^e from e = E - 8 when the mantissa
     * is at most 1.75, else from E - 7; E2M1: 6 = 1.5 * 2^2, from E - 2 when it is at most 1.5, else E - 1 */
    const float m = kind == 1 ? fmaxf(red[0], 1.0e-4f) : fmaxf(red[0], 6.f * ccd_pow2(-126));
    const unsigned mb = __float_as_uint(m), man = mb & 0x7fffffu;
    const int E = (int)((mb >> 23) & 0xffu) - 127;
    int e = kind == 1 ? (man <= 0x600000u ? E - 8 : E - 7) : (man <= 0x400000u ? E - 2 : E - 1);
    e = e < -126 ? -126 : e > 126 ? 126 : e;
    const float sv = v * ccd_pow2(-e);
    float r = kind == 1 ? ccd_e4m3r(fmaxf(-448.f, fminf(sv, 448.f))) * ccd_pow2(e)
                        : ccd_e2m1r(fmaxf(-6.f, fminf(sv, 6.f))) * ccd_pow2(e);
    if (p.flags & 1) r = ccd_bf16r(r);
    if (live) y[ya] = r;
}
static int cc_ds_round(CcBuf *x, CcBuf *y, const CcDsRound *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !y || p->nseg < 0 || p->per_row < 1 || p->len < 1 || p->kind < 0 || p->kind > 3) return 0;
    if (p->nseg == 0) return 1;
    long long blocks;
    if (p->kind == 0) blocks = ((long long)p->nseg * p->len + 255) / 256;
    else if (p->kind == 3) {
        if (p->len > 4096 || (p->len & (p->len - 1))) return 0;
        blocks = p->nseg;
    } else {
        if (p->block < 1 || p->block > 256) return 0;
        blocks = (long long)p->nseg * ((p->len + p->block - 1) / p->block);
    }
    if (blocks > 0x7fffffffLL) return 0;
    coli_launch(ccd_round_k, (unsigned)blocks, 256, 0, c->stream, fp(x), fpw(y), *p);
    return launched(c, "ds round");
}

/* ---- DeepSeek V4's SwiGLU (chain_dsv4.comp's mode 8, coli_v4_swiglu): g = bf16(a), u = bf16(b),
 * with lim > 0 g = min(g, lim) and u clamped to +-lim; y = bf16(g * sigmoid(g) * u) -------------- */
__global__ void __launch_bounds__(256) ccd_swiglu4_k(const float *a, const float *b, float *y, CcDsSwiglu p) {
    COLI_PDL_WAIT();
    const long long t = (long long)blockIdx.x * 256 + threadIdx.x;
    if (t >= p.n) return;
    float g = ccd_bf16r(a[p.a_off + t]), u = ccd_bf16r(b[p.b_off + t]);
    if (p.lim > 0.f) { g = fminf(g, p.lim); u = fmaxf(-p.lim, fminf(u, p.lim)); }
    y[p.y_off + t] = ccd_bf16r(g * ccd_sig(g) * u);
}
static int cc_ds_swiglu(CcBuf *a, CcBuf *b, CcBuf *y, const CcDsSwiglu *p) {
    CcCtx *c = live();
    if (!c || !p || !a || !b || !y || p->n < 0) return 0;
    if (p->n == 0) return 1;
    coli_launch(ccd_swiglu4_k, (unsigned)(((long long)p->n + 255) / 256), 256, 0, c->stream, fp(a), fp(b), fpw(y), *p);
    return launched(c, "ds swiglu");
}
#endif
