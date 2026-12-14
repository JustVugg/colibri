/* backend_cuda_ink2_proj.cuh -- Inkling-2's dense projections, included by backend_cuda.cu after the tiles:
 *   a decode row     f32 and Q8_0 GEMVs, the five matrices (Q, K, V, R, AG) in one launch;
 *   the prompt       Q8_0 projections on HMMA and IMMA; f32 projections as TF32, or BF16 + 2xTF32 with the
 *                    split-K summed in L2; the loop gate; the router's GEMM;
 *   entry points     the extern "C" functions the chain calls (cuda_ink2c_common.cuh declares them). */

/* ---- a decode row: f32 and Q8_0 GEMVs, the five matrices in one launch --------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
static uint4 *ink2_dec_xq_buf(DeviceContext *ctx, size_t need, cudaStream_t st) {
    if (!ctx || !need) return nullptr;
    if (ctx->ink2_dec_xq && ctx->ink2_dec_xq_cap >= need) return (uint4 *)ctx->ink2_dec_xq;
    size_t cap = need < 32768u ? 32768u : ((need + 4095u) & ~(size_t)4095u);
    if (ctx->ink2_dec_xq) {
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
        cudaFree(ctx->ink2_dec_xq);
        ctx->ink2_dec_xq = nullptr; ctx->ink2_dec_xq_cap = 0;
    }
    void *p = nullptr;
    if (cudaMalloc(&p, cap) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    ctx->ink2_dec_xq = p; ctx->ink2_dec_xq_cap = cap;
    return (uint4 *)p;
}

template <int I_CONST, class W = float>
__global__ static void __launch_bounds__(256)
f32_gemv_ink2_k(float *__restrict__ y, const float *__restrict__ x, const W *__restrict__ w, int I, int O) {
    COLI_PDL_WAIT();
    __shared__ float partial[256];
    const int o = (int)blockIdx.x, s = (int)blockIdx.y, t = (int)threadIdx.x;
    const W *wr = w + (size_t)o * I;
    const float *xr = x + (size_t)s * I;
    float sum = 0.f;
    if constexpr (I_CONST == 2304) {
        float a[9], b[9];
        #pragma unroll
        for (int k = 0; k < 9; k++) { a[k] = xr[t + k * 256]; b[k] = ink2_f32_weight(wr[t + k * 256]); }
        #pragma unroll
        for (int k = 0; k < 9; k++) sum = fmaf(a[k], b[k], sum);
    } else if constexpr (I_CONST == 4608) {
        float a0[9], b0[9], a1[9], b1[9];
        #pragma unroll
        for (int k = 0; k < 9; k++) { a0[k] = xr[t + k * 256]; b0[k] = ink2_f32_weight(wr[t + k * 256]); }
        #pragma unroll
        for (int k = 0; k < 9; k++) { a1[k] = xr[t + (k + 9) * 256]; b1[k] = ink2_f32_weight(wr[t + (k + 9) * 256]); }
        #pragma unroll
        for (int k = 0; k < 9; k++) sum = fmaf(a0[k], b0[k], sum);
        #pragma unroll
        for (int k = 0; k < 9; k++) sum = fmaf(a1[k], b1[k], sum);
    } else {
        int i = t;
        for (; i + 7 * 256 < I; i += 8 * 256) {
            float a[8], b[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) { a[k] = xr[i + k * 256]; b[k] = ink2_f32_weight(wr[i + k * 256]); }
            #pragma unroll
            for (int k = 0; k < 8; k++) sum = fmaf(a[k], b[k], sum);
        }
        for (; i < I; i += 256) sum = fmaf(xr[i], ink2_f32_weight(wr[i]), sum);
    }
    if (t >= 32) partial[t] = sum;
    __syncthreads();
    if (t < 32) {
        const float s0 = (sum + partial[t + 128]) + (partial[t + 64] + partial[t + 192]);
        const float s1 = (partial[t + 32] + partial[t + 160]) + (partial[t + 96] + partial[t + 224]);
        sum = s0 + s1;
        #pragma unroll
        for (int n = 16; n; n >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, n);
        if (!t) y[(size_t)s * O + o] = sum;
    }
}
static int ink2_f32_gemv_launch(float *y, const float *x, const ColiCudaTensor *t, int S, bool l4, cudaStream_t st) {
    const int I = t->I, O = t->O;
    const float *w = (const float *)t->weights;
    dim3 g((unsigned)O, (unsigned)S);
    if (I == 2304 && S == 1 && l4 && t->w_bf16)
        coli_launch((f32_gemv_ink2_k<2304, uint16_t>), g, 256, 0, st, y, x, t->w_bf16, I, O);
    else if (I == 2304) coli_launch((f32_gemv_ink2_k<2304, float>), g, 256, 0, st, y, x, w, I, O);
    else if (I == 4608) coli_launch((f32_gemv_ink2_k<4608, float>), g, 256, 0, st, y, x, w, I, O);
    else                coli_launch((f32_gemv_ink2_k<0, float>),    g, 256, 0, st, y, x, w, I, O);
    return cuda_ok(cudaGetLastError(), "ink2 f32 gemv launch");
}

/* the one-row Q8_0 GEMV (O_proj, lm_head), nine words a thread and the blocks aligned to the waves, and the one-row
 * GEMV of the five matrices Q, K, V, R and AG together: 128 threads (four warps a block, ten blocks an SM), no shared
 * memory, no barriers; bit-identical to bd_gemv_i8_k<8, 1> */
template <int LPR, bool P16 = false>
__global__ static void __launch_bounds__(128, (P16 ? 6 : 10))
bd_gemv_q8_s1_k(float *__restrict__ y, const bd_u32 *__restrict__ W, const uint4 *__restrict__ gq,
                const float *__restrict__ gdx, int I, int O, int rowWords) {
    COLI_PDL_WAIT();
    constexpr int RPS = 32 / LPR;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane / LPR, ln = lane & (LPR - 1);
    const int nb = I >> 5, qr = bd_xq_row(I);
    const BdX X = {gq, gdx, nullptr, qr, nb};
    const int o = ((int)blockIdx.x * 4 + warp) * RPS + sub;
    const bool live = o < O;
    float acc = 0.f;
    if (live) {
        if constexpr (P16) {
            const int nk128 = I >> 7;
            for (int q = ln; q < nb; q += LPR)
                bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)W, nk128, o, (bd_u32)q, X, &acc);
        } else {
            const bd_u32 *Wr = W + (size_t)o * rowWords;
            for (int q = ln; q < nb; q += LPR) bdi_q8_step_9w<1>(Wr, (bd_u32)q, X, 1, &acc);
        }
    }
    #pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) acc += bd_shfl_xor(acc, off);
    if (ln == 0 && live) y[o] = acc;
}
/* A half warp reads adjacent rows of the physical 16x128 tile. Transpose the
 * partial sums before applying the same 16-lane reduction as the row GEMV. */
template<int I>
__device__ __forceinline__ void ink2_q8_tile16_s1(float *y, const bd_u32 *W, int first_row,
                                                 const uint4 *gq, const float *gdx) {
    __shared__ float partial[16][17];
    const int tid = threadIdx.x, row = tid & 15, lane = tid >> 4;
    constexpr int nb = I / 32;
    const BdX x = {gq, gdx, nullptr, bd_xq_row(I), nb};
    float sum = 0.f;
    #pragma unroll
    for (int q = lane; q < nb; q += 16)
        bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)W, I / 128, first_row + row, q, x, &sum);
    partial[row][lane] = sum;
    __syncthreads();
    sum = partial[lane][row];
    #pragma unroll
    for (int offset = 8; offset; offset >>= 1) sum += bd_shfl_xor(sum, offset);
    if (row == 0) y[first_row + lane] = sum;
}
__global__ static void __launch_bounds__(256)
bd_gemv_q8_tile16_s1_k(float *y, const bd_u32 *W, const uint4 *gq, const float *gdx) {
    COLI_PDL_WAIT();
    ink2_q8_tile16_s1<3072>(y, W, (int)blockIdx.x * 16, gq, gdx);
}
static int ink2_q8_s1_preq_go(const DeviceContext *ctx, float *y, const bd_u32 *W, const uint4 *gq, const float *gdx,
                              int I, int O, int rowWords, bool p16, cudaStream_t st) {
    if (I < 32 || (I & 31) || O < 1 || !gq || !gdx) return 0;
    if (p16 && ((I & 127) || (O & 15))) return 0;
    const int lpr = bd_lpr(I);
    if (lpr != 8 && lpr != 16 && lpr != 32) return 0;
    const int rows_b = 4 * (32 / lpr);
    const int bx = 1 + (O - 1) / rows_b;
    if (p16 && I == 3072 && ctx->device_profile == Q36_GPU_L4) {
        coli_launch(bd_gemv_q8_tile16_s1_k, (unsigned)(O / 16), 256, 0, st, y, W, gq, gdx);
        return 1;
    }
    #define INK2_Q8_S1(L_) do { \
        if (p16) coli_launch(bd_gemv_q8_s1_k<L_, true>,  (unsigned)bx, 128, 0, st, y, W, gq, gdx, I, O, rowWords); \
        else     coli_launch(bd_gemv_q8_s1_k<L_, false>, (unsigned)bx, 128, 0, st, y, W, gq, gdx, I, O, rowWords); \
    } while (0)
    if (lpr == 16) INK2_Q8_S1(16);
    else if (lpr == 8) INK2_Q8_S1(8);
    else INK2_Q8_S1(32);
    #undef INK2_Q8_S1
    return 1;
}
static int ink2_q8_s1_launch(DeviceContext *ctx, float *y, const float *x, const bd_u32 *W,
                             int I, int O, int rowWords, bool p16, cudaStream_t st) {
    if (I < 32 || (I & 31) || O < 1) return 0;
    if (p16 && ((I & 127) || (O & 15))) return 0;
    const int lpr = bd_lpr(I);
    if (lpr != 8 && lpr != 16 && lpr != 32) return 0;
    uint4 *gq = ink2_dec_xq_buf(ctx, bd_xq_q8_bytes(I, 1), st);
    if (!gq) return 0;
    const int nb = I >> 5, qr = bd_xq_row(I);
    float *gdx = reinterpret_cast<float *>(gq + (size_t)qr);
    coli_launch(bd_gemv_q8_quant_s1_k, (unsigned)((nb + 255) / 256), 256, 0, st, x, x, x, 1, I, gq, gdx);
    return ink2_q8_s1_preq_go(ctx, y, W, gq, gdx, I, O, rowWords, p16, st);
}
template <int LPR>
__global__ static void __launch_bounds__(128, 6)
bd_gemv_q8_mt16_sn_k(float *__restrict__ y, const Ink2Q8MicroTile16x128 *__restrict__ W,
                     const uint4 *__restrict__ gq, const float *__restrict__ gdx, int I, int O, int S) {
    COLI_PDL_WAIT();
    constexpr int RPS = 32 / LPR;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane / LPR, ln = lane & (LPR - 1);
    const int nb = I >> 5, qr = bd_xq_row(I), nk128 = I >> 7;
    const int stride = (int)gridDim.x * 4 * RPS;
    for (int o0 = ((int)blockIdx.x * 4 + warp) * RPS; o0 < O; o0 += stride) {
        const int o = o0 + sub;
        const bool live = o < O;
        float acc[BD_GEMV_MAX_S];
        #pragma unroll
        for (int r = 0; r < BD_GEMV_MAX_S; r++) acc[r] = 0.f;
        if (live) {
            for (int q = ln; q < nb; q += LPR) {
                for (int r = 0; r < S; r++) {
                    const BdX X = {gq + (size_t)r * qr, gdx + (size_t)r * nb, nullptr, qr, nb};
                    bdi_q8_step_mt16(W, nk128, o, (bd_u32)q, X, &acc[r]);
                }
            }
        }
        for (int r = 0; r < S; r++) {
            float v = acc[r];
            #pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
            if (ln == 0 && live) y[(size_t)r * O + o] = v;
        }
    }
}
static int ink2_q8_mt16_sn_launch(DeviceContext *ctx, float *y, const float *x, const void *W,
                                  int I, int O, int S, cudaStream_t st) {
    if (!ctx || S < 1 || S > BD_GEMV_MAX_S || I < 128 || (I & 127) || O < 16 || (O & 15)) return 0;
    const int lpr = bd_lpr(I);
    if (lpr != 8 && lpr != 16 && lpr != 32) return 0;
    uint4 *gq = (uint4 *)bd_xq_scratch(st, bd_x_bytes(I, S));
    if (!gq) gq = ink2_dec_xq_buf(ctx, bd_x_bytes(I, S), st);
    if (!gq) return 0;
    bdx_quant_launch(x, S, I, I, gq, st);
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)S * bd_xq_row(I));
    const int rows_b = 4 * (32 / lpr);
    int bx = (O + rows_b - 1) / rows_b;
    if (bx > 65535) bx = 65535;
    const Ink2Q8MicroTile16x128 *Wm = (const Ink2Q8MicroTile16x128 *)W;
    if (lpr == 16) coli_launch(bd_gemv_q8_mt16_sn_k<16>, (unsigned)bx, 128, 0, st, y, Wm, gq, gdx, I, O, S);
    else if (lpr == 8) coli_launch(bd_gemv_q8_mt16_sn_k<8>, (unsigned)bx, 128, 0, st, y, Wm, gq, gdx, I, O, S);
    else coli_launch(bd_gemv_q8_mt16_sn_k<32>, (unsigned)bx, 128, 0, st, y, Wm, gq, gdx, I, O, S);
    return 1;
}
extern "C" int coli_cuda_ink2_q8_s1_preq_async(ColiCudaTensor *t, const void *xq8, float *y, void *stream) {
    if (fault_injected()) return 0;
    if (!t || !xq8 || !y || t->fmt != 108 || t->I < 32 || (t->I & 31) || t->O < 1) return -1;
    static int exact = -1;
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
    }
    if (exact) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || !ctx->ink2_decode_fast || !select_ctx(ctx)) return -1;
    const uint4 *gq = (const uint4 *)xq8;
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)bd_xq_row(t->I));
    if (!ink2_q8_s1_preq_go(ctx, y, (const bd_u32 *)t->weights, gq, gdx, t->I, t->O, t->row_words, t->planar == 16, (cudaStream_t)stream)) return -1;
    return cuda_ok(cudaGetLastError(), "ink2 q8 s1 preq launch") ? 1 : 0;
}

struct Ink2Q8Mat5 {
    const bd_u32 *W[5];
    float *y[5];
    int off[6];
    int x_idx[5];
    int rw, I;
};
__global__ static void __launch_bounds__(256)
bd_gemv_q8_5mat_tile16_s1_k(Ink2Q8Mat5 m, const uint4 *gq, const float *gdx) {
    COLI_PDL_WAIT();
    const int first = (int)blockIdx.x * 16;
    const int j = (first >= m.off[1]) + (first >= m.off[2]) + (first >= m.off[3]) + (first >= m.off[4]);
    const int x = m.x_idx[j];
    ink2_q8_tile16_s1<2304>(m.y[j], m.W[j], first - m.off[j],
                           gq + x * bd_xq_row(2304), gdx + x * (2304 / 32));
}
template <int LPR, bool P16 = false>
__global__ static void __launch_bounds__(128, (P16 ? 8 : 10))
bd_gemv_q8_5mat_s1_k(Ink2Q8Mat5 m, const uint4 *__restrict__ gq, const float *__restrict__ gdx) {
    COLI_PDL_WAIT();
    constexpr int RPS = 32 / LPR;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane / LPR, ln = lane & (LPR - 1);
    const int nb = m.I >> 5, qr = bd_xq_row(m.I), Otot = m.off[5];
    const int stride = (int)gridDim.x * 4 * RPS;
    for (int u0 = ((int)blockIdx.x * 4 + warp) * RPS; u0 < Otot; u0 += stride) {
        const int u = u0 + sub;
        const bool live = u < Otot;
        int mi = 0;
        if (u >= m.off[1]) mi = 1;
        if (u >= m.off[2]) mi = 2;
        if (u >= m.off[3]) mi = 3;
        if (u >= m.off[4]) mi = 4;
        const int o = u - m.off[mi];
        float acc = 0.f;
        if (live) {
            const int xi = m.x_idx[mi];
            const BdX X = {gq + (size_t)xi * qr, gdx + (size_t)xi * nb, nullptr, qr, nb};
            if constexpr (P16) {
                const int nk128 = m.I >> 7;
                for (int q = ln; q < nb; q += LPR)
                    bdi_q8_step_mt16((const Ink2Q8MicroTile16x128 *)m.W[mi], nk128, o, (bd_u32)q, X, &acc);
            } else {
                const bd_u32 *Wr = m.W[mi] + (size_t)o * m.rw;
                for (int q = ln; q < nb; q += LPR) bdi_q8_step_9w<1>(Wr, (bd_u32)q, X, 1, &acc);
            }
        }
        #pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1) acc += bd_shfl_xor(acc, off);
        if (ln == 0 && live) m.y[mi][o] = acc;
    }
}
static int ink2_qkrvag_s1_go(const DeviceContext *ctx, ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                             ColiCudaTensor *tr, ColiCudaTensor *tag,
                             const uint4 *gq, const float *gdx, int nmat,
                             float *yq, float *yk, float *yv, float *yr, float *ygt, cudaStream_t st) {
    ColiCudaTensor *ts[5] = {tq, tk, tv, tr, tag};
    const int I = tq->I, rw = tq->row_words, p16 = (tq->planar == 16);
    if (p16 && (I & 127)) return -1;
    for (int j = 0; j < 5; j++) {
        if (ts[j]->planar != tq->planar || (p16 && (ts[j]->O & 15))) return -1;
    }
    const int lpr = bd_lpr(I);
    if (lpr != 8 && lpr != 16 && lpr != 32) return -1;
    const int sep = (nmat == 3) ? 1 : 0;
    Ink2Q8Mat5 m{};
    float *ys[5] = {yq, yk, yv, yr, ygt};
    int cur = 0;
    for (int j = 0; j < 5; j++) {
        m.W[j] = (const bd_u32 *)ts[j]->weights;
        m.y[j] = ys[j];
        m.off[j] = cur;
        cur += ts[j]->O;
        m.x_idx[j] = (sep && j == 1) ? 1 : (sep && j == 2) ? 2 : 0;
    }
    m.off[5] = cur; m.rw = rw; m.I = I;
    if (p16 && I == 2304 && ctx->device_profile == Q36_GPU_L4) {
        coli_launch(bd_gemv_q8_5mat_tile16_s1_k, (unsigned)(cur / 16), 256, 0, st, m, gq, gdx);
        return cuda_ok(cudaGetLastError(), "ink2 q8 planar 5mat launch");
    }
    const int rows_b = 4 * (32 / lpr);
    int bx = (cur + rows_b - 1) / rows_b;
    if (bx > 65535) bx = 65535;
    #define INK2_5M(L_) do { \
        if (p16) coli_launch(bd_gemv_q8_5mat_s1_k<L_, true>,  (unsigned)bx, 128, 0, st, m, gq, gdx); \
        else     coli_launch(bd_gemv_q8_5mat_s1_k<L_, false>, (unsigned)bx, 128, 0, st, m, gq, gdx); \
    } while (0)
    if (lpr == 16) INK2_5M(16);
    else if (lpr == 8) INK2_5M(8);
    else INK2_5M(32);
    #undef INK2_5M
    return cuda_ok(cudaGetLastError(), "ink2 q8 5mat s1 launch") ? 1 : 0;
}
extern "C" int coli_cuda_ink2_qkrvag_s1_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                              ColiCudaTensor *tr, ColiCudaTensor *tag,
                                              const float *xq, const float *xk, const float *xv,
                                              float *yq, float *yk, float *yv, float *yr, float *ygt, void *stream) {
    if (fault_injected()) return 0;
    if (!tq || !tk || !tv || !tr || !tag || !xq || !xk || !xv || !yq || !yk || !yv || !yr || !ygt) return -1;
    static int exact = -1;
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
    }
    if (exact) return -1;
    DeviceContext *ctx = find_ctx(tq->device);
    if (!ctx || !ctx->ink2_decode_fast || !select_ctx(ctx)) return -1;
    ColiCudaTensor *ts[5] = {tq, tk, tv, tr, tag};
    const int I = tq->I, rw = tq->row_words;
    if (I < 32 || (I & 31) || (((uintptr_t)xq | (uintptr_t)xk | (uintptr_t)xv) & 15)) return -1;
    for (int j = 0; j < 5; j++)
        if (ts[j]->device != tq->device || ts[j]->fmt != 108 || ts[j]->I != I || ts[j]->row_words != rw || ts[j]->O < 1) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const int sep = (xk != xq || xv != xq) ? 1 : 0;
    const int nmat = sep ? 3 : 1;
    uint4 *gq = ink2_dec_xq_buf(ctx, bd_xq_q8_bytes(I, nmat), st);
    if (!gq) return -1;
    const int nb = I >> 5, qr = bd_xq_row(I);
    float *gdx = reinterpret_cast<float *>(gq + (size_t)nmat * qr);
    coli_launch(bd_gemv_q8_quant_s1_k, (unsigned)((nmat * nb + 255) / 256), 256, 0, st, xq, xk, xv, nmat, I, gq, gdx);
    return ink2_qkrvag_s1_go(ctx, tq, tk, tv, tr, tag, gq, gdx, nmat, yq, yk, yv, yr, ygt, st);
}
extern "C" int coli_cuda_ink2_qkrvag_s1_preq_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                                   ColiCudaTensor *tr, ColiCudaTensor *tag,
                                                   const void *xq8, int nmat,
                                                   float *yq, float *yk, float *yv, float *yr, float *ygt, void *stream) {
    if (fault_injected()) return 0;
    if (!tq || !tk || !tv || !tr || !tag || !xq8 || (nmat != 1 && nmat != 3) || !yq || !yk || !yv || !yr || !ygt) return -1;
    static int exact = -1;
    if (exact < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_FLOAT"), *q = std::getenv("GQ_EXACT");
        exact = (e && *e == '1') || (q && *q == '1');
    }
    if (exact) return -1;
    DeviceContext *ctx = find_ctx(tq->device);
    if (!ctx || !ctx->ink2_decode_fast || !select_ctx(ctx)) return -1;
    ColiCudaTensor *ts[5] = {tq, tk, tv, tr, tag};
    const int I = tq->I, rw = tq->row_words;
    if (I < 32 || (I & 31)) return -1;
    for (int j = 0; j < 5; j++)
        if (ts[j]->device != tq->device || ts[j]->fmt != 108 || ts[j]->I != I || ts[j]->row_words != rw || ts[j]->O < 1) return -1;
    const uint4 *gq = (const uint4 *)xq8;
    const float *gdx = reinterpret_cast<const float *>(gq + (size_t)nmat * bd_xq_row(I));
    return ink2_qkrvag_s1_go(ctx, tq, tk, tv, tr, tag, gq, gdx, nmat, yq, yk, yv, yr, ygt, (cudaStream_t)stream);
}

/* ---- the prompt's Q8_0 projections (HMMA, IMMA) -------------------------------------------------- */

/* sep = 1: nq, nk and nv converted from FP32 to FP16 (xh0, xh1, xh2) in one launch */
__global__ static void hcm_half_3_k(const float4 *__restrict__ x0, const float4 *__restrict__ x1, const float4 *__restrict__ x2,
                                    uint2 *__restrict__ y0, uint2 *__restrict__ y1, uint2 *__restrict__ y2, long long n4) {
    COLI_PDL_WAIT();
#if HCM_BODY
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 *x = blockIdx.y == 0 ? x0 : blockIdx.y == 1 ? x1 : x2;
    uint2 *y = blockIdx.y == 0 ? y0 : blockIdx.y == 1 ? y1 : y2;
    float4 v = x[i];
    y[i] = make_uint2(bd_h2u(__halves2half2(hcg_h(v.x), hcg_h(v.y))), bd_h2u(__halves2half2(hcg_h(v.z), hcg_h(v.w))));
#else
    (void)x0; (void)x1; (void)x2; (void)y0; (void)y1; (void)y2; (void)n4;
#endif
}

/* the prompt's five Q8_0 projections (Q, AG, K, V, R) in one launch, with hcm_body<8, BM, 128> as it is, a branchless
 * ALIGNED_O epilogue, and the split-K summed in L2 by the last CTA (no hcm_sum_k launch) */
struct Ink2Dense5Mat {
    struct Mat {
        float *y, *part;
        unsigned *sem;
        const __half *xh;
        const bd_u32 *w;
        int rw, O, ns, kc, gx, gy, blk0, align_o;
    } m[5];
    int n_mats, S, I;
};
template<int BM, bool P16 = false>
__global__ static void __launch_bounds__(256, (HcmTile<BM, 128>::MINB))
hcm_dense_q8_5mat_k(Ink2Dense5Mat P) {
    COLI_PDL_WAIT();
#if HCM_BODY
    const int b = (int)blockIdx.x;
    int k = P.n_mats - 1;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i + 1 < P.n_mats && b < P.m[i + 1].blk0) { k = i; break; }
    const auto &M = P.m[k];
    const int rem = b - M.blk0, gxy = M.gx * M.gy;
    const int bz = rem / gxy, r2 = rem - bz * gxy, by = r2 / M.gx, bx = r2 - by * M.gx;
    const int m0 = by * BM, rows = P.S - m0 < BM ? P.S - m0 : BM, n0 = bx * 128, kb0 = bz * M.kc;
    const int nk = (P.I - kb0 < M.kc ? P.I - kb0 : M.kc) / HCM_BK;
    const bool sk = (M.ns > 1 && M.sem != nullptr);
    const size_t tile_id = (size_t)r2;
    float *tile_part = sk ? (M.part + tile_id * (size_t)M.ns * (BM * 128)) : nullptr;
    float *ydst = sk ? (tile_part + (size_t)bz * (BM * 128)) : (M.ns > 1 ? (M.part + (size_t)bz * P.S * M.O) : M.y);
    HcmArgs A = {ydst, sk ? 128 : M.O, nullptr, M.xh, P.I, nullptr,
                 m0, rows, n0, kb0, nk, M.w, nullptr, M.rw, M.O, nullptr, nullptr, 0.f, sk};
    hcm_body<8, BM, 128, false, false, true, false, P16>(A);
    if (sk) ink2_last_cta_sum_l2<256, BM, 128>(M.y, M.O, m0, rows, n0, M.O, tile_part, M.ns, M.sem + tile_id);
#else
    (void)P;
#endif
}

/* a coalesced uint4 epilogue, and the IMMA.16832 kernels on the INT8 tensor cores for the five matrices and for O_proj
 * and the dense Q8_0 matrices */
struct Ink2Imma5Mat {
    struct Mat {
        float *y, *part;
        unsigned *sem;
        const char *xi8;
        const Ink2Q8MicroTile16x128 *w;
        int O, ns, kc, gx, gy, blk0;
    } m[5];
    size_t x_row_bytes;
    int n_mats, S, I;
};

#if HCM_BODY
template<int BM>
__device__ __forceinline__ void ink2_imma_epi_store(
        float *ydst, int ldy, bool sk, int m0, int M, int n0, int O,
        const float (&acc)[4][128 / (8 / (BM / 64)) / 8][4], unsigned char *smem) {
    constexpr int WR = BM / 64, WC = 8 / WR, WN = 128 / WC, NJ = WN / 8;
    constexpr int EPI_STR = 136, PHASES = BM / 32; /* 32 * 136 * 4 = 17,408 B <= 22,528 B */
    float *epi = reinterpret_cast<float *>(smem);
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5;
    const int g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int live_groups = M > wr * 64 ? (M - wr * 64 + 15) / 16 : 0;
    const int ni_live = live_groups < 4 ? live_groups : 4;
    __syncthreads();
    #pragma unroll
    for (int ph = 0; ph < PHASES; ph++) {
        const int r_base = ph * 32;
        const int m_ph = M > r_base ? (M - r_base < 32 ? M - r_base : 32) : 0;
        if (m_ph <= 0) break;
        const int tgt_wr = ph >> 1, i_lo = (ph & 1) * 2;
        if (wr == tgt_wr) {
            #pragma unroll
            for (int ii = 0; ii < 2; ii++) {
                const int i = i_lo + ii;
                if (i < ni_live) {
                    #pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        #pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            const int r = ii * 16 + g + (e < 2 ? 0 : 8);
                            const int c = wc * WN + j * 8 + tig * 2;
                            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(acc[i][j][e], acc[i][j][e + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = t; idx < m_ph * 32; idx += 256) {
            const int r = idx >> 5, c4 = idx & 31;
            const int col = c4 * 4;
            if (sk || n0 + col + 3 < O) {
                const size_t r_dst = sk ? (size_t)(r_base + r) : (size_t)(m0 + r_base + r);
                const size_t c_dst = sk ? (size_t)col          : (size_t)(n0 + col);
                *reinterpret_cast<uint4 *>(ydst + r_dst * (size_t)ldy + c_dst) =
                    *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + col);
            }
        }
        if (ph + 1 < PHASES) __syncthreads();
    }
}
#endif

template<int BM>
__global__ static void __launch_bounds__(256, (Ink2ImmaQ8Trait<BM>::MINB))
hcm_imma_q8_5mat_k(Ink2Imma5Mat P) {
    COLI_PDL_WAIT();
#if HCM_BODY
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    float acc[4][128 / (8 / (BM / 64)) / 8][4];
    {
        const int b0 = (int)blockIdx.x;
        int k0 = P.n_mats - 1;
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i + 1 < P.n_mats && b0 < P.m[i + 1].blk0) { k0 = i; break; }
        const auto &M0 = P.m[k0];
        const int rem0 = b0 - M0.blk0, gxy0 = M0.gx * M0.gy;
        const int bz0 = rem0 / gxy0, r2_0 = rem0 - bz0 * gxy0, by0 = r2_0 / M0.gx, bx0 = r2_0 - by0 * M0.gx;
        const int m0_ = by0 * BM, rows_ = P.S - m0_ < BM ? P.S - m0_ : BM, n0_ = bx0 * 128, kb0_ = bz0 * M0.kc;
        const int nk_ = (P.I - kb0_ < M0.kc ? P.I - kb0_ : M0.kc) / 32;
        ink2_imma_q8_mma_loop<BM, false>(acc, hcm_sm, M0.xi8, P.x_row_bytes, nullptr, -1, m0_, rows_,
                                         M0.w, nullptr, n0_, M0.O, kb0_, nk_, P.I);
    }
    asm volatile("" ::: "memory");
    int b = (int)blockIdx.x;
    asm("" : "+r"(b));
    int k = P.n_mats - 1;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i + 1 < P.n_mats && b < P.m[i + 1].blk0) { k = i; break; }
    const auto &M = P.m[k];
    const int rem = b - M.blk0, gxy = M.gx * M.gy;
    const int bz = rem / gxy, r2 = rem - bz * gxy, by = r2 / M.gx, bx = r2 - by * M.gx;
    const int m0 = by * BM, rows = P.S - m0 < BM ? P.S - m0 : BM, n0 = bx * 128;
    const bool sk = (M.ns > 1 && M.sem != nullptr);
    const size_t tile_id = (size_t)r2;
    float *tile_part = sk ? (M.part + tile_id * (size_t)M.ns * (BM * 128)) : nullptr;
    float *ydst = sk ? (tile_part + (size_t)bz * (BM * 128)) : (M.ns > 1 ? (M.part + (size_t)bz * P.S * M.O) : M.y);
    ink2_imma_epi_store<BM>(ydst, sk ? 128 : M.O, sk, m0, rows, n0, M.O, acc, hcm_sm);
    if (sk) ink2_last_cta_sum_l2<256, BM, 128>(M.y, M.O, m0, rows, n0, M.O, tile_part, M.ns, M.sem + tile_id);
#else
    (void)P;
#endif
}

template<int BM>
__global__ static void __launch_bounds__(256, (Ink2ImmaQ8Trait<BM>::MINB))
hcm_imma_q8_l2sk_k(float *__restrict__ y, float *__restrict__ part, unsigned *__restrict__ sem,
                   const char *__restrict__ xi8, size_t x_row_bytes,
                   const Ink2Q8MicroTile16x128 *__restrict__ w,
                   int S, int I, int O, int kc, int ns) {
    COLI_PDL_WAIT();
#if HCM_BODY
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y, bz = (int)blockIdx.z;
    const int m0 = by * BM, rows = S - m0 < BM ? S - m0 : BM, n0 = bx * 128, kb0 = bz * kc;
    const int nk = (I - kb0 < kc ? I - kb0 : kc) / 32;
    const bool sk = (ns > 1 && sem != nullptr);
    const size_t tile_id = (size_t)by * gridDim.x + (size_t)bx;
    float *tile_part = sk ? (part + tile_id * (size_t)ns * (BM * 128)) : nullptr;
    float *ydst = sk ? (tile_part + (size_t)bz * (BM * 128)) : (ns > 1 ? (part + (size_t)bz * S * O) : y);
    float acc[4][128 / (8 / (BM / 64)) / 8][4];
    ink2_imma_q8_mma_loop<BM, false>(acc, hcm_sm, xi8, x_row_bytes, nullptr, -1, m0, rows,
                                     w, nullptr, n0, O, kb0, nk, I);
    ink2_imma_epi_store<BM>(ydst, sk ? 128 : O, sk, m0, rows, n0, O, acc, hcm_sm);
    if (sk) ink2_last_cta_sum_l2<256, BM, 128>(y, O, m0, rows, n0, O, tile_part, ns, sem + tile_id);
#else
    (void)y; (void)part; (void)sem; (void)xi8; (void)x_row_bytes; (void)w; (void)S; (void)I; (void)O; (void)kc; (void)ns;
#endif
}

/* IMMA.16832 for O_proj when S, O, I and kc are multiples of 128 */
__global__ static void __launch_bounds__(256, 2)
hcm_imma_q8_l2sk_128_k(float *__restrict__ y, float *__restrict__ part, unsigned *__restrict__ sem,
                      const char *__restrict__ xi8, size_t x_row_bytes,
                      const Ink2Q8MicroTile16x128 *__restrict__ w,
                      int S, int I, int O, int kc, int ns) {
    COLI_PDL_WAIT();
#if HCM_BODY
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    float acc[4][4][4];
    {
        const int bx0 = (int)blockIdx.x, by0 = (int)blockIdx.y, bz0 = (int)blockIdx.z;
        const int m0_ = by0 * 128, n0_ = bx0 * 128, kb0_ = bz0 * kc;
        const int nk_ = (I - kb0_ < kc ? I - kb0_ : kc) >> 5;
        ink2_imma_q8_mma_loop_128(acc, hcm_sm, xi8, x_row_bytes, m0_, w, n0_, kb0_, nk_, I);
    }
    asm volatile("" ::: "memory");
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y, bz = (int)blockIdx.z;
    const int m0 = by * 128, n0 = bx * 128;
    const bool sk = (ns > 1 && sem != nullptr);
    const size_t tile_id = (size_t)by * gridDim.x + (size_t)bx;
    float *tile_part = sk ? (part + tile_id * (size_t)ns * (128 * 128)) : nullptr;
    float *ydst = sk ? (tile_part + (size_t)bz * (128 * 128)) : (ns > 1 ? (part + (size_t)bz * S * O) : y);
    ink2_imma_epi_store<128>(ydst, sk ? 128 : O, sk, m0, 128, n0, O, acc, hcm_sm);
    if (sk) ink2_last_cta_sum_l2_pre<256, 128, 128>(y, O, m0, 128, n0, O, tile_part, ns, sem + tile_id);
#else
    (void)y; (void)part; (void)sem; (void)xi8; (void)x_row_bytes; (void)w; (void)S; (void)I; (void)O; (void)kc; (void)ns;
#endif
}

/* IMMA.16832 for the five matrices when S, I, the five O and kc are multiples of 128: the main loop with the scales
 * multiplied before the IMMA, without spills, and the split-K from L2 with its slices loaded ahead */
__global__ static void __launch_bounds__(256, 2)
hcm_imma_q8_5mat_128_k(Ink2Imma5Mat P) {
    COLI_PDL_WAIT();
#if HCM_BODY
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    float acc[4][4][4];
    {
        const int b0 = (int)blockIdx.x;
        int k0 = P.n_mats - 1;
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i + 1 < P.n_mats && b0 < P.m[i + 1].blk0) { k0 = i; break; }
        const auto &M0 = P.m[k0];
        const int rem0 = b0 - M0.blk0, gxy0 = M0.gx * M0.gy;
        const int bz0 = rem0 / gxy0, r2_0 = rem0 - bz0 * gxy0, by0 = r2_0 / M0.gx, bx0 = r2_0 - by0 * M0.gx;
        const int m0_ = by0 * 128, n0_ = bx0 * 128, kb0_ = bz0 * M0.kc;
        const int nk_ = (P.I - kb0_ < M0.kc ? P.I - kb0_ : M0.kc) >> 5;
        ink2_imma_q8_mma_loop_128(acc, hcm_sm, M0.xi8, P.x_row_bytes, m0_, M0.w, n0_, kb0_, nk_, P.I);
    }
    asm volatile("" ::: "memory");
    int b = (int)blockIdx.x;
    asm("" : "+r"(b));
    int k = P.n_mats - 1;
    #pragma unroll
    for (int i = 0; i < 4; i++) if (i + 1 < P.n_mats && b < P.m[i + 1].blk0) { k = i; break; }
    const auto &M = P.m[k];
    const int rem = b - M.blk0, gxy = M.gx * M.gy;
    const int bz = rem / gxy, r2 = rem - bz * gxy, by = r2 / M.gx, bx = r2 - by * M.gx;
    const int m0 = by * 128, n0 = bx * 128;
    const bool sk = (M.ns > 1 && M.sem != nullptr);
    const size_t tile_id = (size_t)r2;
    float *tile_part = sk ? (M.part + tile_id * (size_t)M.ns * (128 * 128)) : nullptr;
    float *ydst = sk ? (tile_part + (size_t)bz * (128 * 128)) : (M.ns > 1 ? (M.part + (size_t)bz * P.S * M.O) : M.y);
    ink2_imma_epi_store<128>(ydst, sk ? 128 : M.O, sk, m0, 128, n0, M.O, acc, hcm_sm);
    if (sk) ink2_last_cta_sum_l2_pre<256, 128, 128>(M.y, M.O, m0, 128, n0, M.O, tile_part, M.ns, M.sem + tile_id);
#else
    (void)P;
#endif
}

/* ---- the prompt's f32 projections, the loop gate and the router ---------------------------------- */

/* the loop gate's inverse RMS scales of h and msg into r_hm[2][S] (8 KB at S = 1024), in place of the normed copy
 * ch->hn2 (18.87 MB); the 256-thread binary tree of cc_norm_reduce and ccg_ink2_norm_multi_k<true> */
__global__ static void __launch_bounds__(256)
ink2_rms_hm_k(const float *__restrict__ h, const float *__restrict__ msg, float *__restrict__ r_out, int S, float eps) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int s = (int)blockIdx.x, k = (int)blockIdx.y, tid = (int)threadIdx.x;
    const float *xs = (k == 0 ? h : msg) + (size_t)s * 2304;
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 9; j++) { const float v = xs[tid + j * 256]; acc += v * v; }
    red[tid] = acc;
    __syncthreads();
    #pragma unroll
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) r_out[(size_t)k * S + s] = 1.f / sqrtf(red[0] / 2304.f + eps);
}

/* the loop gate's down projection as a scaled TF32-split GEMM (I = 4608, O = 64, ns = 8, kc = 576: z < 4 reads h,
 * z >= 4 msg). The A fragment is scaled in registers, __fmul_rn(val, r_hm), before f32t_tf32: bit-identical to
 * norm_multi then f32t_gemm_k */
template<int BM>
__global__ static void __launch_bounds__(128, (BM == 32 ? 5 : 3))
f32t_gemm_lg_down_scaled_k(float *__restrict__ y, const float *__restrict__ h, const float *__restrict__ msg,
                           const float *__restrict__ r_hm, const float *__restrict__ w, int S) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, XA = BM * 64, WB = 64 * 64, WI = BM / 32;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int z = (int)blockIdx.z, m0 = (int)blockIdx.y * BM, kb0 = z * 576, nk = 576 / 16;
    const int half = z >> 2, xk0 = (z & 3) * 576;
    const float *xsrc = half ? msg : h;
    const float *rsrc = r_hm + (size_t)half * S;
    y += (size_t)z * S * 64;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    float rs[WI][2];
    #pragma unroll
    for (int i = 0; i < WI; i++) {
        int r0 = m0 + wr * (BM / 2) + i * 16 + g;
        rs[i][0] = (r0     < S) ? rsrc[r0]     : 0.f;
        rs[i][1] = (r0 + 8 < S) ? rsrc[r0 + 8] : 0.f;
    }
    #define LGDS_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        _Pragma("unroll") for (int q = 0; q < BM / 32; q++) { \
            int r_ = cr + 32 * q; bool ok_ = m0 + r_ < S; \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(xsrc + (size_t)(m0 + r_) * 2304 + xk0 + (kb_) * 16 + cc * 4) : (const void *)xsrc, ok_); \
        } \
        _Pragma("unroll") for (int q = 0; q < 2; q++) { \
            int r_ = cr + 32 * q; \
            hcm_cp16(base_ + XA + hcm_swz(r_, cc), (const void *)(w + (size_t)r_ * 4608 + kb0 + (kb_) * 16 + cc * 4), true); \
        } \
    } while (0)
    float tot[WI][4][4], cor[WI][4][4];
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { LGDS_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) LGDS_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            float acc_i[4][4];
            #pragma unroll
            for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r_[4], ah[4], al[4];
                hcm_ldm4(r_, xb + hcm_swz(wr * (BM / 2) + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float f = __fmul_rn(__uint_as_float(r_[e]), rs[i][e & 1]);
                    ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                }
                #pragma unroll
                for (int jp = 0; jp < 2; jp++) {
                    bd_u32 rb[4], bh[4], bl[4];
                    hcm_ldm4(rb, wb + hcm_swz(wc * 32 + jp * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { float f = __uint_as_float(rb[e]); bh[e] = f32t_tf32(f); bl[e] = f32t_tf32(f - __uint_as_float(bh[e])); }
                    #pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
                        const int j = jp * 2 + jj, o = 2 * jj;
                        f32t_mma(cor[i][j], ah, bl[o], bl[o + 1]);
                        f32t_mma(cor[i][j], al, bh[o], bh[o + 1]);
                        f32t_mma(acc_i[j],  ah, bh[o], bh[o + 1]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc_i[j][e];
        }
    }
    #undef LGDS_LD
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e += 2) {
        int r = m0 + wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), c = wc * 32 + j * 8 + tig * 2;
        if (r >= S) continue;
        float *yr = y + (size_t)r * 64 + c;
        yr[0] = tot[i][j][e] + cor[i][j][e];
        yr[1] = tot[i][j][e + 1] + cor[i][j][e + 1];
    }
#else
    (void)y; (void)h; (void)msg; (void)r_hm; (void)w; (void)S;
#endif
}

/* the prompt's loop gate in one pass over both weights (Wf and Wg), BM = 64, BN = 32 (I = 64, O = 2304, 16 KB of shared
 * memory: four blocks an SM). No ch->lf, no ch->lgv, no cc_ew_k: a 32K prompt saves 116 GB of DRAM traffic and 6,144
 * launches. y == h in place is safe */
__global__ static void __launch_bounds__(128, 4)
f32t_loopgate_pf_32_k(float *y, const float *__restrict__ x,
                      const float *__restrict__ wf, const float *__restrict__ wg,
                      const float *h, const float *__restrict__ msg, int S) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int O = 2304, XS = 2, XA = 64 * 64, WB = 32 * 64;
    __shared__ __align__(128) unsigned char sm[XS * (XA + 2 * WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    #define LG32_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + 2 * WB)); \
        _Pragma("unroll") for (int q = 0; q < 2; q++) { \
            int r_ = cr + 32 * q; bool ok_ = m0 + r_ < S; \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * 64 + (kb_) * 16 + cc * 4) : (const void *)x, ok_); \
        } \
        hcm_cp16(base_ + XA      + hcm_swz(cr, cc), (const void *)(wf + (size_t)(n0 + cr) * 64 + (kb_) * 16 + cc * 4), true); \
        hcm_cp16(base_ + XA + WB + hcm_swz(cr, cc), (const void *)(wg + (size_t)(n0 + cr) * 64 + (kb_) * 16 + cc * 4), true); \
    } while (0)
    LG32_LD(0, 0); asm volatile("cp.async.commit_group;\n");
    LG32_LD(1, 1); asm volatile("cp.async.commit_group;\n");
    float tot_f[2][2][4], cor_f[2][2][4], tot_g[2][2][4], cor_g[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++)
        tot_f[i][j][e] = cor_f[i][j][e] = tot_g[i][j][e] = cor_g[i][j][e] = 0.f;
    for (int kb = 0; kb < 4; kb++) {
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        const unsigned xb = s0 + (unsigned)((kb & 1) * (XA + 2 * WB)), wfb = xb + XA, wgb = wfb + WB;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float af[2][4], ag[2][4];
            #pragma unroll
            for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) af[j][e] = ag[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 ra[4], ah[4], al[4];
                hcm_ldm4(ra, xb + hcm_swz(wr * 32 + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(ra[e]); ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e])); }
                {
                    bd_u32 rb[4], bh[4], bl[4];
                    hcm_ldm4(rb, wfb + hcm_swz(wc * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { float f = __uint_as_float(rb[e]); bh[e] = f32t_tf32(f); bl[e] = f32t_tf32(f - __uint_as_float(bh[e])); }
                    f32t_mma(cor_f[i][0], ah, bl[0], bl[1]); f32t_mma(cor_f[i][0], al, bh[0], bh[1]); f32t_mma(af[0], ah, bh[0], bh[1]);
                    f32t_mma(cor_f[i][1], ah, bl[2], bl[3]); f32t_mma(cor_f[i][1], al, bh[2], bh[3]); f32t_mma(af[1], ah, bh[2], bh[3]);
                }
                {
                    bd_u32 rb[4], bh[4], bl[4];
                    hcm_ldm4(rb, wgb + hcm_swz(wc * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { float f = __uint_as_float(rb[e]); bh[e] = f32t_tf32(f); bl[e] = f32t_tf32(f - __uint_as_float(bh[e])); }
                    f32t_mma(cor_g[i][0], ah, bl[0], bl[1]); f32t_mma(cor_g[i][0], al, bh[0], bh[1]); f32t_mma(ag[0], ah, bh[0], bh[1]);
                    f32t_mma(cor_g[i][1], ah, bl[2], bl[3]); f32t_mma(cor_g[i][1], al, bh[2], bh[3]); f32t_mma(ag[1], ah, bh[2], bh[3]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) { tot_f[i][j][e] += af[j][e]; tot_g[i][j][e] += ag[j][e]; }
        }
        if (kb + 2 < 4) { __syncthreads(); LG32_LD(kb & 1, kb + 2); }
        asm volatile("cp.async.commit_group;\n");
    }
    #undef LG32_LD
    asm volatile("cp.async.wait_all;\n");
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e += 2) {
        int r = m0 + wr * 32 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * 16 + j * 8 + tig * 2;
        if (r >= S) continue;
        const size_t idx = (size_t)r * O + c;
        const float f0 = tot_f[i][j][e] + cor_f[i][j][e], f1 = tot_f[i][j][e + 1] + cor_f[i][j][e + 1];
        const float g0 = tot_g[i][j][e] + cor_g[i][j][e], g1 = tot_g[i][j][e + 1] + cor_g[i][j][e + 1];
        const float2 hv = *reinterpret_cast<const float2 *>(h + idx);
        const float2 mv = *reinterpret_cast<const float2 *>(msg + idx);
        *reinterpret_cast<float2 *>(y + idx) = make_float2(
            (1.f - tanhf(f0)) * hv.x + tanhf(g0) * mv.x,
            (1.f - tanhf(f1)) * hv.y + tanhf(g1) * mv.y);
    }
#else
    (void)y; (void)x; (void)wf; (void)wg; (void)h; (void)msg; (void)S;
#endif
}

/* the TF32-split GEMM for the prompt's narrow outputs (t_sink O = 24, wp_dconv O = 32, the router O = 128 with S <= 384),
 * with dev's (ns, kc) and the same tot += acc + cor arithmetic: bit-identical to f32t_gemm_k */
template<int BM, int BN, int MINB>
__global__ static void __launch_bounds__(128, MINB)
f32t_gemm_ink2_k(float *__restrict__ y, const float *__restrict__ x,
                 const float *__restrict__ w, int S, int I, int O, int kc) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, XA = BM * 64, WB = BN * 64, WI = BM / 32, WJ = BN / 16;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, kb0 = blockIdx.z * kc, K = I - kb0 < kc ? I - kb0 : kc, nk = (K + 15) / 16;
    y += (size_t)blockIdx.z * S * O;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3;
    #define F32I_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        _Pragma("unroll") for (int q = 0; q < BM / 32; q++) { \
            int r_ = cr + 32 * q, k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (m0 + r_ < S) && (k_ < kb0 + K); \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * I + k_) : (const void *)x, ok_); \
        } \
        _Pragma("unroll") for (int q = 0; q < BN / 32; q++) { \
            int r_ = cr + 32 * q, k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (n0 + r_ < O) && (k_ < kb0 + K); \
            hcm_cp16(base_ + XA + hcm_swz(r_, cc), ok_ ? (const void *)(w + (size_t)(n0 + r_) * I + k_) : (const void *)w, ok_); \
        } \
    } while (0)
    float tot[WI][WJ][4], cor[WI][WJ][4];
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { if (s < nk) F32I_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) F32I_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            float acc_i[WJ][4];
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r_[4], ah[4], al[4];
                hcm_ldm4(r_, xb + hcm_swz(wr * (BM / 2) + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(r_[e]); ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e])); }
                #pragma unroll
                for (int jp = 0; jp < WJ / 2; jp++) {
                    bd_u32 rb[4], bh[4], bl[4];
                    hcm_ldm4(rb, wb + hcm_swz(wc * (BN / 2) + jp * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { float f = __uint_as_float(rb[e]); bh[e] = f32t_tf32(f); bl[e] = f32t_tf32(f - __uint_as_float(bh[e])); }
                    #pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
                        const int j = jp * 2 + jj, o = 2 * jj;
                        f32t_mma(cor[i][j], ah, bl[o], bl[o + 1]);
                        f32t_mma(cor[i][j], al, bh[o], bh[o + 1]);
                        f32t_mma(acc_i[j],  ah, bh[o], bh[o + 1]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc_i[j][e];
        }
    }
    #undef F32I_LD
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
        int r = m0 + wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * (BN / 2) + j * 8 + tig * 2;
        if (r >= S) continue;
        float *yr = y + (size_t)r * O + c;
        if (c < O) yr[0] = tot[i][j][e] + cor[i][j][e];
        if (c + 1 < O) yr[1] = tot[i][j][e + 1] + cor[i][j][e + 1];
    }
#else
    (void)y; (void)x; (void)w; (void)S; (void)I; (void)O; (void)kc;
#endif
}

/* exact BF16 weights, 2xTF32 products and a split-K summed in L2 behind semaphores: no partial sums in DRAM, no
 * hcm_sum_k, half the weight bytes of FP32 */
template<int BM, int BN, int MINB>
__global__ static void __launch_bounds__(128, MINB)
f32t_bf16_noscr_k(float *__restrict__ y, float *__restrict__ part, unsigned *__restrict__ sem,
                  const float *__restrict__ x, const uint16_t *__restrict__ w_bf16,
                  int S, int I, int O, int kc, int ns) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, XA = BM * 64, WB = BN * 32, WI = BM / 32, WJ = BN / 16;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y, bz = (int)blockIdx.z;
    const int m0 = by * BM, M = S - m0 < BM ? S - m0 : BM, n0 = bx * BN, kb0 = bz * kc;
    const int K = I - kb0 < kc ? I - kb0 : kc, nk = (K + 15) / 16;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    #define F32B_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        _Pragma("unroll") for (int q = 0; q < BM / 32; q++) { \
            int r_ = cr + 32 * q, k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (m0 + r_ < S) && (k_ < kb0 + K); \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * I + k_) : (const void *)x, ok_); \
        } \
        if (BN == 64 || cr2 < 32) { \
            int kw_ = kb0 + (kb_) * 16 + cc2 * 8; bool wok_ = (n0 + cr2 < O) && (kw_ < kb0 + K); \
            hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), wok_ ? (const void *)(w_bf16 + (size_t)(n0 + cr2) * I + kw_) : (const void *)w_bf16, wok_); \
        } \
    } while (0)
    float tot[WI][WJ][4], cor[WI][WJ][4];
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { if (s < nk) F32B_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) F32B_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        bd_u32 bh0[2][WJ], bh1[2][WJ];
        #pragma unroll
        for (int jp = 0; jp < WJ / 2; jp++) {
            bd_u32 rb[4];
            hcm_ldm4(rb, wb + ink2_swz32(wc * (BN / 2) + jp * 16 + bn, bc));
            bf16_ldm_to_tf32(rb[0], lane, bh0[0][jp * 2 + 0], bh1[0][jp * 2 + 0]);
            bf16_ldm_to_tf32(rb[2], lane, bh0[0][jp * 2 + 1], bh1[0][jp * 2 + 1]);
            bf16_ldm_to_tf32(rb[1], lane, bh0[1][jp * 2 + 0], bh1[1][jp * 2 + 0]);
            bf16_ldm_to_tf32(rb[3], lane, bh0[1][jp * 2 + 1], bh1[1][jp * 2 + 1]);
        }
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            float acc_i[WJ][4];
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r_[4], ah[4], al[4];
                hcm_ldm4(r_, xb + hcm_swz(wr * (BM / 2) + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(r_[e]); ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e])); }
                #pragma unroll
                for (int j = 0; j < WJ; j++) {
                    f32t_mma(cor[i][j], al, bh0[kk][j], bh1[kk][j]);
                    f32t_mma(acc_i[j],  ah, bh0[kk][j], bh1[kk][j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc_i[j][e];
        }
    }
    #undef F32B_LD
    if (ns <= 1) {
        #pragma unroll
        for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int r = m0 + wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * (BN / 2) + j * 8 + tig * 2;
            if (r >= S) continue;
            float *yr = y + (size_t)r * O + c;
            if (c + 1 < O && !(O & 1) && (((uintptr_t)yr & 7u) == 0)) *reinterpret_cast<float2 *>(yr) = make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
            else {
                if (c < O) yr[0] = tot[i][j][e] + cor[i][j][e];
                if (c + 1 < O) yr[1] = tot[i][j][e + 1] + cor[i][j][e + 1];
            }
        }
    } else {
        const size_t tile_id = (size_t)by * gridDim.x + (size_t)bx;
        float *tile_part = part + tile_id * (size_t)ns * (BM * BN);
        float *my_part = tile_part + (size_t)bz * (BM * BN);
        #pragma unroll
        for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int rl = wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), cl = wc * (BN / 2) + j * 8 + tig * 2;
            if (rl < M) {
                *reinterpret_cast<float2 *>(my_part + rl * BN + cl) =
                    make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
            }
        }
        ink2_last_cta_sum_l2<128, BM, BN>(y, O, m0, M, n0, O, tile_part, ns, sem + tile_id);
    }
#else
    (void)y; (void)part; (void)sem; (void)x; (void)w_bf16; (void)S; (void)I; (void)O; (void)kc; (void)ns;
#endif
}

struct Ink2LgPrepArgs {
    const uint16_t *wd[3], *wf[3], *wg[3];
    const float *h[3], *vr0, *vr1;
    const float2 *sc[3];
    const float *r_msg[3], *r_h[3];
    float *part, *lz[3], *y[3];
    unsigned *sem;
    int S, n_gates, disc_part; /* bit 0: discard the partials; bit 1: reverse by, gs == 2 with __ldcs */
};

/* the loop gate's down projection for one gate or three scheduled together, BF16 + 2xTF32 with the split-K in L2
 * (I = 4608, O = 64, ns = 8, kc = 576). msg is rebuilt in registers from (vr0, vr1, sc): no msg[0..3], no ink2_rms_hm_k,
 * no partial sums in DRAM, no hcm_sum_k */
__global__ static void __launch_bounds__(128, 5)
f32t_lg_down_prep_bf16_k(Ink2LgPrepArgs P) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, XA = 32 * 64, WB = 64 * 32;
    __shared__ __align__(128) unsigned char sm[XS * (2 * XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int gi = (int)blockIdx.x >> 3, z = (int)blockIdx.x & 7;
    const int by = (int)blockIdx.y, gy = (int)gridDim.y, m0 = by * 32, M = P.S - m0 < 32 ? P.S - m0 : 32;
    const int kb0 = z * 576, nk = 576 / 16, half = z >> 2, xk0 = (z & 3) * 576;
    const uint16_t *wd = P.wd[gi];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int r0 = m0 + wr * 16 + g;
    float rs[2];
    float2 sc_r[2];
    if (!half) {
        const float *rh = P.r_h[gi];
        rs[0] = (r0     < P.S) ? rh[r0]     : 0.f;
        rs[1] = (r0 + 8 < P.S) ? rh[r0 + 8] : 0.f;
        sc_r[0] = sc_r[1] = make_float2(0.f, 0.f);
    } else {
        const float *rm = P.r_msg[gi];
        const float2 *sc = P.sc[gi];
        rs[0]   = (r0     < P.S) ? rm[r0]     : 0.f;
        rs[1]   = (r0 + 8 < P.S) ? rm[r0 + 8] : 0.f;
        sc_r[0] = (r0     < P.S) ? sc[r0]     : make_float2(0.f, 0.f);
        sc_r[1] = (r0 + 8 < P.S) ? sc[r0 + 8] : make_float2(0.f, 0.f);
    }
    const float *x0_src = half ? P.vr0 : P.h[gi];
    const float *x1_src = P.vr1;
    #define LGDP_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (2 * XA + WB)); \
        const bool ok_ = (m0 + cr < P.S); \
        const size_t xoff_ = (size_t)(m0 + cr) * 2304 + xk0 + (kb_) * 16 + cc * 4; \
        hcm_cp16(base_ + hcm_swz(cr, cc), ok_ ? (const void *)(x0_src + xoff_) : (const void *)x0_src, ok_); \
        if (half) hcm_cp16(base_ + XA + hcm_swz(cr, cc), ok_ ? (const void *)(x1_src + xoff_) : (const void *)x1_src, ok_); \
        hcm_cp16(base_ + 2 * XA + ink2_swz32(cr2, cc2), (const void *)(wd + (size_t)cr2 * 4608 + kb0 + (kb_) * 16 + cc2 * 8), true); \
    } while (0)
    float tot[4][4], cor[4][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[j][e] = cor[j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { LGDP_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) LGDP_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb0 = s0 + (unsigned)((kb % XS) * (2 * XA + WB)), xb1 = xb0 + XA, wb = xb0 + 2 * XA;
        bd_u32 bh0[2][4], bh1[2][4];
        #pragma unroll
        for (int jp = 0; jp < 2; jp++) {
            bd_u32 rb[4];
            hcm_ldm4(rb, wb + ink2_swz32(wc * 32 + jp * 16 + bn, bc));
            bf16_ldm_to_tf32(rb[0], lane, bh0[0][jp * 2 + 0], bh1[0][jp * 2 + 0]);
            bf16_ldm_to_tf32(rb[2], lane, bh0[0][jp * 2 + 1], bh1[0][jp * 2 + 1]);
            bf16_ldm_to_tf32(rb[1], lane, bh0[1][jp * 2 + 0], bh1[1][jp * 2 + 0]);
            bf16_ldm_to_tf32(rb[3], lane, bh0[1][jp * 2 + 1], bh1[1][jp * 2 + 1]);
        }
        float acc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            bd_u32 r0v[4], ah[4], al[4];
            hcm_ldm4(r0v, xb0 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
            if (!half) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float f = __fmul_rn(__uint_as_float(r0v[e]), rs[e & 1]);
                    ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                }
            } else {
                bd_u32 r1v[4];
                hcm_ldm4(r1v, xb1 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float2 scv = sc_r[e & 1];
                    const float mv = __fmaf_rn(scv.y, __uint_as_float(r1v[e]), __fmaf_rn(scv.x, __uint_as_float(r0v[e]), 0.f));
                    const float f = __fmul_rn(mv, rs[e & 1]);
                    ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                f32t_mma(cor[j], al, bh0[kk][j], bh1[kk][j]);
                f32t_mma(acc[j], ah, bh0[kk][j], bh1[kk][j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[j][e] += acc[j][e];
    }
    #undef LGDP_LD
    const size_t tile_id = (size_t)gi * (size_t)gy + (size_t)by;
    float *tile_part = P.part + tile_id * 8u * (32 * 64);
    float *my_part = tile_part + (size_t)z * (32 * 64);
    #pragma unroll
    for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e += 2) {
        const int rl = wr * 16 + g + (e < 2 ? 0 : 8), cl = wc * 32 + j * 8 + tig * 2;
        if (rl < M) {
            *reinterpret_cast<float2 *>(my_part + rl * 64 + cl) =
                make_float2(tot[j][e] + cor[j][e], tot[j][e + 1] + cor[j][e + 1]);
        }
    }
    ink2_last_cta_sum_l2<128, 32, 64>(P.lz[gi], 64, m0, M, 0, 64, tile_part, 8, P.sem + tile_id);
#else
    (void)P;
#endif
}

/* the loop gate's up projection for one gate or three, their rows scheduled in the same waves, BF16 + 2xTF32
 * (I = 64, O = 2304, 12 KiB of shared memory: four blocks an SM or more) */
__global__ static void __launch_bounds__(128, 4)
f32t_loopgate_prep_32_bf16_k(Ink2LgPrepArgs P) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int O = 2304, XS = 2, XA = 64 * 64, WB = 32 * 32;
    __shared__ __align__(128) unsigned char sm[XS * (XA + 2 * WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int gi = (int)blockIdx.x / 72, bx = (int)blockIdx.x - gi * 72;
    const int m0 = (int)blockIdx.y * 64, n0 = bx * 32;
    const float *x = P.lz[gi], *h_g = P.h[gi];
    const uint16_t *wf = P.wf[gi], *wg = P.wg[gi];
    const float2 *sc_g = P.sc[gi];
    float *y_g = P.y[gi];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    #define LG32B_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + 2 * WB)); \
        _Pragma("unroll") for (int q = 0; q < 2; q++) { \
            int r_ = cr + 32 * q; bool ok_ = m0 + r_ < P.S; \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * 64 + (kb_) * 16 + cc * 4) : (const void *)x, ok_); \
        } \
        if (cr2 < 32) hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), (const void *)(wf + (size_t)(n0 + cr2) * 64 + (kb_) * 16 + cc2 * 8), true); \
        else          hcm_cp16(base_ + XA + WB + ink2_swz32(cr2 - 32, cc2), (const void *)(wg + (size_t)(n0 + cr2 - 32) * 64 + (kb_) * 16 + cc2 * 8), true); \
    } while (0)
    LG32B_LD(0, 0); asm volatile("cp.async.commit_group;\n");
    LG32B_LD(1, 1); asm volatile("cp.async.commit_group;\n");
    float tot_f[2][2][4], cor_f[2][2][4], tot_g[2][2][4], cor_g[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++)
        tot_f[i][j][e] = cor_f[i][j][e] = tot_g[i][j][e] = cor_g[i][j][e] = 0.f;
    for (int kb = 0; kb < 4; kb++) {
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        const unsigned xb = s0 + (unsigned)((kb & 1) * (XA + 2 * WB)), wfb = xb + XA, wgb = wfb + WB;
        bd_u32 bhf0[2][2], bhf1[2][2], bhg0[2][2], bhg1[2][2];
        {
            bd_u32 rbf[4], rbg[4];
            hcm_ldm4(rbf, wfb + ink2_swz32(wc * 16 + bn, bc));
            hcm_ldm4(rbg, wgb + ink2_swz32(wc * 16 + bn, bc));
            bf16_ldm_to_tf32(rbf[0], lane, bhf0[0][0], bhf1[0][0]);
            bf16_ldm_to_tf32(rbf[2], lane, bhf0[0][1], bhf1[0][1]);
            bf16_ldm_to_tf32(rbf[1], lane, bhf0[1][0], bhf1[1][0]);
            bf16_ldm_to_tf32(rbf[3], lane, bhf0[1][1], bhf1[1][1]);
            bf16_ldm_to_tf32(rbg[0], lane, bhg0[0][0], bhg1[0][0]);
            bf16_ldm_to_tf32(rbg[2], lane, bhg0[0][1], bhg1[0][1]);
            bf16_ldm_to_tf32(rbg[1], lane, bhg0[1][0], bhg1[1][0]);
            bf16_ldm_to_tf32(rbg[3], lane, bhg0[1][1], bhg1[1][1]);
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            float af[2][4], ag[2][4];
            #pragma unroll
            for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) af[j][e] = ag[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 ra[4], ah[4], al[4];
                hcm_ldm4(ra, xb + hcm_swz(wr * 32 + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) { float f = __uint_as_float(ra[e]); ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e])); }
                f32t_mma(cor_f[i][0], al, bhf0[kk][0], bhf1[kk][0]); f32t_mma(af[0], ah, bhf0[kk][0], bhf1[kk][0]);
                f32t_mma(cor_f[i][1], al, bhf0[kk][1], bhf1[kk][1]); f32t_mma(af[1], ah, bhf0[kk][1], bhf1[kk][1]);
                f32t_mma(cor_g[i][0], al, bhg0[kk][0], bhg1[kk][0]); f32t_mma(ag[0], ah, bhg0[kk][0], bhg1[kk][0]);
                f32t_mma(cor_g[i][1], al, bhg0[kk][1], bhg1[kk][1]); f32t_mma(ag[1], ah, bhg0[kk][1], bhg1[kk][1]);
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) { tot_f[i][j][e] += af[j][e]; tot_g[i][j][e] += ag[j][e]; }
        }
        if (kb + 2 < 4) { __syncthreads(); LG32B_LD(kb & 1, kb + 2); }
        asm volatile("cp.async.commit_group;\n");
    }
    #undef LG32B_LD
    asm volatile("cp.async.wait_all;\n");
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e += 2) {
        int r = m0 + wr * 32 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * 16 + j * 8 + tig * 2;
        if (r >= P.S) continue;
        const size_t idx = (size_t)r * O + c;
        const float f0 = tot_f[i][j][e] + cor_f[i][j][e], f1 = tot_f[i][j][e + 1] + cor_f[i][j][e + 1];
        const float g0 = tot_g[i][j][e] + cor_g[i][j][e], g1 = tot_g[i][j][e + 1] + cor_g[i][j][e + 1];
        const float2 hv = *reinterpret_cast<const float2 *>(h_g + idx);
        const float2 v0 = *reinterpret_cast<const float2 *>(P.vr0 + idx);
        const float2 v1 = *reinterpret_cast<const float2 *>(P.vr1 + idx);
        const float2 scv = sc_g[r];
        const float mx = __fmaf_rn(scv.y, v1.x, __fmaf_rn(scv.x, v0.x, 0.f));
        const float my = __fmaf_rn(scv.y, v1.y, __fmaf_rn(scv.x, v0.y, 0.f));
        *reinterpret_cast<float2 *>(y_g + idx) = make_float2(
            (1.f - tanhf(f0)) * hv.x + tanhf(g0) * mx,
            (1.f - tanhf(f1)) * hv.y + tanhf(g1) * my);
    }
#else
    (void)P;
#endif
}

/* BF16 + 2xTF32 on 16x16 micro-tiles permuted [0,4,1,5,2,6,3,7], the split-K in L2, the RMSNorm's scale inline when
 * asked and the sum's slices loaded ahead; bit-identical */
template<int BM, int BN, int MINB, bool NORM_X, bool SUMPRE = false>
__global__ static void __launch_bounds__(128, MINB)
f32t_bf16_noscr_mt_k(float *__restrict__ y, float *__restrict__ part, unsigned *__restrict__ sem,
                     const float *__restrict__ x, const uint16_t *__restrict__ w_mt,
                     const float *__restrict__ w_norm, const float *__restrict__ r_norm,
                     int S, int I, int O, int kc, int ns, int swap_z) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 3, XA = BM * 64, WB = BN * 32, WI = BM / 32, WJ = BN / 16;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int bx = swap_z ? 0 : (int)blockIdx.x;
    const int bz = swap_z ? (int)blockIdx.x : (int)blockIdx.z;
    const int by = (int)blockIdx.y;
    const int gx_eff = swap_z ? 1 : (int)gridDim.x;
    const int m0 = by * BM, M = S - m0 < BM ? S - m0 : BM, n0 = bx * BN, kb0 = bz * kc;
    const int K = I - kb0 < kc ? I - kb0 : kc, nk = (K + 15) / 16, nk16_tot = I >> 4, k16_0 = kb0 >> 4;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    float rs[WI][2];
    if constexpr (NORM_X) {
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            const int r0 = m0 + wr * (BM / 2) + i * 16 + g;
            rs[i][0] = (r0     < S) ? __ldg(r_norm + r0)     : 0.f;
            rs[i][1] = (r0 + 8 < S) ? __ldg(r_norm + r0 + 8) : 0.f;
        }
    }
    #define F32MT_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        _Pragma("unroll") for (int q = 0; q < BM / 32; q++) { \
            int r_ = cr + 32 * q, k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (m0 + r_ < S) && (k_ < kb0 + K); \
            hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * I + k_) : (const void *)x, ok_); \
        } \
        if (BN == 64 || cr2 < 32) { \
            int n_abs_ = n0 + cr2, k16_ = k16_0 + (kb_); bool wok_ = ((kb_) * 16 + cc2 * 8 < K); \
            const uint16_t *wp_ = w_mt + (((size_t)(n_abs_ >> 4) * (size_t)nk16_tot + (size_t)k16_) << 8) + ((n_abs_ & 15) << 4) + (cc2 << 3); \
            hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), wok_ ? (const void *)wp_ : (const void *)w_mt, wok_); \
        } \
    } while (0)
    float tot[WI][WJ][4], cor[WI][WJ][4];
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { if (s < nk) F32MT_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) F32MT_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        bd_u32 bh0[2][WJ], bh1[2][WJ];
        #pragma unroll
        for (int jp = 0; jp < WJ / 2; jp++) {
            bd_u32 rb[4];
            hcm_ldm4(rb, wb + ink2_swz32(wc * (BN / 2) + jp * 16 + bn, bc));
            bf16_mt_to_tf32(rb[0], bh0[0][jp * 2 + 0], bh1[0][jp * 2 + 0]);
            bf16_mt_to_tf32(rb[2], bh0[0][jp * 2 + 1], bh1[0][jp * 2 + 1]);
            bf16_mt_to_tf32(rb[1], bh0[1][jp * 2 + 0], bh1[1][jp * 2 + 0]);
            bf16_mt_to_tf32(rb[3], bh0[1][jp * 2 + 1], bh1[1][jp * 2 + 1]);
        }
        float wn_pair[2][2];
        if constexpr (NORM_X) {
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int kc0 = kb0 + kb * 16 + kk * 8 + tig;
                wn_pair[kk][0] = (kc0     < kb0 + K) ? __ldg(w_norm + kc0)     : 0.f;
                wn_pair[kk][1] = (kc0 + 4 < kb0 + K) ? __ldg(w_norm + kc0 + 4) : 0.f;
            }
        }
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            float acc_i[WJ][4];
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r_[4], ah[4], al[4];
                hcm_ldm4(r_, xb + hcm_swz(wr * (BM / 2) + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float f = __uint_as_float(r_[e]);
                    if constexpr (NORM_X) f = __fmul_rn(__fmul_rn(f, wn_pair[kk][e >> 1]), rs[i][e & 1]);
                    ah[e] = f32t_tf32(f);
                    al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                }
                #pragma unroll
                for (int j = 0; j < WJ; j++) {
                    f32t_mma(cor[i][j], al, bh0[kk][j], bh1[kk][j]);
                    f32t_mma(acc_i[j],  ah, bh0[kk][j], bh1[kk][j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc_i[j][e];
        }
    }
    #undef F32MT_LD
    if (ns <= 1) {
        #pragma unroll
        for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int r = m0 + wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * (BN / 2) + j * 8 + tig * 2;
            if (r >= S) continue;
            float *yr = y + (size_t)r * O + c;
            if (c + 1 < O && !(O & 1) && (((uintptr_t)yr & 7u) == 0)) *reinterpret_cast<float2 *>(yr) = make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
            else {
                if (c < O) yr[0] = tot[i][j][e] + cor[i][j][e];
                if (c + 1 < O) yr[1] = tot[i][j][e + 1] + cor[i][j][e + 1];
            }
        }
    } else {
        const size_t tile_id = (size_t)by * (size_t)gx_eff + (size_t)bx;
        float *tile_part = part + tile_id * (size_t)ns * (BM * BN);
        float *my_part = tile_part + (size_t)bz * (BM * BN);
        #pragma unroll
        for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int rl = wr * (BM / 2) + i * 16 + g + (e < 2 ? 0 : 8), cl = wc * (BN / 2) + j * 8 + tig * 2;
            if (rl < M) {
                *reinterpret_cast<float2 *>(my_part + rl * BN + cl) =
                    make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
            }
        }
        if constexpr (SUMPRE)
            ink2_last_cta_sum_l2_pre<128, BM, BN>(y, O, m0, M, n0, O, tile_part, ns, sem + tile_id);
        else
            ink2_last_cta_sum_l2<128, BM, BN>(y, O, m0, M, n0, O, tile_part, ns, sem + tile_id);
    }
#else
    (void)y; (void)part; (void)sem; (void)x; (void)w_mt; (void)w_norm; (void)r_norm;
    (void)S; (void)I; (void)O; (void)kc; (void)ns; (void)swap_z;
#endif
}

/* a global layer's sink, k_wp and v_wp (O <= 32) as three problems of one launch, BF16 + 2xTF32 with the RMSNorm
 * inline; bit-identical */
struct Ink2F32Norm3Args {
    const float *x[3], *w_norm[3], *r_norm[3];
    const uint16_t *w_mt[3];
    float *y[3], *part[3];
    unsigned *sem[3];
    int O[3];
    int S, I, kc, ns;
};

template<bool SUMPRE>
__global__ static void __launch_bounds__(128, 6)
f32t_bf16_noscr_mt_3g_k(Ink2F32Norm3Args A) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int BM = 32, BN = 32, XS = 3, XA = BM * 64, WB = BN * 32, WJ = 2;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int p = (int)blockIdx.z;
    const int bz = (int)blockIdx.x, by = (int)blockIdx.y;
    const int S = A.S, I = A.I, O = A.O[p], kc = A.kc, ns = A.ns;
    const float *__restrict__ x = A.x[p];
    const uint16_t *__restrict__ w_mt = A.w_mt[p];
    const float *__restrict__ w_norm = A.w_norm[p];
    const float *__restrict__ r_norm = A.r_norm[p];
    float *__restrict__ y = A.y[p];
    const int m0 = by * BM, M = S - m0 < BM ? S - m0 : BM, kb0 = bz * kc;
    const int K = I - kb0 < kc ? I - kb0 : kc, nk = (K + 15) / 16, nk16_tot = I >> 4, k16_0 = kb0 >> 4;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    float rs[2];
    {
        const int r0 = m0 + wr * 16 + g;
        rs[0] = (r0     < S) ? __ldg(r_norm + r0)     : 0.f;
        rs[1] = (r0 + 8 < S) ? __ldg(r_norm + r0 + 8) : 0.f;
    }
    #define F32MT3_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        int k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (m0 + cr < S) && (k_ < kb0 + K); \
        hcm_cp16(base_ + hcm_swz(cr, cc), ok_ ? (const void *)(x + (size_t)(m0 + cr) * I + k_) : (const void *)x, ok_); \
        if (cr2 < 32) { \
            int k16_ = k16_0 + (kb_); bool wok_ = ((kb_) * 16 + cc2 * 8 < K); \
            const uint16_t *wp_ = w_mt + (((size_t)(cr2 >> 4) * (size_t)nk16_tot + (size_t)k16_) << 8) + ((cr2 & 15) << 4) + (cc2 << 3); \
            hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), wok_ ? (const void *)wp_ : (const void *)w_mt, wok_); \
        } \
    } while (0)
    float tot[WJ][4], cor[WJ][4];
    #pragma unroll
    for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[j][e] = cor[j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { if (s < nk) F32MT3_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) F32MT3_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        bd_u32 bh0[2][WJ], bh1[2][WJ];
        {
            bd_u32 rb[4];
            hcm_ldm4(rb, wb + ink2_swz32(wc * 16 + bn, bc));
            bf16_mt_to_tf32(rb[0], bh0[0][0], bh1[0][0]);
            bf16_mt_to_tf32(rb[2], bh0[0][1], bh1[0][1]);
            bf16_mt_to_tf32(rb[1], bh0[1][0], bh1[1][0]);
            bf16_mt_to_tf32(rb[3], bh0[1][1], bh1[1][1]);
        }
        float wn_pair[2][2];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            const int kc0 = kb0 + kb * 16 + kk * 8 + tig;
            wn_pair[kk][0] = (kc0     < kb0 + K) ? __ldg(w_norm + kc0)     : 0.f;
            wn_pair[kk][1] = (kc0 + 4 < kb0 + K) ? __ldg(w_norm + kc0 + 4) : 0.f;
        }
        float acc_i[WJ][4];
        #pragma unroll
        for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            bd_u32 r_[4], ah[4], al[4];
            hcm_ldm4(r_, xb + hcm_swz(wr * 16 + ar, 2 * kk + ac));
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                float f = __fmul_rn(__fmul_rn(__uint_as_float(r_[e]), wn_pair[kk][e >> 1]), rs[e & 1]);
                ah[e] = f32t_tf32(f);
                al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
            }
            #pragma unroll
            for (int j = 0; j < WJ; j++) {
                f32t_mma(cor[j],   al, bh0[kk][j], bh1[kk][j]);
                f32t_mma(acc_i[j], ah, bh0[kk][j], bh1[kk][j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[j][e] += acc_i[j][e];
    }
    #undef F32MT3_LD
    if (ns <= 1) {
        #pragma unroll
        for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int r = m0 + wr * 16 + g + (e < 2 ? 0 : 8), c = wc * 16 + j * 8 + tig * 2;
            if (r >= S) continue;
            float *yr = y + (size_t)r * O + c;
            if (c + 1 < O && !(O & 1) && (((uintptr_t)yr & 7u) == 0))
                *reinterpret_cast<float2 *>(yr) = make_float2(tot[j][e] + cor[j][e], tot[j][e + 1] + cor[j][e + 1]);
            else {
                if (c < O) yr[0] = tot[j][e] + cor[j][e];
                if (c + 1 < O) yr[1] = tot[j][e + 1] + cor[j][e + 1];
            }
        }
    } else {
        const size_t tile_id = (size_t)by;
        float *tile_part = A.part[p] + tile_id * (size_t)ns * (BM * BN);
        float *my_part = tile_part + (size_t)bz * (BM * BN);
        #pragma unroll
        for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            int rl = wr * 16 + g + (e < 2 ? 0 : 8), cl = wc * 16 + j * 8 + tig * 2;
            if (rl < M) {
                *reinterpret_cast<float2 *>(my_part + rl * BN + cl) =
                    make_float2(tot[j][e] + cor[j][e], tot[j][e + 1] + cor[j][e + 1]);
            }
        }
        if constexpr (SUMPRE)
            ink2_last_cta_sum_l2_pre<128, BM, BN>(y, O, m0, M, 0, O, tile_part, ns, A.sem[p] + tile_id);
        else
            ink2_last_cta_sum_l2<128, BM, BN>(y, O, m0, M, 0, O, tile_part, ns, A.sem[p] + tile_id);
    }
#else
    (void)A;
#endif
}

struct Ink2RouterFusedArgs {
    const float *x, *w_norm, *r_norm, *rbias;
    const uint16_t *w_mt;
    float *part, *weff_w;
    unsigned *sem_k, *sem_win;
    int *d_cur_zero, *pos_vm, *cnt_w;
    size_t rk_off;
    float rscale;
    int S, I, kc, ns, gy, disc_x;
};

/* the router's GEMM, BF16 + 2xTF32 on 256 threads (64x128) with the split-K in L2, then in the same kernel the top-8
 * of route_128 in shared memory, cur_zero by atomics, pos_vm, the L2 discard of part and x, and cnt_w written by the
 * last tile: one launch instead of five, bit-identical */
template<bool NORM_X>
__global__ static void __launch_bounds__(256, 2)
f32t_bf16_noscr_router_k(Ink2RouterFusedArgs R) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int BM = 64, BN = 128, XS = 3, XA = BM * 64, WB = BN * 32, WI = 2, WJ = 4;
    __shared__ __align__(128) unsigned char sm[XS * (XA + WB)];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int bz = (int)blockIdx.x, by = (int)blockIdx.y;
    const int m0 = by * BM, M = R.S - m0 < BM ? R.S - m0 : BM, kb0 = bz * R.kc;
    const int K = R.I - kb0 < R.kc ? R.I - kb0 : R.kc, nk = (K + 15) / 16, nk16_tot = R.I >> 4, k16_0 = kb0 >> 4;
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3;
    const int wr = warp >> 2, wc = warp & 3;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    float rs[WI][2];
    if constexpr (NORM_X) {
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            const int r0 = m0 + wr * 32 + i * 16 + g;
            rs[i][0] = (r0     < R.S) ? __ldg(R.r_norm + r0)     : 0.f;
            rs[i][1] = (r0 + 8 < R.S) ? __ldg(R.r_norm + r0 + 8) : 0.f;
        }
    }
    #define F32RT_LD(st_, kb_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * (XA + WB)); \
        int k_ = kb0 + (kb_) * 16 + cc * 4; bool ok_ = (m0 + cr < R.S) && (k_ < kb0 + K); \
        hcm_cp16(base_ + hcm_swz(cr, cc), ok_ ? (const void *)(R.x + (size_t)(m0 + cr) * R.I + k_) : (const void *)R.x, ok_); \
        int k16_ = k16_0 + (kb_); bool wok_ = ((kb_) * 16 + cc2 * 8 < K); \
        const uint16_t *wp_ = R.w_mt + (((size_t)(cr2 >> 4) * (size_t)nk16_tot + (size_t)k16_) << 8) + ((cr2 & 15) << 4) + (cc2 << 3); \
        hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), wok_ ? (const void *)wp_ : (const void *)R.w_mt, wok_); \
    } while (0)
    float tot[WI][WJ][4], cor[WI][WJ][4];
    #pragma unroll
    for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = cor[i][j][e] = 0.f;
    #pragma unroll
    for (int s = 0; s < XS - 1; s++) { if (s < nk) F32RT_LD(s, s); asm volatile("cp.async.commit_group;\n"); }
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    #pragma unroll 1
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        __syncthreads();
        { int nx = kb + XS - 1; if (nx < nk) F32RT_LD(nx % XS, nx); asm volatile("cp.async.commit_group;\n"); }
        const unsigned xb = s0 + (unsigned)((kb % XS) * (XA + WB)), wb = xb + XA;
        bd_u32 bh0[2][WJ], bh1[2][WJ];
        #pragma unroll
        for (int jp = 0; jp < 2; jp++) {
            bd_u32 rb[4];
            hcm_ldm4(rb, wb + ink2_swz32(wc * 32 + jp * 16 + bn, bc));
            bf16_mt_to_tf32(rb[0], bh0[0][jp * 2 + 0], bh1[0][jp * 2 + 0]);
            bf16_mt_to_tf32(rb[2], bh0[0][jp * 2 + 1], bh1[0][jp * 2 + 1]);
            bf16_mt_to_tf32(rb[1], bh0[1][jp * 2 + 0], bh1[1][jp * 2 + 0]);
            bf16_mt_to_tf32(rb[3], bh0[1][jp * 2 + 1], bh1[1][jp * 2 + 1]);
        }
        float wn_pair[2][2];
        if constexpr (NORM_X) {
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int kc0 = kb0 + kb * 16 + kk * 8 + tig;
                wn_pair[kk][0] = (kc0     < kb0 + K) ? __ldg(R.w_norm + kc0)     : 0.f;
                wn_pair[kk][1] = (kc0 + 4 < kb0 + K) ? __ldg(R.w_norm + kc0 + 4) : 0.f;
            }
        }
        #pragma unroll
        for (int i = 0; i < WI; i++) {
            float acc_i[WJ][4];
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) acc_i[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r_[4], ah[4], al[4];
                hcm_ldm4(r_, xb + hcm_swz(wr * 32 + i * 16 + ar, 2 * kk + ac));
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    float f = __uint_as_float(r_[e]);
                    if constexpr (NORM_X) f = __fmul_rn(__fmul_rn(f, wn_pair[kk][e >> 1]), rs[i][e & 1]);
                    ah[e] = f32t_tf32(f);
                    al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                }
                #pragma unroll
                for (int j = 0; j < WJ; j++) {
                    f32t_mma(cor[i][j], al, bh0[kk][j], bh1[kk][j]);
                    f32t_mma(acc_i[j],  ah, bh0[kk][j], bh1[kk][j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] += acc_i[j][e];
        }
    }
    #undef F32RT_LD

    float *tile_part = (R.ns > 1) ? (R.part + (size_t)by * (size_t)R.ns * (BM * BN)) : nullptr;
    if (R.ns > 1) {
        float *my_part = tile_part + (size_t)bz * (BM * BN);
        #pragma unroll
        for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
            const int rl = wr * 32 + i * 16 + g + (e < 2 ? 0 : 8), cl = wc * 32 + j * 8 + tig * 2;
            if (rl < M) {
                *reinterpret_cast<float2 *>(my_part + rl * BN + cl) =
                    make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
            }
        }
        __shared__ int s_last_k;
        __syncthreads();
        if (t == 0) {
            unsigned prev;
            asm volatile("atom.global.acq_rel.gpu.inc.u32 %0, [%1], %2;\n"
                         : "=r"(prev) : "l"(R.sem_k + by), "r"((unsigned)(R.ns - 1)) : "memory");
            s_last_k = (prev == (unsigned)(R.ns - 1));
        }
        __syncthreads();
        if (!s_last_k) return;
    } else {
        __syncthreads();
    }

    float (*s_lg)[128] = reinterpret_cast<float (*)[128]>(sm);
    float rb_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) rb_reg[k] = __ldg(R.rbias + k * 32 + lane);

    for (int hp = 0; hp < 2; hp++) {
        const int r_base = hp * 32;
        if (r_base >= M) break;
        const int rows_hp = (M - r_base < 32) ? (M - r_base) : 32;
        if (R.ns > 1) {
            const int base_idx = r_base * BN;
            for (int idx2 = t * 2; idx2 < rows_hp * BN; idx2 += 512) {
                const int off = base_idx + idx2;
                float2 v = *reinterpret_cast<const float2 *>(tile_part + off);
                for (int z = 1; z < R.ns; z++) {
                    const float2 vz = *reinterpret_cast<const float2 *>(tile_part + (size_t)z * (BM * BN) + off);
                    v.x += vz.x; v.y += vz.y;
                }
                *reinterpret_cast<float2 *>(&s_lg[0][0] + idx2) = v;
            }
        } else if (wr == hp) {
            #pragma unroll
            for (int i = 0; i < WI; i++) for (int j = 0; j < WJ; j++) for (int e = 0; e < 4; e += 2) {
                const int rl = i * 16 + g + (e < 2 ? 0 : 8), cl = wc * 32 + j * 8 + tig * 2;
                if (rl < rows_hp) {
                    *reinterpret_cast<float2 *>(&s_lg[rl][cl]) =
                        make_float2(tot[i][j][e] + cor[i][j][e], tot[i][j][e + 1] + cor[i][j][e + 1]);
                }
            }
        }
        __syncthreads();

        for (int rl = warp; rl < rows_hp; rl += 8) {
            const int s = m0 + r_base + rl;
            const float *lgr = s_lg[rl];
            float sig[4], sc[4];
            bool taken[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int e = k * 32 + lane;
                const float sg = 1.f / (1.f + expf(-lgr[e]));
                sig[k] = sg;
                sc[k] = __fadd_rn(sg, rb_reg[k]);
                taken[k] = false;
            }
            int my_pick = 0;
            float my_psig = 0.f, sum = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                float bv = -1e30f;
                int bi = -1;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int e = k * 32 + lane;
                    if (!taken[k] && sc[k] > bv) { bv = sc[k]; bi = e; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
                }
                const int chosen = (bi >= 0) ? bi : kk;
                const int owner_lane = chosen & 31, owner_k = chosen >> 5;
                float sv = 0.f;
                if (lane == owner_lane) {
                    sv = (owner_k == 0) ? sig[0] : (owner_k == 1) ? sig[1] : (owner_k == 2) ? sig[2] : sig[3];
                    if (owner_k == 0) taken[0] = true;
                    else if (owner_k == 1) taken[1] = true;
                    else if (owner_k == 2) taken[2] = true;
                    else taken[3] = true;
                }
                const float pk_sig = __shfl_sync(0xffffffffu, sv, owner_lane);
                sum = __fadd_rn(sum, pk_sig);
                if (lane == kk) { my_pick = chosen; my_psig = pk_sig; }
            }
            if (lane < 8) {
                const int e = my_pick;
                float w = my_psig;
                if (sum > 0.f) w = w / sum;
                w = w * R.rscale;
                const size_t j_loc = (size_t)s * 8u + (size_t)lane;
                R.weff_w[j_loc] = w;
                const int rel = atomicAdd(&R.d_cur_zero[e], 1);
                R.pos_vm[R.rk_off + j_loc] = (e << 16) | (rel & 0xffff);
            }
        }
        if (hp == 0 && M > 32) __syncthreads();
    }

    if (R.ns > 1 && (((uintptr_t)tile_part & 127u) == 0)) {
        const size_t part_lines = ((size_t)R.ns * (BM * BN) * sizeof(float)) >> 7;
        char *pb = reinterpret_cast<char *>(tile_part);
        for (size_t cl = (size_t)t; cl < part_lines; cl += 256u) ink2_discard_128b(pb + (cl << 7));
    }
    if (R.disc_x && R.I == 2304 && (((uintptr_t)R.x & 127u) == 0)) {
        const size_t x_lines = (size_t)M * 72u;
        char *xb_g = const_cast<char *>(reinterpret_cast<const char *>(R.x + (size_t)m0 * 2304u));
        for (size_t cl = (size_t)t; cl < x_lines; cl += 256u) ink2_discard_128b(xb_g + (cl << 7));
    }

    __shared__ int s_last_win;
    __syncthreads();
    __threadfence();
    if (t == 0) {
        if (R.gy <= 1) {
            s_last_win = 1;
        } else {
            unsigned prev_w;
            asm volatile("atom.global.acq_rel.gpu.inc.u32 %0, [%1], %2;\n"
                         : "=r"(prev_w) : "l"(R.sem_win), "r"((unsigned)(R.gy - 1)) : "memory");
            s_last_win = (prev_w == (unsigned)(R.gy - 1));
        }
    }
    __syncthreads();
    if (s_last_win && t < 128) {
        R.cnt_w[t] = R.d_cur_zero[t];
        R.d_cur_zero[t] = 0;
    }
#else
    (void)R;
#endif
}

/* the loop gate's down projection, BF16 + 2xTF32 on 16x16 permuted tiles, BK = 32, XS = 2, the split-K in L2: 18
 * barriers where the kernel above has 36, no SHFL.IDX; bit-identical */
template<bool HALF0_ONLY = false>
__global__ static void __launch_bounds__(128, 4)
f32t_lg_down_prep_bf16_mt_k(Ink2LgPrepArgs P) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 2, XA16 = 32 * 64, WB16 = 64 * 32, STG_B = 4 * XA16 + 2 * WB16;
    __shared__ __align__(128) unsigned char sm[XS * STG_B];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int gi = HALF0_ONLY ? ((int)blockIdx.x >> 2) : ((int)blockIdx.x >> 3);
    const int z  = HALF0_ONLY ? ((int)blockIdx.x & 3)  : ((int)blockIdx.x & 7);
    const int gy = (int)gridDim.y, by = (P.disc_part & 2) ? (gy - 1 - (int)blockIdx.y) : (int)blockIdx.y;
    const int m0 = by * 32, M = P.S - m0 < 32 ? P.S - m0 : 32;
    const int kb0 = z * 576, nk32 = 576 / 32, half = z >> 2, xk0 = (z & 3) * 576, k16_base = kb0 >> 4;
    const uint16_t *wd = P.wd[gi];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int r0 = m0 + wr * 16 + g;
    float rs[2];
    float2 sc_r[2];
    if (!half) {
        const float *rh = P.r_h[gi];
        rs[0] = (r0     < P.S) ? rh[r0]     : 0.f;
        rs[1] = (r0 + 8 < P.S) ? rh[r0 + 8] : 0.f;
        sc_r[0] = sc_r[1] = make_float2(0.f, 0.f);
    } else {
        const float *rm = P.r_msg[gi];
        const float2 *sc = P.sc[gi];
        rs[0]   = (r0     < P.S) ? rm[r0]     : 0.f;
        rs[1]   = (r0 + 8 < P.S) ? rm[r0 + 8] : 0.f;
        sc_r[0] = (r0     < P.S) ? sc[r0]     : make_float2(0.f, 0.f);
        sc_r[1] = (r0 + 8 < P.S) ? sc[r0 + 8] : make_float2(0.f, 0.f);
    }
    const float *x0_src = half ? P.vr0 : P.h[gi];
    const float *x1_src = P.vr1;
    #define LGDP2_LD(st_, kb32_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * STG_B); \
        const bool ok_ = (m0 + cr < P.S); \
        _Pragma("unroll") for (int sb_ = 0; sb_ < 2; sb_++) { \
            const int kb16_ = 2 * (kb32_) + sb_; \
            const size_t xoff_ = (size_t)(m0 + cr) * 2304u + (size_t)(xk0 + kb16_ * 16 + cc * 4); \
            hcm_cp16(base_ + (unsigned)(sb_ * XA16) + hcm_swz(cr, cc), ok_ ? (const void *)(x0_src + xoff_) : (const void *)x0_src, ok_); \
            if (half) hcm_cp16(base_ + (unsigned)((2 + sb_) * XA16) + hcm_swz(cr, cc), ok_ ? (const void *)(x1_src + xoff_) : (const void *)x1_src, ok_); \
            const uint16_t *wp_ = wd + (((size_t)(cr2 >> 4) * 288u + (size_t)(k16_base + kb16_)) << 8) + ((cr2 & 15) << 4) + (cc2 << 3); \
            hcm_cp16(base_ + (unsigned)(4 * XA16 + sb_ * WB16) + ink2_swz32(cr2, cc2), (const void *)wp_, true); \
        } \
    } while (0)
    float tot[4][4], cor[4][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[j][e] = cor[j][e] = 0.f;
    LGDP2_LD(0, 0); asm volatile("cp.async.commit_group;\n");
    for (int kb32 = 0; kb32 < nk32; kb32++) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (kb32 + 1 < nk32) { LGDP2_LD((kb32 + 1) & 1, kb32 + 1); asm volatile("cp.async.commit_group;\n"); }
        const unsigned st_b = s0 + (unsigned)((kb32 & 1) * STG_B);
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            const unsigned xb0 = st_b + (unsigned)(sb * XA16);
            const unsigned xb1 = st_b + (unsigned)((2 + sb) * XA16);
            const unsigned wb  = st_b + (unsigned)(4 * XA16 + sb * WB16);
            bd_u32 bh0[2][4], bh1[2][4];
            #pragma unroll
            for (int jp = 0; jp < 2; jp++) {
                bd_u32 rb[4];
                hcm_ldm4(rb, wb + ink2_swz32(wc * 32 + jp * 16 + bn, bc));
                bf16_mt_to_tf32(rb[0], bh0[0][jp * 2 + 0], bh1[0][jp * 2 + 0]);
                bf16_mt_to_tf32(rb[2], bh0[0][jp * 2 + 1], bh1[0][jp * 2 + 1]);
                bf16_mt_to_tf32(rb[1], bh0[1][jp * 2 + 0], bh1[1][jp * 2 + 0]);
                bf16_mt_to_tf32(rb[3], bh0[1][jp * 2 + 1], bh1[1][jp * 2 + 1]);
            }
            float acc[4][4];
            #pragma unroll
            for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                bd_u32 r0v[4], ah[4], al[4];
                hcm_ldm4(r0v, xb0 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
                if (!half) {
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float f = __fmul_rn(__uint_as_float(r0v[e]), rs[e & 1]);
                        ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                    }
                } else {
                    bd_u32 r1v[4];
                    hcm_ldm4(r1v, xb1 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float2 scv = sc_r[e & 1];
                        const float mv = __fmaf_rn(scv.y, __uint_as_float(r1v[e]), __fmaf_rn(scv.x, __uint_as_float(r0v[e]), 0.f));
                        const float f = __fmul_rn(mv, rs[e & 1]);
                        ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    f32t_mma(cor[j], al, bh0[kk][j], bh1[kk][j]);
                    f32t_mma(acc[j], ah, bh0[kk][j], bh1[kk][j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e++) tot[j][e] += acc[j][e];
        }
    }
    #undef LGDP2_LD
    const size_t tile_id = (size_t)gi * (size_t)gy + (size_t)by;
    float *tile_part = P.part + tile_id * 8u * (32 * 64);
    float *my_part = tile_part + (size_t)z * (32 * 64);
    #pragma unroll
    for (int j = 0; j < 4; j++) for (int e = 0; e < 4; e += 2) {
        const int rl = wr * 16 + g + (e < 2 ? 0 : 8), cl = wc * 32 + j * 8 + tig * 2;
        if (rl < M) {
            *reinterpret_cast<float2 *>(my_part + rl * 64 + cl) =
                make_float2(tot[j][e] + cor[j][e], tot[j][e + 1] + cor[j][e + 1]);
        }
    }
    ink2_last_cta_sum_l2<128, 32, 64>(P.lz[gi], 64, m0, M, 0, 64, tile_part, 8, P.sem + tile_id);
#else
    (void)P;
#endif
}

/* lg_down for the three gates together on 256 threads (2x4 warps): the shared hq/vr0/vr1 loaded once instead of three
 * times, no spills; bit-identical */
template<bool Z_OFFSET4>
__global__ static void __launch_bounds__(256, 2)
f32t_lg_down_3g_k(Ink2LgPrepArgs P) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int XS = 2, XA16 = 32 * 64, WB16 = 64 * 32, X_ALL = 4 * XA16, STG_B = X_ALL + 6 * WB16;
    __shared__ __align__(128) unsigned char sm[XS * STG_B];
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int z = Z_OFFSET4 ? (4 + (int)blockIdx.x) : (int)blockIdx.x;
    const int gy = (int)gridDim.y, by = (P.disc_part & 2) ? (gy - 1 - (int)blockIdx.y) : (int)blockIdx.y;
    const int m0 = by * 32, M = P.S - m0 < 32 ? P.S - m0 : 32;
    const int kb0 = z * 576, nk32 = 18, half = z >> 2, xk0 = (z & 3) * 576, k16_base = kb0 >> 4;
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3;
    const int wr = warp >> 2, wc = warp & 3;
    const int sb_x = t >> 7, cr_x = (t & 127) >> 2, cc_x = t & 3;
    const int sb_w = t >> 7, cr_w = (t & 127) >> 1, cc_w = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int r0 = m0 + wr * 16 + g;
    float rs_h[2] = {0.f, 0.f};
    float rm[3][2];
    float2 sc_r[3][2];
    if (!half) {
        const float *rh = P.r_h[0];
        rs_h[0] = (r0     < P.S) ? rh[r0]     : 0.f;
        rs_h[1] = (r0 + 8 < P.S) ? rh[r0 + 8] : 0.f;
        #pragma unroll
        for (int gi = 0; gi < 3; gi++) { rm[gi][0] = rm[gi][1] = 0.f; sc_r[gi][0] = sc_r[gi][1] = make_float2(0.f, 0.f); }
    } else {
        #pragma unroll
        for (int gi = 0; gi < 3; gi++) {
            rm[gi][0]   = (r0     < P.S) ? P.r_msg[gi][r0]     : 0.f;
            rm[gi][1]   = (r0 + 8 < P.S) ? P.r_msg[gi][r0 + 8] : 0.f;
            sc_r[gi][0] = (r0     < P.S) ? P.sc[gi][r0]        : make_float2(0.f, 0.f);
            sc_r[gi][1] = (r0 + 8 < P.S) ? P.sc[gi][r0 + 8]    : make_float2(0.f, 0.f);
        }
    }
    const float *x0_src = half ? P.vr0 : P.h[0];
    const float *x1_src = P.vr1;
    #define LG3G_LD(st_, kb32_) do { \
        const unsigned base_ = s0 + (unsigned)((st_) * STG_B); \
        const bool xok_ = (m0 + cr_x < P.S); \
        const int kb16_x = 2 * (kb32_) + sb_x; \
        const size_t xoff_ = (size_t)(m0 + cr_x) * 2304u + (size_t)(xk0 + kb16_x * 16 + cc_x * 4); \
        hcm_cp16(base_ + (unsigned)(sb_x * XA16) + hcm_swz(cr_x, cc_x), xok_ ? (const void *)(x0_src + xoff_) : (const void *)x0_src, xok_); \
        if (half) hcm_cp16(base_ + (unsigned)((2 + sb_x) * XA16) + hcm_swz(cr_x, cc_x), xok_ ? (const void *)(x1_src + xoff_) : (const void *)x1_src, xok_); \
        const size_t w_off_ = (((size_t)(cr_w >> 4) * 288u + (size_t)(k16_base + 2 * (kb32_) + sb_w)) << 8) + ((cr_w & 15) << 4) + (cc_w << 3); \
        hcm_cp16(base_ + (unsigned)(X_ALL + (0 * 2 + sb_w) * WB16) + ink2_swz32(cr_w, cc_w), (const void *)(P.wd[0] + w_off_), true); \
        hcm_cp16(base_ + (unsigned)(X_ALL + (1 * 2 + sb_w) * WB16) + ink2_swz32(cr_w, cc_w), (const void *)(P.wd[1] + w_off_), true); \
        hcm_cp16(base_ + (unsigned)(X_ALL + (2 * 2 + sb_w) * WB16) + ink2_swz32(cr_w, cc_w), (const void *)(P.wd[2] + w_off_), true); \
    } while (0)
    float tot[3][2][4], cor[3][2][4];
    #pragma unroll
    for (int gi = 0; gi < 3; gi++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) tot[gi][j][e] = cor[gi][j][e] = 0.f;
    LG3G_LD(0, 0); asm volatile("cp.async.commit_group;\n");
    for (int kb32 = 0; kb32 < nk32; kb32++) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (kb32 + 1 < nk32) { LG3G_LD((kb32 + 1) & 1, kb32 + 1); asm volatile("cp.async.commit_group;\n"); }
        const unsigned st_b = s0 + (unsigned)((kb32 & 1) * STG_B);
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            const unsigned xb0 = st_b + (unsigned)(sb * XA16);
            const unsigned xb1 = st_b + (unsigned)((2 + sb) * XA16);
            bd_u32 r0v[2][4], r1v[2][4];
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                hcm_ldm4(r0v[kk], xb0 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
                if (half) hcm_ldm4(r1v[kk], xb1 + hcm_swz(wr * 16 + ar, 2 * kk + ac));
            }
            #pragma unroll
            for (int gi = 0; gi < 3; gi++) {
                const unsigned wb = st_b + (unsigned)(X_ALL + (gi * 2 + sb) * WB16);
                bd_u32 rb[4], bh0[2][2], bh1[2][2];
                hcm_ldm4(rb, wb + ink2_swz32(wc * 16 + bn, bc));
                bf16_mt_to_tf32(rb[0], bh0[0][0], bh1[0][0]);
                bf16_mt_to_tf32(rb[2], bh0[0][1], bh1[0][1]);
                bf16_mt_to_tf32(rb[1], bh0[1][0], bh1[1][0]);
                bf16_mt_to_tf32(rb[3], bh0[1][1], bh1[1][1]);
                float acc[2][4];
                #pragma unroll
                for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    bd_u32 ah[4], al[4];
                    if (!half) {
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const float f = __fmul_rn(__uint_as_float(r0v[kk][e]), rs_h[e & 1]);
                            ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const float2 scv = sc_r[gi][e & 1];
                            const float mv = __fmaf_rn(scv.y, __uint_as_float(r1v[kk][e]), __fmaf_rn(scv.x, __uint_as_float(r0v[kk][e]), 0.f));
                            const float f = __fmul_rn(mv, rm[gi][e & 1]);
                            ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e]));
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        f32t_mma(cor[gi][j], al, bh0[kk][j], bh1[kk][j]);
                        f32t_mma(acc[j],     ah, bh0[kk][j], bh1[kk][j]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) tot[gi][j][e] += acc[j][e];
            }
        }
    }
    #undef LG3G_LD
    #pragma unroll
    for (int gi = 0; gi < 3; gi++) {
        float *my_part = P.part + ((size_t)gi * (size_t)gy + (size_t)by) * 8u * (32 * 64) + (size_t)z * (32 * 64);
        #pragma unroll
        for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e += 2) {
            const int rl = wr * 16 + g + (e < 2 ? 0 : 8), cl = wc * 16 + j * 8 + tig * 2;
            if (rl < M) {
                *reinterpret_cast<float2 *>(my_part + rl * 64 + cl) =
                    make_float2(tot[gi][j][e] + cor[gi][j][e], tot[gi][j][e + 1] + cor[gi][j][e + 1]);
            }
        }
    }
    __shared__ int s_last3[3];
    __syncthreads();
    __threadfence();
    if constexpr (!Z_OFFSET4) {
        if (t == 0) {
            unsigned prev;
            asm volatile("atom.global.acq_rel.gpu.inc.u32 %0, [%1], %2;\n"
                         : "=r"(prev) : "l"(P.sem + by), "r"(7u) : "memory");
            s_last3[0] = s_last3[1] = s_last3[2] = (prev == 7u);
        }
    } else {
        if (t < 3) {
            unsigned prev;
            asm volatile("atom.global.acq_rel.gpu.inc.u32 %0, [%1], %2;\n"
                         : "=r"(prev) : "l"(P.sem + (size_t)t * (size_t)gy + (size_t)by), "r"(7u) : "memory");
            s_last3[t] = (prev == 7u);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int gi = 0; gi < 3; gi++) {
        if (s_last3[gi]) {
            const float *tp = P.part + ((size_t)gi * (size_t)gy + (size_t)by) * 8u * (32 * 64);
            float *yd = P.lz[gi];
            for (int idx2 = t * 2; idx2 < M * 64; idx2 += 512) {
                const int r = idx2 >> 6, cl = idx2 & 63;
                float2 v = *reinterpret_cast<const float2 *>(tp + idx2);
                #pragma unroll
                for (int zz = 1; zz < 8; zz++) {
                    const float2 vz = *reinterpret_cast<const float2 *>(tp + (size_t)zz * (32 * 64) + idx2);
                    v.x += vz.x; v.y += vz.y;
                }
                *reinterpret_cast<float2 *>(yd + (size_t)(m0 + r) * 64u + cl) = v;
            }
        }
    }
    /* at the kernel's end, after __syncthreads(), discard the split-K's dead partial sums (64 KiB) from L2 */
    if ((P.disc_part & 1) && (((uintptr_t)P.part & 127u) == 0u)) {
        __syncthreads();
        #pragma unroll
        for (int gi = 0; gi < 3; gi++) {
            if (s_last3[gi]) {
                char *pb = reinterpret_cast<char *>(P.part + ((size_t)gi * (size_t)gy + (size_t)by) * 8u * (32 * 64));
                ink2_discard_128b(pb + (size_t)t * 128u);
                ink2_discard_128b(pb + (size_t)(t + 256) * 128u);
            }
        }
    }
#else
    (void)P;
#endif
}

/* the loop gate's up projection, BF16 + 2xTF32 on 16x16 permuted tiles, XS = 2: no SHFL.IDX, and no spills thanks to
 * s_gp in shared memory at constant indices */
template<bool SINGLE_3G>
__global__ static void __launch_bounds__(128, 4)
f32t_loopgate_prep_32_bf16_mt_k(Ink2LgPrepArgs P) {
    COLI_PDL_WAIT();
#if F32T_BODY
    constexpr int O = 2304, XS = 2, XA = 64 * 64, WB = 32 * 32, STG_B = XA + 2 * WB;
    struct LgGatePtrs { const float *x, *h; const uint16_t *wf, *wg; const float2 *sc; float *y; };
    __shared__ __align__(128) unsigned char sm[XS * STG_B];
    __shared__ LgGatePtrs s_gp;
    const unsigned s0 = (unsigned)__cvta_generic_to_shared(sm);
    const int bx = SINGLE_3G ? (int)blockIdx.x : ((int)blockIdx.x % 72);
    const int gi_init = SINGLE_3G ? 0 : ((int)blockIdx.x / 72);
    const int m0 = (int)blockIdx.y * 64, n0 = bx * 32, n16_0 = n0 >> 4;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp & 1, wc = warp >> 1;
    const int cr = t >> 2, cc = t & 3, cr2 = t >> 1, cc2 = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const int ng_loop = SINGLE_3G ? 3 : 1;

    #pragma unroll 1
    for (int gs = 0; gs < ng_loop; gs++) {
        const int gi = SINGLE_3G ? ((gs == 0) ? 1 : (gs == 1) ? 2 : 0) : gi_init;
        if (t == 0) {
            if (gi == 0)      s_gp = {P.lz[0], P.h[0], P.wf[0], P.wg[0], P.sc[0], P.y[0]};
            else if (gi == 1) s_gp = {P.lz[1], P.h[1], P.wf[1], P.wg[1], P.sc[1], P.y[1]};
            else              s_gp = {P.lz[2], P.h[2], P.wf[2], P.wg[2], P.sc[2], P.y[2]};
        }
        __syncthreads();
        const float *x = s_gp.x, *h_g = s_gp.h;
        const uint16_t *wf = s_gp.wf, *wg = s_gp.wg;
        const float2 *sc_g = s_gp.sc;
        float *y_g = s_gp.y;
        #define LG32M_LD(st_, kb_) do { \
            const unsigned base_ = s0 + (unsigned)((st_) * STG_B); \
            _Pragma("unroll") for (int q = 0; q < 2; q++) { \
                const int r_ = cr + 32 * q; const bool ok_ = (m0 + r_ < P.S); \
                hcm_cp16(base_ + hcm_swz(r_, cc), ok_ ? (const void *)(x + (size_t)(m0 + r_) * 64u + (kb_) * 16 + cc * 4) : (const void *)x, ok_); \
            } \
            if (cr2 < 32) { \
                const uint16_t *wp_ = wf + (((size_t)(n16_0 + (cr2 >> 4)) * 4u + (size_t)(kb_)) << 8) + ((cr2 & 15) << 4) + (cc2 << 3); \
                hcm_cp16(base_ + XA + ink2_swz32(cr2, cc2), (const void *)wp_, true); \
            } else { \
                const int cr_g = cr2 - 32; \
                const uint16_t *wp_ = wg + (((size_t)(n16_0 + (cr_g >> 4)) * 4u + (size_t)(kb_)) << 8) + ((cr_g & 15) << 4) + (cc2 << 3); \
                hcm_cp16(base_ + XA + WB + ink2_swz32(cr_g, cc2), (const void *)wp_, true); \
            } \
        } while (0)
        LG32M_LD(0, 0); asm volatile("cp.async.commit_group;\n");
        LG32M_LD(1, 1); asm volatile("cp.async.commit_group;\n");

        float tot_f[2][2][4], cor_f[2][2][4], tot_g[2][2][4], cor_g[2][2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++)
            tot_f[i][j][e] = cor_f[i][j][e] = tot_g[i][j][e] = cor_g[i][j][e] = 0.f;

        #pragma unroll 1
        for (int kb = 0; kb < 4; kb++) {
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();
            const unsigned xb = s0 + (unsigned)((kb & 1) * STG_B), wfb = xb + XA, wgb = wfb + WB;
            bd_u32 bhf0[2][2], bhf1[2][2], bhg0[2][2], bhg1[2][2];
            {
                bd_u32 rbf[4], rbg[4];
                hcm_ldm4(rbf, wfb + ink2_swz32(wc * 16 + bn, bc));
                hcm_ldm4(rbg, wgb + ink2_swz32(wc * 16 + bn, bc));
                bf16_mt_to_tf32(rbf[0], bhf0[0][0], bhf1[0][0]);
                bf16_mt_to_tf32(rbf[2], bhf0[0][1], bhf1[0][1]);
                bf16_mt_to_tf32(rbf[1], bhf0[1][0], bhf1[1][0]);
                bf16_mt_to_tf32(rbf[3], bhf0[1][1], bhf1[1][1]);
                bf16_mt_to_tf32(rbg[0], bhg0[0][0], bhg1[0][0]);
                bf16_mt_to_tf32(rbg[2], bhg0[0][1], bhg1[0][1]);
                bf16_mt_to_tf32(rbg[1], bhg0[1][0], bhg1[1][0]);
                bf16_mt_to_tf32(rbg[3], bhg0[1][1], bhg1[1][1]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float af[2][4], ag[2][4];
                #pragma unroll
                for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) af[j][e] = ag[j][e] = 0.f;
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    bd_u32 ra[4], ah[4], al[4];
                    hcm_ldm4(ra, xb + hcm_swz(wr * 32 + i * 16 + ar, 2 * kk + ac));
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { float f = __uint_as_float(ra[e]); ah[e] = f32t_tf32(f); al[e] = f32t_tf32(f - __uint_as_float(ah[e])); }
                    f32t_mma(cor_f[i][0], al, bhf0[kk][0], bhf1[kk][0]); f32t_mma(af[0], ah, bhf0[kk][0], bhf1[kk][0]);
                    f32t_mma(cor_f[i][1], al, bhf0[kk][1], bhf1[kk][1]); f32t_mma(af[1], ah, bhf0[kk][1], bhf1[kk][1]);
                    f32t_mma(cor_g[i][0], al, bhg0[kk][0], bhg1[kk][0]); f32t_mma(ag[0], ah, bhg0[kk][0], bhg1[kk][0]);
                    f32t_mma(cor_g[i][1], al, bhg0[kk][1], bhg1[kk][1]); f32t_mma(ag[1], ah, bhg0[kk][1], bhg1[kk][1]);
                }
                #pragma unroll
                for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) { tot_f[i][j][e] += af[j][e]; tot_g[i][j][e] += ag[j][e]; }
            }
            if (kb + 2 < 4) { __syncthreads(); LG32M_LD(kb & 1, kb + 2); }
            asm volatile("cp.async.commit_group;\n");
        }
        #undef LG32M_LD
        asm volatile("cp.async.wait_all;\n");

        const bool stream_vr = (P.S >= 1024) && (!SINGLE_3G || !(P.disc_part & 2) || gs == 2);
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e += 2) {
            const int r = m0 + wr * 32 + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * 16 + j * 8 + tig * 2;
            if (r >= P.S) continue;
            const size_t idx = (size_t)r * O + c;
            const float2 hv  = *reinterpret_cast<const float2 *>(h_g + idx);
            const float2 v0  = stream_vr ? __ldcs(reinterpret_cast<const float2 *>(P.vr0 + idx))
                                         : *reinterpret_cast<const float2 *>(P.vr0 + idx);
            const float2 v1  = stream_vr ? __ldcs(reinterpret_cast<const float2 *>(P.vr1 + idx))
                                         : *reinterpret_cast<const float2 *>(P.vr1 + idx);
            const float2 scv = sc_g[r];
            const float f0 = tot_f[i][j][e] + cor_f[i][j][e], f1 = tot_f[i][j][e + 1] + cor_f[i][j][e + 1];
            const float g0 = tot_g[i][j][e] + cor_g[i][j][e], g1 = tot_g[i][j][e + 1] + cor_g[i][j][e + 1];
            const float tf0 = tanhf(f0), tf1 = tanhf(f1), tg0 = tanhf(g0), tg1 = tanhf(g1);
            const float mx = __fmaf_rn(scv.y, v1.x, __fmaf_rn(scv.x, v0.x, 0.f));
            const float my = __fmaf_rn(scv.y, v1.y, __fmaf_rn(scv.x, v0.y, 0.f));
            *reinterpret_cast<float2 *>(y_g + idx) = make_float2((1.f - tf0) * hv.x + tg0 * mx,
                                                                 (1.f - tf1) * hv.y + tg1 * my);
        }
    }
#else
    (void)P;
#endif
}

/* ---- entry points -------------------------------------------------------------------------------- */

static inline void ink2_f32t_carve_init(int device) {
    if (device >= 0 && device < 32 && !(g_ink2_f32t_carve & (1u << device))) {
        cudaFuncSetAttribute(f32t_gemm_lg_down_scaled_k<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_loopgate_pf_32_k,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_gemm_ink2_k<32, 32, 6>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_gemm_ink2_k<32, 64, 5>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_k<32, 32, 6>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_k<32, 64, 5>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_k<64, 64, 3>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 32, 6, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 64, 5, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<64, 64, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 32, 6, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 64, 5, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<64, 64, 3, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 32, 6, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 64, 5, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<64, 64, 3, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 32, 6, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<32, 64, 5, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_k<64, 64, 3, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_3g_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_mt_3g_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_router_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_bf16_noscr_router_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_lg_down_prep_bf16_k,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_lg_down_prep_bf16_mt_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_lg_down_prep_bf16_mt_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_lg_down_3g_k<false>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_lg_down_3g_k<true>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_loopgate_prep_32_bf16_k,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_loopgate_prep_32_bf16_mt_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(f32t_loopgate_prep_32_bf16_mt_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        g_ink2_f32t_carve |= 1u << device;
    }
}

extern "C" int coli_cuda_ink2_f32_bf16_prep(ColiCudaTensor *t, const float *host_w) {
    if (!t || !host_w || t->fmt != 0 || t->I < 8 || (t->I & 7) || t->O < 1) return 0;
    if (t->w_bf16) return 1;
    const size_t n = (size_t)t->I * (size_t)t->O;
    const uint32_t *u = reinterpret_cast<const uint32_t *>(host_w);
    for (size_t k = 0; k < n; k++) {
        if ((u[k] & 0xffffu) != 0u || (u[k] & 0x7f800000u) == 0x7f800000u) return 0;
    }
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return 0;
    size_t free_b = 0, tot_b = 0;
    const size_t bytes = n * sizeof(uint16_t);
    const bool build_mt = ((t->I & 15) == 0);
    const int o_pad = (t->O + 15) & ~15;
    const size_t mt_bytes = build_mt ? ((size_t)t->I * (size_t)o_pad * sizeof(uint16_t)) : 0u;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < bytes + mt_bytes + (256ULL << 20)) return 0;
    std::vector<uint16_t> tmp(n);
    for (size_t k = 0; k < n; k++) tmp[k] = (uint16_t)(u[k] >> 16);
    uint16_t *d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess || !upload_settled("ink2 bf16 upload")) {
        (void)cudaGetLastError(); cudaFree(d); return 0;
    }
    t->w_bf16 = d;
    if (build_mt) {
        const int nk16 = t->I >> 4, no16 = o_pad >> 4;
        std::vector<uint16_t> mt((size_t)o_pad * (size_t)t->I, 0u);
        static const int perm8[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        for (int n16 = 0; n16 < no16; n16++) {
            for (int k16 = 0; k16 < nk16; k16++) {
                uint16_t *dst_t = mt.data() + (((size_t)n16 * (size_t)nk16 + (size_t)k16) << 8);
                for (int r16 = 0; r16 < 16; r16++) {
                    const int row = n16 * 16 + r16;
                    if (row >= t->O) continue;
                    const uint16_t *src_r = tmp.data() + (size_t)row * (size_t)t->I + (size_t)(k16 * 16);
                    for (int c2 = 0; c2 < 2; c2++) {
                        for (int q = 0; q < 8; q++) {
                            dst_t[r16 * 16 + c2 * 8 + q] = src_r[c2 * 8 + perm8[q]];
                        }
                    }
                }
            }
        }
        uint16_t *d_mt = nullptr;
        if (cudaMalloc(&d_mt, mt_bytes) == cudaSuccess) {
            if (cudaMemcpy(d_mt, mt.data(), mt_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                upload_settled("ink2 bf16 mt upload")) {
                t->w_bf16_mt = d_mt;
            } else {
                (void)cudaGetLastError();
                cudaFree(d_mt);
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    return 1;
}

/* the five matrices' split-K partial sums held at once (hcg_part_buf): each matrix splits as hcm_gemm alone would (the
 * fused bits are its bits), so they grow with the SMs: 52.7 MB at S = 512 on a 170-SM card, at most ~5 x 22 MB there.
 * 48 MiB refused that card's plan; coli_cuda_ink2_vm_reserved_bytes counts past 32 MiB */
static constexpr size_t INK2_5MAT_PART_CAP = (size_t)128u << 20;
extern "C" int coli_cuda_ink2_qkrvag_pf_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                              ColiCudaTensor *tr, ColiCudaTensor *tag,
                                              const float *xq, const float *xk, const float *xv,
                                              float *yq, float *yk, float *yv, float *yr, float *ygt, int S, void *stream) {
    if (fault_injected()) return 0;
    if (!tq || !tk || !tv || !tr || !tag || !xq || !xk || !xv || !yq || !yk || !yv || !yr || !ygt || S <= BD_GEMV_MAX_S) return -1;
    static int hcm_on = -1, ftile = 0, fsplit = 0;
    if (hcm_on < 0) {
        const char *e = std::getenv("COLI_CUDA_BD_HCM"); hcm_on = !(e && *e == '0');
        e = std::getenv("COLI_CUDA_HCM_TILE"); ftile = e ? std::atoi(e) : 0;
        e = std::getenv("COLI_CUDA_HCM_SPLIT"); fsplit = e ? std::atoi(e) : 0;
    }
    if (!hcm_on || ftile || fsplit) return -1;
    DeviceContext *ctx = find_ctx(tq->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    const int I = tq->I;
    if (I < 256 || (I & 255) || ((uintptr_t)xq & 15) || ((uintptr_t)xk & 15) || ((uintptr_t)xv & 15)) return -1;
    /* LPT order: Q, AG, K, V, R (largest blocks scheduled first so small R fills the wave tail). */
    ColiCudaTensor *ts[5] = {tq, tag, tk, tv, tr};
    float *ys[5] = {yq, ygt, yk, yv, yr};
    const int k_idx = xk != xq;
    const int v_idx = xv == xq ? 0 : xv == xk ? k_idx : k_idx + 1;
    const int xidx[5] = {0, 0, k_idx, v_idx, 0};
    for (int j = 0; j < 5; j++) {
        if (ts[j]->device != tq->device || ts[j]->planar != tq->planar || hcm_type(ts[j]->fmt, ts[j]->I) != 8 || ts[j]->I != I || ts[j]->O < 1 || (ts[j]->O & 127)) return -1;
    }
    const int n_xh = 1 + (k_idx > v_idx ? k_idx : v_idx);
    if (S > 96 && tq->planar == 16 && ink2_prefill_imma_on() && !ink2_gq_exact_on() && (I & 127) == 0) {
        const int bm_i8 = 128;
        const int minb_i8 = 2;
        const long long slots_i8 = (long long)ctx->sms * minb_i8;
        const int gy_i8 = (S + bm_i8 - 1) / bm_i8;
        const size_t x_row_b = (size_t)I + (size_t)(I >> 3);
        const size_t xi8_each = (((size_t)S * x_row_b) + 255u) & ~(size_t)255u;
        const size_t xi8_tot_b = (size_t)n_xh * xi8_each;
        size_t need_i8 = xi8_tot_b;
        int ns_i8[5], kc_i8[5];
        size_t poff_i8[5], sem_t_i8 = 0;
        for (int j = 0; j < 5; j++) {
            const int O = ts[j]->O, gx = O / 128;
            const long long blks = (long long)gx * gy_i8;
            int s_ = 1;
            if (blks < slots_i8) {
                long long f = slots_i8 / blks;
                s_ = (int)(f < I / 512 ? f : I / 512);
                if (s_ > 8) s_ = 8;
                if (s_ < 1) s_ = 1;
            }
            int k_ = ((I + s_ - 1) / s_ + 255) / 256 * 256;
            if (k_ > I) k_ = I;
            s_ = (I + k_ - 1) / k_;
            ns_i8[j] = s_; kc_i8[j] = k_;
            poff_i8[j] = need_i8;
            if (s_ > 1) {
                const size_t pb = (size_t)gx * (size_t)gy_i8 * (size_t)s_ * (size_t)(bm_i8 * 128) * sizeof(float);
                need_i8 += (pb + 255u) & ~(size_t)255u;
                sem_t_i8 += ((size_t)gx * (size_t)gy_i8 + 31u) & ~(size_t)31u;
            }
        }
        cudaStream_t st = (cudaStream_t)stream;
        void *scr_i8 = hcg_part_buf(ctx, st, need_i8, INK2_5MAT_PART_CAP);
        if (!scr_i8 && need_i8 > xi8_tot_b) {   /* split K past the cap (or no memory for it): K whole, still IMMA */
            need_i8 = xi8_tot_b; sem_t_i8 = 0;
            for (int j = 0; j < 5; j++) { ns_i8[j] = 1; kc_i8[j] = I; poff_i8[j] = need_i8; }
            scr_i8 = hcg_part_buf(ctx, st, need_i8, INK2_5MAT_PART_CAP);
        }
        if (scr_i8) {
            unsigned *sem_b = sem_t_i8 ? ink2_sem_alloc(ctx, sem_t_i8) : nullptr;
            char *xi8_p[3] = {
                static_cast<char *>(scr_i8),
                static_cast<char *>(scr_i8) + xi8_each,
                static_cast<char *>(scr_i8) + 2u * xi8_each
            };
            const unsigned gx_q = (unsigned)(S < 65535 ? S : 65535);
            if (n_xh == 1) {
                coli_launch(ink2_quant_x_i8_row_k<false>, gx_q, 256, 0, st, xi8_p[0], x_row_b, xq, S, I);
            } else {
                const float *x1p = (xidx[2] == 1) ? xk : xv;
                const float *x2p = (n_xh == 3) ? xv : nullptr;
                coli_launch(ink2_quant_x_i8_3_row_k<false>, dim3(gx_q, (unsigned)n_xh), 256, 0, st,
                            xi8_p[0], xi8_p[1], n_xh == 3 ? xi8_p[2] : nullptr, x_row_b, xq, x1p, x2p, S, I);
            }
            Ink2Imma5Mat P8 = {};
            P8.x_row_bytes = x_row_b; P8.n_mats = 5; P8.S = S; P8.I = I;
            int tot_blk8 = 0;
            size_t sem_o8 = 0;
            for (int j = 0; j < 5; j++) {
                const int O = ts[j]->O, gx = O / 128;
                P8.m[j].y = ys[j];
                P8.m[j].part = ns_i8[j] > 1 ? reinterpret_cast<float *>(static_cast<char *>(scr_i8) + poff_i8[j]) : nullptr;
                P8.m[j].sem = (ns_i8[j] > 1 && sem_b) ? (sem_b + sem_o8) : nullptr;
                if (ns_i8[j] > 1) sem_o8 += ((size_t)gx * (size_t)gy_i8 + 31u) & ~(size_t)31u;
                P8.m[j].xi8 = xi8_p[xidx[j]];
                P8.m[j].w = static_cast<const Ink2Q8MicroTile16x128 *>(ts[j]->weights);
                P8.m[j].O = O; P8.m[j].ns = ns_i8[j]; P8.m[j].kc = kc_i8[j];
                P8.m[j].gx = gx; P8.m[j].gy = gy_i8; P8.m[j].blk0 = tot_blk8;
                tot_blk8 += gx * gy_i8 * ns_i8[j];
            }
            constexpr int sm8 = Ink2ImmaQ8Trait<128>::SMEM;
            bool m128_ok = ink2_prefill_imma_5mat_on() && (S & 127) == 0 && (I & 127) == 0;
            for (int j = 0; j < 5 && m128_ok; j++)
                if ((P8.m[j].O & 127) != 0 || (P8.m[j].kc & 127) != 0 || P8.m[j].kc < 128) m128_ok = false;
            if (m128_ok) {
                ink2_set_smem_carve((const void *)hcm_imma_q8_5mat_128_k, sm8, &g_ink2_imma_5m_128, tq->device);
                coli_launch(hcm_imma_q8_5mat_128_k, (unsigned)tot_blk8, 256, sm8, st, P8);
            } else {
                ink2_set_smem_carve((const void *)hcm_imma_q8_5mat_k<128>, sm8, &g_ink2_imma_5m128, tq->device);
                coli_launch(hcm_imma_q8_5mat_k<128>, (unsigned)tot_blk8, 256, sm8, st, P8);
            }
            for (int j = 0; j < 5; j++) {
                if (ns_i8[j] > 1 && !P8.m[j].sem) {
                    const long long ny = (long long)S * ts[j]->O;
                    coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, ys[j], (const float *)P8.m[j].part, ny, ns_i8[j]);
                }
            }
            (void)coli_cuda_ink2_discard_l2_async(tq->device, scr_i8, xi8_tot_b, st);
            return cuda_ok(cudaGetLastError(), "ink2 qkrvag imma pf launch") ? 1 : 0;
        }
    }
    /* Exact dev (ns, kc) per matrix (matching hcm_gemm:4952-4969) */
    int tile_dev = S <= 64 ? 4 : S > 128 ? 3 : 1;
    if (tile_dev == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile_dev = 1;
    const int BMt = tile_dev == 3 ? 256 : tile_dev == 4 ? 64 : 128;
    const long long slots = (long long)ctx->sms * (tile_dev == 1 || tile_dev == 4 ? 2 : 1);
    const int bf16_on = ink2_prefill_bf16_on();
    const int launch_bm = (S <= 64) ? 64 : ((S == 512 && ctx->smem_optin >= (size_t)HcmTile<256, 128>::SMEM) ? 256 : 128);
    const int gy = (S + launch_bm - 1) / launch_bm;
    const size_t xh_each = (((size_t)S * I * 2u) + 255u) & ~(size_t)255u;
    size_t need = (size_t)n_xh * xh_each;
    int ns[5], kc[5];
    size_t part_off[5], sem_tiles = 0;
    for (int j = 0; j < 5; j++) {
        const int O = ts[j]->O, gx = (O + 127) / 128;
        const long long blocks = (long long)gx * ((S + BMt - 1) / BMt);
        int s_ = 1;
        if (blocks < slots) {
            long long f = slots / blocks;
            s_ = (int)(f < I / 512 ? f : I / 512);
            if (s_ > 8) s_ = 8;
            if (s_ < 1) s_ = 1;
        }
        int k_ = ((I + s_ - 1) / s_ + 255) / 256 * 256;
        if (k_ > I) k_ = I;
        s_ = (I + k_ - 1) / k_;
        ns[j] = s_; kc[j] = k_;
        part_off[j] = need;
        if (s_ > 1) {
            const size_t pb = (size_t)gx * (size_t)gy * (size_t)s_ * (size_t)(launch_bm * 128) * sizeof(float);
            need += (pb + 255u) & ~(size_t)255u;
            sem_tiles += ((size_t)gx * (size_t)gy + 31u) & ~(size_t)31u;
        }
    }
    cudaStream_t st = (cudaStream_t)stream;
    void *scr = hcg_part_buf(ctx, st, need, INK2_5MAT_PART_CAP);
    if (!scr) return -1;
    unsigned *sem_base = sem_tiles ? ink2_sem_alloc(ctx, sem_tiles) : nullptr;
    __half *xh_p[3] = {
        reinterpret_cast<__half *>((char *)scr),
        reinterpret_cast<__half *>((char *)scr + xh_each),
        reinterpret_cast<__half *>((char *)scr + 2 * xh_each)
    };
    const long long n4 = ((long long)S * I) >> 2;
    if (n_xh == 1) {
        coli_launch(hcm_half_k, (unsigned)((n4 + 255) / 256), 256, 0, st,
                    reinterpret_cast<const float4 *>(xq), reinterpret_cast<uint2 *>(xh_p[0]), n4);
    } else {
        const float4 *x1p = (xidx[2] == 1) ? reinterpret_cast<const float4 *>(xk) : reinterpret_cast<const float4 *>(xv);
        const float4 *x2p = (n_xh == 3) ? reinterpret_cast<const float4 *>(xv) : nullptr;
        coli_launch(hcm_half_3_k, dim3((unsigned)((n4 + 255) / 256), (unsigned)n_xh), 256, 0, st,
                    reinterpret_cast<const float4 *>(xq), x1p, x2p,
                    reinterpret_cast<uint2 *>(xh_p[0]), reinterpret_cast<uint2 *>(xh_p[1]),
                    n_xh == 3 ? reinterpret_cast<uint2 *>(xh_p[2]) : nullptr, n4);
    }
    Ink2Dense5Mat P;
    P.n_mats = 5; P.S = S; P.I = I;
    int tot_blk = 0;
    size_t sem_off = 0;
    for (int j = 0; j < 5; j++) {
        const int O = ts[j]->O, gx = (O + 127) / 128;
        P.m[j].y = ys[j];
        P.m[j].part = ns[j] > 1 ? reinterpret_cast<float *>((char *)scr + part_off[j]) : nullptr;
        P.m[j].sem = (ns[j] > 1 && sem_base) ? (sem_base + sem_off) : nullptr;
        if (ns[j] > 1) sem_off += ((size_t)gx * (size_t)gy + 31u) & ~(size_t)31u;
        P.m[j].xh = xh_p[xidx[j]];
        P.m[j].w = (const bd_u32 *)ts[j]->weights;
        P.m[j].rw = ts[j]->row_words;
        P.m[j].O = O; P.m[j].ns = ns[j]; P.m[j].kc = kc[j];
        P.m[j].gx = gx; P.m[j].gy = gy; P.m[j].blk0 = tot_blk;
        P.m[j].align_o = (O & 127) == 0 ? 1 : 0;
        tot_blk += gx * gy * ns[j];
    }
    const bool p16 = (tq->planar == 16);
    if (launch_bm == 64) {
        constexpr int sm = HcmTile<64, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, true>, sm, &g_ink2_q8_5mat_p16_64, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<64, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, false>, sm, &g_ink2_q8_5mat_64, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<64, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    } else if (launch_bm == 256) {
        constexpr int sm = HcmTile<256, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, true>, sm, &g_ink2_q8_5mat_p16_256, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<256, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, false>, sm, &g_ink2_q8_5mat_256, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<256, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    } else {
        constexpr int sm = HcmTile<128, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, true>, sm, &g_ink2_q8_5mat_p16_128, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<128, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, false>, sm, &g_ink2_q8_5mat_128, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<128, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    }
    for (int j = 0; j < 5; j++) {
        if (ns[j] > 1 && !P.m[j].sem) {
            const long long ny = (long long)S * ts[j]->O;
            coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, ys[j], (const float *)P.m[j].part, ny, ns[j]);
        }
    }
    return cuda_ok(cudaGetLastError(), "ink2 qkrvag pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_qkrvag_f16x_ok(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                             ColiCudaTensor *tr, ColiCudaTensor *tag, int S) {
    if (!tq || !tk || !tv || !tr || !tag || S <= BD_GEMV_MAX_S) return 0;
    const char *eh = std::getenv("COLI_CUDA_BD_HCM");
    const char *et = std::getenv("COLI_CUDA_HCM_TILE");
    const char *es = std::getenv("COLI_CUDA_HCM_SPLIT");
    if ((eh && *eh == '0') || (et && std::atoi(et) != 0) || (es && std::atoi(es) != 0)) return 0;
    DeviceContext *ctx = find_ctx(tq->device);
    if (!ctx || ctx->compute_major < 8) return 0;
    const int I = tq->I;
    if (I < 256 || (I & 255)) return 0;
    ColiCudaTensor *ts[5] = {tq, tag, tk, tv, tr};
    for (int j = 0; j < 5; j++) {
        if (ts[j]->device != tq->device || ts[j]->planar != tq->planar ||
            hcm_type(ts[j]->fmt, ts[j]->I) != 8 || ts[j]->I != I || ts[j]->O < 1 || (ts[j]->O & 127))
            return 0;
    }
    return 1;
}

extern "C" int coli_cuda_ink2_qkrvag_f16x_pf_async(ColiCudaTensor *tq, ColiCudaTensor *tk, ColiCudaTensor *tv,
                                                   ColiCudaTensor *tr, ColiCudaTensor *tag,
                                                   const void *xhq, const void *xhk, const void *xhv,
                                                   float *yq, float *yk, float *yv, float *yr, float *ygt, int S, void *stream) {
    if (fault_injected()) return 0;
    const bool x_pre_i8 = (S < 0);
    if (x_pre_i8) S = -S;
    if (!xhq || !yq || !yk || !yv || !yr || !ygt || !coli_cuda_ink2_qkrvag_f16x_ok(tq, tk, tv, tr, tag, S)) return -1;
    const void *hk = xhk ? xhk : xhq;
    const void *hv = xhv ? xhv : xhq;
    if (((uintptr_t)xhq & 15) || ((uintptr_t)hk & 15) || ((uintptr_t)hv & 15)) return -1;
    DeviceContext *ctx = find_ctx(tq->device);
    if (!ctx || !select_ctx(ctx)) return -1;
    const int I = tq->I;
    ColiCudaTensor *ts[5] = {tq, tag, tk, tv, tr};
    float *ys[5] = {yq, ygt, yk, yv, yr};
    const __half *xhs[5] = {
        reinterpret_cast<const __half *>(xhq),
        reinterpret_cast<const __half *>(xhq),
        reinterpret_cast<const __half *>(hk),
        reinterpret_cast<const __half *>(hv),
        reinterpret_cast<const __half *>(xhq)
    };
    if (x_pre_i8 && (S <= 96 || tq->planar != 16 || !ink2_prefill_imma_on() || ink2_gq_exact_on() || (I & 127) != 0)) return -1;
    if (S > 96 && tq->planar == 16 && ink2_prefill_imma_on() && !ink2_gq_exact_on() && (I & 127) == 0) {
        const int xidx[5] = {0, 0, (hk == xhq) ? 0 : 1, (hv == xhq) ? 0 : (hv == hk ? ((hk == xhq) ? 0 : 1) : 2), 0};
        const int n_xh = (xidx[2] == 0 && xidx[3] == 0) ? 1 : (xidx[3] == 2 ? 3 : 2);
        const int bm_i8 = 128;
        const int minb_i8 = 2;
        const long long slots_i8 = (long long)ctx->sms * minb_i8;
        const int gy_i8 = (S + bm_i8 - 1) / bm_i8;
        const size_t x_row_b = x_pre_i8 ? ((size_t)I * 2u) : ((size_t)I + (size_t)(I >> 3));
        const size_t xi8_each = x_pre_i8 ? 0u : ((((size_t)S * x_row_b) + 255u) & ~(size_t)255u);
        const size_t xi8_tot_b = (size_t)n_xh * xi8_each;
        size_t need_i8 = xi8_tot_b;
        int ns_i8[5], kc_i8[5];
        size_t poff_i8[5], sem_t_i8 = 0;
        for (int j = 0; j < 5; j++) {
            const int O = ts[j]->O, gx = O / 128;
            const long long blks = (long long)gx * gy_i8;
            int s_ = 1;
            if (blks < slots_i8) {
                long long f = slots_i8 / blks;
                s_ = (int)(f < I / 512 ? f : I / 512);
                if (s_ > 8) s_ = 8;
                if (s_ < 1) s_ = 1;
            }
            int k_ = ((I + s_ - 1) / s_ + 255) / 256 * 256;
            if (k_ > I) k_ = I;
            s_ = (I + k_ - 1) / k_;
            ns_i8[j] = s_; kc_i8[j] = k_;
            poff_i8[j] = need_i8;
            if (s_ > 1) {
                const size_t pb = (size_t)gx * (size_t)gy_i8 * (size_t)s_ * (size_t)(bm_i8 * 128) * sizeof(float);
                need_i8 += (pb + 255u) & ~(size_t)255u;
                sem_t_i8 += ((size_t)gx * (size_t)gy_i8 + 31u) & ~(size_t)31u;
            }
        }
        cudaStream_t st = (cudaStream_t)stream;
        void *scr_i8 = (need_i8 > 0) ? hcg_part_buf(ctx, st, need_i8, INK2_5MAT_PART_CAP) : nullptr;
        if (need_i8 > xi8_tot_b && !scr_i8) {
            /* split K's partial sums past the cap (or no memory for them): K whole, no partials, rather than a refusal a
             * pre-quantized x cannot fall back from (0: the chain lost) */
            need_i8 = xi8_tot_b; sem_t_i8 = 0;
            for (int j = 0; j < 5; j++) { ns_i8[j] = 1; kc_i8[j] = I; poff_i8[j] = need_i8; }
            scr_i8 = need_i8 > 0 ? hcg_part_buf(ctx, st, need_i8, INK2_5MAT_PART_CAP) : nullptr;
        }
        if (need_i8 == 0 || scr_i8) {
            unsigned *sem_b = sem_t_i8 ? ink2_sem_alloc(ctx, sem_t_i8) : nullptr;
            const char *xi8_p[3];
            if (x_pre_i8) {
                xi8_p[0] = static_cast<const char *>(xhq);
                xi8_p[1] = static_cast<const char *>((xidx[2] == 1) ? hk : hv);
                xi8_p[2] = static_cast<const char *>(hv);
            } else {
                char *w0 = static_cast<char *>(scr_i8);
                char *w1 = w0 + xi8_each;
                char *w2 = w0 + 2u * xi8_each;
                xi8_p[0] = w0; xi8_p[1] = w1; xi8_p[2] = w2;
                const unsigned gx_q = (unsigned)(S < 65535 ? S : 65535);
                if (n_xh == 1) {
                    coli_launch(ink2_quant_x_i8_row_k<true>, gx_q, 256, 0, st, w0, x_row_b, xhq, S, I);
                } else {
                    const void *x1p = (xidx[2] == 1) ? hk : hv;
                    const void *x2p = (n_xh == 3) ? hv : nullptr;
                    coli_launch(ink2_quant_x_i8_3_row_k<true>, dim3(gx_q, (unsigned)n_xh), 256, 0, st,
                                w0, w1, n_xh == 3 ? w2 : nullptr, x_row_b, xhq, x1p, x2p, S, I);
                }
            }
            Ink2Imma5Mat P8 = {};
            P8.x_row_bytes = x_row_b; P8.n_mats = 5; P8.S = S; P8.I = I;
            int tot_blk8 = 0;
            size_t sem_o8 = 0;
            for (int j = 0; j < 5; j++) {
                const int O = ts[j]->O, gx = O / 128;
                P8.m[j].y = ys[j];
                P8.m[j].part = ns_i8[j] > 1 ? reinterpret_cast<float *>(static_cast<char *>(scr_i8) + poff_i8[j]) : nullptr;
                P8.m[j].sem = (ns_i8[j] > 1 && sem_b) ? (sem_b + sem_o8) : nullptr;
                if (ns_i8[j] > 1) sem_o8 += ((size_t)gx * (size_t)gy_i8 + 31u) & ~(size_t)31u;
                P8.m[j].xi8 = xi8_p[xidx[j]];
                P8.m[j].w = static_cast<const Ink2Q8MicroTile16x128 *>(ts[j]->weights);
                P8.m[j].O = O; P8.m[j].ns = ns_i8[j]; P8.m[j].kc = kc_i8[j];
                P8.m[j].gx = gx; P8.m[j].gy = gy_i8; P8.m[j].blk0 = tot_blk8;
                tot_blk8 += gx * gy_i8 * ns_i8[j];
            }
            constexpr int sm8 = Ink2ImmaQ8Trait<128>::SMEM;
            bool m128_ok = ink2_prefill_imma_5mat_on() && (S & 127) == 0 && (I & 127) == 0;
            for (int j = 0; j < 5 && m128_ok; j++)
                if ((P8.m[j].O & 127) != 0 || (P8.m[j].kc & 127) != 0 || P8.m[j].kc < 128) m128_ok = false;
            if (m128_ok) {
                ink2_set_smem_carve((const void *)hcm_imma_q8_5mat_128_k, sm8, &g_ink2_imma_5m_128, tq->device);
                coli_launch(hcm_imma_q8_5mat_128_k, (unsigned)tot_blk8, 256, sm8, st, P8);
            } else {
                ink2_set_smem_carve((const void *)hcm_imma_q8_5mat_k<128>, sm8, &g_ink2_imma_5m128, tq->device);
                coli_launch(hcm_imma_q8_5mat_k<128>, (unsigned)tot_blk8, 256, sm8, st, P8);
            }
            for (int j = 0; j < 5; j++) {
                if (ns_i8[j] > 1 && !P8.m[j].sem) {
                    const long long ny = (long long)S * ts[j]->O;
                    coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, ys[j], (const float *)P8.m[j].part, ny, ns_i8[j]);
                }
            }
            if (!x_pre_i8 && xi8_tot_b > 0) (void)coli_cuda_ink2_discard_l2_async(tq->device, scr_i8, xi8_tot_b, st);
            return cuda_ok(cudaGetLastError(), "ink2 qkrvag f16x imma pf launch") ? 1 : 0;
        }
        if (x_pre_i8) return 0;
    }
    int tile_dev = S <= 64 ? 4 : S > 128 ? 3 : 1;
    if (tile_dev == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile_dev = 1;
    const int BMt = tile_dev == 3 ? 256 : tile_dev == 4 ? 64 : 128;
    const long long slots = (long long)ctx->sms * (tile_dev == 1 || tile_dev == 4 ? 2 : 1);
    const int launch_bm = (S <= 64) ? 64 : ((S == 512 && ctx->smem_optin >= (size_t)HcmTile<256, 128>::SMEM) ? 256 : 128);
    const int gy = (S + launch_bm - 1) / launch_bm;
    size_t need = 0;
    int ns[5], kc[5];
    size_t part_off[5], sem_tiles = 0;
    for (int j = 0; j < 5; j++) {
        const int O = ts[j]->O, gx = (O + 127) / 128;
        const long long blocks = (long long)gx * ((S + BMt - 1) / BMt);
        int s_ = 1;
        if (blocks < slots) {
            long long f = slots / blocks;
            s_ = (int)(f < I / 512 ? f : I / 512);
            if (s_ > 8) s_ = 8;
            if (s_ < 1) s_ = 1;
        }
        int k_ = ((I + s_ - 1) / s_ + 255) / 256 * 256;
        if (k_ > I) k_ = I;
        s_ = (I + k_ - 1) / k_;
        ns[j] = s_; kc[j] = k_;
        part_off[j] = need;
        if (s_ > 1) {
            const size_t pb = (size_t)gx * (size_t)gy * (size_t)s_ * (size_t)(launch_bm * 128) * sizeof(float);
            need += (pb + 255u) & ~(size_t)255u;
            sem_tiles += ((size_t)gx * (size_t)gy + 31u) & ~(size_t)31u;
        }
    }
    cudaStream_t st = (cudaStream_t)stream;
    void *scr = nullptr;
    if (need > 0) {
        scr = hcg_part_buf(ctx, st, need, INK2_5MAT_PART_CAP);
        if (!scr) return -1;
    }
    unsigned *sem_base = sem_tiles ? ink2_sem_alloc(ctx, sem_tiles) : nullptr;
    Ink2Dense5Mat P;
    P.n_mats = 5; P.S = S; P.I = I;
    int tot_blk = 0;
    size_t sem_off = 0;
    for (int j = 0; j < 5; j++) {
        const int O = ts[j]->O, gx = (O + 127) / 128;
        P.m[j].y = ys[j];
        P.m[j].part = ns[j] > 1 ? reinterpret_cast<float *>((char *)scr + part_off[j]) : nullptr;
        P.m[j].sem = (ns[j] > 1 && sem_base) ? (sem_base + sem_off) : nullptr;
        if (ns[j] > 1) sem_off += ((size_t)gx * (size_t)gy + 31u) & ~(size_t)31u;
        P.m[j].xh = xhs[j];
        P.m[j].w = (const bd_u32 *)ts[j]->weights;
        P.m[j].rw = ts[j]->row_words;
        P.m[j].O = O; P.m[j].ns = ns[j]; P.m[j].kc = kc[j];
        P.m[j].gx = gx; P.m[j].gy = gy; P.m[j].blk0 = tot_blk;
        P.m[j].align_o = (O & 127) == 0 ? 1 : 0;
        tot_blk += gx * gy * ns[j];
    }
    const bool p16 = (tq->planar == 16);
    if (launch_bm == 64) {
        constexpr int sm = HcmTile<64, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, true>, sm, &g_ink2_q8_5mat_p16_64, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<64, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<64, false>, sm, &g_ink2_q8_5mat_64, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<64, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    } else if (launch_bm == 256) {
        constexpr int sm = HcmTile<256, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, true>, sm, &g_ink2_q8_5mat_p16_256, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<256, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<256, false>, sm, &g_ink2_q8_5mat_256, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<256, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    } else {
        constexpr int sm = HcmTile<128, 128>::SMEM;
        if (p16) {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, true>, sm, &g_ink2_q8_5mat_p16_128, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<128, true>, (unsigned)tot_blk, 256, sm, st, P);
        } else {
            ink2_set_smem_carve((const void *)hcm_dense_q8_5mat_k<128, false>, sm, &g_ink2_q8_5mat_128, tq->device);
            coli_launch(hcm_dense_q8_5mat_k<128, false>, (unsigned)tot_blk, 256, sm, st, P);
        }
    }
    for (int j = 0; j < 5; j++) {
        if (ns[j] > 1 && !P.m[j].sem) {
            const long long ny = (long long)S * ts[j]->O;
            coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, ys[j], (const float *)P.m[j].part, ny, ns[j]);
        }
    }
    return cuda_ok(cudaGetLastError(), "ink2 qkrvag f16x pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_q8_f16x_ok(ColiCudaTensor *t, int S) {
    if (!t || S <= BD_GEMV_MAX_S) return 0;
    const char *eh = std::getenv("COLI_CUDA_BD_HCM");
    const char *et = std::getenv("COLI_CUDA_HCM_TILE");
    const int ftile = et ? std::atoi(et) : 0;
    if ((eh && *eh == '0') || ftile == 2) return 0;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || ctx->compute_major < 8) return 0;
    if (hcm_type(t->fmt, t->I) != 8 || t->O < 1 || (t->O & 127)) return 0;
    const bool force_p16 = (t->planar == 16);
    if (!ctx->ink2_persist_scr && !force_p16) return 0;
    return 1;
}

static int ink2_imma_q8_gemm_try(DeviceContext *ctx, ColiCudaTensor *t, const void *x_in, int x_mode,
                                 float *y, int S, cudaStream_t st) {
    if (!ctx || !t || !x_in || !y || S <= 96 || t->planar != 16 ||
        !ink2_prefill_imma_on() || ink2_gq_exact_on()) return 0;
    const int I = t->I, O = t->O;
    if ((I & 127) != 0 || (O & 127) != 0 || ((uintptr_t)x_in & 15u) != 0 || ((uintptr_t)y & 15u) != 0) return 0;
    const int gx = O / 128;
    const int BM = 128;
    const int MINB = 2;
    const int gy = (S + BM - 1) / BM;
    const long long blocks = (long long)gx * gy, slots = (long long)ctx->sms * MINB;
    int ns = 1;
    if (blocks < slots) {
        long long f = slots / blocks;
        ns = (int)(f < I / 512 ? f : I / 512);
        if (ns > 8) ns = 8;
        if (ns < 1) ns = 1;
    }
    int kc = ((I + ns - 1) / ns + 255) / 256 * 256;
    if (kc > I) kc = I;
    ns = (I + kc - 1) / kc;
    const bool pre_i8 = (x_mode == 2);
    const size_t x_row_b = pre_i8 ? ((size_t)I * 2u) : ((size_t)I + (size_t)(I >> 3));
    const size_t xi8_b = pre_i8 ? 0u : ((((size_t)S * x_row_b) + 255u) & ~(size_t)255u);
    const size_t n_tiles = (size_t)gx * (size_t)gy;
    unsigned *sem = (ns > 1) ? ink2_sem_alloc(ctx, n_tiles) : nullptr;
    const size_t part_b = (ns > 1)
        ? ((sem != nullptr) ? n_tiles * (size_t)ns * (size_t)(BM * 128) * sizeof(float)
                            : (size_t)ns * (size_t)S * (size_t)O * sizeof(float))
        : 0u;
    const size_t need_scr = xi8_b + part_b;
    void *scr = (need_scr > 0) ? hcg_part_buf(ctx, st, need_scr + 256u, 48u << 20) : nullptr;
    if (need_scr > 0 && !scr) return 0;
    const char *xi8 = pre_i8 ? static_cast<const char *>(x_in) : static_cast<const char *>(scr);
    float *yp = (ns > 1) ? reinterpret_cast<float *>(static_cast<char *>(scr) + xi8_b) : y;
    if (!pre_i8) {
        const unsigned gx_q = (unsigned)(S < 65535 ? S : 65535);
        char *xi8_w = static_cast<char *>(scr);
        if (x_mode == 1) coli_launch(ink2_quant_x_i8_row_k<true>,  gx_q, 256, 0, st, xi8_w, x_row_b, x_in, S, I);
        else             coli_launch(ink2_quant_x_i8_row_k<false>, gx_q, 256, 0, st, xi8_w, x_row_b, x_in, S, I);
    }
    const dim3 gq((unsigned)gx, (unsigned)gy, (unsigned)ns);
    const Ink2Q8MicroTile16x128 *wm = static_cast<const Ink2Q8MicroTile16x128 *>(t->weights);
    constexpr int sm8 = Ink2ImmaQ8Trait<128>::SMEM;
    if (ink2_prefill_gemm_tiles_on() && (S & 127) == 0 && (kc & 127) == 0 && (I & 127) == 0 && (O & 127) == 0) {
        ink2_set_smem_carve((const void *)hcm_imma_q8_l2sk_128_k, sm8, &g_ink2_imma_sk_128, t->device);
        coli_launch(hcm_imma_q8_l2sk_128_k, gq, 256, sm8, st, y, yp, sem, xi8, x_row_b, wm, S, I, O, kc, ns);
    } else {
        ink2_set_smem_carve((const void *)hcm_imma_q8_l2sk_k<128>, sm8, &g_ink2_imma_sk128, t->device);
        coli_launch(hcm_imma_q8_l2sk_k<128>, gq, 256, sm8, st, y, yp, sem, xi8, x_row_b, wm, S, I, O, kc, ns);
    }
    if (ns > 1 && sem == nullptr) {
        const long long ny = (long long)S * O;
        coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, y, (const float *)yp, ny, ns);
    }
    if (!pre_i8 && xi8_b > 0) (void)coli_cuda_ink2_discard_l2_async(t->device, scr, xi8_b, st);
    return cuda_ok(cudaGetLastError(), "ink2 imma q8 l2sk launch") ? 1 : -1;
}

extern "C" int coli_cuda_ink2_q8_gemm_f16x_pf_async(ColiCudaTensor *t, const void *xh_in, float *y, int S, void *stream) {
    if (fault_injected()) return 0;
    const bool x_pre_i8 = (S < 0);
    if (x_pre_i8) S = -S;
    if (!xh_in || !y || ((uintptr_t)xh_in & 15) || !coli_cuda_ink2_q8_f16x_ok(t, S)) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || !select_ctx(ctx)) return -1;
    const char *et = std::getenv("COLI_CUDA_HCM_TILE");
    const char *es = std::getenv("COLI_CUDA_HCM_SPLIT");
    const int ftile = et ? std::atoi(et) : 0;
    const int fsplit = es ? std::atoi(es) : 0;
    if (t->planar == 16 && !ftile && !fsplit) {
        const int r_i8 = ink2_imma_q8_gemm_try(ctx, t, xh_in, x_pre_i8 ? 2 : 1, y, S, (cudaStream_t)stream);
        if (r_i8 > 0) return 1;
        if (r_i8 < 0 || x_pre_i8) return 0;
    } else if (x_pre_i8) {
        return -1;
    }
    const int I = t->I, O = t->O;
    int tile = (ftile >= 1 && ftile <= 4) ? ftile : (S <= 64 ? 4 : (S > 128 ? 3 : 1));
    if (tile == 3 && ctx->smem_optin < (size_t)HcmTile<256, 128>::SMEM) tile = 1;
    const int BMt = tile == 3 ? 256 : tile == 4 ? 64 : 128;
    const long long blocks = (long long)((O + 127) / 128) * ((S + BMt - 1) / BMt);
    const long long slots = (long long)ctx->sms * (tile == 1 || tile == 4 ? 2 : 1);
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
    ns = (I + kc - 1) / kc;
    int launch_tile = tile;
    if (ctx->ink2_persist_scr && !ftile && tile == 3 && ctx->sms > 0) {
        const long long tot_blk = blocks * ns;
        const long long rem = tot_blk % ctx->sms;
        if ((tot_blk < ctx->sms) || (tot_blk > ctx->sms && rem > 0 && rem < ctx->sms / 2))
            launch_tile = 1;
    }
    const int BMl = launch_tile == 3 ? 256 : launch_tile == 4 ? 64 : 128;
    dim3 gq((unsigned)((O + 127) / 128), (unsigned)((S + BMl - 1) / BMl), (unsigned)ns);
    const bool force_p16 = (t->planar == 16);
    const size_t n_tiles = (size_t)gq.x * (size_t)gq.y;
    unsigned *sem = (ns > 1) ? ink2_sem_alloc(ctx, n_tiles) : nullptr;
    if (ns > 1 && sem == nullptr && !force_p16 && !ctx->ink2_persist_scr) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    float *yp = y;
    if (ns > 1) {
        const size_t part_b = (sem != nullptr)
            ? n_tiles * (size_t)ns * (size_t)(BMl * 128) * sizeof(float)
            : (size_t)ns * (size_t)S * (size_t)O * sizeof(float);
        void *scr = hcg_part_buf(ctx, st, part_b + 256u);
        if (!scr) return -1;
        yp = reinterpret_cast<float *>(scr);
    }
    const bd_u32 *wv = (const bd_u32 *)t->weights;
    const __half *xh = reinterpret_cast<const __half *>(xh_in);
    if (launch_tile == 3)      hcm_q8_l2sk_launch<256>(gq, st, y, yp, sem, xh, wv, t->row_words, S, I, O, kc, ns, force_p16);
    else if (launch_tile == 4) hcm_q8_l2sk_launch<64>(gq, st, y, yp, sem, xh, wv, t->row_words, S, I, O, kc, ns, force_p16);
    else                       hcm_q8_l2sk_launch<128>(gq, st, y, yp, sem, xh, wv, t->row_words, S, I, O, kc, ns, force_p16);
    if (ns > 1 && sem == nullptr) {
        const long long ny = (long long)S * O;
        coli_launch(hcm_sum_k, (unsigned)((ny + 255) / 256), 256, 0, st, y, (const float *)yp, ny, ns);
    }
    return cuda_ok(cudaGetLastError(), "ink2 q8 gemm f16x pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_loopgate_pf_async(ColiCudaTensor *tdown, ColiCudaTensor *tf, ColiCudaTensor *tg,
                                                const float *h, const float *msg, float *lz, float *y,
                                                int S, float eps, void *stream) {
    if (fault_injected()) return 0;
    if (!tdown || !tf || !tg || !h || !msg || !lz || !y || S <= BD_GEMV_MAX_S) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    if (!f32t_on) return -1;
    DeviceContext *ctx = find_ctx(tdown->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    if (tdown->fmt != 0 || tf->fmt != 0 || tg->fmt != 0 ||
        tdown->I != 4608 || tdown->O != 64 || tf->I != 64 || tf->O != 2304 || tg->I != 64 || tg->O != 2304 ||
        tf->device != tdown->device || tg->device != tdown->device) return -1;
    if (((uintptr_t)h & 15) || ((uintptr_t)msg & 15) || ((uintptr_t)lz & 15) ||
        ((uintptr_t)tdown->weights & 15) || ((uintptr_t)tf->weights & 15) || ((uintptr_t)tg->weights & 15)) return -1;
    /* check that dev's f32t_gemm takes (ns = 8, kc = 576) for lg_down (I = 4608, O = 64): 4 * 576 == 2304, an exact split */
    const long long blocks = (long long)((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < 4608 / 256 ? f : 4608 / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((4608 + ns - 1) / ns + 15) / 16 * 16;
    ns = (4608 + kc - 1) / kc;
    if (ns != 8 || kc != 576) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t part_off = (((size_t)8 * S * 64 * sizeof(float)) + 255u) & ~(size_t)255u;
    const size_t need = part_off + (size_t)2 * S * sizeof(float);
    void *scr = hcg_part_buf(ctx, st, need);
    if (!scr) return -1;
    float *yp = (float *)scr;
    float *r_hm = reinterpret_cast<float *>((char *)scr + part_off);
    ink2_f32t_carve_init(tdown->device);
    coli_launch(ink2_rms_hm_k, dim3((unsigned)S, 2u), 256, 0, st, h, msg, r_hm, S, eps);
    coli_launch(f32t_gemm_lg_down_scaled_k<32>, dim3(1u, (unsigned)((S + 31) / 32), 8u), 128, 0, st,
                yp, h, msg, r_hm, (const float *)tdown->weights, S);
    const long long ny = (long long)S * 64;
    coli_launch(hcm_sum_k, dim3((unsigned)((ny + 255) / 256)), 256, 0, st, lz, (const float *)yp, ny, 8);
    coli_launch(f32t_loopgate_pf_32_k, dim3((unsigned)((2304 + 31) / 32), (unsigned)((S + 63) / 64), 1u), 128, 0, st,
                y, lz, (const float *)tf->weights, (const float *)tg->weights, h, msg, S);
    return cuda_ok(cudaGetLastError(), "ink2 loopgate pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_loopgate_prep_pf_async(ColiCudaTensor *const *t_lg, int n_gates, int n_layers, int l_idx, int gate0,
                                                     const float *h0, const float *h1, const float *h2,
                                                     const float *vr_buf, const float *meta_buf, int r_h_off,
                                                     float *lz_buf, float *y0, float *y1, float *y2, int S, void *stream) {
    if (fault_injected()) return 0;
    if (!t_lg || (n_gates != 1 && n_gates != 3) || n_layers < 1 || l_idx < 0 || l_idx >= n_layers ||
        gate0 < 0 || gate0 + n_gates > 4 || !h0 || !vr_buf || !meta_buf || !lz_buf || !y0 || S <= BD_GEMV_MAX_S) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    if (!f32t_on) return -1;
    DeviceContext *ctx = find_ctx(t_lg[0]->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    const bool sep_h = (h1 != nullptr && h2 != nullptr);
    if (((uintptr_t)h0 & 15) || (sep_h && (((uintptr_t)h1 & 15) || ((uintptr_t)h2 & 15))) ||
        ((uintptr_t)vr_buf & 15) || ((uintptr_t)lz_buf & 15) ||
        ((uintptr_t)y0 & 15) || (n_gates == 3 && (((uintptr_t)y1 & 15) || ((uintptr_t)y2 & 15)))) return -1;
    for (int g = 0; g < n_gates; g++) {
        ColiCudaTensor *td = t_lg[g * 3 + 0], *tf = t_lg[g * 3 + 1], *tg = t_lg[g * 3 + 2];
        if (!td->w_bf16 || !tf->w_bf16 || !tg->w_bf16 ||
            ((uintptr_t)td->w_bf16 & 15) || ((uintptr_t)tf->w_bf16 & 15) || ((uintptr_t)tg->w_bf16 & 15)) return -1;
    }
    const long long blocks = (long long)((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < 4608 / 256 ? f : 4608 / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((4608 + ns - 1) / ns + 15) / 16 * 16;
    ns = (4608 + kc - 1) / kc;
    if (ns != 8 || kc != 576) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t gy = (size_t)((S + 31) / 32);
    const size_t n_tiles = (size_t)n_gates * gy;
    const size_t part_bytes = n_tiles * 8u * (32u * 64u) * sizeof(float);
    void *scr = hcg_part_buf(ctx, st, part_bytes);
    unsigned *sem = scr ? ink2_sem_alloc(ctx, n_tiles) : nullptr;
    if (!scr || !sem) return -1;
    const float2 *sc_tab = reinterpret_cast<const float2 *>(meta_buf);
    const float *r_msg_tab = meta_buf + (size_t)8 * n_layers * S;
    const float *r_h_base = meta_buf + r_h_off;
    Ink2LgPrepArgs P = {};
    P.vr0 = vr_buf;
    P.vr1 = vr_buf + (size_t)S * 2304;
    P.part = (float *)scr;
    P.sem = sem;
    P.S = S;
    P.n_gates = n_gates;
    P.disc_part = (ink2_prefill_gemm_tiles_on() ? 1 : 0) | ((ink2_prefill_gemm_tiles_on() && S >= 1024) ? 2 : 0);
    const bool lg_mt = ink2_prefill_norm_fuse_on() && ([&]() {
        for (int g = 0; g < n_gates; g++) {
            if (!t_lg[g * 3 + 0]->w_bf16_mt || !t_lg[g * 3 + 1]->w_bf16_mt || !t_lg[g * 3 + 2]->w_bf16_mt) return false;
        }
        return true;
    })();
    for (int g = 0; g < n_gates; g++) {
        P.wd[g] = lg_mt ? t_lg[g * 3 + 0]->w_bf16_mt : t_lg[g * 3 + 0]->w_bf16;
        P.wf[g] = lg_mt ? t_lg[g * 3 + 1]->w_bf16_mt : t_lg[g * 3 + 1]->w_bf16;
        P.wg[g] = lg_mt ? t_lg[g * 3 + 2]->w_bf16_mt : t_lg[g * 3 + 2]->w_bf16;
        P.h[g] = !sep_h ? h0 : (g == 0 ? h0 : g == 1 ? h1 : h2);
        P.y[g] = (g == 0 ? y0 : g == 1 ? y1 : y2);
        P.lz[g] = lz_buf + (size_t)g * S * 64;
        const size_t moff = (size_t)(l_idx * 4 + gate0 + g) * S;
        P.sc[g] = sc_tab + moff;
        P.r_msg[g] = r_msg_tab + moff;
        P.r_h[g] = r_h_base + (sep_h ? (size_t)g * S : 0u);
    }
    ink2_f32t_carve_init(t_lg[0]->device);
    if (lg_mt) {
        const bool lg_3g = ink2_prefill_coal_i8_on() && (S >= 256 || !ink2_prefill_gemm_tiles_on());
        if (lg_3g && n_gates == 3) {
            if (!sep_h) {
                coli_launch(f32t_lg_down_3g_k<false>, dim3(8u, (unsigned)gy, 1u), 256, 0, st, P);
            } else {
                coli_launch(f32t_lg_down_prep_bf16_mt_k<true>, dim3(12u, (unsigned)gy, 1u), 128, 0, st, P);
                coli_launch(f32t_lg_down_3g_k<true>,        dim3(4u,  (unsigned)gy, 1u), 256, 0, st, P);
            }
        } else {
            coli_launch(f32t_lg_down_prep_bf16_mt_k<false>, dim3((unsigned)(8 * n_gates), (unsigned)gy, 1u), 128, 0, st, P);
        }
        if ((!ink2_prefill_sconv_route_on() || lg_3g) && n_gates == 3 && S >= 256) {
            coli_launch(f32t_loopgate_prep_32_bf16_mt_k<true>, dim3(72u, (unsigned)((S + 63) / 64), 1u), 128, 0, st, P);
        } else {
            const bool y0_alias_m = (n_gates == 3) && (y0 == P.h[1] || y0 == P.h[2]);
            if (y0_alias_m) {
                Ink2LgPrepArgs Pkv = P;
                Pkv.n_gates = 2;
                for (int k = 0; k < 2; k++) {
                    Pkv.wd[k] = P.wd[k + 1]; Pkv.wf[k] = P.wf[k + 1]; Pkv.wg[k] = P.wg[k + 1];
                    Pkv.h[k] = P.h[k + 1]; Pkv.y[k] = P.y[k + 1]; Pkv.lz[k] = P.lz[k + 1];
                    Pkv.sc[k] = P.sc[k + 1]; Pkv.r_msg[k] = P.r_msg[k + 1]; Pkv.r_h[k] = P.r_h[k + 1];
                }
                Ink2LgPrepArgs Pq = P;
                Pq.n_gates = 1;
                coli_launch(f32t_loopgate_prep_32_bf16_mt_k<false>, dim3(72u * 2u, (unsigned)((S + 63) / 64), 1u), 128, 0, st, Pkv);
                coli_launch(f32t_loopgate_prep_32_bf16_mt_k<false>, dim3(72u,      (unsigned)((S + 63) / 64), 1u), 128, 0, st, Pq);
            } else {
                coli_launch(f32t_loopgate_prep_32_bf16_mt_k<false>, dim3((unsigned)(72 * n_gates), (unsigned)((S + 63) / 64), 1u), 128, 0, st, P);
            }
        }
        return cuda_ok(cudaGetLastError(), "ink2 loopgate prep pf mt launch") ? 1 : 0;
    }
    coli_launch(f32t_lg_down_prep_bf16_k, dim3((unsigned)(8 * n_gates), (unsigned)gy, 1u), 128, 0, st, P);
    const bool y0_alias = (n_gates == 3) && (y0 == P.h[1] || y0 == P.h[2]);
    if (y0_alias) {
        /* a sliding layer has h0 == h1 == h2 == y0: k and v first, which do not alias it, then q in place, last */
        Ink2LgPrepArgs Pkv = P;
        Pkv.n_gates = 2;
        for (int k = 0; k < 2; k++) {
            Pkv.wd[k] = P.wd[k + 1]; Pkv.wf[k] = P.wf[k + 1]; Pkv.wg[k] = P.wg[k + 1];
            Pkv.h[k] = P.h[k + 1]; Pkv.y[k] = P.y[k + 1]; Pkv.lz[k] = P.lz[k + 1];
            Pkv.sc[k] = P.sc[k + 1]; Pkv.r_msg[k] = P.r_msg[k + 1]; Pkv.r_h[k] = P.r_h[k + 1];
        }
        Ink2LgPrepArgs Pq = P;
        Pq.n_gates = 1;
        coli_launch(f32t_loopgate_prep_32_bf16_k, dim3(72u * 2u, (unsigned)((S + 63) / 64), 1u), 128, 0, st, Pkv);
        coli_launch(f32t_loopgate_prep_32_bf16_k, dim3(72u,      (unsigned)((S + 63) / 64), 1u), 128, 0, st, Pq);
    } else {
        coli_launch(f32t_loopgate_prep_32_bf16_k, dim3((unsigned)(72 * n_gates), (unsigned)((S + 63) / 64), 1u), 128, 0, st, P);
    }
    return cuda_ok(cudaGetLastError(), "ink2 loopgate prep pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_f32_gemm_pf_async(ColiCudaTensor *t, const float *x, float *y, int S, void *stream) {
    if (fault_injected()) return 0;
    if (!t || !x || !y || S <= BD_GEMV_MAX_S || t->fmt != 0) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    const int I = t->I, O = t->O;
    if (!f32t_on || (I & 3) || ((uintptr_t)x & 15) || ((uintptr_t)t->weights & 15)) return -1;
    if (O > 128) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    /* Exact dev (ns, kc) matching f32t_gemm:5543-5547 */
    const long long blocks = (long long)((O + 63) / 64) * ((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 256 ? f : I / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((I + ns - 1) / ns + 15) / 16 * 16;
    ns = (I + kc - 1) / kc;
    cudaStream_t st = (cudaStream_t)stream;
    ink2_f32t_carve_init(t->device);
    const int bf16_on = ink2_prefill_bf16_on();
    if (bf16_on && t->w_bf16 && !(I & 7) && !((uintptr_t)t->w_bf16 & 15)) {
        const bool use_mt = ink2_prefill_norm_fuse_on() && t->w_bf16_mt && !(I & 15) && !((uintptr_t)t->w_bf16_mt & 15);
        const int s_32_lim = use_mt ? 512 : 384;
        const int gy64 = (S + 63) / 64, gx64 = (O + 63) / 64;
        const bool tile32 = use_mt && ink2_prefill_gemm_tiles_on() && O > 32 && S > s_32_lim &&
                               ((long long)gx64 * gy64 * ns > 3LL * (ctx->sms > 0 ? ctx->sms : 1));
        const int bm = (O <= 32 || S <= s_32_lim || tile32) ? 32 : 64;
        const int bn = (O <= 32) ? 32 : 64;
        const unsigned gx = (unsigned)((O + bn - 1) / bn), gy = (unsigned)((S + bm - 1) / bm);
        const size_t n_tiles = (size_t)gx * (size_t)gy;
        float *part = nullptr;
        unsigned *sem = nullptr;
        if (ns > 1) {
            part = (float *)hcg_part_buf(ctx, st, n_tiles * (size_t)ns * (size_t)(bm * bn) * sizeof(float));
            sem = part ? ink2_sem_alloc(ctx, n_tiles) : nullptr;
        }
        if (ns <= 1 || (part && sem)) {
            if (use_mt) {
                const int swap_z = (gx == 1 && ns > 1) ? 1 : 0;
                const dim3 gd = swap_z ? dim3((unsigned)ns, gy, 1u) : dim3(gx, gy, (unsigned)ns);
                const bool sp = (ns > 1 && ink2_prefill_gemm_tiles_on());
                if (O <= 32) {
                    if (sp) coli_launch((f32t_bf16_noscr_mt_k<32, 32, 6, false, true>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                    else    coli_launch((f32t_bf16_noscr_mt_k<32, 32, 6, false, false>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                } else if (bm == 32) {
                    if (sp) coli_launch((f32t_bf16_noscr_mt_k<32, 64, 5, false, true>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                    else    coli_launch((f32t_bf16_noscr_mt_k<32, 64, 5, false, false>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                } else {
                    if (sp) coli_launch((f32t_bf16_noscr_mt_k<64, 64, 3, false, true>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                    else    coli_launch((f32t_bf16_noscr_mt_k<64, 64, 3, false, false>), gd, 128, 0, st,
                                        y, part, sem, x, t->w_bf16_mt, nullptr, nullptr, S, I, O, kc, ns, swap_z);
                }
            } else if (O <= 32) {
                coli_launch(f32t_bf16_noscr_k<32, 32, 6>, dim3(gx, gy, (unsigned)ns), 128, 0, st,
                            y, part, sem, x, t->w_bf16, S, I, O, kc, ns);
            } else if (S <= 384) {
                coli_launch(f32t_bf16_noscr_k<32, 64, 5>, dim3(gx, gy, (unsigned)ns), 128, 0, st,
                            y, part, sem, x, t->w_bf16, S, I, O, kc, ns);
            } else {
                coli_launch(f32t_bf16_noscr_k<64, 64, 3>, dim3(gx, gy, (unsigned)ns), 128, 0, st,
                            y, part, sem, x, t->w_bf16, S, I, O, kc, ns);
            }
            return cuda_ok(cudaGetLastError(), "ink2 f32 bf16 gemm pf launch") ? 1 : 0;
        }
    }
    const bool use_32x32 = (O <= 32);
    const bool use_32x64 = (!use_32x32 && O <= 128 && S <= 384);
    if (!use_32x32 && !use_32x64) return -1;
    float *yp = y;
    if (ns > 1) {
        void *scr = hcg_part_buf(ctx, st, (size_t)ns * S * O * sizeof(float));
        if (!scr) return -1;
        yp = (float *)scr;
    }
    if (use_32x32) {
        coli_launch(f32t_gemm_ink2_k<32, 32, 6>, dim3((unsigned)((O + 31) / 32), (unsigned)((S + 31) / 32), (unsigned)ns), 128, 0, st,
                    yp, x, (const float *)t->weights, S, I, O, kc);
    } else {
        coli_launch(f32t_gemm_ink2_k<32, 64, 5>, dim3((unsigned)((O + 63) / 64), (unsigned)((S + 31) / 32), (unsigned)ns), 128, 0, st,
                    yp, x, (const float *)t->weights, S, I, O, kc);
    }
    if (ns > 1) {
        const long long ny = (long long)S * O;
        coli_launch(hcm_sum_k, dim3((unsigned)((ny + 255) / 256)), 256, 0, st, y, (const float *)yp, ny, ns);
    }
    return cuda_ok(cudaGetLastError(), "ink2 f32 gemm pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_f32_gemm_norm_pf_async(ColiCudaTensor *t, const float *x,
                                                     const float *w_norm, const float *r_norm,
                                                     float *y, int S, void *stream) {
    if (fault_injected()) return 0;
    if (!t || S <= BD_GEMV_MAX_S || t->fmt != 0 || t->O > 128 || (t->I & 15) || !t->w_bf16_mt ||
        ((uintptr_t)t->w_bf16_mt & 15) || !ink2_prefill_norm_fuse_on()) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    if (!f32t_on || !ink2_prefill_bf16_on()) return -1;
    DeviceContext *ctx = find_ctx(t->device);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    if (!y) return 1; /* dry-run capability probe */
    if (!x || !w_norm || !r_norm || ((uintptr_t)x & 15)) return -1;
    const int I = t->I, O = t->O;
    const long long blocks = (long long)((O + 63) / 64) * ((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 256 ? f : I / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((I + ns - 1) / ns + 15) / 16 * 16;
    ns = (I + kc - 1) / kc;
    cudaStream_t st = (cudaStream_t)stream;
    ink2_f32t_carve_init(t->device);
    const int gy64 = (S + 63) / 64, gx64 = (O + 63) / 64;
    const bool tile32 = ink2_prefill_gemm_tiles_on() && O > 32 && S > 512 &&
                           ((long long)gx64 * gy64 * ns > 3LL * (ctx->sms > 0 ? ctx->sms : 1));
    const int bm = (O <= 32 || S <= 512 || tile32) ? 32 : 64;
    const int bn = (O <= 32) ? 32 : 64;
    const unsigned gx = (unsigned)((O + bn - 1) / bn), gy = (unsigned)((S + bm - 1) / bm);
    const size_t n_tiles = (size_t)gx * (size_t)gy;
    float *part = nullptr;
    unsigned *sem = nullptr;
    if (ns > 1) {
        part = (float *)hcg_part_buf(ctx, st, n_tiles * (size_t)ns * (size_t)(bm * bn) * sizeof(float));
        sem = part ? ink2_sem_alloc(ctx, n_tiles) : nullptr;
        if (!part || !sem) return -1;
    }
    const int swap_z = (gx == 1 && ns > 1) ? 1 : 0;
    const dim3 gd = swap_z ? dim3((unsigned)ns, gy, 1u) : dim3(gx, gy, (unsigned)ns);
    const bool sp = (ns > 1 && ink2_prefill_gemm_tiles_on());
    if (O <= 32) {
        if (sp) coli_launch((f32t_bf16_noscr_mt_k<32, 32, 6, true, true>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
        else    coli_launch((f32t_bf16_noscr_mt_k<32, 32, 6, true, false>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
    } else if (bm == 32) {
        if (sp) coli_launch((f32t_bf16_noscr_mt_k<32, 64, 5, true, true>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
        else    coli_launch((f32t_bf16_noscr_mt_k<32, 64, 5, true, false>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
    } else {
        if (sp) coli_launch((f32t_bf16_noscr_mt_k<64, 64, 3, true, true>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
        else    coli_launch((f32t_bf16_noscr_mt_k<64, 64, 3, true, false>), gd, 128, 0, st,
                            y, part, sem, x, t->w_bf16_mt, w_norm, r_norm, S, I, O, kc, ns, swap_z);
    }
    return cuda_ok(cudaGetLastError(), "ink2 f32 bf16 norm gemm pf launch") ? 1 : 0;
}

extern "C" int coli_cuda_ink2_f32_gemm_norm3_pf_async(ColiCudaTensor *const t[3], const float *const x[3],
                                                      const float *const w_norm[3], const float *const r_norm[3],
                                                      float *const y[3], int S, void *stream) {
    if (fault_injected()) return 0;
    if (!ink2_prefill_gemm_tiles_on() || !ink2_prefill_norm_fuse_on() || !t || !x || !w_norm || !r_norm || !y || S <= BD_GEMV_MAX_S) return -1;
    static int f32t_on = -1;
    if (f32t_on < 0) { const char *e = std::getenv("COLI_CUDA_F32T"); f32t_on = !(e && *e == '0'); }
    if (!f32t_on || !ink2_prefill_bf16_on()) return -1;
    if (!t[0] || !t[1] || !t[2]) return -1;
    const int dev = t[0]->device, I = t[0]->I;
    if (I < 16 || (I & 15)) return -1;
    for (int p = 0; p < 3; p++) {
        if (t[p]->device != dev || t[p]->fmt != 0 || t[p]->I != I || t[p]->O < 1 || t[p]->O > 32 ||
            !t[p]->w_bf16_mt || ((uintptr_t)t[p]->w_bf16_mt & 15) || !x[p] || ((uintptr_t)x[p] & 15) ||
            !w_norm[p] || !r_norm[p] || !y[p]) return -1;
    }
    DeviceContext *ctx = find_ctx(dev);
    if (!ctx || ctx->compute_major < 8 || !select_ctx(ctx)) return -1;
    const long long blocks = (long long)((S + 63) / 64), slots = 4LL * (ctx->sms > 0 ? ctx->sms : 1);
    int ns = 1;
    if (blocks < slots) { long long f = slots / blocks; ns = (int)(f < I / 256 ? f : I / 256); if (ns > 8) ns = 8; if (ns < 1) ns = 1; }
    int kc = ((I + ns - 1) / ns + 15) / 16 * 16;
    ns = (I + kc - 1) / kc;
    cudaStream_t st = (cudaStream_t)stream;
    ink2_f32t_carve_init(dev);
    const unsigned gy = (unsigned)((S + 31) / 32);
    const size_t part_each_elems = (size_t)gy * (size_t)ns * (32u * 32u);
    float *part_base = nullptr;
    unsigned *sem_base = nullptr;
    if (ns > 1) {
        part_base = (float *)hcg_part_buf(ctx, st, 3u * part_each_elems * sizeof(float));
        sem_base = part_base ? ink2_sem_alloc(ctx, 3u * (size_t)gy) : nullptr;
        if (!part_base || !sem_base) return -1;
    }
    Ink2F32Norm3Args A = {};
    A.S = S; A.I = I; A.kc = kc; A.ns = ns;
    for (int p = 0; p < 3; p++) {
        A.x[p] = x[p]; A.w_norm[p] = w_norm[p]; A.r_norm[p] = r_norm[p];
        A.w_mt[p] = t[p]->w_bf16_mt; A.y[p] = y[p]; A.O[p] = t[p]->O;
        A.part[p] = part_base ? (part_base + (size_t)p * part_each_elems) : nullptr;
        A.sem[p]  = sem_base  ? (sem_base  + (size_t)p * (size_t)gy)      : nullptr;
    }
    const dim3 gd((unsigned)ns, gy, 3u);
    if (ns > 1 && ink2_prefill_gemm_tiles_on())
        coli_launch(f32t_bf16_noscr_mt_3g_k<true>, gd, 128, 0, st, A);
    else
        coli_launch(f32t_bf16_noscr_mt_3g_k<false>, gd, 128, 0, st, A);
    return cuda_ok(cudaGetLastError(), "ink2 f32 bf16 norm3 gemm pf launch") ? 1 : 0;
}
#else
extern "C" int coli_cuda_ink2_f32_bf16_prep(ColiCudaTensor *, const float *) { return 0; }
extern "C" int coli_cuda_ink2_qkrvag_pf_async(ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *,
                                              const float *, const float *, const float *, float *, float *, float *, float *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_qkrvag_f16x_ok(ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, int) { return 0; }
extern "C" int coli_cuda_ink2_qkrvag_f16x_pf_async(ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *,
                                                   const void *, const void *, const void *, float *, float *, float *, float *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_q8_f16x_ok(ColiCudaTensor *, int) { return 0; }
extern "C" int coli_cuda_ink2_q8_gemm_f16x_pf_async(ColiCudaTensor *, const void *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_loopgate_pf_async(ColiCudaTensor *, ColiCudaTensor *, ColiCudaTensor *,
                                                const float *, const float *, float *, float *, int, float, void *) { return -1; }
extern "C" int coli_cuda_ink2_loopgate_prep_pf_async(ColiCudaTensor *const *, int, int, int, int,
                                                     const float *, const float *, const float *,
                                                     const float *, const float *, int,
                                                     float *, float *, float *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_f32_gemm_pf_async(ColiCudaTensor *, const float *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_f32_gemm_norm_pf_async(ColiCudaTensor *, const float *, const float *, const float *, float *, int, void *) { return -1; }
extern "C" int coli_cuda_ink2_f32_gemm_norm3_pf_async(ColiCudaTensor *const *, const float *const *, const float *const *, const float *const *, float *const *, int, void *) { return -1; }
#endif
