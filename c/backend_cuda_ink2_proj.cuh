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

#else
#endif
