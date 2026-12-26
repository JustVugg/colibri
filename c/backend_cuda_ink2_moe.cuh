/* backend_cuda_ink2_moe.cuh -- Inkling-2's experts, included by backend_cuda.cu after the routing:
 *   kernels          grouped GEMVs for small groups, grouped GEMMs on the tensor cores, the repack into
 *                    micro-tiles, the scatter-sum back to the rows, the activation;
 *   the plan         the split-K's parameters, and waves sized to L2;
 *   a decode row     the experts of one row, by cp.async in stages;
 *   the prompt       the super-batch over several windows (visit-major), and coli_cuda_ink2_prefill_moe_async,
 *                    the prompt's MoE on the device, bit-identical to the host's. */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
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
    if (!cuda_ok(cudaGetLastError(), "ink2 expert repack launch")) return 0;
    ctx->ink2_repacked = target_planar == 16;
    return 1;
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

#else
extern "C" int coli_cuda_ink2_expert_repack_async(int, CcExpert *, const int *, const int *, const char *,
                                                  int, int, int, int, int, void *) { return 1; }

#endif
