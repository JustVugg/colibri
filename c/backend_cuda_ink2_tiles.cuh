/* backend_cuda_ink2_tiles.cuh -- the tiles of Inkling-2's experts, included by backend_cuda.cu after
 * backend_cuda_ink2_common.cuh: the tasks a grouped launch hands its CTAs, SiTU (the experts' activation), the
 * NVFP4 tiles on the tensor cores (HMMA), the [O/16, I/128] micro-tiles and their Simt8 kernels, the tiles' second
 * version (BK = 64), X quantized to INT8, and Q8_0 x Q8_1 on the INT8 tensor cores (IMMA). The kernels that use
 * them are in backend_cuda_ink2_proj.cuh and backend_cuda_ink2_moe.cuh. */

/* ---- the tasks a grouped launch hands its CTAs --------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
struct Ink2S1Task    { const bd_u32 *W; const float *x; float *y; };
struct Ink2S1GuTask  { const bd_u32 *Wg; const bd_u32 *Wu; const float *x; float *y; };
struct Ink2SmTask    { const bd_u32 *W; const float *x; float *y; int nrow; };
struct Ink2SmGuTask  { const bd_u32 *Wg; const bd_u32 *Wu; const float *x; float *y; int nrow; };
struct Ink2HcgTask   { const uint8_t *w; const float *x; float *yp; float *y; int S, gx, gy, ns, kc; };
struct Ink2HcmTask   { const bd_u32 *w; const __half *xh; float *yp; float *y; int S, gx, gy, ns, kc; };
struct Ink2HcmGluTask{ const bd_u32 *wg; const bd_u32 *wu; const __half *xh; void *y; int S, gx, gy, ns, kc; };
struct Ink2SumTask   { float *y; const float *yp; int ny, ns; };

/* ---- SiTU, the experts' activation --------------------------------------------------------------- */

/* cu_xb.cu's cu_act_k, the SiTU-GLU arithmetic exactly. */
__device__ __forceinline__ float ink2_pf_situ_tanh(float x) {
    return fabsf(x) < 0.000244140625f ? x : tanhf(x);
}
__device__ __forceinline__ float ink2_pf_situ_val(float gt, float ut, float a, float b) {
    return a * ink2_pf_situ_tanh(gt / a) * (1.f / (1.f + expf(-gt))) * (b * ink2_pf_situ_tanh(ut / b));
}

// Distribute the SiTU epilogue across the 16 lanes that own one output column.
template<int NR>
__device__ __forceinline__ void ink2_gu_situ_rows(const float (&g0)[NR], const float (&g1)[NR],
                                                  const float (&u0)[NR], const float (&u1)[NR],
                                                  float *y, int rows, int columns, int column,
                                                  float act_a, float act_b) {
    static_assert(NR <= 16, "one live row per half-warp lane");
    const int lane = threadIdx.x & 15;
    const int leader = threadIdx.x & 16;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int r = 0; r < NR; ++r) if (r < rows) {
        float vg = __fadd_rn(g0[r], g1[r]);
        float vu = __fadd_rn(u0[r], u1[r]);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vg += bd_shfl_xor(vg, off);
            vu += bd_shfl_xor(vu, off);
        }
        // Each half-warp uses precisely its former writer's two reduced values.
        vg = bd_shfl(vg, leader);
        vu = bd_shfl(vu, leader);
        if (lane == r) {
            gate = vg;
            up = vu;
        }
    }
    if (column < columns && lane < rows)
        y[(size_t)lane * columns + column] = ink2_pf_situ_val(gate, up, act_a, act_b);
}

/* ---- NVFP4 tiles on the tensor cores (HMMA) ------------------------------------------------------ */

/* One CTA computes a single output tile. All rows of a shortened tail use
 * the split count and K span calculated for their original expert. */
enum class Ink2TileShape { Rows64, Split128, Single128, Rows32, Rows48 };
struct Ink2MixedTileTask { Ink2HcmGluTask task; Ink2TileShape shape; };

#if HCM_BODY
template<int BM, int BN, bool GLU, bool UnrollK = false>
__device__ __forceinline__ void hcm_nvfp4_grp_coal_tile(const Ink2HcmGluTask &s_t, int s_rem,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    static_assert(BM == 64 || BM == 96 || BM == 128);
    constexpr int WR = (BM + 63) / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8;
    constexpr int WM = BM / WR, NI = WM / 16, NX = WR;
    // The 96-row tile replaces the last tile of a 128-row split task in place.
    constexpr int row_stride = BM == 96 ? 128 : BM;
    constexpr int XS = 3, XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2;
    constexpr int RAW_U32 = 18, RAW_B = BN * RAW_U32 * 4;
    constexpr int ITEMS = BN * 9, N_IT = (ITEMS + 255) / 256;
    constexpr int W_THR = BN * 2;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = threadIdx.x;
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * row_stride, M = s_t.S - m0 < BM ? s_t.S - m0 : BM, n0 = bx * BN;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int xr = t >> 2, xc = t & 3, lr = t >> 1, lh = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;

    unsigned char *Wsm = hcm_sm + XS * XB;
    unsigned char *Wraw_sm = Wsm + 2 * WB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm);
    const unsigned wr0 = xs0 + XS * XB + 2 * WB;

    const __half *Xp_base[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = xr + 64 * q < M;
        Xp_base[q] = s_t.xh + (size_t)(m0 + (xl[q] ? xr + 64 * q : 0)) * ldx + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }
    const bd_u32 *Wsrc[N_IT]; unsigned wdst[N_IT]; bool wok[N_IT];
    #pragma unroll
    for (int k = 0; k < N_IT; k++) {
        const int idx = k * 256 + t;
        if (idx < ITEMS) {
            const int r = idx / 9, c = idx - r * 9;
            int orow; bool is_up;
            if constexpr (GLU) { orow = (n0 >> 1) + ((r >> 4) << 3) + (r & 7); is_up = ((r >> 3) & 1) != 0; }
            else               { orow = n0 + r; is_up = false; }
            wok[k] = orow < O;
            const int col = c * 2;
            Wsrc[k] = (is_up ? s_t.wu : s_t.wg) + (size_t)(wok[k] ? orow : 0) * rw + col;
            wdst[k] = (unsigned)(r * RAW_U32 + col) * 4u;
        } else { wok[k] = false; Wsrc[k] = nullptr; wdst[k] = 0u; }
    }
    const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
    const int ni_live = live_groups < NI ? live_groups : NI;
    float tot[NI][NJ][4];
    for (int z = 0; z < s_t.ns; z++) {
        const int kb0 = z * s_t.kc;
        const int nk = (I - kb0 < s_t.kc ? I - kb0 : s_t.kc) / HCM_BK;
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
        auto ld_x = [&](int st, int kb) {
            #pragma unroll
            for (int q = 0; q < NX; q++)
                if (64 * (q + 1) <= BM || xr + 64 * q < BM)
                    hcm_cp16(xs0 + (unsigned)(st * XB) + xd[q], Xp_base[q] + kb0 + (size_t)kb * HCM_BK, xl[q]);
        };
        auto ld_wraw = [&](int wst, int kb_start) {
            const bd_u32 bw0 = (bd_u32)((kb0 + kb_start * HCM_BK) >> 6) * 9u;
            const unsigned base_dst = wr0 + (unsigned)(wst * RAW_B);
            #pragma unroll
            for (int k = 0; k < N_IT; k++)
                if (k * 256 + t < ITEMS) hcm_cp8(base_dst + wdst[k], Wsrc[k] + bw0, wok[k]);
        };
        auto dec_w = [&](int wsm_st, int kb) {
            if (t < W_THR) {
                const int wstage = (kb >> 2) & 1;
                const bd_u32 *row_p = reinterpret_cast<const bd_u32 *>(Wraw_sm + wstage * RAW_B) + lr * RAW_U32;
                const int sub_blk = (kb >> 1) & 1, sb = ((kb & 1) << 1) + lh;
                const bd_u32 *bp = row_p + sub_blk * 9;
                bd_u32 h_[8];
                bd_nvfp4_dec16h((bp[0] >> (8u * sb)) & 255u, bp[1 + 2 * sb], bp[2 + 2 * sb], h_);
                unsigned char *d_ = Wsm + wsm_st * WB;
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
                *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
            }
        };
        ld_x(0, 0); ld_wraw(0, 0); asm volatile("cp.async.commit_group;\n");
        if (1 < nk) ld_x(1, 1); asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n"); __syncthreads();
        dec_w(0, 0); __syncthreads();
        if (2 < nk) ld_x(2, 2);
        if (4 < nk) ld_wraw(1, 4);
        asm volatile("cp.async.commit_group;\n");
        auto k_step = [&](int kb) {
            if (kb > 0) {
                asm volatile("cp.async.wait_group 1;\n"); __syncthreads();
                const int nx = kb + 2;
                if (nx < nk) ld_x(nx % XS, nx);
                if (((nx & 3) == 2) && (nx + 2 < nk)) ld_wraw(((nx + 2) >> 2) & 1, nx + 2);
                asm volatile("cp.async.commit_group;\n");
            }
            const unsigned xb = xs0 + (unsigned)((kb % XS) * XB), wb = xs0 + (unsigned)(XS * XB + (kb & 1) * WB);
            bd_u32 a[2][4], b[2][NJ / 2][4];
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
            hcm_ldm4(a[0], xb + hcm_swz(wr * WM + ar, ac));
            #pragma unroll
            for (int q = 0; q < 2 * NI; q++) {
                const int kk = q / NI, i = q % NI;
                if (q + 1 < 2 * NI)
                    hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * WM + ((q + 1) % NI) * 16 + ar, 2 * ((q + 1) / NI) + ac));
                if (q == 0) {
                    #pragma unroll
                    for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
                }
                #pragma unroll
                for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
                if (q == 2 && kb + 1 < nk) dec_w((kb + 1) & 1, kb + 1);
            }
        };
        if constexpr (UnrollK) {
            #pragma unroll 4
            for (int kb = 0; kb < nk; ++kb) k_step(kb);
        } else {
            for (int kb = 0; kb < nk; ++kb) k_step(kb);
        }
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = __fadd_rn(tot[i][j][e], acc[i][j][e]);
        }
        if (z + 1 < s_t.ns) { asm volatile("cp.async.wait_all;\n"); __syncthreads(); }
    }
    if constexpr (GLU) {
        asm volatile("cp.async.wait_all;\n"); __syncthreads();
        constexpr int O_EFF = BN / 2, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
        uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
        #pragma unroll
        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
            const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
            const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
            const float v0 = ink2_pf_situ_val(tot[i][j][e],     tot[i][j + 1][e],     act_a, act_b);
            const float v1 = ink2_pf_situ_val(tot[i][j][e + 1], tot[i][j + 1][e + 1], act_a, act_b);
            epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
        }
        __syncthreads();
        const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
        __half *yh = reinterpret_cast<__half *>(s_t.y);
        for (int idx = t; idx < M * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
            if ((n0 >> 1) + c4 * 8 < O)
                *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ldy_h + (n0 >> 1) + c4 * 8) = src4[idx];
        }
    } else {
        float *yf = reinterpret_cast<float *>(s_t.y);
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
            const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8), c = n0 + wc * WN + j * 8 + tig * 2;
            if (r >= M) continue;
            float *yr = yf + (size_t)(m0 + r) * O + c;
            if (c + 1 < O && !(O & 1)) *reinterpret_cast<float2 *>(yr) = make_float2(tot[i][j][e], tot[i][j][e + 1]);
            else { if (c < O) yr[0] = tot[i][j][e]; if (c + 1 < O) yr[1] = tot[i][j][e + 1]; }
        }
    }
}

template<bool GLU, bool MixedDown = false>
__device__ __forceinline__ void hcm_nvfp4_grp_coal_ns1_128_tile(const Ink2HcmGluTask &s_t, int s_rem,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    constexpr int BM = 128, BN = 128, WC = 4, WN = 32, NJ = 4;
    constexpr int XS = 2, XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2;
    constexpr int RAW_U32 = 9, RAW_B = BN * RAW_U32 * 4, ITEMS = BN * 9, N_IT = (ITEMS + 255) / 256;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = threadIdx.x;
    const int by = s_rem / s_t.gx, bx = s_rem - by * s_t.gx;
    const int m0 = by * BM, M = s_t.S - m0 < BM ? s_t.S - m0 : BM, n0 = bx * BN;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int xr = t >> 2, xc = t & 3, lr = t >> 1, lh = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    unsigned char *Wsm = hcm_sm + XS * XB, *Wraw_sm = Wsm + 2 * WB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm), ws0 = xs0 + XS * XB, wr0 = ws0 + 2 * WB;
    const bool xl0 = xr < M, xl1 = xr + 64 < M;
    const __half *Xp0 = s_t.xh + (size_t)(m0 + (xl0 ? xr : 0)) * ldx + xc * 8;
    const __half *Xp1 = s_t.xh + (size_t)(m0 + (xl1 ? xr + 64 : 0)) * ldx + xc * 8;
    const unsigned xd0 = hcm_swz(xr, xc), xd1 = hcm_swz(xr + 64, xc);
    const int nk = I / HCM_BK;
    float acc[4][NJ][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    auto ld_x = [&](int st, int kb) {
        const unsigned base = xs0 + (unsigned)(st * XB);
        const size_t off = (size_t)kb * HCM_BK;
        hcm_cp16(base + xd0, Xp0 + off, xl0);
        hcm_cp16(base + xd1, Xp1 + off, xl1);
    };
    auto ld_wraw = [&](int wst, int blk64) {
        const bd_u32 bw0 = (bd_u32)blk64 * 9u;
        const unsigned bd = wr0 + (unsigned)(wst * RAW_B);
        if constexpr (MixedDown) {
            static_assert(!GLU);
            constexpr int down_k = 1152, down_cols = 2304;
            constexpr int words_per_row = (down_k / 64) * RAW_U32;
            if (I == down_k && O == down_cols && rw == words_per_row &&
                (unsigned)bx < down_cols / BN) {
                const bd_u32 *tile = s_t.wg + (size_t)n0 * words_per_row + bw0;
                #pragma unroll
                for (int k = 0; k < N_IT; k++) {
                    const int idx = k * 256 + t;
                    if (idx < ITEMS) {
                        // idx = row * RAW_U32 + column within the raw tile.
                        const int off = idx + (idx / RAW_U32) * (words_per_row - RAW_U32);
                        hcm_cp4(bd + (unsigned)idx * 4u, tile + off, true);
                    }
                }
                return;
            }
        }
        #pragma unroll
        for (int k = 0; k < N_IT; k++) {
            const int idx = k * 256 + t;
            if (idx < ITEMS) {
                const int r = idx / 9, c = idx - r * 9;
                int orow; bool is_up;
                if constexpr (GLU) { orow = (n0 >> 1) + ((r >> 4) << 3) + (r & 7); is_up = ((r >> 3) & 1) != 0; }
                else               { orow = n0 + r; is_up = false; }
                const bool ok = orow < O;
                const bd_u32 *src = (is_up ? s_t.wu : s_t.wg) + (size_t)(ok ? orow : 0) * rw + bw0 + c;
                hcm_cp4(bd + (unsigned)(r * RAW_U32 + c) * 4u, src, ok);
            }
        }
    };
    auto dec_w = [&](int wsm_st, int kb) {
        const int wstage = (kb >> 1) & 1;
        const bd_u32 *bp = reinterpret_cast<const bd_u32 *>(Wraw_sm + wstage * RAW_B) + lr * RAW_U32;
        const int sb = ((kb & 1) << 1) + lh;
        bd_u32 h_[8];
        bd_nvfp4_dec16h((bp[0] >> (8u * sb)) & 255u, bp[1 + 2 * sb], bp[2 + 2 * sb], h_);
        unsigned char *d_ = Wsm + wsm_st * WB;
        *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
        *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
    };
    ld_x(0, 0); ld_wraw(0, 0); asm volatile("cp.async.commit_group;\n");
    if (1 < nk) ld_x(1, 1); asm volatile("cp.async.commit_group;\n");
    if (2 < nk) ld_wraw(1, 1); asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 2;\n"); __syncthreads();
    dec_w(0, 0); __syncthreads();
    for (int kb = 0; kb < nk; kb++) {
        if (kb > 0) {
            if ((kb & 1) == 0) {
                asm volatile("cp.async.wait_group 1;\n"); __syncthreads();
                const int nx = kb + 1;
                if (nx < nk) ld_x(nx & 1, nx);
                asm volatile("cp.async.commit_group;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n"); __syncthreads();
                const int nx = kb + 1;
                if (nx < nk) ld_x(nx & 1, nx);
                asm volatile("cp.async.commit_group;\n");
                if (kb + 3 < nk) ld_wraw(((kb + 3) >> 1) & 1, (kb + 3) >> 1);
                asm volatile("cp.async.commit_group;\n");
            }
        }
        const unsigned xb = xs0 + (unsigned)((kb & 1) * XB), wb = ws0 + (unsigned)((kb & 1) * WB);
        bd_u32 a[2][4], b[2][NJ / 2][4];
        #pragma unroll
        for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[0][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
        hcm_ldm4(a[0], xb + hcm_swz(wr * 64 + ar, ac));
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const int kk = q >> 2, i = q & 3;
            if (q < 7)
                hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(wr * 64 + ((q + 1) & 3) * 16 + ar, 2 * ((q + 1) >> 2) + ac));
            if (q == 0) {
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++) hcm_ldm4(b[1][jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
            }
            #pragma unroll
            for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][j >> 1][2 * (j & 1)], b[kk][j >> 1][2 * (j & 1) + 1]);
            if (q == 2 && kb + 1 < nk) dec_w((kb + 1) & 1, kb + 1);
        }
    }
    const int ni_live = (M > wr * 64) ? (((M - wr * 64 + 15) >> 4) < 4 ? ((M - wr * 64 + 15) >> 4) : 4) : 0;
    if constexpr (GLU) {
        asm volatile("cp.async.wait_all;\n"); __syncthreads();
        constexpr int O_EFF = BN / 2, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
        uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
        #pragma unroll
        for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
            const int r = wr * 64 + i * 16 + g + (e < 2 ? 0 : 8);
            const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
            const float v0 = ink2_pf_situ_val(acc[i][j][e],     acc[i][j + 1][e],     act_a, act_b);
            const float v1 = ink2_pf_situ_val(acc[i][j][e + 1], acc[i][j + 1][e + 1], act_a, act_b);
            epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
        }
        __syncthreads();
        const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
        __half *yh = reinterpret_cast<__half *>(s_t.y);
        for (int idx = t; idx < M * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
            if ((n0 >> 1) + c4 * 8 < O)
                *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ldy_h + (n0 >> 1) + c4 * 8) = src4[idx];
        }
    } else {
        asm volatile("cp.async.wait_all;\n"); __syncthreads();
        constexpr int EPI_STR = 136; // 64 * 136 * 4 = 34,816 B <= 41,984 B (SM_NVC128_N1)
        float *epi = reinterpret_cast<float *>(hcm_sm);
        float *yf = reinterpret_cast<float *>(s_t.y);
        const bool o_al4 = (O & 3) == 0 && (n0 & 3) == 0;
        #pragma unroll
        for (int wh = 0; wh < 2; wh++) {
            const int r_base = wh * 64;
            if (r_base >= M) break;
            const int m_rows = (M - r_base < 64) ? (M - r_base) : 64;
            if (wh > 0) __syncthreads();
            if (wr == wh) {
                #pragma unroll
                for (int i = 0; i < 4; i++) if (i < ni_live) {
                    #pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        #pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            const int r = i * 16 + g + (e < 2 ? 0 : 8);
                            const int c = wc * WN + j * 8 + tig * 2;
                            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(acc[i][j][e], acc[i][j][e + 1]);
                        }
                    }
                }
            }
            __syncthreads();
            if (o_al4) {
                for (int idx = t; idx < m_rows * 32; idx += 256) {
                    const int r = idx >> 5, c4 = idx & 31;
                    const int gc = n0 + c4 * 4;
                    if (gc + 3 < O)
                        *reinterpret_cast<uint4 *>(yf + (size_t)(m0 + r_base + r) * O + gc) =
                            *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4);
                }
            } else {
                for (int idx = t; idx < m_rows * BN; idx += 256) {
                    const int r = idx >> 7, c = idx & 127;
                    if (n0 + c < O) yf[(size_t)(m0 + r_base + r) * O + n0 + c] = epi[r * EPI_STR + c];
                }
            }
        }
    }
}

template<int BM, bool GLU>
__device__ __forceinline__ void ink2_nvfp4_short_tile(const Ink2HcmGluTask &s_t, int s_rem,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    static_assert(BM == 32 || BM == 48);
    constexpr int BN = 128, WN = 16, NJ = 2, NI = BM / 16;
    constexpr int XS = 3, XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2;
    constexpr int RAW_U32 = 18, RAW_B = BN * RAW_U32 * 4, ITEMS = BN * 9, N_IT = (ITEMS + 255) / 256;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = threadIdx.x;
    const int M = s_t.S, n0 = s_rem * BN;
    const int lane = t & 31, wc = t >> 5, g = lane >> 2, tig = lane & 3;
    const int xr = t >> 2, xc = t & 3, lr = t >> 1, lh = t & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm);
    const unsigned ws0 = xs0 + XS * XB, wr0 = ws0 + 2 * WB;
    unsigned char *Wsm = hcm_sm + XS * XB, *Wraw_sm = Wsm + 2 * WB;
    const bool xl0 = (xr < M);
    const __half *Xp0_base = s_t.xh + (size_t)(xl0 ? xr : 0) * ldx + xc * 8;
    const unsigned xd0 = (t < 4 * BM) ? hcm_swz(xr, xc) : 0u;
    const bd_u32 *Wsrc[N_IT]; unsigned wdst[N_IT]; bool wok[N_IT];
    #pragma unroll
    for (int k = 0; k < N_IT; k++) {
        const int idx = k * 256 + t;
        if (idx < ITEMS) {
            const int r = idx / 9, c = idx - r * 9;
            int orow; bool is_up;
            if constexpr (GLU) { orow = (n0 >> 1) + ((r >> 4) << 3) + (r & 7); is_up = ((r >> 3) & 1) != 0; }
            else               { orow = n0 + r; is_up = false; }
            wok[k] = orow < O;
            const int col = c * 2;
            Wsrc[k] = (is_up ? s_t.wu : s_t.wg) + (size_t)(wok[k] ? orow : 0) * rw + col;
            wdst[k] = (unsigned)(r * RAW_U32 + col) * 4u;
        } else { wok[k] = false; Wsrc[k] = nullptr; wdst[k] = 0u; }
    }
    float tot[NI][NJ][4];
    for (int z = 0; z < s_t.ns; z++) {
        const int kb0 = z * s_t.kc, nk = (I - kb0 < s_t.kc ? I - kb0 : s_t.kc) / HCM_BK;
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
        auto ld_x = [&](int st, int kb) {
            if (t < 4 * BM) hcm_cp16(xs0 + (unsigned)(st * XB) + xd0, Xp0_base + kb0 + (size_t)kb * HCM_BK, xl0);
        };
        auto ld_wraw = [&](int wst, int kb_start) {
            const bd_u32 bw0 = (bd_u32)((kb0 + kb_start * HCM_BK) >> 6) * 9u;
            const unsigned base_dst = wr0 + (unsigned)(wst * RAW_B);
            #pragma unroll
            for (int k = 0; k < N_IT; k++)
                if (k * 256 + t < ITEMS) hcm_cp8(base_dst + wdst[k], Wsrc[k] + bw0, wok[k]);
        };
        auto dec_w = [&](int wsm_st, int kb) {
            const int wstage = (kb >> 2) & 1;
            const bd_u32 *row_p = reinterpret_cast<const bd_u32 *>(Wraw_sm + wstage * RAW_B) + lr * RAW_U32;
            const int sub_blk = (kb >> 1) & 1, sb = ((kb & 1) << 1) + lh;
            const bd_u32 *bp = row_p + sub_blk * 9;
            bd_u32 h_[8];
            bd_nvfp4_dec16h((bp[0] >> (8u * sb)) & 255u, bp[1 + 2 * sb], bp[2 + 2 * sb], h_);
            unsigned char *d_ = Wsm + wsm_st * WB;
            *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
            *reinterpret_cast<uint4 *>(d_ + hcm_swz(lr, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
        };
        ld_x(0, 0); ld_wraw(0, 0); asm volatile("cp.async.commit_group;\n");
        if (1 < nk) ld_x(1, 1); asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n"); __syncthreads();
        dec_w(0, 0); __syncthreads();
        if (2 < nk) ld_x(2, 2);
        if (4 < nk) ld_wraw(1, 4);
        asm volatile("cp.async.commit_group;\n");
        for (int kb = 0; kb < nk; kb++) {
            if (kb > 0) {
                asm volatile("cp.async.wait_group 1;\n"); __syncthreads();
                const int nx = kb + 2;
                if (nx < nk) ld_x(nx % XS, nx);
                if (((nx & 3) == 2) && (nx + 2 < nk)) ld_wraw(((nx + 2) >> 2) & 1, nx + 2);
                asm volatile("cp.async.commit_group;\n");
            }
            const unsigned xb = xs0 + (unsigned)((kb % XS) * XB), wb = xs0 + (unsigned)(XS * XB + (kb & 1) * WB);
            bd_u32 a[2][4], b[2][4];
            hcm_ldm4(b[0], wb + hcm_swz(wc * WN + bn, bc));
            hcm_ldm4(a[0], xb + hcm_swz(ar, ac));
            #pragma unroll
            for (int q = 0; q < 2 * NI; q++) {
                const int kk = q / NI, i = q - kk * NI;
                if (q + 1 < 2 * NI) {
                    const int nkk = (q + 1) / NI, ni = (q + 1) - nkk * NI;
                    hcm_ldm4(a[(q + 1) & 1], xb + hcm_swz(ni * 16 + ar, 2 * nkk + ac));
                }
                if (q == 0) hcm_ldm4(b[1], wb + hcm_swz(wc * WN + bn, 2 + bc));
                #pragma unroll
                for (int j = 0; j < NJ; j++) hcm_mma(acc[i][j], a[q & 1], b[kk][2 * j], b[kk][2 * j + 1]);
                if (q + 1 == NI && kb + 1 < nk) dec_w((kb + 1) & 1, kb + 1);
            }
        }
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = __fadd_rn(tot[i][j][e], acc[i][j][e]);
        }
        if (z + 1 < s_t.ns) { asm volatile("cp.async.wait_all;\n"); __syncthreads(); }
    }
    asm volatile("cp.async.wait_all;\n"); __syncthreads();
    const int ni_live = ((M + 15) >> 4) < NI ? ((M + 15) >> 4) : NI;
    if constexpr (GLU) {
        constexpr int O_EFF = BN / 2, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
        uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
        #pragma unroll
        for (int i = 0; i < NI; i++) if (i < ni_live) for (int e = 0; e < 4; e += 2) {
            const int r = i * 16 + g + (e < 2 ? 0 : 8), c2 = (wc * (WN >> 1) + tig * 2) >> 1;
            const float v0 = ink2_pf_situ_val(tot[i][0][e],     tot[i][1][e],     act_a, act_b);
            const float v1 = ink2_pf_situ_val(tot[i][0][e + 1], tot[i][1][e + 1], act_a, act_b);
            epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
        }
        __syncthreads();
        const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
        __half *yh = reinterpret_cast<__half *>(s_t.y);
        for (int idx = t; idx < M * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
            if ((n0 >> 1) + c4 * 8 < O)
                *reinterpret_cast<uint4 *>(yh + (size_t)r * ldy_h + (n0 >> 1) + c4 * 8) = src4[idx];
        }
    } else {
        constexpr int EPI_STR = 136;
        float *epi = reinterpret_cast<float *>(hcm_sm);
        #pragma unroll
        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
            const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(tot[i][j][e], tot[i][j][e + 1]);
        }
        __syncthreads();
        float *yf = reinterpret_cast<float *>(s_t.y);
        if ((O & 3) == 0 && (n0 & 3) == 0) {
            for (int idx = t; idx < M * 32; idx += 256) {
                const int r = idx >> 5, c4 = idx & 31, gc = n0 + c4 * 4;
                if (gc + 3 < O)
                    *reinterpret_cast<uint4 *>(yf + (size_t)r * O + gc) =
                        *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4);
            }
        } else {
            for (int idx = t; idx < M * BN; idx += 256) {
                const int r = idx >> 7, c = idx & 127;
                if (n0 + c < O) yf[(size_t)r * O + n0 + c] = epi[r * EPI_STR + c];
            }
        }
    }
}
#endif

template<bool GLU>
__global__ static void __launch_bounds__(256, 2) ink2_nvfp4_mixed_k(
        const Ink2MixedTileTask *tasks, const int *cum_blk, int count,
        int rw, int I, int O, int ldx, int ldy_h, float act_a, float act_b) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2MixedTileTask item;
    __shared__ int local_block;
    if (threadIdx.x == 0) {
        int lo = 0, hi = count - 1;
        const int block = blockIdx.x;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (cum_blk[mid] <= block) lo = mid;
            else hi = mid - 1;
        }
        item = tasks[lo];
        local_block = block - cum_blk[lo];
    }
    __syncthreads();
    switch (item.shape) {
    case Ink2TileShape::Rows32:
        ink2_nvfp4_short_tile<32, GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        break;
    case Ink2TileShape::Rows48:
        ink2_nvfp4_short_tile<48, GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        break;
    case Ink2TileShape::Rows64:
        hcm_nvfp4_grp_coal_tile<64, 128, GLU, GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        break;
    case Ink2TileShape::Split128: {
        const int tail = item.task.S % 128;
        if (tail >= 65 && tail <= 96 && local_block >= (item.task.S / 128) * item.task.gx)
            hcm_nvfp4_grp_coal_tile<96, 64, GLU, GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        else
            hcm_nvfp4_grp_coal_tile<128, 64, GLU, GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        break;
    }
    case Ink2TileShape::Single128:
        hcm_nvfp4_grp_coal_ns1_128_tile<GLU, !GLU>(item.task, local_block, rw, I, O, ldx, ldy_h, act_a, act_b);
        break;
    }
#endif
}

/* ---- the [O/16, I/128] micro-tiles and the Simt8 kernels ----------------------------------------- */

enum class Ink2MoEShape : uint8_t {
    Rows32    = 0,
    Rows48    = 1,
    Rows64    = 2,
    Single128 = 3,
};

struct __align__(64) Ink2MoETileTask {
    const void *wg;
    const void *wu;
    const void *x_in;
    void       *y_out;
    float       xgsc;
    int32_t     pos0;
    uint16_t    S;
    uint16_t    gx;
    uint16_t    gy;
    uint16_t    kc;
    uint16_t    col0;
    uint16_t    ystride;
    uint8_t     ns;
    Ink2MoEShape shape;
    uint16_t    ex;
    uint8_t     l2_keep;
    uint8_t     pad1_[7]; /* pad1_[0]: stream-out dY_full via st.global.cs, visit-major, VARIANT != 0 */
};
static_assert(sizeof(Ink2MoETileTask) == 64, "exact 64B MoE tile task");

__device__ __forceinline__ void ink2_st_u4_opt(uint4 *dst, uint4 v, bool stream_out) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (stream_out) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        return;
    }
#else
    (void)stream_out;
#endif
    *dst = v;
}

__device__ __forceinline__ uint32_t ink2_ld_u32_opt(const uint32_t *p, bool keep_l2) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (keep_l2) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    }
#else
    (void)keep_l2;
#endif
    return __ldcs(p);
}

__device__ __forceinline__ uint2 ink2_ld_u2_opt(const uint2 *p, bool keep_l2) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (keep_l2) {
        uint2 v;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
    }
#else
    (void)keep_l2;
#endif
    return __ldcs(p);
}

__device__ __forceinline__ uint4 ink2_ld_u4_opt(const uint4 *p, bool keep_l2) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (keep_l2) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
    }
#else
    (void)keep_l2;
#endif
    return __ldcs(p);
}

struct __align__(16) Ink2Simt8Task {
    const void  *wg;
    const void  *wu;
    const float *x_in;
    float       *y_out;
    float        xgsc;
    int32_t      pos0;
    uint16_t     nrow;
    uint16_t     ex;
    uint32_t     pad_;
};
static_assert(sizeof(Ink2Simt8Task) == 48, "exact 48B Simt8 task");

/* gate, up and SiTU-GLU in SIMT FP32 for NVFP4, ne = 1..15, bit-identical (NR = 8, PR = 4, no spills, s_rsrc computed once) */
template<bool XSCALED>
__global__ static void __launch_bounds__(256, 2) ink2_nvfp4_simt8_gu_k(
        const Ink2Simt8Task *__restrict__ tasks, const int *__restrict__ d_tok,
        const float *__restrict__ d_xgsc, int D, int I, float act_a, float act_b) {
    COLI_PDL_WAIT();
    constexpr int NR = 8, PR = 4;
    __shared__ __align__(16) float4 sm_x[NR * 128];
    __shared__ int s_rsrc[NR];
    const Ink2Simt8Task t = tasks[blockIdx.y];
    const int nrow = (int)t.nrow, D4 = D >> 2, units = D >> 5, n_k128 = D >> 7;
    const int tid = (int)threadIdx.x, r16 = tid & 15, u_lane = tid >> 4;
    if (tid < nrow) s_rsrc[tid] = (t.pos0 >= 0) ? d_tok[t.pos0 + tid] : tid;
    __syncthreads();
    const int o16 = (int)blockIdx.x, o = o16 * 16 + r16;
    const bool live_o = (o < I);
    const Ink2Nvfp4MicroTile16x128 *Wg_base = static_cast<const Ink2Nvfp4MicroTile16x128 *>(t.wg) + (size_t)o16 * n_k128;
    const Ink2Nvfp4MicroTile16x128 *Wu_base = static_cast<const Ink2Nvfp4MicroTile16x128 *>(t.wu) + (size_t)o16 * n_k128;
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x_in);
    const float sc = XSCALED ? (d_xgsc ? d_xgsc[t.ex] : t.xgsc) : 1.f;
    float g0[NR], g1[NR], u0a[NR], u1a[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { g0[r] = 0.f; g1[r] = 0.f; u0a[r] = 0.f; u1a[r] = 0.f; }

    auto load_sm_x = [&](int u_step) {
        const int tf4 = (D4 - 8 * u_step) < 128 ? (D4 - 8 * u_step) : 128;
        const int tot_f4 = nrow * tf4;
        for (int k = tid; k < tot_f4; k += 256) {
            const int r = (tf4 == 128) ? (k >> 7) : (k / tf4);
            const int kk = (tf4 == 128) ? (k & 127) : (k - r * tf4);
            const int r_src = s_rsrc[r];
            float4 v = x4[(size_t)r_src * D4 + 8 * u_step + kk];
            if constexpr (XSCALED) {
                v.x = __fmul_rn(v.x, sc); v.y = __fmul_rn(v.y, sc);
                v.z = __fmul_rn(v.z, sc); v.w = __fmul_rn(v.w, sc);
            }
            sm_x[r * 128 + kk] = v;
        }
    };
    auto run_gu_pair = [&](int ubase, float (&acc_g)[NR], float (&acc_u)[NR]) {
        const int u = ubase + u_lane;
        if (!live_o || u >= units) return;
        const int mt_k = u >> 2, s32 = u & 3, s64 = (u >> 1) & 1;
        const bd_u32 hh = (bd_u32)u & 1u;
        const Ink2Nvfp4MicroTile16x128 *mtg = Wg_base + mt_k;
        const Ink2Nvfp4MicroTile16x128 *mtu = Wu_base + mt_k;
        const float2 sp_g = bdi_ue4m3h_pair(__ldcs(&mtg->scales[s64][r16]), hh);
        const float2 sp_u = bdi_ue4m3h_pair(__ldcs(&mtu->scales[s64][r16]), hh);
        const uint2 wg01 = __ldcs(&mtg->quants[s32][r16][0]);
        const uint2 wu01 = __ldcs(&mtu->quants[s32][r16][0]);
        const uint2 wg23 = __ldcs(&mtg->quants[s32][r16][1]);
        const uint2 wu23 = __ldcs(&mtu->quants[s32][r16][1]);
        const int bidx = 8 * u_lane;
        #pragma unroll
        for (int r0 = 0; r0 < NR; r0 += PR) {
            if (r0 < nrow) {
                float ag[PR], au[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) { ag[rr] = 0.f; au[rr] = 0.f; }
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
                    bd_nvfp4_dec4f(wg01.x, wg01.y, j4, fg0, fg1, fg2, fg3);
                    bd_nvfp4_dec4f(wu01.x, wu01.y, j4, fu0, fu1, fu2, fu3);
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                        const float4 p = sm_x[(r0 + rr) * 128 + bidx + j4];
                        ag[rr] += fg0 * p.x + fg1 * p.y + fg2 * p.z + fg3 * p.w;
                        au[rr] += fu0 * p.x + fu1 * p.y + fu2 * p.z + fu3 * p.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) {
                    ag[rr] = __fmul_rn(sp_g.x, ag[rr]);
                    au[rr] = __fmul_rn(sp_u.x, au[rr]);
                }
                float btg[PR], btu[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) { btg[rr] = 0.f; btu[rr] = 0.f; }
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
                    bd_nvfp4_dec4f(wg23.x, wg23.y, j4, fg0, fg1, fg2, fg3);
                    bd_nvfp4_dec4f(wu23.x, wu23.y, j4, fu0, fu1, fu2, fu3);
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                        const float4 q = sm_x[(r0 + rr) * 128 + bidx + 4 + j4];
                        btg[rr] += fg0 * q.x + fg1 * q.y + fg2 * q.z + fg3 * q.w;
                        btu[rr] += fu0 * q.x + fu1 * q.y + fu2 * q.z + fu3 * q.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                    acc_g[r0 + rr] = __fadd_rn(acc_g[r0 + rr], __fmaf_rn(sp_g.y, btg[rr], ag[rr]));
                    acc_u[r0 + rr] = __fadd_rn(acc_u[r0 + rr], __fmaf_rn(sp_u.y, btu[rr], au[rr]));
                }
            }
        }
    };
    for (int u0 = 0; u0 < units; u0 += 32) {
        load_sm_x(u0);
        __syncthreads();
        run_gu_pair(u0, g0, u0a);
        if (u0 + 16 < units) {
            __syncthreads();
            load_sm_x(u0 + 16);
            __syncthreads();
            run_gu_pair(u0 + 16, g1, u1a);
        }
        __syncthreads();
    }
    float (*s_red)[64][16] = reinterpret_cast<float (*)[64][16]>(sm_x);
    float (*s_out)[16]     = reinterpret_cast<float (*)[16]>(reinterpret_cast<float *>(sm_x) + 2 * 64 * 16);
    const int h = tid & 15, c16 = tid >> 4, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int r_half = 0; r_half < NR; r_half += 4) {
        if (r_half < nrow) {
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                s_red[0][rr * 16 + r16][u_lane ^ r16] = __fadd_rn(g0[r_half + rr], g1[r_half + rr]);
                s_red[1][rr * 16 + r16][u_lane ^ r16] = __fadd_rn(u0a[r_half + rr], u1a[r_half + rr]);
            }
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                float vg = s_red[0][rr * 16 + c16][h ^ c16];
                float vu = s_red[1][rr * 16 + c16][h ^ c16];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    vg += bd_shfl_xor(vg, off);
                    vu += bd_shfl_xor(vu, off);
                }
                if (h == 0) s_out[rr][c16] = ink2_pf_situ_val(vg, vu, act_a, act_b);
            }
            __syncthreads();
            if (warp < 4 && r_half + warp < nrow && lane < 16 && o16 * 16 + lane < I) {
                t.y_out[(size_t)(r_half + warp) * I + o16 * 16 + lane] = s_out[warp][lane];
            }
            if (r_half + 4 < nrow) __syncthreads();
        }
    }
}

/* down in SIMT FP32 for NVFP4, ne = 1..15, bit-identical (col0 and ystride = D_slice supported) */
__global__ static void __launch_bounds__(256, 2) ink2_nvfp4_simt8_dn_k(
        const Ink2Simt8Task *__restrict__ tasks, int I, int O, int col0, int ystride) {
    COLI_PDL_WAIT();
    constexpr int NR = 8, PR = 4;
    __shared__ __align__(16) float4 sm_x[NR * 128];
    const Ink2Simt8Task t = tasks[blockIdx.y];
    const int nrow = (int)t.nrow, I4 = I >> 2, units = I >> 5, n_k128 = I >> 7;
    const int tid = (int)threadIdx.x, r16 = tid & 15, u_lane = tid >> 4;
    const int loc_o16 = (int)blockIdx.x, o16 = (col0 >> 4) + loc_o16, o = o16 * 16 + r16;
    const bool live_o = (o < O);
    const Ink2Nvfp4MicroTile16x128 *Wd_base = static_cast<const Ink2Nvfp4MicroTile16x128 *>(t.wg) + (size_t)o16 * n_k128;
    const float4 *x4 = reinterpret_cast<const float4 *>(t.x_in);
    float acc0[NR], acc1[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { acc0[r] = 0.f; acc1[r] = 0.f; }

    auto load_sm_x = [&](int u_step) {
        const int tf4 = (I4 - 8 * u_step) < 128 ? (I4 - 8 * u_step) : 128;
        const int tot_f4 = nrow * tf4;
        for (int k = tid; k < tot_f4; k += 256) {
            const int r = (tf4 == 128) ? (k >> 7) : (k / tf4);
            const int kk = (tf4 == 128) ? (k & 127) : (k - r * tf4);
            sm_x[r * 128 + kk] = x4[(size_t)r * I4 + 8 * u_step + kk];
        }
    };
    auto run_dn = [&](int ubase, float (&acc)[NR]) {
        const int u = ubase + u_lane;
        if (!live_o || u >= units) return;
        const int mt_k = u >> 2, s32 = u & 3, s64 = (u >> 1) & 1;
        const bd_u32 hh = (bd_u32)u & 1u;
        const Ink2Nvfp4MicroTile16x128 *mtd = Wd_base + mt_k;
        const float2 sp = bdi_ue4m3h_pair(__ldcs(&mtd->scales[s64][r16]), hh);
        const uint2 wd01 = __ldcs(&mtd->quants[s32][r16][0]);
        const uint2 wd23 = __ldcs(&mtd->quants[s32][r16][1]);
        const int bidx = 8 * u_lane;
        #pragma unroll
        for (int r0 = 0; r0 < NR; r0 += PR) {
            if (r0 < nrow) {
                float a[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) a[rr] = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float f0, f1, f2, f3;
                    bd_nvfp4_dec4f(wd01.x, wd01.y, j4, f0, f1, f2, f3);
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                        const float4 p = sm_x[(r0 + rr) * 128 + bidx + j4];
                        a[rr] += f0 * p.x + f1 * p.y + f2 * p.z + f3 * p.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) a[rr] = __fmul_rn(sp.x, a[rr]);
                float bt[PR];
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) bt[rr] = 0.f;
                #pragma unroll
                for (int j4 = 0; j4 < 4; j4++) {
                    float f0, f1, f2, f3;
                    bd_nvfp4_dec4f(wd23.x, wd23.y, j4, f0, f1, f2, f3);
                    #pragma unroll
                    for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                        const float4 q = sm_x[(r0 + rr) * 128 + bidx + 4 + j4];
                        bt[rr] += f0 * q.x + f1 * q.y + f2 * q.z + f3 * q.w;
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < PR; rr++) if (r0 + rr < nrow) {
                    acc[r0 + rr] = __fadd_rn(acc[r0 + rr], __fmaf_rn(sp.y, bt[rr], a[rr]));
                }
            }
        }
    };
    for (int u0 = 0; u0 < units; u0 += 32) {
        load_sm_x(u0);
        __syncthreads();
        run_dn(u0, acc0);
        if (u0 + 16 < units) {
            __syncthreads();
            load_sm_x(u0 + 16);
            __syncthreads();
            run_dn(u0 + 16, acc1);
        }
        __syncthreads();
    }
    float (*s_red)[16] = reinterpret_cast<float (*)[16]>(sm_x);
    float (*s_out)[16] = reinterpret_cast<float (*)[16]>(reinterpret_cast<float *>(sm_x) + 64 * 16);
    const int h = tid & 15, c16 = tid >> 4, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int r_half = 0; r_half < NR; r_half += 4) {
        if (r_half < nrow) {
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                s_red[rr * 16 + r16][u_lane ^ r16] = __fadd_rn(acc0[r_half + rr], acc1[r_half + rr]);
            }
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                float v = s_red[rr * 16 + c16][h ^ c16];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
                if (h == 0) s_out[rr][c16] = v;
            }
            __syncthreads();
            if (warp < 4 && r_half + warp < nrow && lane < 16 && o16 * 16 + lane < O) {
                t.y_out[(size_t)(r_half + warp) * ystride + loc_o16 * 16 + lane] = s_out[warp][lane];
            }
            if (r_half + 4 < nrow) __syncthreads();
        }
    }
}

/* gate, up and SiTU-GLU with dp4a for Q8_0, ne = 1..15, bit-identical (I = 2304, lpr = 16): one launch instead of eight, no dX */
__global__ static void __launch_bounds__(256, 3) ink2_q8_simt8_gu_k(
        const Ink2Simt8Task *__restrict__ tasks, const int *__restrict__ d_tok,
        int D, int I, float act_a, float act_b) {
    COLI_PDL_WAIT();
    constexpr int NR = 8, D_NB = 72, D_QR = bd_xq_row(2304);
    __shared__ __align__(16) uint4 s_xq[NR * D_QR];
    __shared__ float               s_xdx[NR * D_NB];
    const Ink2Simt8Task t = tasks[blockIdx.y];
    const int nrow = (int)t.nrow, nb = D >> 5, qr = bd_xq_row(D), n_k128 = D >> 7;
    const int tid = (int)threadIdx.x, r16 = tid & 15, ql = tid >> 4;
    for (int k = tid; k < nrow * nb; k += 256) {
        const int r = k / nb, b = k - r * nb;
        const int r_src = (t.pos0 >= 0) ? d_tok[t.pos0 + r] : r;
        bdx_quant_q8_block(t.x_in + (size_t)r_src * D, D, r, b, s_xq, s_xdx);
    }
    __syncthreads();
    const BdX X = {s_xq, s_xdx, nullptr, qr, nb};
    const int o16 = (int)blockIdx.x, o = o16 * 16 + r16;
    const bool live_o = (o < I);
    const Ink2Q8MicroTile16x128 *Wg_base = static_cast<const Ink2Q8MicroTile16x128 *>(t.wg) + (size_t)o16 * n_k128;
    const Ink2Q8MicroTile16x128 *Wu_base = static_cast<const Ink2Q8MicroTile16x128 *>(t.wu) + (size_t)o16 * n_k128;
    float acc_g[NR], acc_u[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) { acc_g[r] = 0.f; acc_u[r] = 0.f; }
    if (live_o) {
        for (int q = ql; q < nb; q += 16) {
            const int mt_k = q >> 2, b4 = q & 3;
            const Ink2Q8MicroTile16x128 *mtg = Wg_base + mt_k;
            const Ink2Q8MicroTile16x128 *mtu = Wu_base + mt_k;
            const uint2 scg = __ldcs(&mtg->scales[r16]);
            const uint2 scu = __ldcs(&mtu->scales[r16]);
            const bd_u32 dg_w = (b4 < 2) ? scg.x : scg.y;
            const bd_u32 du_w = (b4 < 2) ? scu.x : scu.y;
            const float dqg = bd_h2f((b4 & 1) ? (dg_w >> 16) : dg_w);
            const float dqu = bd_h2f((b4 & 1) ? (du_w >> 16) : du_w);
            const uint4 qg0 = __ldcs(&mtg->quants[2 * b4 + 0][r16]);
            const uint4 qg1 = __ldcs(&mtg->quants[2 * b4 + 1][r16]);
            const uint4 qu0 = __ldcs(&mtu->quants[2 * b4 + 0][r16]);
            const uint4 qu1 = __ldcs(&mtu->quants[2 * b4 + 1][r16]);
            const int wg[8] = {(int)qg0.x, (int)qg0.y, (int)qg0.z, (int)qg0.w, (int)qg1.x, (int)qg1.y, (int)qg1.z, (int)qg1.w};
            const int wu[8] = {(int)qu0.x, (int)qu0.y, (int)qu0.z, (int)qu0.w, (int)qu1.x, (int)qu1.y, (int)qu1.z, (int)qu1.w};
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                int xw[8]; bdx_step8(X, r, (bd_u32)q, xw);
                int sg = 0, su = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) { sg = bd_dp4a(wg[k], xw[k], sg); su = bd_dp4a(wu[k], xw[k], su); }
                acc_g[r] = bdi_upd_1(acc_g[r], X.dx[r * nb + q], dqg, sg);
                acc_u[r] = bdi_upd_1(acc_u[r], X.dx[r * nb + q], dqu, su);
            }
        }
    }
    __syncthreads();
    float (*s_red)[64][16] = reinterpret_cast<float (*)[64][16]>(s_xq);
    float (*s_out)[16]     = reinterpret_cast<float (*)[16]>(s_xdx);
    const int h = tid & 15, c16 = tid >> 4, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int r_half = 0; r_half < NR; r_half += 4) {
        if (r_half < nrow) {
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                s_red[0][rr * 16 + r16][ql ^ r16] = acc_g[r_half + rr];
                s_red[1][rr * 16 + r16][ql ^ r16] = acc_u[r_half + rr];
            }
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                float vg = s_red[0][rr * 16 + c16][h ^ c16];
                float vu = s_red[1][rr * 16 + c16][h ^ c16];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    vg += bd_shfl_xor(vg, off);
                    vu += bd_shfl_xor(vu, off);
                }
                if (h == 0) s_out[rr][c16] = ink2_pf_situ_val(vg, vu, act_a, act_b);
            }
            __syncthreads();
            if (warp < 4 && r_half + warp < nrow && lane < 16 && o16 * 16 + lane < I) {
                t.y_out[(size_t)(r_half + warp) * I + o16 * 16 + lane] = s_out[warp][lane];
            }
            if (r_half + 4 < nrow) __syncthreads();
        }
    }
}

/* down with dp4a for Q8_0, ne = 1..15, bit-identical (I = 1152, lpr = 8, 128 threads): one launch instead of four */
__global__ static void __launch_bounds__(128, 6) ink2_q8_simt8_dn_k(
        const Ink2Simt8Task *__restrict__ tasks, int I, int O, int col0, int ystride) {
    COLI_PDL_WAIT();
    constexpr int NR = 8, I_NB = 36, I_QR = bd_xq_row(1152);
    __shared__ __align__(16) uint4 s_xq[NR * I_QR];
    __shared__ float               s_xdx[NR * I_NB];
    const Ink2Simt8Task t = tasks[blockIdx.y];
    const int nrow = (int)t.nrow, nb = I >> 5, qr = bd_xq_row(I), n_k128 = I >> 7;
    const int tid = (int)threadIdx.x, r16 = tid & 15, ql = tid >> 4;
    for (int k = tid; k < nrow * nb; k += 128) {
        const int r = k / nb, b = k - r * nb;
        bdx_quant_q8_block(t.x_in + (size_t)r * I, I, r, b, s_xq, s_xdx);
    }
    __syncthreads();
    const BdX X = {s_xq, s_xdx, nullptr, qr, nb};
    const int loc_o16 = (int)blockIdx.x, o16 = (col0 >> 4) + loc_o16, o = o16 * 16 + r16;
    const bool live_o = (o < O);
    const Ink2Q8MicroTile16x128 *Wd_base = static_cast<const Ink2Q8MicroTile16x128 *>(t.wg) + (size_t)o16 * n_k128;
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.f;
    if (live_o) {
        for (int q = ql; q < nb; q += 8) {
            const int mt_k = q >> 2, b4 = q & 3;
            const Ink2Q8MicroTile16x128 *mtd = Wd_base + mt_k;
            const uint2 sc2 = __ldcs(&mtd->scales[r16]);
            const bd_u32 dw = (b4 < 2) ? sc2.x : sc2.y;
            const float dq = bd_h2f((b4 & 1) ? (dw >> 16) : dw);
            const uint4 q0 = __ldcs(&mtd->quants[2 * b4 + 0][r16]);
            const uint4 q1 = __ldcs(&mtd->quants[2 * b4 + 1][r16]);
            const int wd[8] = {(int)q0.x, (int)q0.y, (int)q0.z, (int)q0.w, (int)q1.x, (int)q1.y, (int)q1.z, (int)q1.w};
            #pragma unroll
            for (int r = 0; r < NR; r++) if (r < nrow) {
                int xw[8]; bdx_step8(X, r, (bd_u32)q, xw);
                int s = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) s = bd_dp4a(wd[k], xw[k], s);
                acc[r] = bdi_upd_1(acc[r], X.dx[r * nb + q], dq, s);
            }
        }
    }
    __syncthreads();
    float (*s_red)[16] = reinterpret_cast<float (*)[16]>(s_xq);
    float (*s_out)[16] = reinterpret_cast<float (*)[16]>(s_xdx);
    const int h8 = tid & 7, c16 = tid >> 3, warp = tid >> 5, lane = tid & 31;
    const int swz_st = ((r16 & 2) << 2) | ((r16 & 12) >> 1) | (r16 & 1);
    const int swz_ld = ((c16 & 2) << 2) | ((c16 & 12) >> 1) | (c16 & 1);
    #pragma unroll
    for (int r_half = 0; r_half < NR; r_half += 4) {
        if (r_half < nrow) {
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                s_red[rr * 16 + r16][ql ^ swz_st] = acc[r_half + rr];
            }
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) if (r_half + rr < nrow) {
                float v = s_red[rr * 16 + c16][h8 ^ swz_ld];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
                if (h8 == 0) s_out[rr][c16] = v;
            }
            __syncthreads();
            if (warp < 4 && r_half + warp < nrow && lane < 16 && o16 * 16 + lane < O) {
                t.y_out[(size_t)(r_half + warp) * ystride + loc_o16 * 16 + lane] = s_out[warp][lane];
            }
            if (r_half + 4 < nrow) __syncthreads();
        }
    }
}

/* ---- the tiles' second version (BK = 64) --------------------------------------------------------- */

#if HCM_BODY
template<int BM>
__device__ __forceinline__ unsigned ink2_swz_bk64(int r, int c8) {
    return (unsigned)((c8 >> 2) * (BM * 64)) + hcm_swz(r, c8 & 3);
}

template<bool GLU>
__device__ __forceinline__ void ink2_prefetch_nvfp4_mt_bk32(
        uint2 &q_reg, uint32_t &sc_reg,
        const Ink2Nvfp4MicroTile16x128 *mt_base,
        int k_abs, bool force_sc, bool keep_l2 = false) {
    const int lane = threadIdx.x & 31;
    const int r16 = lane >> 1, lh = lane & 1;
    const int mt_k = k_abs >> 7, s32 = (k_abs >> 5) & 3, s64 = (k_abs >> 6) & 1;
    const Ink2Nvfp4MicroTile16x128 *mt = mt_base + mt_k;
    q_reg = ink2_ld_u2_opt(&mt->quants[s32][r16][lh], keep_l2);
    if (force_sc || (k_abs & 63) == 0) {
        sc_reg = ink2_ld_u32_opt(&mt->scales[s64][r16], keep_l2);
    }
}

template<bool GLU>
__device__ __forceinline__ void ink2_dec_nvfp4_bk32(
        unsigned char *Wsm_dst, uint2 q_reg, uint32_t sc_reg, int k_abs) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r16 = lane >> 1, lh = lane & 1;
    const int sb = (((k_abs >> 5) & 1) << 1) + lh;
    const int r_wsm = GLU
        ? (((warp >> 1) << 5) + ((r16 >> 3) << 4) + ((warp & 1) << 3) + (r16 & 7))
        : ((warp << 4) + r16);
    bd_u32 h_[8];
    bd_nvfp4_dec16h((sc_reg >> (8u * sb)) & 255u, q_reg.x, q_reg.y, h_);
    *reinterpret_cast<uint4 *>(Wsm_dst + hcm_swz(r_wsm, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
    *reinterpret_cast<uint4 *>(Wsm_dst + hcm_swz(r_wsm, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
}

template<bool GLU>
__device__ __forceinline__ void ink2_prefetch_nvfp4_bk64(
        uint2 &q0_reg, uint2 &q1_reg, uint32_t &sc_reg,
        const Ink2Nvfp4MicroTile16x128 *wg, const Ink2Nvfp4MicroTile16x128 *wu,
        int n0, int k_abs, int n_k128, bool keep_l2 = false) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r16 = lane >> 1, lh = lane & 1;
    const int mt_k = k_abs >> 7, s64 = (k_abs >> 6) & 1;
    const Ink2Nvfp4MicroTile16x128 *mt = GLU
        ? (((warp & 1) ? wu : wg) + (size_t)((n0 >> 5) + (warp >> 1)) * n_k128 + mt_k)
        : (wg + (size_t)((n0 >> 4) + warp) * n_k128 + mt_k);
    q0_reg = ink2_ld_u2_opt(&mt->quants[2 * s64 + 0][r16][lh], keep_l2);
    q1_reg = ink2_ld_u2_opt(&mt->quants[2 * s64 + 1][r16][lh], keep_l2);
    sc_reg = ink2_ld_u32_opt(&mt->scales[s64][r16], keep_l2);
}

template<bool GLU>
__device__ __forceinline__ void ink2_dec_nvfp4_bk64(
        unsigned char *Wsm_dst, uint2 q0_reg, uint2 q1_reg, uint32_t sc_reg) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r16 = lane >> 1, lh = lane & 1;
    const int r_wsm = GLU
        ? (((warp >> 1) << 5) + ((r16 >> 3) << 4) + ((warp & 1) << 3) + (r16 & 7))
        : ((warp << 4) + r16);
    bd_u32 h_[8];
    bd_nvfp4_dec16h((sc_reg >> (8u * lh)) & 255u, q0_reg.x, q0_reg.y, h_);
    *reinterpret_cast<uint4 *>(Wsm_dst + ink2_swz_bk64<128>(r_wsm, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
    *reinterpret_cast<uint4 *>(Wsm_dst + ink2_swz_bk64<128>(r_wsm, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
    bd_nvfp4_dec16h((sc_reg >> (8u * (2 + lh))) & 255u, q1_reg.x, q1_reg.y, h_);
    *reinterpret_cast<uint4 *>(Wsm_dst + ink2_swz_bk64<128>(r_wsm, 4 + 2 * lh)) = make_uint4(h_[0], h_[1], h_[2], h_[3]);
    *reinterpret_cast<uint4 *>(Wsm_dst + ink2_swz_bk64<128>(r_wsm, 5 + 2 * lh)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
}

template<bool XSCALED>
__device__ __forceinline__ void ink2_st_xh8_vals(
        unsigned xs_dst, bool row_ok, float4 a, float4 b, float sc) {
    if (row_ok) {
        if constexpr (XSCALED) {
            a.x = __fmul_rn(a.x, sc); a.y = __fmul_rn(a.y, sc);
            a.z = __fmul_rn(a.z, sc); a.w = __fmul_rn(a.w, sc);
            b.x = __fmul_rn(b.x, sc); b.y = __fmul_rn(b.y, sc);
            b.z = __fmul_rn(b.z, sc); b.w = __fmul_rn(b.w, sc);
        }
        const uint2 ha = make_uint2(bd_h2u(__halves2half2(hcg_h(a.x), hcg_h(a.y))),
                                    bd_h2u(__halves2half2(hcg_h(a.z), hcg_h(a.w))));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(xs_dst), "r"(ha.x), "r"(ha.y));
        const uint2 hb = make_uint2(bd_h2u(__halves2half2(hcg_h(b.x), hcg_h(b.y))),
                                    bd_h2u(__halves2half2(hcg_h(b.z), hcg_h(b.w))));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(xs_dst + 8u), "r"(hb.x), "r"(hb.y));
    } else {
        asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};\n" :: "r"(xs_dst));
    }
}

/* an expert row's activation in the rows path: Inkling-2's softcapped SwiGLU, a tanh(g/a) sigmoid(g) b tanh(u/b), g and
 * u first scaled by the row's gsc when it has one */
__device__ __forceinline__ float ink2_moe_rows_glu(float g, float u, float gsc, float a, float b) {
    if (gsc != 0.f) { g *= gsc; u *= gsc; }
    return a * tanhf(g / a) * (1.f / (1.f + expf(-g))) * b * tanhf(u / b);
}

/* the short tiles Rows32 and Rows48, BK = 64: no Wraw in shared memory, XS = 2 (40,960 and 45,056 B, under the 50,048 B
 * that keep two CTAs an SM), the planar ink2_swz_bk64 swizzle (no bank conflicts), every thread decoding weights, Xp
 * computed ahead and X's prefetch overlapped */
template<int BM, bool GLU, bool XSCALED, bool MROWS = false, int VARIANT = 0>
__device__ __forceinline__ void ink2_nvfp4_short_mt16_tile(
        const Ink2MoETileTask &s_t, int s_rem, const int *d_tok, const float *d_xgsc,
        int I, int O, float act_a, float act_b, int col0_base = 0, uint32_t tile_flags = 0u) {
    static_assert(BM == 32 || BM == 48, "short mt16 tile rows");
    constexpr bool X_F32 = GLU && XSCALED && !MROWS;
    constexpr int BN = 128, BK = 64, WC = 4, WN = 32, NJ = 4;
    constexpr int WM = (BM == 32) ? 16 : 32, NI = WM / 16;
    constexpr int XB = BM * BK * 2, WB = BN * BK * 2;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = (int)threadIdx.x;
    const int by = s_rem / (int)s_t.gx, bx = s_rem - by * (int)s_t.gx;
    const int m0 = by * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
    const int loc_n0 = bx * (GLU ? 64 : 128);
    const int n0 = (int)s_t.col0 + col0_base + bx * 128;
    const int n_k128 = I >> 7;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;

    unsigned char *Wsm = hcm_sm + 2 * XB;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm);
    const unsigned ws0 = xs0 + 2 * XB;
    const Ink2Nvfp4MicroTile16x128 *wg = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wg);
    const Ink2Nvfp4MicroTile16x128 *wu = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wu);
    const float sc = X_F32 ? (d_xgsc ? d_xgsc[s_t.ex] : s_t.xgsc) : 1.f;
    const int pos_base = (s_t.pos0 >= 0) ? (s_t.pos0 + m0) : -1;

    /* the threads' map onto 32x64 (256 x 16 B) and, for BM = 48, 16x64 (128 x 16 B), computed once */
    const int sub0 = t >> 7, xr0 = (t & 127) >> 2, xc0 = t & 3;
    const bool ok0 = xr0 < M;
    const unsigned xd0 = ink2_swz_bk64<BM>(xr0, sub0 * 4 + xc0);
    const int r0_src = ok0 ? ((pos_base >= 0) ? d_tok[pos_base + xr0] : (m0 + xr0)) : 0;
    const float  *Xp0_f = X_F32  ? (static_cast<const float *>(s_t.x_in)  + (size_t)r0_src * I + sub0 * 32 + xc0 * 8) : nullptr;
    const __half *Xp0_h = !X_F32 ? (static_cast<const __half *>(s_t.x_in) + (size_t)r0_src * I + sub0 * 32 + xc0 * 8) : nullptr;

    const int sub1 = t >> 6, xr1 = 32 + ((t & 63) >> 2), xc1 = t & 3;
    const bool ok1 = (BM == 48) && (t < 128) && (xr1 < M);
    const unsigned xd1 = (BM == 48) ? ink2_swz_bk64<BM>(xr1, sub1 * 4 + xc1) : 0u;
    const int r1_src = ok1 ? ((pos_base >= 0) ? d_tok[pos_base + xr1] : (m0 + xr1)) : 0;
    const float  *Xp1_f = (X_F32  && BM == 48) ? (static_cast<const float *>(s_t.x_in)  + (size_t)r1_src * I + sub1 * 32 + xc1 * 8) : nullptr;
    const __half *Xp1_h = (!X_F32 && BM == 48) ? (static_cast<const __half *>(s_t.x_in) + (size_t)r1_src * I + sub1 * 32 + xc1 * 8) : nullptr;

    const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
    const int ni_live = live_groups < NI ? live_groups : NI;
    float tot[NI][NJ][4];

    for (int z = 0; z < (int)s_t.ns; z++) {
        const int kb0 = z * (int)s_t.kc;
        const int nk64 = (I - kb0 < (int)s_t.kc ? I - kb0 : (int)s_t.kc) / BK;
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

        auto cp_xh_stage = [&](int st, int kb64) {
            const unsigned base = xs0 + (unsigned)(st * XB);
            const int k_abs = kb0 + kb64 * BK;
            hcm_cp16(base + xd0, Xp0_h + k_abs, ok0);
            if constexpr (BM == 48) {
                if (t < 128) hcm_cp16(base + xd1, Xp1_h + k_abs, ok1);
            }
        };

        const bool keep_l2 = (s_t.l2_keep != 0);
        uint2 q0_r, q1_r; uint32_t sc_r;
        ink2_prefetch_nvfp4_bk64<GLU>(q0_r, q1_r, sc_r, wg, wu, n0, kb0, n_k128, keep_l2);
        if constexpr (X_F32) {
            float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), b0 = a0;
            if (ok0) { const float4 *p = reinterpret_cast<const float4 *>(Xp0_f + kb0); a0 = p[0]; b0 = p[1]; }
            ink2_st_xh8_vals<XSCALED>(xs0 + xd0, ok0, a0, b0, sc);
            if constexpr (BM == 48) {
                if (t < 128) {
                    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = a1;
                    if (ok1) { const float4 *p = reinterpret_cast<const float4 *>(Xp1_f + kb0); a1 = p[0]; b1 = p[1]; }
                    ink2_st_xh8_vals<XSCALED>(xs0 + xd1, ok1, a1, b1, sc);
                }
            }
        } else {
            cp_xh_stage(0, 0);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (VARIANT == 0) asm volatile("cp.async.wait_group 0;\n");
        }
        ink2_dec_nvfp4_bk64<GLU>(Wsm, q0_r, q1_r, sc_r);
        if constexpr (!X_F32 && VARIANT != 0) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll 1
        for (int kb64 = 0; kb64 < nk64; ++kb64) {
            const bool has_nxt = (kb64 + 1 < nk64);
            uint2 nq0 = make_uint2(0u, 0u), nq1 = make_uint2(0u, 0u);
            uint32_t nsc = 0u;
            float4 nx0a = make_float4(0.f, 0.f, 0.f, 0.f), nx0b = nx0a;
            float4 nx1a = nx0a, nx1b = nx0a;
            if (has_nxt) {
                const int k_nxt = kb0 + (kb64 + 1) * BK;
                ink2_prefetch_nvfp4_bk64<GLU>(nq0, nq1, nsc, wg, wu, n0, k_nxt, n_k128, keep_l2);
                if constexpr (X_F32) {
                    if (ok0) { const float4 *p = reinterpret_cast<const float4 *>(Xp0_f + k_nxt); nx0a = p[0]; nx0b = p[1]; }
                    if constexpr (BM == 48) {
                        if (ok1) { const float4 *p = reinterpret_cast<const float4 *>(Xp1_f + k_nxt); nx1a = p[0]; nx1b = p[1]; }
                    }
                } else {
                    cp_xh_stage((kb64 + 1) & 1, kb64 + 1);
                    asm volatile("cp.async.commit_group;\n");
                }
            }
            const unsigned xb = xs0 + (unsigned)((kb64 & 1) * XB), wb = ws0 + (unsigned)((kb64 & 1) * WB);
            #pragma unroll
            for (int sub_k = 0; sub_k < 2; ++sub_k) {
                const unsigned xb_s = xb + (unsigned)(sub_k * BM * 64);
                const unsigned wb_s = wb + (unsigned)(sub_k * BN * 64);
                if (ni_live > 0) {
                    #pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        bd_u32 b[NJ / 2][4];
                        #pragma unroll
                        for (int jp = 0; jp < NJ / 2; jp++)
                            hcm_ldm4(b[jp], wb_s + hcm_swz(wc * WN + jp * 16 + bn, 2 * kk + bc));
                        #pragma unroll
                        for (int i = 0; i < NI; ++i) if (i < ni_live) {
                            bd_u32 a[4];
                            hcm_ldm4(a, xb_s + hcm_swz(wr * WM + i * 16 + ar, 2 * kk + ac));
                            #pragma unroll
                            for (int j = 0; j < NJ; j++)
                                hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                        }
                    }
                }
            }
            if (has_nxt) {
                ink2_dec_nvfp4_bk64<GLU>(Wsm + ((kb64 + 1) & 1) * WB, nq0, nq1, nsc);
                if constexpr (X_F32) {
                    const unsigned b_dst = xs0 + (unsigned)(((kb64 + 1) & 1) * XB);
                    ink2_st_xh8_vals<XSCALED>(b_dst + xd0, ok0, nx0a, nx0b, sc);
                    if constexpr (BM == 48) {
                        if (t < 128) ink2_st_xh8_vals<XSCALED>(b_dst + xd1, ok1, nx1a, nx1b, sc);
                    }
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();
            }
        }
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) tot[i][j][e] = __fadd_rn(tot[i][j][e], acc[i][j][e]);
        }
        if (z + 1 < (int)s_t.ns) __syncthreads();
    }
    __syncthreads();
    if constexpr (GLU) {
        constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
        uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
        const float gsc = s_t.xgsc;
        #pragma unroll
        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
            const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
            const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
            const float v0 = MROWS ? ink2_moe_rows_glu(tot[i][j][e],     tot[i][j + 1][e],     gsc, act_a, act_b)
                                      : ink2_pf_situ_val(tot[i][j][e],      tot[i][j + 1][e],     act_a, act_b);
            const float v1 = MROWS ? ink2_moe_rows_glu(tot[i][j][e + 1], tot[i][j + 1][e + 1], gsc, act_a, act_b)
                                      : ink2_pf_situ_val(tot[i][j][e + 1],  tot[i][j + 1][e + 1], act_a, act_b);
            epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
        }
        __syncthreads();
        const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
        __half *yh = static_cast<__half *>(s_t.y_out);
        const int ystr = (int)s_t.ystride;
        for (int idx = t; idx < M * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
            if (loc_n0 + c4 * 8 < O)
                *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
        }
    } else {
        constexpr int EPI_STR = 136;
        float *epi = reinterpret_cast<float *>(hcm_sm);
        const float osc = s_t.xgsc;
        #pragma unroll
        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
            const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
            float v0 = tot[i][j][e], v1 = tot[i][j][e + 1];
            if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
        }
        __syncthreads();
        float *yf = static_cast<float *>(s_t.y_out);
        const int ystr = (int)s_t.ystride;
        const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
        for (int idx = t; idx < M * 32; idx += 256) {
            const int r = idx >> 5, c4 = idx & 31;
            if (n0 + c4 * 4 + 3 < O)
                ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 4),
                               *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
        }
    }
}

/* Rows64 (BM = 64, BN = 128, ns >= 1, 16 floats of tot a thread parked in shared memory: no spills) and Single128
 * (BM = 128, BN = 128, ns == 1: no tot, no spills): no Wraw in shared memory, the f32 X by cp.async without registers,
 * overlapped with the HMMA when GLU, at most 49,152 B of shared memory so two CTAs (16 warps) fit an SM. XS = 4 (four
 * cp.async stages, wait_group 2), and on Down the weights prefetched into registers two stages ahead (Gate/Up keeps
 * no spills) */
template<int BM, bool GLU, bool XSCALED, bool MROWS = false, int VARIANT = 0>
__device__ __forceinline__ void ink2_nvfp4_main_mt16_tile(
        const Ink2MoETileTask &s_t, int s_rem, const int *d_tok, const float *d_xgsc,
        int I, int O, float act_a, float act_b, int col0_base = 0, uint32_t tile_flags = 0u) {
    static_assert(BM == 64 || BM == 128, "main mt16 tile rows");
    constexpr bool X_F32 = GLU && XSCALED && !MROWS;
    constexpr bool FAST_PATH = (VARIANT == 3 || VARIANT == 4) && !X_F32;
    constexpr bool W_PF2 = (VARIANT == 1 || VARIANT == 3 || VARIANT == 4 || (VARIANT == 2 && !GLU)) && !X_F32 &&
                           (BM == 128 || (BM == 64 && VARIANT >= 4 && MROWS));
    constexpr int BN = 128, WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8;
    constexpr int WM = 64, NI = 4, NX = WR;
    constexpr int XS = X_F32 ? 2 : (BM == 64 ? 3 : ((VARIANT != 0) ? 4 : 2));
    constexpr int XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = (int)threadIdx.x;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int xr = t >> 2, xc = t & 3;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;

    unsigned char *Wsm = hcm_sm + XS * XB;
    float *tot_sm = (BM == 64) ? reinterpret_cast<float *>(hcm_sm + 32768) : nullptr; /* 32,768..49,152 B */
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm);
    const float sc = X_F32 ? (d_xgsc ? d_xgsc[s_t.ex] : s_t.xgsc) : 1.f;

    if constexpr (FAST_PATH && (BM == 128 || (BM == 64 && VARIANT >= 4 && MROWS))) {
        /* Single128 and Rows64 (ns == 1) without spills: a signed 32-bit roff, a warp-uniform fast path for ni_live == 4,
         * W_PF2 between the HMMAs, cp_x128 after kk = 0, a 32-bit w_off, keep_l2 */
        int roff0, roff1 = -1, ni_live;
        const Ink2Nvfp4MicroTile16x128 *mt_base;
        {
            const int by_init = s_rem / (int)s_t.gx, bx_init = s_rem - by_init * (int)s_t.gx;
            const int m0_init = by_init * BM;
            const int M_init = (int)s_t.S - m0_init < BM ? (int)s_t.S - m0_init : BM;
            const int pb_init = (s_t.pos0 >= 0) ? (s_t.pos0 + m0_init) : -1;
            const int n0_init = (int)s_t.col0 + col0_base + bx_init * 128;
            const int n_k128 = I >> 7;
            const Ink2Nvfp4MicroTile16x128 *wg = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wg);
            const Ink2Nvfp4MicroTile16x128 *wu = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wu);
            mt_base = GLU
                ? (((warp & 1) ? wu : wg) + (size_t)((n0_init >> 5) + (warp >> 1)) * n_k128)
                : (wg + (size_t)((n0_init >> 4) + warp) * n_k128);
            const int lg = M_init > wr * WM ? (M_init - wr * WM + 15) / 16 : 0;
            ni_live = lg < NI ? lg : NI;
            roff0 = (xr < M_init) ? (((pb_init >= 0) ? d_tok[pb_init + xr] : (m0_init + xr)) * I) : -1;
            if constexpr (BM == 128) {
                roff1 = (xr + 64 < M_init) ? (((pb_init >= 0) ? d_tok[pb_init + xr + 64] : (m0_init + xr + 64)) * I) : -1;
            }
        }
        const int nk = I >> 5;
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

        auto cp_x128 = [&](int st, int kb) {
            const unsigned base = xs0 + (unsigned)(st * XB);
            const __half *xh_col = static_cast<const __half *>(s_t.x_in) + kb * HCM_BK + (t & 3) * 8;
            const bool ok0 = (roff0 >= 0);
            hcm_cp16(base + hcm_swz(t >> 2, t & 3), xh_col + (size_t)(ok0 ? roff0 : 0), ok0);
            if constexpr (BM == 128) {
                const bool ok1 = (roff1 >= 0);
                hcm_cp16(base + hcm_swz((t >> 2) + 64, t & 3), xh_col + (size_t)(ok1 ? roff1 : 0), ok1);
            }
        };

        const int keep_gy = (int)((tile_flags >> 4) & 15u);
        const bool keep_l2 = (!MROWS && (s_t.l2_keep != 0)) ||
                             (VARIANT == 4 && MROWS && (BM == 128) && ((tile_flags & 4u) != 0u) &&
                              ((int)s_t.gy >= (keep_gy > 0 ? keep_gy : 7)));
        uint2 q_pf1 = make_uint2(0u, 0u);
        uint32_t sc_pf1 = 0u;
        {
            uint2 q0 = make_uint2(0u, 0u);
            uint32_t sc0 = 0u;
            ink2_prefetch_nvfp4_mt_bk32<GLU>(q0, sc0, mt_base, 0, true, keep_l2);
            #pragma unroll
            for (int s = 0; s < XS - 1; s++) {
                if (s < nk) cp_x128(s, s);
                asm volatile("cp.async.commit_group;\n");
            }
            ink2_dec_nvfp4_bk32<GLU>(Wsm, q0, sc0, 0);
            sc_pf1 = sc0;
            if (1 < nk) ink2_prefetch_nvfp4_mt_bk32<GLU>(q_pf1, sc_pf1, mt_base, HCM_BK, false, keep_l2);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
            __syncthreads();
        }

        #pragma unroll 1
        for (int kb = 0; kb < nk; ++kb) {
            const bool has_nxt = (kb + 1 < nk);
            const int nx = kb + XS - 1;
            if (nx < nk) cp_x128(nx % XS, nx);
            asm volatile("cp.async.commit_group;\n");
            const unsigned xb = xs0 + (unsigned)((kb % XS) * XB), wb = xs0 + (unsigned)(XS * XB + (kb & 1) * WB);

            /* Sub-step kk = 0 */
            if (ni_live == NI) {
                bd_u32 b[NJ / 2][4];
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++)
                    hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
                #pragma unroll
                for (int i = 0; i < NI; ++i) {
                    bd_u32 a[4];
                    hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, ac));
                    #pragma unroll
                    for (int j = 0; j < NJ; j++)
                        hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                }
            } else if (ni_live > 0) {
                bd_u32 b[NJ / 2][4];
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++)
                    hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, bc));
                #pragma unroll
                for (int i = 0; i < NI; ++i) if (i < ni_live) {
                    bd_u32 a[4];
                    hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, ac));
                    #pragma unroll
                    for (int j = 0; j < NJ; j++)
                        hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                }
            }

            /* decode kb+1 from q_pf1, then reuse q_pf1/sc_pf1 to prefetch kb+2 while the kk = 1 HMMAs run: three registers fewer, no spills */
            if (has_nxt) {
                ink2_dec_nvfp4_bk32<GLU>(Wsm + ((kb + 1) & 1) * WB, q_pf1, sc_pf1, (kb + 1) * HCM_BK);
                if (kb + 2 < nk) ink2_prefetch_nvfp4_mt_bk32<GLU>(q_pf1, sc_pf1, mt_base, (kb + 2) * HCM_BK, false, keep_l2);
            }

            /* sub-step kk = 1, which hides Wsm's STS.128 and kb+2's LDG before wait_group and __syncthreads */
            if (ni_live == NI) {
                bd_u32 b[NJ / 2][4];
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++)
                    hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
                #pragma unroll
                for (int i = 0; i < NI; ++i) {
                    bd_u32 a[4];
                    hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, 2 + ac));
                    #pragma unroll
                    for (int j = 0; j < NJ; j++)
                        hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                }
            } else if (ni_live > 0) {
                bd_u32 b[NJ / 2][4];
                #pragma unroll
                for (int jp = 0; jp < NJ / 2; jp++)
                    hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 + bc));
                #pragma unroll
                for (int i = 0; i < NI; ++i) if (i < ni_live) {
                    bd_u32 a[4];
                    hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, 2 + ac));
                    #pragma unroll
                    for (int j = 0; j < NJ; j++)
                        hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                }
            }

            if (has_nxt) {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
                __syncthreads();
            }
        }

        asm volatile("cp.async.wait_all;\n");
        __syncthreads();
        const int by_e = s_rem / (int)s_t.gx, bx_e = s_rem - by_e * (int)s_t.gx;
        const int m0 = by_e * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
        const int loc_n0 = bx_e * (GLU ? 64 : 128);
        const int n0 = (int)s_t.col0 + col0_base + bx_e * 128;
        if constexpr (GLU) {
            constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
            uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
            const float gsc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
                const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
                const float v0 = MROWS ? ink2_moe_rows_glu(acc[i][j][e],     acc[i][j + 1][e],     gsc, act_a, act_b)
                                          : ink2_pf_situ_val(acc[i][j][e],      acc[i][j + 1][e],     act_a, act_b);
                const float v1 = MROWS ? ink2_moe_rows_glu(acc[i][j][e + 1], acc[i][j + 1][e + 1], gsc, act_a, act_b)
                                          : ink2_pf_situ_val(acc[i][j][e + 1],  acc[i][j + 1][e + 1], act_a, act_b);
                epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
            }
            __syncthreads();
            const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
            __half *yh = static_cast<__half *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            for (int idx = t; idx < M * U4_ROW; idx += 256) {
                const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
                if (loc_n0 + c4 * 8 < O)
                    *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
            }
        } else {
            constexpr int EPI_STR = 136;
            float *epi = reinterpret_cast<float *>(hcm_sm);
            float *yf = static_cast<float *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const float osc = s_t.xgsc;
            #pragma unroll
            for (int ph = 0; ph < WR; ph++) {
                const int row_base = ph * 64;
                const int m_ph = M > row_base ? (M - row_base < 64 ? M - row_base : 64) : 0;
                if (m_ph <= 0) break;
                if (wr == ph) {
                    #pragma unroll
                    for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                        const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                        float v0 = acc[i][j][e], v1 = acc[i][j][e + 1];
                        if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                        *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
                    }
                }
                __syncthreads();
                const bool y_str = (s_t.pad1_[0] != 0);
                for (int idx = t; idx < m_ph * 32; idx += 256) {
                    const int r = idx >> 5, c4 = idx & 31;
                    if (n0 + c4 * 4 + 3 < O)
                        ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + row_base + r) * ystr + loc_n0 + c4 * 4),
                                       *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
                }
                if (WR > 1 && ph == 0) __syncthreads();
            }
        }
        return;
    }

    /* Xp[NX], xl[NX], mt_base and ni_live computed in a block of their own, so wg, wu, n0, n_k128, m0, M, pos_base and d_tok die before kb */
    const void *Xp[NX];
    bool xl[NX];
    const Ink2Nvfp4MicroTile16x128 *mt_base;
    int ni_live;
    {
        const int by_init = s_rem / (int)s_t.gx, bx_init = s_rem - by_init * (int)s_t.gx;
        const int m0_init = by_init * BM;
        const int M_init = (int)s_t.S - m0_init < BM ? (int)s_t.S - m0_init : BM;
        const int pb_init = (s_t.pos0 >= 0) ? (s_t.pos0 + m0_init) : -1;
        const int n0_init = (int)s_t.col0 + col0_base + bx_init * 128;
        const int n_k128 = I >> 7;
        const Ink2Nvfp4MicroTile16x128 *wg = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wg);
        const Ink2Nvfp4MicroTile16x128 *wu = static_cast<const Ink2Nvfp4MicroTile16x128 *>(s_t.wu);
        mt_base = GLU
            ? (((warp & 1) ? wu : wg) + (size_t)((n0_init >> 5) + (warp >> 1)) * n_k128)
            : (wg + (size_t)((n0_init >> 4) + warp) * n_k128);
        const int lg = M_init > wr * WM ? (M_init - wr * WM + 15) / 16 : 0;
        ni_live = lg < NI ? lg : NI;
        #pragma unroll
        for (int q = 0; q < NX; q++) {
            xl[q] = (xr + 64 * q < M_init);
            const int r_src = xl[q] ? ((pb_init >= 0) ? d_tok[pb_init + xr + 64 * q] : (m0_init + xr + 64 * q)) : 0;
            if constexpr (X_F32) Xp[q] = static_cast<const float *>(s_t.x_in)  + (size_t)r_src * I + xc * 8;
            else                 Xp[q] = static_cast<const __half *>(s_t.x_in) + (size_t)r_src * I + xc * 8;
        }
    }

    constexpr int TOT_LO_I = (BM == 64) ? 2 : 1;
    constexpr int TOT_LO_J = (BM == 64) ? NJ : 1;
    float tot_lo[TOT_LO_I][TOT_LO_J][4];

    const int ns_eff = (BM == 128) ? 1 : (int)s_t.ns;
    for (int z = 0; z < ns_eff; z++) {
        const int kb0 = (BM == 128) ? 0 : (z * (int)s_t.kc);
        const int nk = (BM == 128) ? (I / HCM_BK) : ((I - kb0 < (int)s_t.kc ? I - kb0 : (int)s_t.kc) / HCM_BK);
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

        auto cp_x_f32 = [&](int k_abs) {
            #pragma unroll
            for (int q = 0; q < NX; q++) {
                const float *src = static_cast<const float *>(Xp[q]) + k_abs;
                const unsigned dst = xs0 + (unsigned)(XS * XB + 2 * WB + q * 8192 + t * 32);
                hcm_cp16(dst,       src,     xl[q]);
                hcm_cp16(dst + 16u, src + 4, xl[q]);
            }
            asm volatile("cp.async.commit_group;\n");
        };
        auto cvt_x_f32 = [&](int st) {
            asm volatile("cp.async.wait_group 0;\n");
            const unsigned base = xs0 + (unsigned)(st * XB);
            #pragma unroll
            for (int q = 0; q < NX; q++) {
                const unsigned src = xs0 + (unsigned)(XS * XB + 2 * WB + q * 8192 + t * 32);
                float4 a, b;
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(src));
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(src + 16u));
                ink2_st_xh8_vals<XSCALED>(base + hcm_swz((t >> 2) + 64 * q, t & 3), xl[q], a, b, sc);
            }
        };
        auto cp_x_f16 = [&](int st, int kb) {
            const unsigned base = xs0 + (unsigned)(st * XB);
            const int k_abs = kb0 + kb * HCM_BK;
            #pragma unroll
            for (int q = 0; q < NX; q++) {
                hcm_cp16(base + hcm_swz((t >> 2) + 64 * q, t & 3), static_cast<const __half *>(Xp[q]) + k_abs, xl[q]);
            }
        };

        const bool keep_l2 = !MROWS && (s_t.l2_keep != 0);
        uint2 q_reg = make_uint2(0u, 0u);
        uint32_t sc_reg = 0u;
        uint2 q_pf1 = make_uint2(0u, 0u);
        uint32_t sc_pf1 = 0u;
        ink2_prefetch_nvfp4_mt_bk32<GLU>(q_reg, sc_reg, mt_base, kb0, true, keep_l2);
        if constexpr (X_F32) {
            cp_x_f32(kb0);
            ink2_dec_nvfp4_bk32<GLU>(Wsm, q_reg, sc_reg, kb0);
            cvt_x_f32(0);
            __syncthreads();
        } else {
            #pragma unroll
            for (int s = 0; s < XS - 1; s++) {
                if (s < nk) cp_x_f16(s, s);
                asm volatile("cp.async.commit_group;\n");
            }
            ink2_dec_nvfp4_bk32<GLU>(Wsm, q_reg, sc_reg, kb0);
            if constexpr (W_PF2) {
                sc_pf1 = sc_reg;
                if (1 < nk) ink2_prefetch_nvfp4_mt_bk32<GLU>(q_pf1, sc_pf1, mt_base, kb0 + HCM_BK, false, keep_l2);
            }
            asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
            __syncthreads();
        }

        #pragma unroll 1
        for (int kb = 0; kb < nk; ++kb) {
            const bool has_nxt = (kb + 1 < nk);
            uint2 nq_reg = make_uint2(0u, 0u);
            uint32_t nsc_reg = W_PF2 ? sc_pf1 : sc_reg;
            if constexpr (W_PF2) {
                if (kb + 2 < nk) {
                    ink2_prefetch_nvfp4_mt_bk32<GLU>(nq_reg, nsc_reg, mt_base, kb0 + (kb + 2) * HCM_BK, false, keep_l2);
                }
            } else if (has_nxt) {
                const int k_nxt = kb0 + (kb + 1) * HCM_BK;
                ink2_prefetch_nvfp4_mt_bk32<GLU>(nq_reg, nsc_reg, mt_base, k_nxt, false, keep_l2);
                if constexpr (X_F32) cp_x_f32(k_nxt);
            }
            if constexpr (!X_F32) {
                const int nx = kb + XS - 1;
                if (nx < nk) cp_x_f16(nx % XS, nx);
                asm volatile("cp.async.commit_group;\n");
            }
            const unsigned xb = xs0 + (unsigned)((kb % XS) * XB), wb = xs0 + (unsigned)(XS * XB + (kb & 1) * WB);
            if (ni_live > 0) {
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    bd_u32 b[NJ / 2][4];
                    #pragma unroll
                    for (int jp = 0; jp < NJ / 2; jp++)
                        hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int i = 0; i < NI; ++i) if (i < ni_live) {
                        bd_u32 a[4];
                        hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, 2 * kk + ac));
                        #pragma unroll
                        for (int j = 0; j < NJ; j++)
                            hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                    }
                }
            }
            if constexpr (W_PF2) {
                if (has_nxt) {
                    ink2_dec_nvfp4_bk32<GLU>(Wsm + ((kb + 1) & 1) * WB, q_pf1, sc_pf1, kb0 + (kb + 1) * HCM_BK);
                    q_pf1 = nq_reg;
                    sc_pf1 = nsc_reg;
                    asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
                    __syncthreads();
                }
            } else {
                sc_reg = nsc_reg;
                if (has_nxt) {
                    ink2_dec_nvfp4_bk32<GLU>(Wsm + ((kb + 1) & 1) * WB, nq_reg, sc_reg, kb0 + (kb + 1) * HCM_BK);
                    if constexpr (X_F32) cvt_x_f32((kb + 1) & 1);
                    else                 asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
                    __syncthreads();
                }
            }
        }

        if constexpr (BM == 128) {
            /* Single128 (ns == 1): the epilogue's coordinates computed again from the shared s_t/s_rem, so none stays live across kb */
            asm volatile("cp.async.wait_all;\n");
            __syncthreads();
            const int by_e = s_rem / (int)s_t.gx, bx_e = s_rem - by_e * (int)s_t.gx;
            const int m0 = by_e * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
            const int loc_n0 = bx_e * (GLU ? 64 : 128);
            const int n0 = (int)s_t.col0 + col0_base + bx_e * 128;
            if constexpr (GLU) {
                constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
                uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
                const float gsc = s_t.xgsc;
                #pragma unroll
                for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                    const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
                    const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
                    const float v0 = MROWS ? ink2_moe_rows_glu(acc[i][j][e],     acc[i][j + 1][e],     gsc, act_a, act_b)
                                              : ink2_pf_situ_val(acc[i][j][e],      acc[i][j + 1][e],     act_a, act_b);
                    const float v1 = MROWS ? ink2_moe_rows_glu(acc[i][j][e + 1], acc[i][j + 1][e + 1], gsc, act_a, act_b)
                                              : ink2_pf_situ_val(acc[i][j][e + 1],  acc[i][j + 1][e + 1], act_a, act_b);
                    epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
                }
                __syncthreads();
                const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
                __half *yh = static_cast<__half *>(s_t.y_out);
                const int ystr = (int)s_t.ystride;
                for (int idx = t; idx < M * U4_ROW; idx += 256) {
                    const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
                    if (loc_n0 + c4 * 8 < O)
                        *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
                }
            } else {
                constexpr int EPI_STR = 136;
                float *epi = reinterpret_cast<float *>(hcm_sm);
                float *yf = static_cast<float *>(s_t.y_out);
                const int ystr = (int)s_t.ystride;
                const float osc = s_t.xgsc;
                #pragma unroll
                for (int ph = 0; ph < 2; ph++) {
                    const int row_base = ph * 64;
                    const int m_ph = M > row_base ? (M - row_base < 64 ? M - row_base : 64) : 0;
                    if (m_ph <= 0) break;
                    if (wr == ph) {
                        #pragma unroll
                        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                            const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                            float v0 = acc[i][j][e], v1 = acc[i][j][e + 1];
                            if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
                        }
                    }
                    __syncthreads();
                    const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
                    for (int idx = t; idx < m_ph * 32; idx += 256) {
                        const int r = idx >> 5, c4 = idx & 31;
                        if (n0 + c4 * 4 + 3 < O)
                            ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + row_base + r) * ystr + loc_n0 + c4 * 4),
                                           *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
                    }
                    if (ph == 0) __syncthreads();
                }
            }
            return;
        } else {
            if (z == 0) {
                #pragma unroll
                for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_lo[i][j][e] = acc[i][j][e];
                #pragma unroll
                for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_sm[((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t] = acc[i][j][e];
            } else {
                #pragma unroll
                for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_lo[i][j][e] = __fadd_rn(tot_lo[i][j][e], acc[i][j][e]);
                #pragma unroll
                for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) {
                    const int slot = ((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t;
                    tot_sm[slot] = __fadd_rn(tot_sm[slot], acc[i][j][e]);
                }
            }
            if (z + 1 < ns_eff) {
                asm volatile("cp.async.wait_all;\n");
                __syncthreads();
            }
        }
    }

    if constexpr (BM == 64) {
        asm volatile("cp.async.wait_all;\n");
        const int by_e = s_rem / (int)s_t.gx, bx_e = s_rem - by_e * (int)s_t.gx;
        const int m0 = by_e * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
        const int loc_n0 = bx_e * (GLU ? 64 : 128);
        const int n0 = (int)s_t.col0 + col0_base + bx_e * 128;
        float hi[2][NJ][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
            hi[i][j][e] = tot_sm[(i * (NJ * 4) + j * 4 + e) * 256 + t];
        __syncthreads();
        if constexpr (GLU) {
            constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
            uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
            const float gsc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8);
                const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
                const float g_v0 = (i < 2) ? tot_lo[i][j][e]         : hi[i - 2][j][e];
                const float u_v0 = (i < 2) ? tot_lo[i][j + 1][e]     : hi[i - 2][j + 1][e];
                const float g_v1 = (i < 2) ? tot_lo[i][j][e + 1]     : hi[i - 2][j][e + 1];
                const float u_v1 = (i < 2) ? tot_lo[i][j + 1][e + 1] : hi[i - 2][j + 1][e + 1];
                const float v0 = MROWS ? ink2_moe_rows_glu(g_v0, u_v0, gsc, act_a, act_b) : ink2_pf_situ_val(g_v0, u_v0, act_a, act_b);
                const float v1 = MROWS ? ink2_moe_rows_glu(g_v1, u_v1, gsc, act_a, act_b) : ink2_pf_situ_val(g_v1, u_v1, act_a, act_b);
                epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
            }
            __syncthreads();
            const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
            __half *yh = static_cast<__half *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            for (int idx = t; idx < M * U4_ROW; idx += 256) {
                const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
                if (loc_n0 + c4 * 8 < O)
                    *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
            }
        } else {
            constexpr int EPI_STR = 136;
            float *epi = reinterpret_cast<float *>(hcm_sm);
            const float osc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                float v0 = (i < 2) ? tot_lo[i][j][e]     : hi[i - 2][j][e];
                float v1 = (i < 2) ? tot_lo[i][j][e + 1] : hi[i - 2][j][e + 1];
                if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
            }
            __syncthreads();
            float *yf = static_cast<float *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
            for (int idx = t; idx < M * 32; idx += 256) {
                const int r = idx >> 5, c4 = idx & 31;
                if (n0 + c4 * 4 + 3 < O)
                    ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 4),
                                   *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
            }
        }
    }
}

/* Unified Q8_0 (layers 20..23, xscaled=0) mixed tile (BM in {64, 128}, BN=128, BK=32, XS=3..4, 2 CTA/SM,
 * 256B coalesced Ink2Q8MicroTile16x128 loads, 0 __funnelshift_r, indirect cp.async from xh_visit -> 0 dX). */
template<int BM, bool GLU, bool MROWS = false, bool VARIANT = false>
__device__ __forceinline__ void ink2_q8_mt16_tile(
        const Ink2MoETileTask &s_t, int s_rem, const int *d_tok,
        int I, int O, float act_a, float act_b, int col0_base = 0) {
    static_assert(BM == 64 || BM == 128, "Q8 mt16 tile rows");
    constexpr int BN = 128, WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8;
    constexpr int WM = 64, NI = 4, NX = WR;
    constexpr int XS = (BM == 64) ? 3 : (VARIANT ? 4 : 2);
    constexpr int XB = BM * HCM_BK * 2, WB = BN * HCM_BK * 2;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = (int)threadIdx.x;
    const int by = s_rem / (int)s_t.gx, bx = s_rem - by * (int)s_t.gx;
    const int m0 = by * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
    const int loc_n0 = bx * (GLU ? 64 : 128);
    const int n0 = (int)s_t.col0 + col0_base + bx * 128;
    const int n_k128 = I >> 7;
    const int lane = t & 31, warp = t >> 5, g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int xr = t >> 2, xc = t & 3, r16 = lane >> 1, lh = lane & 1;
    const int ar = lane & 15, ac = lane >> 4, bn = (lane & 7) + ((lane >> 4) << 3), bc = (lane >> 3) & 1;

    unsigned char *Wsm = hcm_sm + XS * XB;
    float *tot_sm = (BM == 64) ? reinterpret_cast<float *>(hcm_sm + 28672) : nullptr;
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(hcm_sm);
    const Ink2Q8MicroTile16x128 *wg = static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wg);
    const Ink2Q8MicroTile16x128 *wu = static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wu);
    const __half *xh = static_cast<const __half *>(s_t.x_in);
    const int pos_base = (s_t.pos0 >= 0) ? (s_t.pos0 + m0) : -1;

    const __half *Xp[NX]; unsigned xd[NX]; bool xl[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        xl[q] = (xr + 64 * q < M);
        const int r_src = xl[q] ? ((pos_base >= 0) ? d_tok[pos_base + xr + 64 * q] : (m0 + xr + 64 * q)) : 0;
        Xp[q] = xh + (size_t)r_src * I + xc * 8;
        xd[q] = hcm_swz(xr + 64 * q, xc);
    }

    const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
    const int ni_live = live_groups < NI ? live_groups : NI;
    constexpr int TOT_LO_I = (BM == 64) ? 2 : 1;
    constexpr int TOT_LO_J = (BM == 64) ? NJ : 1;
    float tot_lo[TOT_LO_I][TOT_LO_J][4];

    const bool keep_l2 = (s_t.l2_keep != 0);
    auto prefetch_q8 = [&](uint4 &qv, uint2 &sc2, int k_abs, bool force_sc) {
        const int mt_k = k_abs >> 7, b4 = (k_abs >> 5) & 3, s16 = 2 * b4 + lh;
        const Ink2Q8MicroTile16x128 *mt = GLU
            ? (((warp & 1) ? wu : wg) + (size_t)((n0 >> 5) + (warp >> 1)) * n_k128 + mt_k)
            : (wg + (size_t)((n0 >> 4) + warp) * n_k128 + mt_k);
        qv = ink2_ld_u4_opt(&mt->quants[s16][r16], keep_l2);
        if (force_sc || (k_abs & 127) == 0) sc2 = ink2_ld_u2_opt(&mt->scales[r16], keep_l2);
    };
    auto dec_q8 = [&](unsigned char *Wsm_dst, uint4 qv, uint2 sc2, int k_abs) {
        const int b4 = (k_abs >> 5) & 3;
        const bd_u32 dw = (b4 < 2) ? sc2.x : sc2.y;
        const float d = bd_h2f((b4 & 1) ? (dw >> 16) : dw);
        const __half2 off = __float2half2_rn(1152.f), s2 = __float2half2_rn(d), z2 = __float2half2_rn(0.f);
        bd_u32 h_[8];
        bd_codes_h(qv.x ^ 0x80808080u, off, s2, z2, h_ + 0);
        bd_codes_h(qv.y ^ 0x80808080u, off, s2, z2, h_ + 2);
        bd_codes_h(qv.z ^ 0x80808080u, off, s2, z2, h_ + 4);
        bd_codes_h(qv.w ^ 0x80808080u, off, s2, z2, h_ + 6);
        const int r_wsm = GLU
            ? (((warp >> 1) << 5) + ((r16 >> 3) << 4) + ((warp & 1) << 3) + (r16 & 7))
            : ((warp << 4) + r16);
        *reinterpret_cast<uint4 *>(Wsm_dst + hcm_swz(r_wsm, 2 * lh))     = make_uint4(h_[0], h_[1], h_[2], h_[3]);
        *reinterpret_cast<uint4 *>(Wsm_dst + hcm_swz(r_wsm, 2 * lh + 1)) = make_uint4(h_[4], h_[5], h_[6], h_[7]);
    };

    const int ns_eff = (BM == 128) ? 1 : (int)s_t.ns;
    for (int z = 0; z < ns_eff; z++) {
        const int kb0 = z * (int)s_t.kc;
        const int nk = (I - kb0 < (int)s_t.kc ? I - kb0 : (int)s_t.kc) / HCM_BK;
        float acc[NI][NJ][4];
        #pragma unroll
        for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

        uint4 qv_reg = make_uint4(0u, 0u, 0u, 0u);
        uint2 sc2_reg = make_uint2(0u, 0u);
        prefetch_q8(qv_reg, sc2_reg, kb0, true);
        #pragma unroll
        for (int s = 0; s < XS - 1; s++) {
            if (s < nk) {
                #pragma unroll
                for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (unsigned)(s * XB) + xd[q], Xp[q] + kb0 + (size_t)s * HCM_BK, xl[q]);
            }
            asm volatile("cp.async.commit_group;\n");
        }
        asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
        dec_q8(Wsm, qv_reg, sc2_reg, kb0);
        __syncthreads();

        #pragma unroll 1
        for (int kb = 0; kb < nk; ++kb) {
            const bool has_nxt = (kb + 1 < nk);
            uint4 nqv = make_uint4(0u, 0u, 0u, 0u);
            uint2 nsc2 = sc2_reg;
            if (has_nxt) prefetch_q8(nqv, nsc2, kb0 + (kb + 1) * HCM_BK, false);
            const int nx = kb + XS - 1;
            if (nx < nk) {
                #pragma unroll
                for (int q = 0; q < NX; q++) hcm_cp16(xs0 + (unsigned)((nx % XS) * XB) + xd[q], Xp[q] + kb0 + (size_t)nx * HCM_BK, xl[q]);
            }
            asm volatile("cp.async.commit_group;\n");

            const unsigned xb = xs0 + (unsigned)((kb % XS) * XB), wb = xs0 + (unsigned)(XS * XB + (kb & 1) * WB);
            if (ni_live > 0) {
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    bd_u32 b[NJ / 2][4];
                    #pragma unroll
                    for (int jp = 0; jp < NJ / 2; jp++)
                        hcm_ldm4(b[jp], wb + hcm_swz(wc * WN + jp * 16 + bn, 2 * kk + bc));
                    #pragma unroll
                    for (int i = 0; i < NI; ++i) if (i < ni_live) {
                        bd_u32 a[4];
                        hcm_ldm4(a, xb + hcm_swz(wr * WM + i * 16 + ar, 2 * kk + ac));
                        #pragma unroll
                        for (int j = 0; j < NJ; j++)
                            hcm_mma(acc[i][j], a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                    }
                }
            }
            sc2_reg = nsc2;
            if (has_nxt) {
                dec_q8(Wsm + ((kb + 1) & 1) * WB, nqv, sc2_reg, kb0 + (kb + 1) * HCM_BK);
                asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
                __syncthreads();
            }
        }

        if constexpr (BM == 128) {
            asm volatile("cp.async.wait_all;\n");
            __syncthreads();
            if constexpr (GLU) {
                constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
                uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
                const float gsc = s_t.xgsc;
                #pragma unroll
                for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                    const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
                    const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
                    const float v0 = MROWS ? ink2_moe_rows_glu(acc[i][j][e],     acc[i][j + 1][e],     gsc, act_a, act_b)
                                              : ink2_pf_situ_val(acc[i][j][e],      acc[i][j + 1][e],     act_a, act_b);
                    const float v1 = MROWS ? ink2_moe_rows_glu(acc[i][j][e + 1], acc[i][j + 1][e + 1], gsc, act_a, act_b)
                                              : ink2_pf_situ_val(acc[i][j][e + 1],  acc[i][j + 1][e + 1], act_a, act_b);
                    epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
                }
                __syncthreads();
                const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
                __half *yh = static_cast<__half *>(s_t.y_out);
                const int ystr = (int)s_t.ystride;
                for (int idx = t; idx < M * U4_ROW; idx += 256) {
                    const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
                    if (loc_n0 + c4 * 8 < O)
                        *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
                }
            } else {
                constexpr int EPI_STR = 136;
                float *epi = reinterpret_cast<float *>(hcm_sm);
                float *yf = static_cast<float *>(s_t.y_out);
                const int ystr = (int)s_t.ystride;
                const float osc = s_t.xgsc;
                #pragma unroll
                for (int ph = 0; ph < 2; ph++) {
                    const int row_base = ph * 64;
                    const int m_ph = M > row_base ? (M - row_base < 64 ? M - row_base : 64) : 0;
                    if (m_ph <= 0) break;
                    if (wr == ph) {
                        #pragma unroll
                        for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                            const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                            float v0 = acc[i][j][e], v1 = acc[i][j][e + 1];
                            if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                            *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
                        }
                    }
                    __syncthreads();
                    const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
                    for (int idx = t; idx < m_ph * 32; idx += 256) {
                        const int r = idx >> 5, c4 = idx & 31;
                        if (n0 + c4 * 4 + 3 < O)
                            ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + row_base + r) * ystr + loc_n0 + c4 * 4),
                                           *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
                    }
                    if (ph == 0) __syncthreads();
                }
            }
            return;
        } else {
            if (z == 0) {
                #pragma unroll
                for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_lo[i][j][e] = acc[i][j][e];
                #pragma unroll
                for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_sm[((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t] = acc[i][j][e];
            } else {
                #pragma unroll
                for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                    tot_lo[i][j][e] = __fadd_rn(tot_lo[i][j][e], acc[i][j][e]);
                #pragma unroll
                for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) {
                    const int slot = ((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t;
                    tot_sm[slot] = __fadd_rn(tot_sm[slot], acc[i][j][e]);
                }
            }
            if (z + 1 < ns_eff) {
                asm volatile("cp.async.wait_all;\n");
                __syncthreads();
            }
        }
    }

    if constexpr (BM == 64) {
        asm volatile("cp.async.wait_all;\n");
        float hi[2][NJ][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
            hi[i][j][e] = tot_sm[(i * (NJ * 4) + j * 4 + e) * 256 + t];
        __syncthreads();
        if constexpr (GLU) {
            constexpr int O_EFF = 64, EPI_STR = O_EFF / 2, U4_ROW = O_EFF / 8;
            uint32_t *epi = reinterpret_cast<uint32_t *>(hcm_sm);
            const float gsc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8);
                const int c2 = (wc * (WN >> 1) + (j >> 1) * 8 + tig * 2) >> 1;
                const float g_v0 = (i < 2) ? tot_lo[i][j][e]         : hi[i - 2][j][e];
                const float u_v0 = (i < 2) ? tot_lo[i][j + 1][e]     : hi[i - 2][j + 1][e];
                const float g_v1 = (i < 2) ? tot_lo[i][j][e + 1]     : hi[i - 2][j][e + 1];
                const float u_v1 = (i < 2) ? tot_lo[i][j + 1][e + 1] : hi[i - 2][j + 1][e + 1];
                const float v0 = MROWS ? ink2_moe_rows_glu(g_v0, u_v0, gsc, act_a, act_b) : ink2_pf_situ_val(g_v0, u_v0, act_a, act_b);
                const float v1 = MROWS ? ink2_moe_rows_glu(g_v1, u_v1, gsc, act_a, act_b) : ink2_pf_situ_val(g_v1, u_v1, act_a, act_b);
                epi[r * EPI_STR + c2] = bd_h2u(__halves2half2(hcg_h(v0), hcg_h(v1)));
            }
            __syncthreads();
            const uint4 *src4 = reinterpret_cast<const uint4 *>(epi);
            __half *yh = static_cast<__half *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            for (int idx = t; idx < M * U4_ROW; idx += 256) {
                const int r = idx / U4_ROW, c4 = idx - r * U4_ROW;
                if (loc_n0 + c4 * 8 < O)
                    *reinterpret_cast<uint4 *>(yh + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 8) = src4[idx];
            }
        } else {
            constexpr int EPI_STR = 136;
            float *epi = reinterpret_cast<float *>(hcm_sm);
            const float osc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                float v0 = (i < 2) ? tot_lo[i][j][e]     : hi[i - 2][j][e];
                float v1 = (i < 2) ? tot_lo[i][j][e + 1] : hi[i - 2][j][e + 1];
                if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
            }
            __syncthreads();
            float *yf = static_cast<float *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
            for (int idx = t; idx < M * 32; idx += 256) {
                const int r = idx >> 5, c4 = idx & 31;
                if (n0 + c4 * 4 + 3 < O)
                    ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 4),
                                   *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
            }
        }
    }
}
#endif

static constexpr int SM_INK2_MIXED_MT16 = 49152; /* 48 KiB (+128B static + 1024B drv = 50,304 B <= 51,200 B -> true 2 CTAs/SM) */

template<bool GLU, bool XSCALED, bool MROWS = false, int VARIANT = 0>
__global__ static void __launch_bounds__(256, 2) ink2_nvfp4_mixed_mt16_k(
        const Ink2MoETileTask *__restrict__ tasks, const int *__restrict__ cum_blk, int count,
        const int *__restrict__ d_tok, const float *__restrict__ d_xgsc,
        int I, int O, float act_a, float act_b, int col0_base, uint32_t tile_flags = 0u) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2MoETileTask item;
    __shared__ int local_block;
    if (threadIdx.x == 0) {
        int lo = 0, hi = count - 1;
        const int block = (int)blockIdx.x;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= block) lo = mid;
            else hi = mid - 1;
        }
        item = tasks[lo];
        local_block = block - cum_blk[lo];
    }
    __syncthreads();
    if (item.shape == Ink2MoEShape::Rows32) {
        ink2_nvfp4_short_mt16_tile<32, GLU, XSCALED, MROWS, VARIANT>(item, local_block, d_tok, d_xgsc, I, O, act_a, act_b, col0_base, tile_flags);
    } else if ((VARIANT == 3 || VARIANT == 4) && item.shape == Ink2MoEShape::Rows48) {
        ink2_nvfp4_short_mt16_tile<48, GLU, XSCALED, MROWS, VARIANT>(item, local_block, d_tok, d_xgsc, I, O, act_a, act_b, col0_base, tile_flags);
    } else if (item.shape == Ink2MoEShape::Single128) {
        ink2_nvfp4_main_mt16_tile<128, GLU, XSCALED, MROWS, VARIANT>(item, local_block, d_tok, d_xgsc, I, O, act_a, act_b, col0_base, tile_flags);
    } else {
        ink2_nvfp4_main_mt16_tile<64, GLU, XSCALED, MROWS, VARIANT>(item, local_block, d_tok, d_xgsc, I, O, act_a, act_b, col0_base, tile_flags);
    }
#else
    (void)tasks; (void)cum_blk; (void)count; (void)d_tok; (void)d_xgsc; (void)I; (void)O; (void)act_a; (void)act_b; (void)col0_base; (void)tile_flags;
#endif
}

template<bool GLU, bool MROWS = false, bool VARIANT = false>
__global__ static void __launch_bounds__(256, 2) ink2_q8_mixed_mt16_k(
        const Ink2MoETileTask *__restrict__ tasks, const int *__restrict__ cum_blk, int count,
        const int *__restrict__ d_tok, int I, int O, float act_a, float act_b, int col0_base) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2MoETileTask item;
    __shared__ int local_block;
    if (threadIdx.x == 0) {
        int lo = 0, hi = count - 1;
        const int block = (int)blockIdx.x;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= block) lo = mid;
            else hi = mid - 1;
        }
        item = tasks[lo];
        local_block = block - cum_blk[lo];
    }
    __syncthreads();
    if (item.shape == Ink2MoEShape::Single128) {
        ink2_q8_mt16_tile<128, GLU, MROWS, VARIANT>(item, local_block, d_tok, I, O, act_a, act_b, col0_base);
    } else {
        ink2_q8_mt16_tile<64, GLU, MROWS, VARIANT>(item, local_block, d_tok, I, O, act_a, act_b, col0_base);
    }
#else
    (void)tasks; (void)cum_blk; (void)count; (void)d_tok; (void)I; (void)O; (void)act_a; (void)act_b; (void)col0_base;
#endif
}

/* ---- X quantized to INT8 ------------------------------------------------------------------------- */

/* Block-32 symmetric INT8 activation quantizer into per-row interleaved [xq: I bytes | xs: (I/32)*4 bytes].
 * Safe for in-place execution when IS_F16 == true, I <= 3072, and dst == src (dst_row_bytes == 2 * I). */
template<bool IS_F16>
__global__ static void __launch_bounds__(256) ink2_quant_x_i8_row_k(
        void *dst, size_t dst_row_bytes, const void *src, int S, int I) {
    COLI_PDL_WAIT();
    const int grp = (int)threadIdx.x >> 3, lane8 = (int)threadIdx.x & 7;
    const int n_b32 = I >> 5;
    const bool inplace = IS_F16 && (dst == src);
    if (inplace) {
        for (int r = (int)blockIdx.x; r < S; r += (int)gridDim.x) {
            const uint2 *src2 = reinterpret_cast<const uint2 *>(static_cast<const __half *>(src) + (size_t)r * I);
            float4 v[3];
            #pragma unroll
            for (int p = 0; p < 3; p++) {
                const int b32 = p * 32 + grp;
                if (b32 < n_b32) {
                    const uint2 h = src2[b32 * 8 + lane8];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
                    v[p] = make_float4(f0.x, f0.y, f1.x, f1.y);
                } else {
                    v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            __syncthreads();
            char *row_out = static_cast<char *>(dst) + (size_t)r * dst_row_bytes;
            bd_u32 *xq4 = reinterpret_cast<bd_u32 *>(row_out);
            float  *xs  = reinterpret_cast<float *>(row_out + I);
            #pragma unroll
            for (int p = 0; p < 3; p++) {
                const int b32 = p * 32 + grp;
                if (b32 < n_b32) {
                    float amax = fmaxf(fmaxf(fabsf(v[p].x), fabsf(v[p].y)), fmaxf(fabsf(v[p].z), fabsf(v[p].w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(v[p], inv);
                }
            }
            if (r + (int)gridDim.x < S) __syncthreads();
        }
        return;
    }
    for (int r = (int)blockIdx.x; r < S; r += (int)gridDim.x) {
        char *row_out = static_cast<char *>(dst) + (size_t)r * dst_row_bytes;
        bd_u32 *xq4 = reinterpret_cast<bd_u32 *>(row_out);
        float  *xs  = reinterpret_cast<float *>(row_out + I);
        if constexpr (IS_F16) {
            const uint2 *src2 = reinterpret_cast<const uint2 *>(static_cast<const __half *>(src) + (size_t)r * I);
            for (int b0 = 0; b0 < n_b32; b0 += 32) {
                const int b32 = b0 + grp;
                if (b32 < n_b32) {
                    const uint2 h = src2[b32 * 8 + lane8];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
                    const float4 fv = make_float4(f0.x, f0.y, f1.x, f1.y);
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        } else {
            const float4 *src4 = reinterpret_cast<const float4 *>(static_cast<const float *>(src) + (size_t)r * I);
            for (int b0 = 0; b0 < n_b32; b0 += 32) {
                const int b32 = b0 + grp;
                if (b32 < n_b32) {
                    const float4 fv = src4[b32 * 8 + lane8];
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        }
    }
}

template<bool IS_F16>
__global__ static void __launch_bounds__(256) ink2_quant_x_i8_3_row_k(
        void *__restrict__ d0, void *__restrict__ d1, void *__restrict__ d2, size_t dst_row_bytes,
        const void *__restrict__ s0, const void *__restrict__ s1, const void *__restrict__ s2,
        int S, int I) {
    COLI_PDL_WAIT();
    const int k = (int)blockIdx.y;
    void *dst = (k == 0) ? d0 : ((k == 1) ? d1 : d2);
    const void *src = (k == 0) ? s0 : ((k == 1) ? s1 : s2);
    if (!dst || !src) return;
    const int grp = (int)threadIdx.x >> 3, lane8 = (int)threadIdx.x & 7;
    const int n_b32 = I >> 5;
    for (int r = (int)blockIdx.x; r < S; r += (int)gridDim.x) {
        char *row_out = static_cast<char *>(dst) + (size_t)r * dst_row_bytes;
        bd_u32 *xq4 = reinterpret_cast<bd_u32 *>(row_out);
        float  *xs  = reinterpret_cast<float *>(row_out + I);
        if constexpr (IS_F16) {
            const uint2 *src2 = reinterpret_cast<const uint2 *>(static_cast<const __half *>(src) + (size_t)r * I);
            for (int b0 = 0; b0 < n_b32; b0 += 32) {
                const int b32 = b0 + grp;
                if (b32 < n_b32) {
                    const uint2 h = src2[b32 * 8 + lane8];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
                    const float4 fv = make_float4(f0.x, f0.y, f1.x, f1.y);
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        } else {
            const float4 *src4 = reinterpret_cast<const float4 *>(static_cast<const float *>(src) + (size_t)r * I);
            for (int b0 = 0; b0 < n_b32; b0 += 32) {
                const int b32 = b0 + grp;
                if (b32 < n_b32) {
                    const float4 fv = src4[b32 * 8 + lane8];
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (lane8 == 0) xs[b32] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    xq4[b32 * 8 + lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        }
    }
}

/* ---- Q8_0 x Q8_1 on the INT8 tensor cores (IMMA) ------------------------------------------------- */

template<int BM>
struct Ink2ImmaQ8Trait {
    static constexpr int XS   = (BM == 64) ? 3 : 4;
    static constexpr int XB   = BM * 32;
    static constexpr int WB   = 128 * 32;
    static constexpr int SMEM = XS * (XB + WB) + 2 * BM * 16 + 2 * 128 * 8;
    /* BM = 64: 22,528 B (three CTAs an SM); BM = 128: 38,912 B (two); BM = 256: 59,392 B (one, at 255 registers) */
    static constexpr int MINB = (BM == 64) ? 3 : ((BM == 128) ? 2 : 1);
};

#if HCM_BODY
/* Conflict-free 32-byte/row swizzle for BK=32 int8 SMEM (0 bank conflicts on cp.async 16B & ldmatrix.m8n8.x4.b16). */
__device__ __forceinline__ unsigned ink2_swz_i8(int r, int c16) {
    return (unsigned)((r << 5) | (((c16 ^ (r >> 2)) & 1) << 4));
}

__device__ __forceinline__ void ink2_ldm_a_i8(bd_u32 (&a)[4], unsigned xb, int r0, int lane) {
    hcm_ldm4(a, xb + ink2_swz_i8(r0 + (lane & 15), lane >> 4));
}

__device__ __forceinline__ void ink2_ldm_b_i8(bd_u32 (&b)[4], unsigned wb, int c0, int lane) {
    hcm_ldm4(b, wb + ink2_swz_i8(c0 + (lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1));
}

__device__ __forceinline__ void ink2_mma_i8(int (&d)[4], const bd_u32 (&a)[4], bd_u32 b0, bd_u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/* the IMMA.16832 main loop shared by the five matrices (BM = 64/128/256), O_proj and the Q8_0 experts: sw[NJ] taken
 * out of the i loop (a quarter of the LDS and H2F), the constant shared-memory offsets kept as immediates (no spills) */
template<int BM, bool GLU>
__device__ __forceinline__ void ink2_imma_q8_mma_loop(
        float (&acc)[4][128 / (8 / (BM / 64)) / 8][4],
        unsigned char *smem,
        const char *x_base, size_t x_row_bytes, const int *d_tok, int pos_base, int m0, int M,
        const Ink2Q8MicroTile16x128 *wg, const Ink2Q8MicroTile16x128 *wu,
        int n0, int O, int kb0, int nk, int I) {
    static_assert(BM == 64 || BM == 128 || BM == 256, "IMMA Q8 BM");
    constexpr int BN = 128, WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8;
    constexpr int WM = 64, NI = 4, NX = (BM == 256) ? 2 : 1;
    constexpr int XS = Ink2ImmaQ8Trait<BM>::XS, XB = Ink2ImmaQ8Trait<BM>::XB, WB = Ink2ImmaQ8Trait<BM>::WB;
    constexpr unsigned WS_OFF  = (unsigned)(XS * XB);
    constexpr unsigned SXS_OFF = (unsigned)(XS * (XB + WB));
    constexpr unsigned SWS_OFF = SXS_OFF + (unsigned)(2 * BM * 16);
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5;
    const int g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int n_k128 = I >> 7;
    const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
    const int ni_live = live_groups < NI ? live_groups : NI;

    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(smem);
    const float4 (*sXs4)[BM]  = reinterpret_cast<const float4 (*)[BM]>(smem + SXS_OFF);
    const uint2  (*sWs2)[128] = reinterpret_cast<const uint2  (*)[128]>(smem + SWS_OFF);

    const int xr = t >> 1, xc16 = t & 1;
    const char *xq_ptr[NX];
    bool x_ok[NX];
    #pragma unroll
    for (int q = 0; q < NX; q++) {
        const int r_loc = xr + 128 * q;
        x_ok[q] = (r_loc < BM) && (r_loc < M);
        const int r_src = x_ok[q] ? ((pos_base >= 0) ? d_tok[pos_base + r_loc] : (m0 + r_loc)) : 0;
        xq_ptr[q] = x_base + (size_t)r_src * x_row_bytes + xc16 * 16;
    }

    const bool sx_ok = (t < BM) && (t < M);
    const int sx_rsrc = sx_ok ? ((pos_base >= 0) ? d_tok[pos_base + t] : (m0 + t)) : 0;
    const float *xs_ptr = reinterpret_cast<const float *>(x_base + (size_t)sx_rsrc * x_row_bytes + I);

    const int r16 = lane & 15, wc16 = lane >> 4;
    const int orow_base = GLU ? ((n0 >> 1) + (warp >> 1) * 16) : (n0 + warp * 16);
    const bool w_ok = (orow_base + r16 < O);
    const int mt_row = (orow_base < O) ? (orow_base >> 4) : 0;
    const Ink2Q8MicroTile16x128 *mt_base = GLU
        ? (((warp & 1) ? wu : wg) + (size_t)mt_row * n_k128)
        : (wg + (size_t)mt_row * n_k128);
    const bool sw_ok = (lane < 8) && (orow_base + 2 * lane < O);

    auto issue_stage = [&](int s) {
        const int st = s % XS;
        const int k_abs = kb0 + s * 32;
        const int mt_k = k_abs >> 7, b4 = (k_abs >> 5) & 3;
        if constexpr (BM == 64) {
            if (t < 128) hcm_cp16(sm0 + (unsigned)(st * XB) + ink2_swz_i8(xr, xc16), xq_ptr[0] + k_abs, x_ok[0]);
        } else {
            #pragma unroll
            for (int q = 0; q < NX; q++)
                hcm_cp16(sm0 + (unsigned)(st * XB) + ink2_swz_i8(xr + 128 * q, xc16), xq_ptr[q] + k_abs, x_ok[q]);
        }
        const int r_wsm = GLU
            ? (((warp >> 1) << 5) + ((r16 >> 3) << 4) + ((warp & 1) << 3) + (r16 & 7))
            : ((warp << 4) + r16);
        hcm_cp16(sm0 + WS_OFF + (unsigned)(st * WB) + ink2_swz_i8(r_wsm, wc16),
                 &mt_base[mt_k].quants[2 * b4 + wc16][r16], w_ok);
        if ((s & 3) == 0) {
            const int s4 = (s >> 2) & 1;
            if (BM == 256 || t < BM)
                hcm_cp16(sm0 + SXS_OFF + (unsigned)(s4 * BM * 16 + t * 16), xs_ptr + (k_abs >> 5), sx_ok);
            if (lane < 8) {
                const int rp = 2 * lane;
                const int rw_s = GLU
                    ? (((warp >> 1) << 5) + ((rp >> 3) << 4) + ((warp & 1) << 3) + (rp & 7))
                    : ((warp << 4) + rp);
                hcm_cp16(sm0 + SWS_OFF + (unsigned)(s4 * 1024 + rw_s * 8), &mt_base[mt_k].scales[rp], sw_ok);
            }
        }
    };

    #pragma unroll
    for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int s = 0; s < XS - 1; s++) {
        if (s < nk) issue_stage(s);
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
    __syncthreads();

    #pragma unroll 1
    for (int kb = 0; kb < nk; ++kb) {
        const int nx = kb + XS - 1;
        if (nx < nk) issue_stage(nx);
        asm volatile("cp.async.commit_group;\n");

        const unsigned xb = sm0 + (unsigned)((kb % XS) * XB);
        const unsigned wb = sm0 + WS_OFF + (unsigned)((kb % XS) * WB);
        const int s4 = (kb >> 2) & 1, b4 = kb & 3;

        if (ni_live == NI) {
            bd_u32 b[NJ / 2][4];
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++)
                ink2_ldm_b_i8(b[jp], wb, wc * WN + jp * 16, lane);
            #pragma unroll
            for (int i = 0; i < NI; ++i) {
                bd_u32 a[4];
                ink2_ldm_a_i8(a, xb, wr * WM + i * 16, lane);
                const float sx0 = reinterpret_cast<const float *>(&sXs4[s4][wr * WM + i * 16 + g])[b4];
                const float sx1 = reinterpret_cast<const float *>(&sXs4[s4][wr * WM + i * 16 + g + 8])[b4];
                #pragma unroll
                for (int j = 0; j < NJ; j++) {
                    int d[4] = {0, 0, 0, 0};
                    ink2_mma_i8(d, a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                    const int c_col = wc * WN + j * 8 + tig * 2;
                    const float sw0 = __half2float(reinterpret_cast<const __half *>(&sWs2[s4][c_col])[b4]);
                    const float sw1 = __half2float(reinterpret_cast<const __half *>(&sWs2[s4][c_col + 1])[b4]);
                    acc[i][j][0] = __fmaf_rn((float)d[0], __fmul_rn(sx0, sw0), acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn((float)d[1], __fmul_rn(sx0, sw1), acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn((float)d[2], __fmul_rn(sx1, sw0), acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn((float)d[3], __fmul_rn(sx1, sw1), acc[i][j][3]);
                }
            }
        } else if (ni_live > 0) {
            bd_u32 b[NJ / 2][4];
            #pragma unroll
            for (int jp = 0; jp < NJ / 2; jp++)
                ink2_ldm_b_i8(b[jp], wb, wc * WN + jp * 16, lane);
            #pragma unroll
            for (int i = 0; i < NI; ++i) if (i < ni_live) {
                bd_u32 a[4];
                ink2_ldm_a_i8(a, xb, wr * WM + i * 16, lane);
                const float sx0 = reinterpret_cast<const float *>(&sXs4[s4][wr * WM + i * 16 + g])[b4];
                const float sx1 = reinterpret_cast<const float *>(&sXs4[s4][wr * WM + i * 16 + g + 8])[b4];
                #pragma unroll
                for (int j = 0; j < NJ; j++) {
                    int d[4] = {0, 0, 0, 0};
                    ink2_mma_i8(d, a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                    const int c_col = wc * WN + j * 8 + tig * 2;
                    const float sw0 = __half2float(reinterpret_cast<const __half *>(&sWs2[s4][c_col])[b4]);
                    const float sw1 = __half2float(reinterpret_cast<const __half *>(&sWs2[s4][c_col + 1])[b4]);
                    acc[i][j][0] = __fmaf_rn((float)d[0], __fmul_rn(sx0, sw0), acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn((float)d[1], __fmul_rn(sx0, sw1), acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn((float)d[2], __fmul_rn(sx1, sw0), acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn((float)d[3], __fmul_rn(sx1, sw1), acc[i][j][3]);
                }
            }
        }

        if (kb + 1 < nk) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(XS - 2));
            __syncthreads();
        }
    }
    asm volatile("cp.async.wait_all;\n");
}

/* the Q8_0 IMMA.16832 main loop for an aligned O_proj (S, O, I and kb0 multiples of 128, nk of 4),
 * without spills: XS = 4 with wait_group 2, a volatile mma.sync, 32-bit shared-memory base addresses computed ahead,
 * sw0/sw1 out of the loop (16 LDS where l2sk_k has 40), the FMUL before the IMMA, and the next cp.async at i == 1
 * with an unconditional commit_group */
__device__ __forceinline__ uint16_t ink2_lds_u16(unsigned sm_addr) {
    uint16_t v;
    asm("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(sm_addr));
    return v;
}
__device__ __forceinline__ float ink2_lds_f32(unsigned sm_addr) {
    float v;
    asm("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(sm_addr));
    return v;
}

__device__ __forceinline__ void ink2_imma_q8_mma_loop_128(
        float (&acc)[4][4][4],
        unsigned char *smem,
        const char *x_base, size_t x_row_bytes, int m0,
        const Ink2Q8MicroTile16x128 *wg,
        int n0, int kb0, int nk, int I) {
    constexpr int BM = 128, BN = 128, WN = 32, NJ = 4, WM = 64, NI = 4;
    constexpr int XS = 4, XB = BM * 32, WB = BN * 32;
    constexpr unsigned WS_OFF  = (unsigned)(XS * XB);
    constexpr unsigned SXS_OFF = (unsigned)(XS * (XB + WB));
    constexpr unsigned SWS_OFF = SXS_OFF + (unsigned)(2 * BM * 16);
    const unsigned sm0 = (unsigned)__cvta_generic_to_shared(smem);

    const char *xq_p, *wq_p, *xs_p, *ws_p;
    unsigned x_dst, w_dst, a_ld, b_ld, sxs_ld, sws_ld;
    {
        const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5;
        const int g = lane >> 2, tig = lane & 3, wr = warp >> 2, wc = warp & 3;
        const int xr = t >> 1, xc16 = t & 1, r16 = lane & 15, wc16 = lane >> 4;
        const Ink2Q8MicroTile16x128 *mt0 = wg + (size_t)((n0 + (warp << 4)) >> 4) * (I >> 7) + (size_t)(kb0 >> 7);
        xq_p = x_base + (size_t)(m0 + xr) * x_row_bytes + (size_t)kb0 + (size_t)(xc16 << 4);
        wq_p = reinterpret_cast<const char *>(&mt0->quants[wc16][r16]);
        xs_p = x_base + (size_t)(m0 + (t < 128 ? t : 0)) * x_row_bytes + (size_t)I + (size_t)(kb0 >> 3);
        ws_p = reinterpret_cast<const char *>(&mt0->scales[2 * (lane & 7)]);
        x_dst  = sm0 + ink2_swz_i8(xr, xc16);
        w_dst  = sm0 + WS_OFF + ink2_swz_i8((warp << 4) + r16, wc16);
        a_ld   = sm0 + ink2_swz_i8(wr * WM + (lane & 15), lane >> 4);
        b_ld   = sm0 + WS_OFF + ink2_swz_i8(wc * WN + (lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1);
        sxs_ld = sm0 + SXS_OFF + (unsigned)((wr * WM + g) * 16);
        sws_ld = sm0 + SWS_OFF + (unsigned)((wc * WN + tig * 2) * 8);
    }

    #pragma unroll
    for (int i = 0; i < NI; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

    if ((int)threadIdx.x < 128)  { ink2_cp16_cg_ordered(sm0 + SXS_OFF + ((unsigned)threadIdx.x << 4), xs_p); xs_p += 16; }
    if ((threadIdx.x & 31) < 8)  {
        const unsigned w_ = threadIdx.x >> 5, l_ = threadIdx.x & 31;
        ink2_cp16_cg_ordered(sm0 + SWS_OFF + (((w_ << 4) + (l_ << 1)) << 3), ws_p);
        ws_p += 2176;
    }
    #pragma unroll
    for (int s = 0; s < 3; s++) {
        ink2_cp16_cg_ordered(x_dst + (unsigned)(s * XB), xq_p);
        ink2_cp16_cg_ordered(w_dst + (unsigned)(s * WB), wq_p);
        xq_p += 32; wq_p += 512;
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int kb = 0; kb < nk; ++kb) {
        const unsigned b4 = (unsigned)(kb & 3), s4 = (unsigned)((kb >> 2) & 1);
        const unsigned ab = a_ld + b4 * (unsigned)XB, bb = b_ld + b4 * (unsigned)WB;
        const unsigned sxb = sxs_ld + s4 * 2048u + (b4 << 2), swb = sws_ld + s4 * 1024u + (b4 << 1);

        bd_u32 b[2][4];
        #pragma unroll
        for (int jp = 0; jp < 2; jp++) hcm_ldm4(b[jp], bb + (unsigned)(jp * 512));

        float sw0[4], sw1[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint16_t h0 = ink2_lds_u16(swb + (unsigned)(j * 64));
            const uint16_t h1 = ink2_lds_u16(swb + (unsigned)(j * 64 + 8));
            sw0[j] = __half2float(*reinterpret_cast<const __half *>(&h0));
            sw1[j] = __half2float(*reinterpret_cast<const __half *>(&h1));
        }

        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            bd_u32 a[4];
            hcm_ldm4(a, ab + (unsigned)(i * 512));
            const float sx0 = ink2_lds_f32(sxb + (unsigned)(i * 256));
            const float sx1 = ink2_lds_f32(sxb + (unsigned)(i * 256 + 128));
            #pragma unroll
            for (int j = 0; j < NJ; j++) {
                int d[4] = {0, 0, 0, 0};
                const float f00 = __fmul_rn(sx0, sw0[j]), f01 = __fmul_rn(sx0, sw1[j]);
                const float f10 = __fmul_rn(sx1, sw0[j]), f11 = __fmul_rn(sx1, sw1[j]);
                ink2_mma_i8(d, a, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
                acc[i][j][0] = __fmaf_rn((float)d[0], f00, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn((float)d[1], f01, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn((float)d[2], f10, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn((float)d[3], f11, acc[i][j][3]);
            }
            if (i == 1) {
                if (kb + 3 < nk) {
                    const unsigned nx_st = (b4 + 3u) & 3u;
                    ink2_cp16_cg_ordered(x_dst + nx_st * (unsigned)XB, xq_p);
                    ink2_cp16_cg_ordered(w_dst + nx_st * (unsigned)WB, wq_p);
                    xq_p += 32; wq_p += (nx_st == 3u) ? 640 : 512;
                    if (nx_st == 0u) {
                        const unsigned s4_nx = s4 ^ 1u;
                        if ((int)threadIdx.x < 128) {
                            ink2_cp16_cg_ordered(sm0 + SXS_OFF + s4_nx * 2048u + ((unsigned)threadIdx.x << 4), xs_p);
                            xs_p += 16;
                        }
                        if ((threadIdx.x & 31) < 8) {
                            const unsigned w_ = threadIdx.x >> 5, l_ = threadIdx.x & 31;
                            ink2_cp16_cg_ordered(sm0 + SWS_OFF + s4_nx * 1024u + (((w_ << 4) + (l_ << 1)) << 3), ws_p);
                            ws_p += 2176;
                        }
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
        }
        if (kb + 1 < nk) {
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            __syncthreads();
        }
    }
    ink2_cp_wait_all_ordered();
}

template<int BM, bool GLU, bool MROWS = false, int VARIANT = 0>
__device__ __forceinline__ void ink2_q8_imma_tile(
        const Ink2MoETileTask &s_t, int s_rem, const int *d_tok,
        int I, int O, float act_a, float act_b, int col0_base = 0) {
    static_assert(BM == 64 || BM == 128, "Q8 IMMA tile rows");
    constexpr int BN = 128, WR = BM / 64, WC = 8 / WR, WN = BN / WC, NJ = WN / 8;
    constexpr int WM = 64, NI = 4;
    extern __shared__ __align__(128) unsigned char hcm_sm[];
    const int t = (int)threadIdx.x, lane = t & 31, warp = t >> 5;
    if constexpr (BM == 128 || (MROWS && VARIANT >= 2)) {
        float acc[NI][NJ][4];
        {
            const int by0 = s_rem / (int)s_t.gx, bx0 = s_rem - by0 * (int)s_t.gx;
            const int m0_ = by0 * BM, M_ = (int)s_t.S - m0_ < BM ? (int)s_t.S - m0_ : BM;
            const int n0_ = (int)s_t.col0 + col0_base + bx0 * 128;
            const int pos_b = (s_t.pos0 >= 0) ? (s_t.pos0 + m0_) : -1;
            const int nk_ = (I < (int)s_t.kc ? I : (int)s_t.kc) / 32;
            ink2_imma_q8_mma_loop<BM, GLU>(
                acc, hcm_sm, static_cast<const char *>(s_t.x_in), (size_t)I * 2u,
                d_tok, pos_b, m0_, M_,
                static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wg),
                static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wu),
                n0_, O, 0, nk_, I);
        }
        asm volatile("" ::: "memory");
        __syncthreads();
        const int g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
        const int by = s_rem / (int)s_t.gx, bx = s_rem - by * (int)s_t.gx;
        const int m0 = by * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
        const int loc_n0 = bx * (GLU ? 64 : 128);
        const int n0 = (int)s_t.col0 + col0_base + bx * 128;
        const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
        const int ni_live = live_groups < NI ? live_groups : NI;
        if constexpr (GLU) {
            float *epi_f = reinterpret_cast<float *>(hcm_sm);
            const float gsc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                const int r = wr * WM + i * 16 + g + (e < 2 ? 0 : 8);
                const int c = wc * (WN >> 1) + (j >> 1) * 8 + tig * 2;
                const float v0 = MROWS ? ink2_moe_rows_glu(acc[i][j][e],     acc[i][j + 1][e],     gsc, act_a, act_b)
                                          : ink2_pf_situ_val(acc[i][j][e],      acc[i][j + 1][e],     act_a, act_b);
                const float v1 = MROWS ? ink2_moe_rows_glu(acc[i][j][e + 1], acc[i][j + 1][e + 1], gsc, act_a, act_b)
                                          : ink2_pf_situ_val(acc[i][j][e + 1],  acc[i][j + 1][e + 1], act_a, act_b);
                *reinterpret_cast<float2 *>(epi_f + r * 64 + c) = make_float2(v0, v1);
            }
            __syncthreads();
            char *y_base = static_cast<char *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const size_t y_row_b = (size_t)ystr * 2u;
            const int grp = t >> 3, lane8 = t & 7;
            for (int blk = grp; blk < M * 2; blk += 32) {
                const int r = blk >> 1, b_sub = blk & 1;
                const int col = loc_n0 + b_sub * 32;
                if (col < O) {
                    const float4 fv = *reinterpret_cast<const float4 *>(epi_f + r * 64 + b_sub * 32 + lane8 * 4);
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    char *rptr = y_base + (size_t)(m0 + r) * y_row_b;
                    if (lane8 == 0) reinterpret_cast<float *>(rptr + ystr)[col >> 5] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    reinterpret_cast<bd_u32 *>(rptr + col)[lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        } else {
            constexpr int EPI_STR = 136;
            float *epi = reinterpret_cast<float *>(hcm_sm);
            float *yf = static_cast<float *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const float osc = s_t.xgsc;
            #pragma unroll
            for (int ph = 0; ph < WR; ph++) {
                const int row_base = ph * 64;
                const int m_ph = M > row_base ? (M - row_base < 64 ? M - row_base : 64) : 0;
                if (m_ph <= 0) break;
                if (wr == ph) {
                    #pragma unroll
                    for (int i = 0; i < NI; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                        const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                        float v0 = acc[i][j][e], v1 = acc[i][j][e + 1];
                        if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                        *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
                    }
                }
                __syncthreads();
                const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
                for (int idx = t; idx < m_ph * 32; idx += 256) {
                    const int r = idx >> 5, c4 = idx & 31;
                    if (n0 + c4 * 4 + 3 < O)
                        ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + row_base + r) * ystr + loc_n0 + c4 * 4),
                                       *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
                }
                if (WR > 1 && ph == 0) __syncthreads();
            }
        }
        return;
    }
    const int g = lane >> 2, tig = lane & 3, wr = warp / WC, wc = warp % WC;
    const int by = s_rem / (int)s_t.gx, bx = s_rem - by * (int)s_t.gx;
    const int m0 = by * BM, M = (int)s_t.S - m0 < BM ? (int)s_t.S - m0 : BM;
    const int loc_n0 = bx * (GLU ? 64 : 128);
    const int n0 = (int)s_t.col0 + col0_base + bx * 128;
    const int pos_base = (s_t.pos0 >= 0) ? (s_t.pos0 + m0) : -1;
    const int live_groups = M > wr * WM ? (M - wr * WM + 15) / 16 : 0;
    const int ni_live = live_groups < NI ? live_groups : NI;
    const Ink2Q8MicroTile16x128 *wg = static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wg);
    const Ink2Q8MicroTile16x128 *wu = static_cast<const Ink2Q8MicroTile16x128 *>(s_t.wu);
    const char *x_base = static_cast<const char *>(s_t.x_in);
    const size_t x_row_bytes = (size_t)I * 2u; /* 4,608 B for Gate/Up (I=2304), 2,304 B for Down (I=1152) */

    float *tot_sm = reinterpret_cast<float *>(hcm_sm + 24576); /* [24576..40960) <= 49152 */
    float tot_lo[2][NJ][4];

    const int ns_eff = (int)s_t.ns;
    for (int z = 0; z < ns_eff; z++) {
        const int kb0 = z * (int)s_t.kc;
        const int nk = (I - kb0 < (int)s_t.kc ? I - kb0 : (int)s_t.kc) / 32;
        float acc[NI][NJ][4];
        ink2_imma_q8_mma_loop<BM, GLU>(acc, hcm_sm, x_base, x_row_bytes, d_tok, pos_base, m0, M,
                                       wg, wu, n0, O, kb0, nk, I);
        if (z == 0) {
            #pragma unroll
            for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                tot_lo[i][j][e] = acc[i][j][e];
            #pragma unroll
            for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                tot_sm[((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t] = acc[i][j][e];
        } else {
            #pragma unroll
            for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
                tot_lo[i][j][e] = __fadd_rn(tot_lo[i][j][e], acc[i][j][e]);
            #pragma unroll
            for (int i = 2; i < 4; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++) {
                const int slot = ((i - 2) * (NJ * 4) + j * 4 + e) * 256 + t;
                tot_sm[slot] = __fadd_rn(tot_sm[slot], acc[i][j][e]);
            }
        }
        if (z + 1 < ns_eff) __syncthreads();
    }

    if constexpr (BM == 64) {
        float hi[2][NJ][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e++)
            hi[i][j][e] = tot_sm[(i * (NJ * 4) + j * 4 + e) * 256 + t];
        __syncthreads();
        if constexpr (GLU) {
            float *epi_f = reinterpret_cast<float *>(hcm_sm); /* 64 * 64 * 4 = 16,384 B <= 49,152 B */
            const float gsc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j += 2) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8);
                const int c = wc * (WN >> 1) + (j >> 1) * 8 + tig * 2;
                const float g_v0 = (i < 2) ? tot_lo[i][j][e]         : hi[i - 2][j][e];
                const float u_v0 = (i < 2) ? tot_lo[i][j + 1][e]     : hi[i - 2][j + 1][e];
                const float g_v1 = (i < 2) ? tot_lo[i][j][e + 1]     : hi[i - 2][j][e + 1];
                const float u_v1 = (i < 2) ? tot_lo[i][j + 1][e + 1] : hi[i - 2][j + 1][e + 1];
                const float v0 = MROWS ? ink2_moe_rows_glu(g_v0, u_v0, gsc, act_a, act_b) : ink2_pf_situ_val(g_v0, u_v0, act_a, act_b);
                const float v1 = MROWS ? ink2_moe_rows_glu(g_v1, u_v1, gsc, act_a, act_b) : ink2_pf_situ_val(g_v1, u_v1, act_a, act_b);
                *reinterpret_cast<float2 *>(epi_f + r * 64 + c) = make_float2(v0, v1);
            }
            __syncthreads();
            char *y_base = static_cast<char *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const size_t y_row_b = (size_t)ystr * 2u;
            const int grp = t >> 3, lane8 = t & 7;
            for (int blk = grp; blk < M * 2; blk += 32) {
                const int r = blk >> 1, b_sub = blk & 1;
                const int col = loc_n0 + b_sub * 32;
                if (col < O) {
                    const float4 fv = *reinterpret_cast<const float4 *>(epi_f + r * 64 + b_sub * 32 + lane8 * 4);
                    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    char *rptr = y_base + (size_t)(m0 + r) * y_row_b;
                    if (lane8 == 0) reinterpret_cast<float *>(rptr + ystr)[col >> 5] = amax * (1.f / 127.f);
                    const float inv = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
                    reinterpret_cast<bd_u32 *>(rptr + col)[lane8] = ink2_f4_s8x4(fv, inv);
                }
            }
        } else {
            constexpr int EPI_STR = 136;
            float *epi = reinterpret_cast<float *>(hcm_sm); /* 64 * 136 * 4 = 34,816 B <= 49,152 B */
            const float osc = s_t.xgsc;
            #pragma unroll
            for (int i = 0; i < 4; i++) if (i < ni_live) for (int j = 0; j < NJ; j++) for (int e = 0; e < 4; e += 2) {
                const int r = i * 16 + g + (e < 2 ? 0 : 8), c = wc * WN + j * 8 + tig * 2;
                float v0 = (i < 2) ? tot_lo[i][j][e]     : hi[i - 2][j][e];
                float v1 = (i < 2) ? tot_lo[i][j][e + 1] : hi[i - 2][j][e + 1];
                if constexpr (MROWS) { if (osc != 0.f) { v0 *= osc; v1 *= osc; } }
                *reinterpret_cast<float2 *>(epi + r * EPI_STR + c) = make_float2(v0, v1);
            }
            __syncthreads();
            float *yf = static_cast<float *>(s_t.y_out);
            const int ystr = (int)s_t.ystride;
            const bool y_str = (VARIANT != 0) && (s_t.pad1_[0] != 0);
            for (int idx = t; idx < M * 32; idx += 256) {
                const int r = idx >> 5, c4 = idx & 31;
                if (n0 + c4 * 4 + 3 < O)
                    ink2_st_u4_opt(reinterpret_cast<uint4 *>(yf + (size_t)(m0 + r) * ystr + loc_n0 + c4 * 4),
                                   *reinterpret_cast<const uint4 *>(epi + r * EPI_STR + c4 * 4), y_str);
            }
        }
    }
}
#endif

template<bool GLU, bool MROWS = false, int VARIANT = 0>
__global__ static void __launch_bounds__(256, 2) ink2_q8_imma_k(
        const Ink2MoETileTask *__restrict__ tasks, const int *__restrict__ cum_blk, int count,
        const int *__restrict__ d_tok, int I, int O, float act_a, float act_b, int col0_base) {
    COLI_PDL_WAIT();
#if HCM_BODY
    __shared__ Ink2MoETileTask item;
    __shared__ int local_block;
    if (threadIdx.x == 0) {
        int lo = 0, hi = count - 1;
        const int block = (int)blockIdx.x;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cum_blk[mid] <= block) lo = mid;
            else hi = mid - 1;
        }
        item = tasks[lo];
        local_block = block - cum_blk[lo];
    }
    __syncthreads();
    if (item.shape == Ink2MoEShape::Single128) {
        ink2_q8_imma_tile<128, GLU, MROWS, VARIANT>(item, local_block, d_tok, I, O, act_a, act_b, col0_base);
    } else {
        ink2_q8_imma_tile<64, GLU, MROWS, VARIANT>(item, local_block, d_tok, I, O, act_a, act_b, col0_base);
    }
#else
    (void)tasks; (void)cum_blk; (void)count; (void)d_tok; (void)I; (void)O; (void)act_a; (void)act_b; (void)col0_base;
#endif
}
#endif
