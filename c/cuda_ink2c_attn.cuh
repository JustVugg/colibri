/* cuda_ink2c_attn.cuh -- Inkling-2's attention (relative positions, GQA-3, a sink), included by cuda_inkc.cuh
 * after the projections: the prompt's kernels (several tokens a warp, then one pass on the tensor cores), a
 * decode row's kernels (split over the positions and joined, or a single tile), and their launchers.
 * cc_relattn_impl picks the kernel; Inkling's cc_relattn, in cuda_inkc.cuh, calls it. */

/* ---- the prompt's attention ---------------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template <int MT, typename KT = float>
__global__ static void __launch_bounds__(32 * MT, MT == 16 ? 2 : 3)
ccg_ink2_relattn_pf_k(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
                 float *__restrict__ o, const float *__restrict__ kvs, const float *__restrict__ r,
                 const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate, CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int NT = 32 * MT;
    constexpr int K_PAD = (MT == 16) ? 146 : (MT == 8) ? 138 : 134;   /* (4 * K_PAD) % 32 == 8: 0 bank conflicts */
    constexpr int REL_PAD = 144;
    constexpr int PF_N = (4 * (128 + MT - 1) + NT - 1) / NT;
    union Stage {
        float sK[2][16][K_PAD];
        float sRelp[16][REL_PAD];
        float sV[2][16][128];
    };
    __shared__ __align__(16) float sQ[MT][3][128];
    __shared__ __align__(16) float sR[MT][3][16];
    __shared__ float sML[MT][6];
    __shared__ __align__(16) Stage stg;

    const int qt = (int)(gridDim.x - 1u - blockIdx.x);
    const int kvh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int s_first = qt * MT;
    const int s_last = min(p.S - 1, s_first + MT - 1);
    const int s = s_first + wp;
    const bool valid_w = s < p.S;

    for (int e = tid; e < MT * 3 * 32; e += NT) {
        const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
        if (tok < p.S) {
            reinterpret_cast<float4 *>(sQ[m_][g])[d4] =
                *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
        }
    }
    for (int e = tid; e < MT * 3 * 16; e += NT) {
        const int m_ = e / 48, rem = e - m_ * 48, g = rem >> 4, j = rem & 15, tok = s_first + m_;
        if (tok < p.S) sR[m_][g][j] = r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g) * 16 + j];
    }
    if (ln < 3) {
        sML[wp][ln]     = (valid_w && p.has_sink) ? tau[p.sink_off + s * p.H + (3 * kvh + ln)] : -3.0e38f;
        sML[wp][3 + ln] = (valid_w && p.has_sink) ? 1.f : 0.f;
    }
    __syncthreads();

    const int qpos_first = p.pos_base + s_first, qpos_last = p.pos_base + s_last;
    const int t0_first = p.window > 0 ? max(0, qpos_first - p.window + 1) : 0;
    const int t0_last = p.window > 0 ? max(0, qpos_last - p.window + 1) : 0;
    const int n_first = qpos_first - t0_first + 1, n_last = qpos_last - t0_last + 1;

    const int qpos_w = p.pos_base + s;
    const int t0_w = p.window > 0 ? max(0, qpos_w - p.window + 1) : 0;
    const int n_w = valid_w ? (qpos_w - t0_w + 1) : 0;
    const int k_off = valid_w ? (t0_w - t0_first) : 0;

    float4 acc[3];
    acc[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    acc[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    acc[2] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int b0 = 0; b0 < n_last; b0 += 128) {
        const int t_min = t0_first + b0;
        const int t_max = min(t0_last + b0 + 127, qpos_last);
        const int n_keys = t_max - t_min + 1;
        const int n_k4 = 4 * n_keys;
        const bool active_w = valid_w && b0 < n_w;
        const int cnt_w = active_w ? min(128, n_w - b0) : 0;

        float a[3][4];
#pragma unroll
        for (int g = 0; g < 3; g++) a[g][0] = a[g][1] = a[g][2] = a[g][3] = 0.f;

        {
            const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
            const float *ks_h = kvs + p.ks_off + (long)kvh * 128;
            /* Stage K slab 0 (d0 = 0..15) */
            for (int e = tid; e < n_k4; e += NT) {
                const int k_idx = e >> 2, d4 = e & 3, t = t_min + k_idx;
                const float4 v = t < p.pos_base ? ccg_ld_kv4(kc_h + (long)(t % p.cap) * 128 + 4 * d4)
                                                : ccg_ld_kv4(ks_h + (long)(t - p.pos_base) * p.kv_row + 4 * d4);
                stg.sK[0][4 * d4 + 0][k_idx] = v.x; stg.sK[0][4 * d4 + 1][k_idx] = v.y;
                stg.sK[0][4 * d4 + 2][k_idx] = v.z; stg.sK[0][4 * d4 + 3][k_idx] = v.w;
            }
            __syncthreads();

            /* QK dot over d0 = 0, 16, ..., 112 with register-prefetched next K slab */
            for (int s_d = 0; s_d < 8; s_d++) {
                const int cur = s_d & 1, d0 = s_d * 16;
                float4 pf[PF_N];
                if (s_d < 7) {
                    const int d_nxt = d0 + 16;
#pragma unroll
                    for (int it = 0; it < PF_N; it++) {
                        const int e = tid + it * NT;
                        if (e < n_k4) {
                            const int k_idx = e >> 2, d4 = e & 3, t = t_min + k_idx;
                            pf[it] = t < p.pos_base ? ccg_ld_kv4(kc_h + (long)(t % p.cap) * 128 + d_nxt + 4 * d4)
                                                    : ccg_ld_kv4(ks_h + (long)(t - p.pos_base) * p.kv_row + d_nxt + 4 * d4);
                        }
                    }
                }
                if (active_w) {
                    const int kl = k_off + ln;
#pragma unroll
                    for (int d = 0; d < 16; d++) {
                        const float q0 = sQ[wp][0][d0 + d], q1 = sQ[wp][1][d0 + d], q2 = sQ[wp][2][d0 + d];
                        const float k0 = stg.sK[cur][d][kl];
                        const float k1 = stg.sK[cur][d][kl + 32];
                        const float k2 = stg.sK[cur][d][kl + 64];
                        const float k3 = stg.sK[cur][d][kl + 96];
                        a[0][0] += q0 * k0; a[0][1] += q0 * k1; a[0][2] += q0 * k2; a[0][3] += q0 * k3;
                        a[1][0] += q1 * k0; a[1][1] += q1 * k1; a[1][2] += q1 * k2; a[1][3] += q1 * k3;
                        a[2][0] += q2 * k0; a[2][1] += q2 * k1; a[2][2] += q2 * k2; a[2][3] += q2 * k3;
                    }
                }
                if (s_d < 7) {
                    const int nxt = cur ^ 1;
#pragma unroll
                    for (int it = 0; it < PF_N; it++) {
                        const int e = tid + it * NT;
                        if (e < n_k4) {
                            const int k_idx = e >> 2, d4 = e & 3;
                            stg.sK[nxt][4 * d4 + 0][k_idx] = pf[it].x; stg.sK[nxt][4 * d4 + 1][k_idx] = pf[it].y;
                            stg.sK[nxt][4 * d4 + 2][k_idx] = pf[it].z; stg.sK[nxt][4 * d4 + 3][k_idx] = pf[it].w;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();   /* done reading sK before union is reused by sRelp or sV */

        /* Relative position bias (skipped when every key in this tile has dist >= ext) */
        const float ts_w = active_w ? tau[p.tau_off + s] : 1.f;
        const int d_min = max(0, n_first - b0 - 128);
        const int d_max = (n_last - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1;
            const int tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int jk = ln + 32 * c;
                    if (jk < cnt_w) {
                        const int dist = (n_w - 1) - b0 - jk;
                        float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                        if (dist < p.ext) {
                            const int ru = dist - d_min;
#pragma unroll
                            for (int j = 0; j < 16; j++) {
                                const float rv = stg.sRelp[j][ru];
                                b0_ += sR[wp][0][j] * rv;
                                b1_ += sR[wp][1][j] * rv;
                                b2_ += sR[wp][2][j] * rv;
                            }
                        }
                        a[0][c] = ts_w * (a[0][c] * p.scale + b0_);
                        a[1][c] = ts_w * (a[1][c] * p.scale + b1_);
                        a[2][c] = ts_w * (a[2][c] * p.scale + b2_);
                    } else {
                        a[0][c] = a[1][c] = a[2][c] = -3.0e38f;
                    }
                }
            }
            __syncthreads();   /* done reading sRelp before union is reused by sV */
        } else if (active_w) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int jk = ln + 32 * c;
                if (jk < cnt_w) {
                    a[0][c] = ts_w * __fmaf_rn(a[0][c], p.scale, 0.f);
                    a[1][c] = ts_w * __fmaf_rn(a[1][c], p.scale, 0.f);
                    a[2][c] = ts_w * __fmaf_rn(a[2][c], p.scale, 0.f);
                } else {
                    a[0][c] = a[1][c] = a[2][c] = -3.0e38f;
                }
            }
        }

        /* Exact 128-element online softmax purely in warp registers (off = 64, 32, 16, 8, 4, 2, 1) */
        if (active_w) {
#pragma unroll
            for (int g = 0; g < 3; g++) {
                float mx = fmaxf(fmaxf(a[g][0], a[g][2]), fmaxf(a[g][1], a[g][3]));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
                mx = __shfl_sync(0xffffffffu, mx, 0);
                const float mg = sML[wp][g];
                const float mn = fmaxf(mg, mx);
                a[g][0] = (ln      < cnt_w) ? expf(a[g][0] - mn) : 0.f;
                a[g][1] = (ln + 32 < cnt_w) ? expf(a[g][1] - mn) : 0.f;
                a[g][2] = (ln + 64 < cnt_w) ? expf(a[g][2] - mn) : 0.f;
                a[g][3] = (ln + 96 < cnt_w) ? expf(a[g][3] - mn) : 0.f;
                float sm = (a[g][0] + a[g][2]) + (a[g][1] + a[g][3]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
                sm = __shfl_sync(0xffffffffu, sm, 0);
                const float corr = expf(mg - mn);
                if (ln == 0) {
                    sML[wp][g] = mn;
                    sML[wp][3 + g] = sML[wp][3 + g] * corr + sm;
                }
                acc[g].x *= corr; acc[g].y *= corr; acc[g].z *= corr; acc[g].w *= corr;
            }
        }

        /* Double-buffered cp.async.cg PV accumulation in exact j = 0..cnt_w-1 order */
        {
            const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
            const float *vs_h = kvs + p.vs_off + (long)kvh * 128;
            const int n_slabs = (n_keys + 15) >> 4;
            auto issue_v = [&](int buf, int u0) {
                for (int e = tid; e < 512; e += NT) {
                    const int u = e >> 5, d4 = e & 31;
                    const bool ok = (u0 + u) < n_keys;
                    const int t = t_min + (ok ? (u0 + u) : 0);
                    const bool from_ring = (t < p.pos_base);
                    const KT *sr = ok && from_ring ? (vc_h + (long)(t % p.cap) * 128 + 4 * d4) : vc;
                    const float *sn = ok && !from_ring ? (vs_h + (long)(t - p.pos_base) * p.kv_row + 4 * d4) : vs_h;
                    ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sV[buf][u])[d4], sr, sn, from_ring, ok);
                }
                ink2_cp_commit();
            };
            issue_v(0, 0);
            ink2_cp_wait<0>();
            __syncthreads();
            for (int sl = 0; sl < n_slabs; sl++) {
                const int cur = sl & 1, u0 = sl * 16, nv = min(16, n_keys - u0);
                if (sl + 1 < n_slabs) issue_v(cur ^ 1, u0 + 16);
                if (active_w) {
                    const int u_lo = max(0, k_off - u0);
                    const int u_hi = min(nv, k_off + cnt_w - u0);
                    for (int u = u_lo; u < u_hi; u++) {
                        const int j = (u0 + u) - k_off;
                        const int sln = j & 31, seg = j >> 5;
                        const float e0 = seg == 0 ? a[0][0] : seg == 1 ? a[0][1] : seg == 2 ? a[0][2] : a[0][3];
                        const float e1 = seg == 0 ? a[1][0] : seg == 1 ? a[1][1] : seg == 2 ? a[1][2] : a[1][3];
                        const float e2 = seg == 0 ? a[2][0] : seg == 1 ? a[2][1] : seg == 2 ? a[2][2] : a[2][3];
                        const float w0 = __shfl_sync(0xffffffffu, e0, sln);
                        const float w1 = __shfl_sync(0xffffffffu, e1, sln);
                        const float w2 = __shfl_sync(0xffffffffu, e2, sln);
                        const float4 v = reinterpret_cast<const float4 *>(stg.sV[cur][u])[ln];
                        acc[0].x += w0 * v.x; acc[0].y += w0 * v.y; acc[0].z += w0 * v.z; acc[0].w += w0 * v.w;
                        acc[1].x += w1 * v.x; acc[1].y += w1 * v.y; acc[1].z += w1 * v.z; acc[1].w += w1 * v.w;
                        acc[2].x += w2 * v.x; acc[2].y += w2 * v.y; acc[2].z += w2 * v.z; acc[2].w += w2 * v.w;
                    }
                }
                if (sl + 1 < n_slabs) {
                    ink2_cp_wait<0>();
                    __syncthreads();
                }
            }
        }
        __syncthreads();   /* done reading sV before next b0 tile writes sK */
    }

    if (valid_w) {
#pragma unroll
        for (int g = 0; g < 3; g++) {
            const float lg = sML[wp][3 + g];
            const float inv = lg > 0.f ? 1.f / lg : 0.f;
            const long oidx = p.o_off + (long)s * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
            float4 out = make_float4(acc[g].x * inv, acc[g].y * inv, acc[g].z * inv, acc[g].w * inv);
            if (gate) {
                const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                out.x = out.x * cc_sig(gv.x); out.y = out.y * cc_sig(gv.y);
                out.z = out.z * cc_sig(gv.z); out.w = out.w * cc_sig(gv.w);
            }
            *reinterpret_cast<float4 *>(o + oidx) = out;
        }
    }
}

/* The prompt's attention with several tokens a warp, bit-identical, for sm_89:
 *   - ccg_relattn_pf_glob_long_k: MT = 36, NT = 384 (12 warps of MW = 3, one block an SM, 168 registers, no spills,
 *     96,160 B of dynamic shared memory; at S = 1024 its 232 CTAs are exactly four waves on 58 SMs). sK[2][8][129]
 *     keeps cp.async free of bank conflicts; redux.sync.max.s32; V's first slab comes by cp.async during the 36x3
 *     expf() of the softmax when d_min >= ext.
 *   - ccg_relattn_pf_glob_k<LPT_GRID>: MT = 16, NT = 256 (8 warps of MW = 2, two blocks an SM, 128 registers, no
 *     spills, 48,768 B of shared memory): an LPT grid when pb == 0, the K/V heads shared through L2 when pb > 0,
 *     sR[16][3][16] kept in shared memory, redux.sync.max.s32, V's first slab during the softmax.
 *   - ccg_relattn_pf_slid_k<MT,NT,MINB,SK,SP,LPT>: the sliding layers, MT = 16 (two blocks an SM, 49,024 B) for
 *     S > 200 and MT = 8 (three blocks an SM, 168 registers, no spills, 32,864 B) for 64 < S <= 200: sR, sBlk, sWp
 *     and sPtr kept in shared memory, a power-of-2 cap_mask, conflict-free STS.128 into sP, fast paths for both_full
 *     and full16, V's first slab during the softmax. */
struct CcRelAttnGlobalLongSmem {
    static constexpr int NW = 12, MW = 3, MT = 36, NT = 384;
    static constexpr int SP4_STRIDE = 2 * NW + 1;   /* 25: (25*4)%32 == 4 -> 0 bank conflicts */
    static constexpr int SP1_STRIDE = NW + 1;       /* 13 -> 0 bank conflicts */
    union Stage {
        float4 sK[2][8][129];                       /* 33,024 B (129*4=516=4 mod 32 -> 0 cp.async conflicts for d4=e&7) */
        float  sRelp[16][166];                      /* 10,624 B (fits 128 + 35 + 1 = 164 <= 166) */
        struct {
            float4 sV[2][32][32];                   /* 32,768 B (4 slabs instead of 8) */
            float4 sP4[16][SP4_STRIDE];             /* 6,400 B */
            float  sP1[16][SP1_STRIDE];             /* 832 B */
        } pv;                                       /* 40,000 B */
    };
    float4 sQ[MT][3][32];                           /* 55,296 B */
    float  sML[MT][6];                              /* 864 B */
    Stage  stg;                                     /* 40,000 B -> total 96,160 B (+1,024 drv <= 102,400 B) */
};

template<bool RING_NEW = false, typename KT = float>
__global__ static void __launch_bounds__(384, 1)
ccg_relattn_pf_glob_long_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                          float *__restrict__ o, const float *ks, const float *vs, const float *__restrict__ r,
                          const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate,
                          CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int MW = 3, MT = 36, NT = 384;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    CcRelAttnGlobalLongSmem &sm = *reinterpret_cast<CcRelAttnGlobalLongSmem *>(sm_raw);
    auto &sQ = sm.sQ; auto &sML = sm.sML; auto &stg = sm.stg;

    const int qt = (int)(gridDim.x - 1u - blockIdx.x);
    const int kvh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int s_first = qt * MT;
    const int s_last = min(p.S - 1, s_first + MT - 1);
    const int sb = s_first + MW * wp;

    for (int e = tid; e < MT * 3 * 32; e += NT) {
        const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
        if (tok < p.S)
            sQ[m_][g][d4] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
    }
    if (ln < 12) {
        const int m = ln >> 2, g = ln & 3;
        if (g < 3) {
            const int tok = sb + m;
            const bool vld = tok < p.S;
            sML[MW * wp + m][g]     = (vld && p.has_sink) ? tau[p.sink_off + tok * p.H + (3 * kvh + g)] : -3.0e38f;
            sML[MW * wp + m][3 + g] = (vld && p.has_sink) ? 1.f : 0.f;
        }
    }
    __syncthreads();

    const int n_first = p.pos_base + s_first + 1, n_last = p.pos_base + s_last + 1;
    bool valid[3]; int n_w[3]; float ts[3];
#pragma unroll
    for (int m = 0; m < 3; m++) {
        const int tok = sb + m;
        valid[m] = tok < p.S;
        n_w[m]   = valid[m] ? (p.pos_base + tok + 1) : 0;
        ts[m]    = valid[m] ? tau[p.tau_off + tok] : 1.f;
    }

    float4 acc[3][3];
#pragma unroll
    for (int m = 0; m < 3; m++)
#pragma unroll
        for (int g = 0; g < 3; g++) acc[m][g] = make_float4(0.f, 0.f, 0.f, 0.f);

    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const float *ks_h = RING_NEW ? (ks + p.k_off + (long)kvh * p.cap * 128) : (ks + p.ks_off + (long)kvh * 128);
    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *vs_h = RING_NEW ? (vs + p.v_off + (long)kvh * p.cap * 128) : (vs + p.vs_off + (long)kvh * 128);
    const bool same_kv = RING_NEW && (sizeof(KT) == 4) && ((const void *)ks == (const void *)kc) && ((const void *)vs == (const void *)vc);
    const int cap_mask = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;

    for (int b0 = 0; b0 < n_last; b0 += 128) {
        const int n_keys = min(128, n_last - b0);
        const int r_min = cap_mask >= 0 ? (b0 & cap_mask) : (b0 % p.cap);
        const bool fast_lin = same_kv ? (r_min + n_keys <= p.cap)
                                      : ((b0 + n_keys <= p.pos_base) && (r_min + n_keys <= p.cap));
        const bool any_act = (valid[0] && b0 < n_w[0]) || (valid[1] && b0 < n_w[1]) || (valid[2] && b0 < n_w[2]);
        const bool all_full = valid[2] && (b0 + 128 <= n_w[0]);

        float a[3][3][4];
#pragma unroll
        for (int m = 0; m < 3; m++)
#pragma unroll
            for (int g = 0; g < 3; g++) a[m][g][0] = a[m][g][1] = a[m][g][2] = a[m][g][3] = 0.f;

        auto issue_k8 = [&](int buf, int d0) {
            for (int e = tid; e < 1024; e += NT) {
                const int k_idx = e >> 3, d4 = e & 7;
                const bool ok = k_idx < n_keys;
                bool from_ring = true;
                const KT *sr = kc;
                const float *sn = ks_h;
                if (ok) {
                    if (fast_lin) sr = kc_h + (long)(r_min + k_idx) * 128 + d0 + 4 * d4;
                    else {
                        const int t = b0 + k_idx;
                        const int rmod = cap_mask >= 0 ? (t & cap_mask) : (t % p.cap);
                        if (t < p.pos_base) sr = kc_h + (long)rmod * 128 + d0 + 4 * d4;
                        else {
                            from_ring = false;
                            if constexpr (RING_NEW) sn = ks_h + (long)rmod * 128 + d0 + 4 * d4;
                            else sn = ks_h + (long)(t - p.pos_base) * p.kv_row + d0 + 4 * d4;
                        }
                    }
                }
                ccg_stage_kv4(&stg.sK[buf][d4][k_idx], sr, sn, from_ring, ok);
            }
            ink2_cp_commit();
        };
        issue_k8(0, 0); ink2_cp_wait<0>(); __syncthreads();

        for (int s_d = 0; s_d < 4; s_d++) {
            const int cur = s_d & 1, d4_base = s_d * 8;
            if (s_d < 3) issue_k8(cur ^ 1, (s_d + 1) * 32);
            if (any_act) {
                float4 kc0 = stg.sK[cur][0][ln],      kc1 = stg.sK[cur][0][ln + 32],
                       kc2 = stg.sK[cur][0][ln + 64], kc3 = stg.sK[cur][0][ln + 96];
                float4 q0 = sQ[3 * wp][0][d4_base], q1 = sQ[3 * wp][1][d4_base], q2 = sQ[3 * wp][2][d4_base];
#define CCG_QK_M(m_, qa_, qb_, qc_, k0_, k1_, k2_, k3_) do { \
    a[m_][0][0] += qa_.x * k0_.x; a[m_][0][1] += qa_.x * k1_.x; a[m_][0][2] += qa_.x * k2_.x; a[m_][0][3] += qa_.x * k3_.x; \
    a[m_][1][0] += qb_.x * k0_.x; a[m_][1][1] += qb_.x * k1_.x; a[m_][1][2] += qb_.x * k2_.x; a[m_][1][3] += qb_.x * k3_.x; \
    a[m_][2][0] += qc_.x * k0_.x; a[m_][2][1] += qc_.x * k1_.x; a[m_][2][2] += qc_.x * k2_.x; a[m_][2][3] += qc_.x * k3_.x; \
    a[m_][0][0] += qa_.y * k0_.y; a[m_][0][1] += qa_.y * k1_.y; a[m_][0][2] += qa_.y * k2_.y; a[m_][0][3] += qa_.y * k3_.y; \
    a[m_][1][0] += qb_.y * k0_.y; a[m_][1][1] += qb_.y * k1_.y; a[m_][1][2] += qb_.y * k2_.y; a[m_][1][3] += qb_.y * k3_.y; \
    a[m_][2][0] += qc_.y * k0_.y; a[m_][2][1] += qc_.y * k1_.y; a[m_][2][2] += qc_.y * k2_.y; a[m_][2][3] += qc_.y * k3_.y; \
    a[m_][0][0] += qa_.z * k0_.z; a[m_][0][1] += qa_.z * k1_.z; a[m_][0][2] += qa_.z * k2_.z; a[m_][0][3] += qa_.z * k3_.z; \
    a[m_][1][0] += qb_.z * k0_.z; a[m_][1][1] += qb_.z * k1_.z; a[m_][1][2] += qb_.z * k2_.z; a[m_][1][3] += qb_.z * k3_.z; \
    a[m_][2][0] += qc_.z * k0_.z; a[m_][2][1] += qc_.z * k1_.z; a[m_][2][2] += qc_.z * k2_.z; a[m_][2][3] += qc_.z * k3_.z; \
    a[m_][0][0] += qa_.w * k0_.w; a[m_][0][1] += qa_.w * k1_.w; a[m_][0][2] += qa_.w * k2_.w; a[m_][0][3] += qa_.w * k3_.w; \
    a[m_][1][0] += qb_.w * k0_.w; a[m_][1][1] += qb_.w * k1_.w; a[m_][1][2] += qb_.w * k2_.w; a[m_][1][3] += qb_.w * k3_.w; \
    a[m_][2][0] += qc_.w * k0_.w; a[m_][2][1] += qc_.w * k1_.w; a[m_][2][2] += qc_.w * k2_.w; a[m_][2][3] += qc_.w * k3_.w; \
} while (0)
#pragma unroll
                for (int d4 = 0; d4 < 8; d4++) {
                    float4 qn0 = sQ[3 * wp + 1][0][d4_base + d4], qn1 = sQ[3 * wp + 1][1][d4_base + d4], qn2 = sQ[3 * wp + 1][2][d4_base + d4];
                    CCG_QK_M(0, q0, q1, q2, kc0, kc1, kc2, kc3);
                    q0 = sQ[3 * wp + 2][0][d4_base + d4]; q1 = sQ[3 * wp + 2][1][d4_base + d4]; q2 = sQ[3 * wp + 2][2][d4_base + d4];
                    CCG_QK_M(1, qn0, qn1, qn2, kc0, kc1, kc2, kc3);
                    float4 kn0, kn1, kn2, kn3;
                    if (d4 < 7) {
                        kn0 = stg.sK[cur][d4 + 1][ln];      kn1 = stg.sK[cur][d4 + 1][ln + 32];
                        kn2 = stg.sK[cur][d4 + 1][ln + 64]; kn3 = stg.sK[cur][d4 + 1][ln + 96];
                        qn0 = sQ[3 * wp][0][d4_base + d4 + 1]; qn1 = sQ[3 * wp][1][d4_base + d4 + 1]; qn2 = sQ[3 * wp][2][d4_base + d4 + 1];
                    }
                    CCG_QK_M(2, q0, q1, q2, kc0, kc1, kc2, kc3);
                    if (d4 < 7) { kc0 = kn0; kc1 = kn1; kc2 = kn2; kc3 = kn3; q0 = qn0; q1 = qn1; q2 = qn2; }
                }
            }
            if (s_d < 3) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        __syncthreads();

        const int d_min = max(0, n_first - b0 - 128), d_max = (n_last - 1) - b0;
        const int n_slabs = (n_keys + 31) >> 5;
        auto issue_v32 = [&](int buf, int u0) {
            for (int e = tid; e < 1024; e += NT) {
                const int u = e >> 5, d4 = e & 31;
                const bool ok = (u0 + u) < n_keys;
                bool from_ring = true;
                const KT *sr = vc;
                const float *sn = vs_h;
                if (ok) {
                    const int k_idx = u0 + u;
                    if (fast_lin) sr = vc_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                    else {
                        const int t = b0 + k_idx;
                        const int rmod = cap_mask >= 0 ? (t & cap_mask) : (t % p.cap);
                        if (t < p.pos_base) sr = vc_h + (long)rmod * 128 + 4 * d4;
                        else {
                            from_ring = false;
                            if constexpr (RING_NEW) sn = vs_h + (long)rmod * 128 + 4 * d4;
                            else sn = vs_h + (long)(t - p.pos_base) * p.kv_row + 4 * d4;
                        }
                    }
                }
                ccg_stage_kv4(&stg.pv.sV[buf][u][d4], sr, sn, from_ring, ok);
            }
            ink2_cp_commit();
        };
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 3; m++) {
                if (valid[m] && b0 < n_w[m]) {
                    const int cnt = min(128, n_w[m] - b0);
                    const float *r0 = r + p.r_off + (long)(sb + m) * p.r_row + (long)(3 * kvh) * 16;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (jk < cnt) {
                            const int dist = (n_w[m] - 1) - b0 - jk;
                            float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                            if (dist < p.ext) {
                                const int ru = dist - d_min;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    const float rv = stg.sRelp[j][ru];
                                    b0_ += __ldg(r0 + j) * rv; b1_ += __ldg(r0 + 16 + j) * rv; b2_ += __ldg(r0 + 32 + j) * rv;
                                }
                            }
                            a[m][0][c] = ts[m] * (a[m][0][c] * p.scale + b0_);
                            a[m][1][c] = ts[m] * (a[m][1][c] * p.scale + b1_);
                            a[m][2][c] = ts[m] * (a[m][2][c] * p.scale + b2_);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
            __syncthreads();
        } else {
            /* V's first slab comes by cp.async during the scaling and the 36x3 expf() of the softmax (stg is free by now) */
            issue_v32(0, 0);
            if (all_full) {
#pragma unroll
                for (int m = 0; m < 3; m++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        a[m][0][c] = ts[m] * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                        a[m][1][c] = ts[m] * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                        a[m][2][c] = ts[m] * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                    }
            } else {
#pragma unroll
                for (int m = 0; m < 3; m++) {
                    if (valid[m] && b0 < n_w[m]) {
                        const int cnt = min(128, n_w[m] - b0);
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            if (ln + 32 * c < cnt) {
                                a[m][0][c] = ts[m] * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                                a[m][1][c] = ts[m] * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                                a[m][2][c] = ts[m] * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                            } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < 3; m++) {
            if (valid[m] && b0 < n_w[m]) {
                const int cnt = all_full ? 128 : min(128, n_w[m] - b0), row = 3 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[m][g][0], a[m][g][2]), fmaxf(a[m][g][1], a[m][g][3])));
                    const float mg = sML[row][g], mn = fmaxf(mg, mx);
                    if (all_full) {
                        a[m][g][0] = expf(a[m][g][0] - mn); a[m][g][1] = expf(a[m][g][1] - mn);
                        a[m][g][2] = expf(a[m][g][2] - mn); a[m][g][3] = expf(a[m][g][3] - mn);
                    } else {
                        a[m][g][0] = (ln      < cnt) ? expf(a[m][g][0] - mn) : 0.f;
                        a[m][g][1] = (ln + 32 < cnt) ? expf(a[m][g][1] - mn) : 0.f;
                        a[m][g][2] = (ln + 64 < cnt) ? expf(a[m][g][2] - mn) : 0.f;
                        a[m][g][3] = (ln + 96 < cnt) ? expf(a[m][g][3] - mn) : 0.f;
                    }
                    float smv = (a[m][g][0] + a[m][g][2]) + (a[m][g][1] + a[m][g][3]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) smv += __shfl_down_sync(0xffffffffu, smv, off);
                    smv = __shfl_sync(0xffffffffu, smv, 0);
                    const float corr = expf(mg - mn);
                    __syncwarp();
                    if (ln == 0) { sML[row][g] = mn; sML[row][3 + g] = sML[row][3 + g] * corr + smv; }
                    acc[m][g].x *= corr; acc[m][g].y *= corr; acc[m][g].z *= corr; acc[m][g].w *= corr;
                }
            }
        }
        if (d_min < p.ext) issue_v32(0, 0);
        ink2_cp_wait<0>(); __syncthreads();

        for (int sl = 0; sl < n_slabs; sl++) {
            const int cur = sl & 1, u0 = sl * 32, nv = min(32, n_keys - u0);
            if (sl + 1 < n_slabs) issue_v32(cur ^ 1, u0 + 32);
            if (any_act) {
#pragma unroll
                for (int sub16 = 0; sub16 < 2; sub16++) {
                    const int u_off = sub16 * 16;
                    if (u_off >= nv) break;
                    const int nsub = min(16, nv - u_off);
                    if ((ln >> 4) == sub16) {
                        const int u = ln & 15;
                        auto pk = [&](int m, int g) {
                            return sl == 0 ? a[m][g][0] : sl == 1 ? a[m][g][1] : sl == 2 ? a[m][g][2] : a[m][g][3];
                        };
                        stg.pv.sP4[u][2 * wp + 0] = make_float4(pk(0, 0), pk(0, 1), pk(0, 2), pk(1, 0));
                        stg.pv.sP4[u][2 * wp + 1] = make_float4(pk(1, 1), pk(1, 2), pk(2, 0), pk(2, 1));
                        stg.pv.sP1[u][wp]         = pk(2, 2);
                    }
                    __syncwarp();
                    if (all_full) {
                        float4 vc_ = stg.pv.sV[cur][u_off][ln];
                        float4 p0c = stg.pv.sP4[0][2 * wp + 0], p1c = stg.pv.sP4[0][2 * wp + 1];
                        float  p2c = stg.pv.sP1[0][wp];
#pragma unroll
                        for (int u = 0; u < 16; u++) {
                            float4 vn_, p0n, p1n; float p2n;
                            if (u < 15) {
                                vn_ = stg.pv.sV[cur][u_off + u + 1][ln];
                                p0n = stg.pv.sP4[u + 1][2 * wp + 0];
                                p1n = stg.pv.sP4[u + 1][2 * wp + 1];
                                p2n = stg.pv.sP1[u + 1][wp];
                            }
#define CCG_PV6_AX(ax_) do { \
    acc[0][0].ax_ += p0c.x * vc_.ax_; acc[0][1].ax_ += p0c.y * vc_.ax_; acc[0][2].ax_ += p0c.z * vc_.ax_; \
    acc[1][0].ax_ += p0c.w * vc_.ax_; acc[1][1].ax_ += p1c.x * vc_.ax_; acc[1][2].ax_ += p1c.y * vc_.ax_; \
    acc[2][0].ax_ += p1c.z * vc_.ax_; acc[2][1].ax_ += p1c.w * vc_.ax_; acc[2][2].ax_ += p2c   * vc_.ax_; \
} while (0)
                            CCG_PV6_AX(x); CCG_PV6_AX(y); CCG_PV6_AX(z); CCG_PV6_AX(w);
#undef CCG_PV6_AX
                            if (u < 15) { vc_ = vn_; p0c = p0n; p1c = p1n; p2c = p2n; }
                        }
                    } else {
                        for (int u = 0; u < nsub; u++) {
                            const float4 v = stg.pv.sV[cur][u_off + u][ln];
                            const float4 p0 = stg.pv.sP4[u][2 * wp + 0], p1 = stg.pv.sP4[u][2 * wp + 1];
                            const float  p2 = stg.pv.sP1[u][wp];
                            const int kg = b0 + u0 + u_off + u;
                            if (valid[0] && kg < n_w[0]) {
                                acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                                acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                                acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                            }
                            if (valid[1] && kg < n_w[1]) {
                                acc[1][0].x += p0.w * v.x; acc[1][0].y += p0.w * v.y; acc[1][0].z += p0.w * v.z; acc[1][0].w += p0.w * v.w;
                                acc[1][1].x += p1.x * v.x; acc[1][1].y += p1.x * v.y; acc[1][1].z += p1.x * v.z; acc[1][1].w += p1.x * v.w;
                                acc[1][2].x += p1.y * v.x; acc[1][2].y += p1.y * v.y; acc[1][2].z += p1.y * v.z; acc[1][2].w += p1.y * v.w;
                            }
                            if (valid[2] && kg < n_w[2]) {
                                acc[2][0].x += p1.z * v.x; acc[2][0].y += p1.z * v.y; acc[2][0].z += p1.z * v.z; acc[2][0].w += p1.z * v.w;
                                acc[2][1].x += p1.w * v.x; acc[2][1].y += p1.w * v.y; acc[2][1].z += p1.w * v.z; acc[2][1].w += p1.w * v.w;
                                acc[2][2].x += p2   * v.x; acc[2][2].y += p2   * v.y; acc[2][2].z += p2   * v.z; acc[2][2].w += p2   * v.w;
                            }
                        }
                    }
                    if (sub16 == 0) __syncwarp();
                }
            }
            if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 3; m++) {
        if (valid[m]) {
            const int row = 3 * wp + m, s_tok = sb + m;
#pragma unroll
            for (int g = 0; g < 3; g++) {
                const float inv = sML[row][3 + g] > 0.f ? 1.f / sML[row][3 + g] : 0.f;
                const long oidx = p.o_off + (long)s_tok * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
                float4 out = make_float4(acc[m][g].x * inv, acc[m][g].y * inv, acc[m][g].z * inv, acc[m][g].w * inv);
                if (gate) {
                    const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                    out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
                }
                *reinterpret_cast<float4 *>(o + oidx) = out;
            }
        }
    }
}

template<bool LPT_GRID, bool RING_NEW = false, typename KT = float>
__global__ static void __launch_bounds__(256, 2)
ccg_relattn_pf_glob_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                          float *__restrict__ o, const float *ks, const float *vs, const float *__restrict__ r,
                          const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate,
                          CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int MT = 16, NT = 256;
    union Stage {
        float4 sK[2][4][130];
        float  sRelp[16][146];
        struct {
            float4 sV[2][16][32];
            float4 sP[16][17];
        } pv;
    };
    __shared__ __align__(16) float4 sQ[MT][3][32];
    __shared__ float sR[MT][3][16];
    __shared__ float sML[MT][6];
    __shared__ int sBlk[6];              /* [0]=n_first [1]=n_last [2]=cap_mask [3]=same_kv [4]=kvh [5]=s_first */
    __shared__ int sWpI[8][2];           /* [0]=n_w0 [1]=n_w1 */
    __shared__ float sWpF[8][2];         /* [0]=ts0 [1]=ts1 */
    __shared__ const KT *sPtrC[2];       /* [0]=kc_h [1]=vc_h */
    __shared__ const float *sPtrS[2];    /* [0]=ks_h [1]=vs_h */
    __shared__ __align__(16) Stage stg;

    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    {
        const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
        const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
        const int s_first = qt * MT, s_last = min(p.S - 1, s_first + MT - 1);
        const int s0 = s_first + 2 * wp, s1 = s0 + 1;
        const bool v0 = s0 < p.S, v1 = s1 < p.S;

#pragma unroll
        for (int it = 0; it < 6; it++) {
            const int e = tid + it * NT;
            const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
            if (tok < p.S)
                sQ[m_][g][d4] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
        }
#pragma unroll
        for (int it = 0; it < 3; it++) {
            const int e = tid + it * NT;
            const int m_ = e / 48, rem = e - m_ * 48, g_ = rem >> 4, j_ = rem & 15, tok = s_first + m_;
            sR[m_][g_][j_] = (tok < p.S) ? r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g_) * 16 + j_] : 0.f;
        }
        if (ln < 6) {
            const int m = ln >= 3 ? 1 : 0, g = ln >= 3 ? (ln - 3) : ln;
            const int tok = m ? s1 : s0;
            const bool vld = m ? v1 : v0;
            sML[2 * wp + m][g]     = (vld && p.has_sink) ? tau[p.sink_off + tok * p.H + (3 * kvh + g)] : -3.0e38f;
            sML[2 * wp + m][3 + g] = (vld && p.has_sink) ? 1.f : 0.f;
        }
        if (tid == 0) {
            sBlk[0] = p.pos_base + s_first + 1;
            sBlk[1] = p.pos_base + s_last + 1;
            sBlk[2] = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
            sBlk[3] = (RING_NEW && (sizeof(KT) == 4) && ((const void *)ks == (const void *)kc) && ((const void *)vs == (const void *)vc)) ? 1 : 0;
            sBlk[4] = kvh;
            sBlk[5] = s_first;
            sPtrC[0] = kc + p.k_off + (long)kvh * p.cap * 128;
            sPtrS[0] = RING_NEW ? (ks + p.k_off + (long)kvh * p.cap * 128) : (ks + p.ks_off + (long)kvh * 128);
            sPtrC[1] = vc + p.v_off + (long)kvh * p.cap * 128;
            sPtrS[1] = RING_NEW ? (vs + p.v_off + (long)kvh * p.cap * 128) : (vs + p.vs_off + (long)kvh * 128);
        }
        if (ln == 0) {
            sWpI[wp][0] = v0 ? (p.pos_base + s0 + 1) : 0;
            sWpI[wp][1] = v1 ? (p.pos_base + s1 + 1) : 0;
            sWpF[wp][0] = v0 ? tau[p.tau_off + s0] : 1.f;
            sWpF[wp][1] = v1 ? tau[p.tau_off + s1] : 1.f;
        }
        __syncthreads();
    }

    float4 acc[2][3];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int g = 0; g < 3; g++) acc[m][g] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int b0 = 0; b0 < sBlk[1]; b0 += 128) {
        const int n_keys = min(128, sBlk[1] - b0);
        const int cap_mask = sBlk[2];
        const int r_min = cap_mask >= 0 ? (b0 & cap_mask) : (b0 % p.cap);
        const bool fast_lin = sBlk[3] ? (r_min + n_keys <= p.cap)
                                      : ((b0 + n_keys <= p.pos_base) && (r_min + n_keys <= p.cap));
        const bool act0 = b0 < sWpI[wp][0], act1 = b0 < sWpI[wp][1];
        const bool any_act = act0 || act1;
        const bool both_full = act0 && act1 && (b0 + 128 <= sWpI[wp][0]);

        float a[2][3][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int g = 0; g < 3; g++) a[m][g][0] = a[m][g][1] = a[m][g][2] = a[m][g][3] = 0.f;

        #define CCG_V4A_ISSUE_K(BUF_, D0_) do { \
            const KT *kc_h_ = sPtrC[0]; const float *ks_h_ = sPtrS[0]; \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 2; it_++) { \
                const int e_ = tid + it_ * NT, k_idx_ = e_ >> 2, d4_ = e_ & 3; \
                const bool ok_ = k_idx_ < n_keys; \
                bool fr_ = true; \
                const KT *sr_ = kc; \
                const float *sn_ = ks_h_; \
                if (ok_) { \
                    if (fast_lin) sr_ = kc_h_ + (long)(r_min + k_idx_) * 128 + (D0_) + 4 * d4_; \
                    else { \
                        const int t_ = b0 + k_idx_; \
                        const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                        if (t_ < p.pos_base) sr_ = kc_h_ + (long)rmod_ * 128 + (D0_) + 4 * d4_; \
                        else { \
                            fr_ = false; \
                            if constexpr (RING_NEW) sn_ = ks_h_ + (long)rmod_ * 128 + (D0_) + 4 * d4_; \
                            else sn_ = ks_h_ + (long)(t_ - p.pos_base) * p.kv_row + (D0_) + 4 * d4_; \
                        } \
                    } \
                } \
                ccg_stage_kv4(&stg.sK[BUF_][d4_][k_idx_], sr_, sn_, fr_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)
        CCG_V4A_ISSUE_K(0, 0); ink2_cp_wait<0>(); __syncthreads();

#pragma unroll 1
        for (int s_d = 0; s_d < 8; s_d++) {
            const int cur = s_d & 1, d4_base = s_d * 4;
            if (s_d < 7) CCG_V4A_ISSUE_K(cur ^ 1, (s_d + 1) * 16);
            if (any_act) {
                float4 kc0 = stg.sK[cur][0][ln],      kc1 = stg.sK[cur][0][ln + 32],
                       kc2 = stg.sK[cur][0][ln + 64], kc3 = stg.sK[cur][0][ln + 96];
                float4 q00 = sQ[2 * wp][0][d4_base], q01 = sQ[2 * wp][1][d4_base], q02 = sQ[2 * wp][2][d4_base];
#pragma unroll
                for (int d4 = 0; d4 < 4; d4++) {
                    float4 q10 = sQ[2 * wp + 1][0][d4_base + d4], q11 = sQ[2 * wp + 1][1][d4_base + d4], q12 = sQ[2 * wp + 1][2][d4_base + d4];
                    CCG_QK_M(0, q00, q01, q02, kc0, kc1, kc2, kc3);
                    float4 kn0, kn1, kn2, kn3, qn0, qn1, qn2;
                    if (d4 < 3) {
                        kn0 = stg.sK[cur][d4 + 1][ln];      kn1 = stg.sK[cur][d4 + 1][ln + 32];
                        kn2 = stg.sK[cur][d4 + 1][ln + 64]; kn3 = stg.sK[cur][d4 + 1][ln + 96];
                        qn0 = sQ[2 * wp][0][d4_base + d4 + 1]; qn1 = sQ[2 * wp][1][d4_base + d4 + 1]; qn2 = sQ[2 * wp][2][d4_base + d4 + 1];
                    }
                    CCG_QK_M(1, q10, q11, q12, kc0, kc1, kc2, kc3);
                    if (d4 < 3) { kc0 = kn0; kc1 = kn1; kc2 = kn2; kc3 = kn3; q00 = qn0; q01 = qn1; q02 = qn2; }
                }
            }
            if (s_d < 7) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        #undef CCG_V4A_ISSUE_K
        __syncthreads();

        const int d_min = max(0, sBlk[0] - b0 - 128), d_max = (sBlk[1] - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = sWpI[wp][m];
                    const float ts_w = sWpF[wp][m];
                    const int cnt = min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (jk < cnt) {
                            const int dist = (nw - 1) - b0 - jk;
                            float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                            if (dist < p.ext) {
                                const int ru = dist - d_min;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    const float rv = stg.sRelp[j][ru];
                                    b0_ += sR[row][0][j] * rv; b1_ += sR[row][1][j] * rv; b2_ += sR[row][2][j] * rv;
                                }
                            }
                            a[m][0][c] = ts_w * (a[m][0][c] * p.scale + b0_);
                            a[m][1][c] = ts_w * (a[m][1][c] * p.scale + b1_);
                            a[m][2][c] = ts_w * (a[m][2][c] * p.scale + b2_);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
            __syncthreads();
        } else if (both_full) {
            const float ts0 = sWpF[wp][0], ts1 = sWpF[wp][1];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                a[0][0][c] = ts0 * __fmaf_rn(a[0][0][c], p.scale, 0.f);
                a[0][1][c] = ts0 * __fmaf_rn(a[0][1][c], p.scale, 0.f);
                a[0][2][c] = ts0 * __fmaf_rn(a[0][2][c], p.scale, 0.f);
                a[1][0][c] = ts1 * __fmaf_rn(a[1][0][c], p.scale, 0.f);
                a[1][1][c] = ts1 * __fmaf_rn(a[1][1][c], p.scale, 0.f);
                a[1][2][c] = ts1 * __fmaf_rn(a[1][2][c], p.scale, 0.f);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int cnt = min(128, sWpI[wp][m] - b0);
                    const float ts_w = sWpF[wp][m];
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (ln + 32 * c < cnt) {
                            a[m][0][c] = ts_w * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                            a[m][1][c] = ts_w * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                            a[m][2][c] = ts_w * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
        }

        const int n_slabs = (n_keys + 15) >> 4;
        #define CCG_V4A_ISSUE_V(BUF_, U0_) do { \
            const KT *vc_h_ = sPtrC[1]; const float *vs_h_ = sPtrS[1]; \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 2; it_++) { \
                const int e_ = tid + it_ * NT, u_ = e_ >> 5, d4_ = e_ & 31; \
                const bool ok_ = ((U0_) + u_) < n_keys; \
                bool fr_ = true; \
                const KT *sr_ = vc; \
                const float *sn_ = vs_h_; \
                if (ok_) { \
                    const int k_idx_ = (U0_) + u_; \
                    if (fast_lin) sr_ = vc_h_ + (long)(r_min + k_idx_) * 128 + 4 * d4_; \
                    else { \
                        const int t_ = b0 + k_idx_; \
                        const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                        if (t_ < p.pos_base) sr_ = vc_h_ + (long)rmod_ * 128 + 4 * d4_; \
                        else { \
                            fr_ = false; \
                            if constexpr (RING_NEW) sn_ = vs_h_ + (long)rmod_ * 128 + 4 * d4_; \
                            else sn_ = vs_h_ + (long)(t_ - p.pos_base) * p.kv_row + 4 * d4_; \
                        } \
                    } \
                } \
                ccg_stage_kv4(&stg.pv.sV[BUF_][u_][d4_], sr_, sn_, fr_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)
        /* V's first slab comes by cp.async during the softmax (sK and sRelp are already synced) */
        CCG_V4A_ISSUE_V(0, 0);

#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 0 ? act0 : act1) {
                const int cnt = both_full ? 128 : min(128, sWpI[wp][m] - b0), row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[m][g][0], a[m][g][2]), fmaxf(a[m][g][1], a[m][g][3])));
                    const float mg = sML[row][g], mn = fmaxf(mg, mx);
                    if (both_full) {
                        a[m][g][0] = expf(a[m][g][0] - mn); a[m][g][1] = expf(a[m][g][1] - mn);
                        a[m][g][2] = expf(a[m][g][2] - mn); a[m][g][3] = expf(a[m][g][3] - mn);
                    } else {
                        a[m][g][0] = (ln      < cnt) ? expf(a[m][g][0] - mn) : 0.f;
                        a[m][g][1] = (ln + 32 < cnt) ? expf(a[m][g][1] - mn) : 0.f;
                        a[m][g][2] = (ln + 64 < cnt) ? expf(a[m][g][2] - mn) : 0.f;
                        a[m][g][3] = (ln + 96 < cnt) ? expf(a[m][g][3] - mn) : 0.f;
                    }
                    float smv = (a[m][g][0] + a[m][g][2]) + (a[m][g][1] + a[m][g][3]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) smv += __shfl_down_sync(0xffffffffu, smv, off);
                    smv = __shfl_sync(0xffffffffu, smv, 0);
                    const float corr = expf(mg - mn);
                    __syncwarp();
                    if (ln == 0) { sML[row][g] = mn; sML[row][3 + g] = sML[row][3 + g] * corr + smv; }
                    acc[m][g].x *= corr; acc[m][g].y *= corr; acc[m][g].z *= corr; acc[m][g].w *= corr;
                }
            }
        }
        ink2_cp_wait<0>(); __syncthreads();

#pragma unroll 1
        for (int sl = 0; sl < n_slabs; sl++) {
            const int cur = sl & 1, u0 = sl * 16, nv = min(16, n_keys - u0);
            if (sl + 1 < n_slabs) CCG_V4A_ISSUE_V(cur ^ 1, u0 + 16);
            if (any_act) {
                const int seg = sl >> 1, sub16 = sl & 1;
                if ((ln >> 4) == sub16) {
                    const int u = ln & 15;
                    #define CCG_V4A_PICK(M_, G_) (seg == 0 ? a[M_][G_][0] : seg == 1 ? a[M_][G_][1] : seg == 2 ? a[M_][G_][2] : a[M_][G_][3])
                    stg.pv.sP[u][2 * wp]     = make_float4(CCG_V4A_PICK(0, 0), CCG_V4A_PICK(0, 1), CCG_V4A_PICK(0, 2), CCG_V4A_PICK(1, 0));
                    stg.pv.sP[u][2 * wp + 1] = make_float4(CCG_V4A_PICK(1, 1), CCG_V4A_PICK(1, 2), 0.f, 0.f);
                    #undef CCG_V4A_PICK
                }
                __syncwarp();
                if (both_full) {
                    float4 vc_ = stg.pv.sV[cur][0][ln];
                    float4 p0c = stg.pv.sP[0][2 * wp], p1c = stg.pv.sP[0][2 * wp + 1];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        float4 vn_, p0n, p1n;
                        if (u < 15) {
                            vn_ = stg.pv.sV[cur][u + 1][ln];
                            p0n = stg.pv.sP[u + 1][2 * wp]; p1n = stg.pv.sP[u + 1][2 * wp + 1];
                        }
                        acc[0][0].x += p0c.x * vc_.x; acc[0][1].x += p0c.y * vc_.x; acc[0][2].x += p0c.z * vc_.x;
                        acc[1][0].x += p0c.w * vc_.x; acc[1][1].x += p1c.x * vc_.x; acc[1][2].x += p1c.y * vc_.x;
                        acc[0][0].y += p0c.x * vc_.y; acc[0][1].y += p0c.y * vc_.y; acc[0][2].y += p0c.z * vc_.y;
                        acc[1][0].y += p0c.w * vc_.y; acc[1][1].y += p1c.x * vc_.y; acc[1][2].y += p1c.y * vc_.y;
                        acc[0][0].z += p0c.x * vc_.z; acc[0][1].z += p0c.y * vc_.z; acc[0][2].z += p0c.z * vc_.z;
                        acc[1][0].z += p0c.w * vc_.z; acc[1][1].z += p1c.x * vc_.z; acc[1][2].z += p1c.y * vc_.z;
                        acc[0][0].w += p0c.x * vc_.w; acc[0][1].w += p0c.y * vc_.w; acc[0][2].w += p0c.z * vc_.w;
                        acc[1][0].w += p0c.w * vc_.w; acc[1][1].w += p1c.x * vc_.w; acc[1][2].w += p1c.y * vc_.w;
                        if (u < 15) { vc_ = vn_; p0c = p0n; p1c = p1n; }
                    }
                } else {
                    for (int u = 0; u < nv; u++) {
                        const float4 v = stg.pv.sV[cur][u][ln];
                        const float4 p0 = stg.pv.sP[u][2 * wp], p1 = stg.pv.sP[u][2 * wp + 1];
                        if (act0 && b0 + u0 + u < sWpI[wp][0]) {
                            acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                            acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                            acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                        }
                        if (act1 && b0 + u0 + u < sWpI[wp][1]) {
                            acc[1][0].x += p0.w * v.x; acc[1][0].y += p0.w * v.y; acc[1][0].z += p0.w * v.z; acc[1][0].w += p0.w * v.w;
                            acc[1][1].x += p1.x * v.x; acc[1][1].y += p1.x * v.y; acc[1][1].z += p1.x * v.z; acc[1][1].w += p1.x * v.w;
                            acc[1][2].x += p1.y * v.x; acc[1][2].y += p1.y * v.y; acc[1][2].z += p1.y * v.z; acc[1][2].w += p1.y * v.w;
                        }
                    }
                }
            }
            if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        #undef CCG_V4A_ISSUE_V
        __syncthreads();
    }

    {
        const int kvh = sBlk[4], s_base = sBlk[5] + 2 * wp;
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const int s_tok = s_base + m;
            if (s_tok < p.S) {
                const int row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    const float inv = sML[row][3 + g] > 0.f ? 1.f / sML[row][3 + g] : 0.f;
                    const long oidx = p.o_off + (long)s_tok * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
                    float4 out = make_float4(acc[m][g].x * inv, acc[m][g].y * inv, acc[m][g].z * inv, acc[m][g].w * inv);
                    if (gate) {
                        const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                        out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
                    }
                    *reinterpret_cast<float4 *>(o + oidx) = out;
                }
            }
        }
    }
}

template<int MT_T, int NT_T, int MINB_T, int SK_STRIDE, int SP_COL, bool LPT_GRID, bool RING_NEW = false, typename KT = float>
__global__ static void __launch_bounds__(NT_T, MINB_T)
ccg_relattn_pf_slid_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                         float *__restrict__ o, const float *ks, const float *vs, const float *__restrict__ r,
                         const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate,
                         CcRelAttn p) {
    COLI_PDL_WAIT();
    union Stage {
        float4 sK[2][4][SK_STRIDE];
        float  sRelp[16][SK_STRIDE];
        struct {
            float4 sV[2][16][32];
            float4 sP[16][SP_COL];
        } pv;
    };
    __shared__ __align__(16) float4 sQ[MT_T][3][32];
    __shared__ float sR[MT_T][3][16];
    __shared__ float sML[MT_T][6];
    __shared__ int sBlk[6];              /* [0]=qpl [1]=t0f [2]=t0l [3]=nf [4]=nl [5]=cap_mask */
    __shared__ int sWpI[NT_T / 32][4];   /* [0]=n_w0 [1]=n_w1 [2]=ko0 [3]=ko1 */
    __shared__ float sWpF[NT_T / 32][2]; /* [0]=ts0 [1]=ts1 */
    __shared__ const KT *sPtrC[2];       /* [0]=kc_h [1]=vc_h */
    __shared__ const float *sPtrS[2];    /* [0]=ks_h [1]=vs_h */
    __shared__ __align__(16) Stage stg;

    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    {
        const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
        const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
        const int s_first = qt * MT_T, s_last = min(p.S - 1, s_first + MT_T - 1);
        const int s0 = s_first + 2 * wp, s1 = s0 + 1;
        const bool v0 = s0 < p.S, v1 = s1 < p.S;

#pragma unroll
        for (int it = 0; it < (MT_T * 96) / NT_T; it++) {
            const int e = tid + it * NT_T;
            const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
            if (tok < p.S)
                sQ[m_][g][d4] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
        }
#pragma unroll
        for (int it = 0; it < (MT_T * 48) / NT_T; it++) {
            const int e = tid + it * NT_T;
            const int m_ = e / 48, rem = e - m_ * 48, g_ = rem >> 4, j_ = rem & 15, tok = s_first + m_;
            sR[m_][g_][j_] = (tok < p.S) ? r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g_) * 16 + j_] : 0.f;
        }
        if (ln < 6) {
            const int m = ln >= 3 ? 1 : 0, g = ln >= 3 ? (ln - 3) : ln;
            const int tok = m ? s1 : s0;
            const bool vld = m ? v1 : v0;
            sML[2 * wp + m][g]     = (vld && p.has_sink) ? tau[p.sink_off + tok * p.H + (3 * kvh + g)] : -3.0e38f;
            sML[2 * wp + m][3 + g] = (vld && p.has_sink) ? 1.f : 0.f;
        }
        if (tid == 0) {
            const int qpf = p.pos_base + s_first, qpl = p.pos_base + s_last;
            const int t0f = p.window > 0 ? max(0, qpf - p.window + 1) : 0;
            const int t0l = p.window > 0 ? max(0, qpl - p.window + 1) : 0;
            sBlk[0] = qpl; sBlk[1] = t0f; sBlk[2] = t0l;
            sBlk[3] = qpf - t0f + 1; sBlk[4] = qpl - t0l + 1;
            sBlk[5] = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
            sPtrC[0] = kc + p.k_off + (long)kvh * p.cap * 128;
            sPtrS[0] = RING_NEW ? (ks + p.k_off + (long)kvh * p.cap * 128) : (ks + p.ks_off + (long)kvh * 128);
            sPtrC[1] = vc + p.v_off + (long)kvh * p.cap * 128;
            sPtrS[1] = RING_NEW ? (vs + p.v_off + (long)kvh * p.cap * 128) : (vs + p.vs_off + (long)kvh * 128);
        }
        __syncthreads();
        if (ln == 0) {
            const int qp0 = p.pos_base + s0, qp1 = p.pos_base + s1;
            const int t0_0 = p.window > 0 ? max(0, qp0 - p.window + 1) : 0;
            const int t0_1 = p.window > 0 ? max(0, qp1 - p.window + 1) : 0;
            sWpI[wp][0] = v0 ? (qp0 - t0_0 + 1) : 0;
            sWpI[wp][1] = v1 ? (qp1 - t0_1 + 1) : 0;
            sWpI[wp][2] = v0 ? (t0_0 - sBlk[1]) : 0;
            sWpI[wp][3] = v1 ? (t0_1 - sBlk[1]) : 0;
            sWpF[wp][0] = v0 ? tau[p.tau_off + s0] : 1.f;
            sWpF[wp][1] = v1 ? tau[p.tau_off + s1] : 1.f;
        }
        __syncwarp();
    }

    float4 acc[2][3];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int g = 0; g < 3; g++) acc[m][g] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int b0 = 0; b0 < sBlk[4]; b0 += 128) {
        const int t_min = sBlk[1] + b0;
        const int t_max = min(sBlk[2] + b0 + 127, sBlk[0]);
        const int n_keys = t_max - t_min + 1, n_k4 = 4 * n_keys;
        const int cap_mask = sBlk[5];
        const bool act0 = b0 < sWpI[wp][0], act1 = b0 < sWpI[wp][1];
        const bool any_act = act0 || act1;
        const bool both_full = act0 && act1 && (b0 + 128 <= sWpI[wp][0]) && (b0 + 128 <= sWpI[wp][1]);

        float a[2][3][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int g = 0; g < 3; g++) a[m][g][0] = a[m][g][1] = a[m][g][2] = a[m][g][3] = 0.f;

        #define CCG_SLID_ISSUE_K(BUF_, D0_) do { \
            const KT *kc_h_ = sPtrC[0]; const float *ks_h_ = sPtrS[0]; \
            for (int e_ = tid; e_ < n_k4; e_ += NT_T) { \
                const int k_idx_ = e_ >> 2, d4_ = e_ & 3, t_ = t_min + k_idx_; \
                const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                const bool fr_ = (t_ < p.pos_base); \
                const KT *sr_ = fr_ ? (kc_h_ + (long)rmod_ * 128 + (D0_) + 4 * d4_) : kc_h_; \
                const float *sn_ = !fr_ ? (RING_NEW ? (ks_h_ + (long)rmod_ * 128 + (D0_) + 4 * d4_) \
                                                    : (ks_h_ + (long)(t_ - p.pos_base) * p.kv_row + (D0_) + 4 * d4_)) : ks_h_; \
                ccg_stage_kv4(&stg.sK[BUF_][d4_][k_idx_], sr_, sn_, fr_, true); \
            } \
            ink2_cp_commit(); \
        } while (0)
        CCG_SLID_ISSUE_K(0, 0); ink2_cp_wait<0>(); __syncthreads();

        for (int s_d = 0; s_d < 8; s_d++) {
            const int cur = s_d & 1, d4_base = s_d * 4;
            if (s_d < 7) CCG_SLID_ISSUE_K(cur ^ 1, (s_d + 1) * 16);
            if (any_act) {
                const int kl0 = sWpI[wp][2] + ln, kl1 = sWpI[wp][3] + ln;
#pragma unroll
                for (int d4 = 0; d4 < 4; d4++) {
                    float4 k0 = stg.sK[cur][d4][kl0],      k1 = stg.sK[cur][d4][kl0 + 32],
                           k2 = stg.sK[cur][d4][kl0 + 64], k3 = stg.sK[cur][d4][kl0 + 96];
#pragma unroll
                    for (int g = 0; g < 3; g++) {
                        const float4 qg = sQ[2 * wp][g][d4_base + d4];
                        a[0][g][0] += qg.x * k0.x; a[0][g][1] += qg.x * k1.x; a[0][g][2] += qg.x * k2.x; a[0][g][3] += qg.x * k3.x;
                        a[0][g][0] += qg.y * k0.y; a[0][g][1] += qg.y * k1.y; a[0][g][2] += qg.y * k2.y; a[0][g][3] += qg.y * k3.y;
                        a[0][g][0] += qg.z * k0.z; a[0][g][1] += qg.z * k1.z; a[0][g][2] += qg.z * k2.z; a[0][g][3] += qg.z * k3.z;
                        a[0][g][0] += qg.w * k0.w; a[0][g][1] += qg.w * k1.w; a[0][g][2] += qg.w * k2.w; a[0][g][3] += qg.w * k3.w;
                    }
                    if (kl1 != kl0) {
                        k0 = stg.sK[cur][d4][kl1];      k1 = stg.sK[cur][d4][kl1 + 32];
                        k2 = stg.sK[cur][d4][kl1 + 64]; k3 = stg.sK[cur][d4][kl1 + 96];
                    }
#pragma unroll
                    for (int g = 0; g < 3; g++) {
                        const float4 qg = sQ[2 * wp + 1][g][d4_base + d4];
                        a[1][g][0] += qg.x * k0.x; a[1][g][1] += qg.x * k1.x; a[1][g][2] += qg.x * k2.x; a[1][g][3] += qg.x * k3.x;
                        a[1][g][0] += qg.y * k0.y; a[1][g][1] += qg.y * k1.y; a[1][g][2] += qg.y * k2.y; a[1][g][3] += qg.y * k3.y;
                        a[1][g][0] += qg.z * k0.z; a[1][g][1] += qg.z * k1.z; a[1][g][2] += qg.z * k2.z; a[1][g][3] += qg.z * k3.z;
                        a[1][g][0] += qg.w * k0.w; a[1][g][1] += qg.w * k1.w; a[1][g][2] += qg.w * k2.w; a[1][g][3] += qg.w * k3.w;
                    }
                }
            }
            if (s_d < 7) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        #undef CCG_SLID_ISSUE_K
        __syncthreads();

        const int d_min = max(0, sBlk[3] - b0 - 128), d_max = (sBlk[4] - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT_T) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = sWpI[wp][m];
                    const float ts_w = sWpF[wp][m];
                    const int cnt = both_full ? 128 : min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (both_full || jk < cnt) {
                            const int dist = (nw - 1) - b0 - jk;
                            float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                            if (dist < p.ext) {
                                const int ru = dist - d_min;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    const float rv = stg.sRelp[j][ru];
                                    b0_ += sR[row][0][j] * rv; b1_ += sR[row][1][j] * rv; b2_ += sR[row][2][j] * rv;
                                }
                            }
                            a[m][0][c] = ts_w * (a[m][0][c] * p.scale + b0_);
                            a[m][1][c] = ts_w * (a[m][1][c] * p.scale + b1_);
                            a[m][2][c] = ts_w * (a[m][2][c] * p.scale + b2_);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = sWpI[wp][m];
                    const float ts_w = sWpF[wp][m];
                    const int cnt = both_full ? 128 : min(128, nw - b0);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (both_full || ln + 32 * c < cnt) {
                            a[m][0][c] = ts_w * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                            a[m][1][c] = ts_w * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                            a[m][2][c] = ts_w * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
        }

        const int n_slabs = (n_keys + 15) >> 4;
        #define CCG_SLID_ISSUE_V(BUF_, U0_) do { \
            const KT *vc_h_ = sPtrC[1]; const float *vs_h_ = sPtrS[1]; \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 512 / NT_T; it_++) { \
                const int e_ = tid + it_ * NT_T, u_ = e_ >> 5, d4_ = e_ & 31; \
                const bool ok_ = ((U0_) + u_) < n_keys; \
                const int t_ = t_min + (ok_ ? ((U0_) + u_) : 0); \
                const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                const bool fr_ = (t_ < p.pos_base); \
                const KT *sr_ = ok_ && fr_ ? (vc_h_ + (long)rmod_ * 128 + 4 * d4_) : vc_h_; \
                const float *sn_ = ok_ && !fr_ ? (RING_NEW ? (vs_h_ + (long)rmod_ * 128 + 4 * d4_) \
                                                           : (vs_h_ + (long)(t_ - p.pos_base) * p.kv_row + 4 * d4_)) : vs_h_; \
                ccg_stage_kv4(&stg.pv.sV[BUF_][u_][d4_], sr_, sn_, fr_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)
        /* V's first slab comes by cp.async during the 2x3x4 expf() of the softmax */
        CCG_SLID_ISSUE_V(0, 0);

#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 0 ? act0 : act1) {
                const int nw = sWpI[wp][m];
                const int cnt = both_full ? 128 : min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[m][g][0], a[m][g][2]), fmaxf(a[m][g][1], a[m][g][3])));
                    const float mg = sML[row][g], mn = fmaxf(mg, mx);
                    if (both_full) {
                        a[m][g][0] = expf(a[m][g][0] - mn); a[m][g][1] = expf(a[m][g][1] - mn);
                        a[m][g][2] = expf(a[m][g][2] - mn); a[m][g][3] = expf(a[m][g][3] - mn);
                    } else {
                        a[m][g][0] = (ln      < cnt) ? expf(a[m][g][0] - mn) : 0.f;
                        a[m][g][1] = (ln + 32 < cnt) ? expf(a[m][g][1] - mn) : 0.f;
                        a[m][g][2] = (ln + 64 < cnt) ? expf(a[m][g][2] - mn) : 0.f;
                        a[m][g][3] = (ln + 96 < cnt) ? expf(a[m][g][3] - mn) : 0.f;
                    }
                    float smv = (a[m][g][0] + a[m][g][2]) + (a[m][g][1] + a[m][g][3]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) smv += __shfl_down_sync(0xffffffffu, smv, off);
                    smv = __shfl_sync(0xffffffffu, smv, 0);
                    const float corr = expf(mg - mn);
                    __syncwarp();
                    if (ln == 0) { sML[row][g] = mn; sML[row][3 + g] = sML[row][3 + g] * corr + smv; }
                    acc[m][g].x *= corr; acc[m][g].y *= corr; acc[m][g].z *= corr; acc[m][g].w *= corr;
                }
            }
        }
        ink2_cp_wait<0>(); __syncthreads();

        for (int sl = 0; sl < n_slabs; sl++) {
            const int cur = sl & 1, u0 = sl * 16, nv = min(16, n_keys - u0);
            if (sl + 1 < n_slabs) CCG_SLID_ISSUE_V(cur ^ 1, u0 + 16);
            if (any_act) {
                const int ko0_ = sWpI[wp][2], ko1_ = sWpI[wp][3];
                const int cnt0 = act0 ? min(128, sWpI[wp][0] - b0) : 0;
                const int cnt1 = act1 ? min(128, sWpI[wp][1] - b0) : 0;
                if (ln < 16) {
                    stg.pv.sP[ln][2 * wp]     = make_float4(0.f, 0.f, 0.f, 0.f);
                    stg.pv.sP[ln][2 * wp + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
                __syncwarp();
                /* Conflict-free STS.128 per active token (eliminates 6 scalar STS.32 & 1.41M bank conflicts). */
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int j = ln + 32 * c;
                    if (act0 && j < cnt0) {
                        const int u = j + ko0_ - u0;
                        if ((unsigned)u < 16u) stg.pv.sP[u][2 * wp]     = make_float4(a[0][0][c], a[0][1][c], a[0][2][c], 0.f);
                    }
                    if (act1 && j < cnt1) {
                        const int u = j + ko1_ - u0;
                        if ((unsigned)u < 16u) stg.pv.sP[u][2 * wp + 1] = make_float4(a[1][0][c], a[1][1][c], a[1][2][c], 0.f);
                    }
                }
                __syncwarp();
                const bool full16 = act0 && act1 && (u0 >= ko0_) && (u0 >= ko1_) &&
                                    (u0 + 16 <= ko0_ + cnt0) && (u0 + 16 <= ko1_ + cnt1);
                if (full16) {
                    float4 vc_ = stg.pv.sV[cur][0][ln];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        float4 vn_;
                        if (u < 15) vn_ = stg.pv.sV[cur][u + 1][ln];
                        const float4 p0c = stg.pv.sP[u][2 * wp], p1c = stg.pv.sP[u][2 * wp + 1];
                        acc[0][0].x += p0c.x * vc_.x; acc[0][1].x += p0c.y * vc_.x; acc[0][2].x += p0c.z * vc_.x;
                        acc[1][0].x += p1c.x * vc_.x; acc[1][1].x += p1c.y * vc_.x; acc[1][2].x += p1c.z * vc_.x;
                        acc[0][0].y += p0c.x * vc_.y; acc[0][1].y += p0c.y * vc_.y; acc[0][2].y += p0c.z * vc_.y;
                        acc[1][0].y += p1c.x * vc_.y; acc[1][1].y += p1c.y * vc_.y; acc[1][2].y += p1c.z * vc_.y;
                        acc[0][0].z += p0c.x * vc_.z; acc[0][1].z += p0c.y * vc_.z; acc[0][2].z += p0c.z * vc_.z;
                        acc[1][0].z += p1c.x * vc_.z; acc[1][1].z += p1c.y * vc_.z; acc[1][2].z += p1c.z * vc_.z;
                        acc[0][0].w += p0c.x * vc_.w; acc[0][1].w += p0c.y * vc_.w; acc[0][2].w += p0c.z * vc_.w;
                        acc[1][0].w += p1c.x * vc_.w; acc[1][1].w += p1c.y * vc_.w; acc[1][2].w += p1c.z * vc_.w;
                        if (u < 15) vc_ = vn_;
                    }
                } else {
                    const int u_lo = max(0, min(act0 ? ko0_ : 1000, act1 ? ko1_ : 1000) - u0);
                    const int u_hi = min(nv, max(act0 ? ko0_ + cnt0 : 0, act1 ? ko1_ + cnt1 : 0) - u0);
                    for (int u = u_lo; u < u_hi; u++) {
                        const float4 v = stg.pv.sV[cur][u][ln];
                        const float4 p0 = stg.pv.sP[u][2 * wp], p1 = stg.pv.sP[u][2 * wp + 1];
                        if (act0 && (u0 + u >= ko0_) && (u0 + u < ko0_ + cnt0)) {
                            acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                            acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                            acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                        }
                        if (act1 && (u0 + u >= ko1_) && (u0 + u < ko1_ + cnt1)) {
                            acc[1][0].x += p1.x * v.x; acc[1][0].y += p1.x * v.y; acc[1][0].z += p1.x * v.z; acc[1][0].w += p1.x * v.w;
                            acc[1][1].x += p1.y * v.x; acc[1][1].y += p1.y * v.y; acc[1][1].z += p1.y * v.z; acc[1][1].w += p1.y * v.w;
                            acc[1][2].x += p1.z * v.x; acc[1][2].y += p1.z * v.y; acc[1][2].z += p1.z * v.z; acc[1][2].w += p1.z * v.w;
                        }
                    }
                }
            }
            if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        #undef CCG_SLID_ISSUE_V
        __syncthreads();
    }

    {
        const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
        const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
        const int s_base = qt * MT_T + 2 * wp;
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const int s_tok = s_base + m;
            if (s_tok < p.S) {
                const int row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    const float inv = sML[row][3 + g] > 0.f ? 1.f / sML[row][3 + g] : 0.f;
                    const long oidx = p.o_off + (long)s_tok * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
                    float4 out = make_float4(acc[m][g].x * inv, acc[m][g].y * inv, acc[m][g].z * inv, acc[m][g].w * inv);
                    if (gate) {
                        const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                        out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
                    }
                    *reinterpret_cast<float4 *>(o + oidx) = out;
                }
            }
        }
    }
}

/* the ring-aware GQA-3 fallback for a small S (<= 128) or before sm_80: MT in {4, 8}, at most 38 KiB of static
 * shared memory, bit-identical */
template <int MT, bool RING_NEW = true, typename KT = float>
__global__ static void __launch_bounds__(32 * MT, MT == 8 ? 2 : 3)
ccg_relattn_pf_ring_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                      float *__restrict__ o, const float *kc_new, const float *vc_new, const float *__restrict__ r,
                      const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate, CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int NT = 32 * MT;
    constexpr int K_PAD = (MT == 8) ? 138 : 134;
    union Stage {
        float sK[2][16][K_PAD];
        float sRelp[16][144];
        float sV[2][16][128];
    };
    __shared__ __align__(16) float sQ[MT][3][128];
    __shared__ __align__(16) float sR[MT][3][16];
    __shared__ float sML[MT][6];
    __shared__ __align__(16) Stage stg;

    const int qt = (int)(gridDim.x - 1u - blockIdx.x), kvh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int s_first = qt * MT, s_last = min(p.S - 1, s_first + MT - 1), s = s_first + wp;
    const bool valid_w = s < p.S;

    for (int e = tid; e < MT * 3 * 32; e += NT) {
        const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
        if (tok < p.S)
            reinterpret_cast<float4 *>(sQ[m_][g])[d4] =
                *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
    }
    for (int e = tid; e < MT * 3 * 16; e += NT) {
        const int m_ = e / 48, rem = e - m_ * 48, g = rem >> 4, j = rem & 15, tok = s_first + m_;
        if (tok < p.S) sR[m_][g][j] = r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g) * 16 + j];
    }
    if (ln < 3) {
        sML[wp][ln]     = (valid_w && p.has_sink) ? tau[p.sink_off + s * p.H + (3 * kvh + ln)] : -3.0e38f;
        sML[wp][3 + ln] = (valid_w && p.has_sink) ? 1.f : 0.f;
    }
    __syncthreads();

    const int qpos_first = p.pos_base + s_first, qpos_last = p.pos_base + s_last;
    const int t0_first = p.window > 0 ? max(0, qpos_first - p.window + 1) : 0;
    const int t0_last  = p.window > 0 ? max(0, qpos_last  - p.window + 1) : 0;
    const int n_first = qpos_first - t0_first + 1, n_last = qpos_last - t0_last + 1;
    const int qpos_w = p.pos_base + s, t0_w = p.window > 0 ? max(0, qpos_w - p.window + 1) : 0;
    const int n_w = valid_w ? (qpos_w - t0_w + 1) : 0, k_off = valid_w ? (t0_w - t0_first) : 0;
    const float ts_w = valid_w ? tau[p.tau_off + s] : 1.f;
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *kn_h = RING_NEW ? (kc_new + p.k_off + (long)kvh * p.cap * 128) : (kc_new + p.ks_off + (long)kvh * 128);
    const float *vn_h = RING_NEW ? (vc_new + p.v_off + (long)kvh * p.cap * 128) : (vc_new + p.vs_off + (long)kvh * 128);

    float4 acc[3] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};

    for (int b0 = 0; b0 < n_last; b0 += 128) {
        const int t_min = t0_first + b0, t_max = min(t0_last + b0 + 127, qpos_last);
        const int n_keys = t_max - t_min + 1, n_k4 = 4 * n_keys;
        const bool active_w = valid_w && b0 < n_w;
        const int cnt_w = active_w ? min(128, n_w - b0) : 0;
        float a[3][4] = {};

        for (int s_d = 0; s_d < 8; s_d++) {
            const int d0 = s_d * 16;
            for (int e = tid; e < n_k4; e += NT) {
                const int k_idx = e >> 2, d4 = e & 3, t = t_min + k_idx;
                const float4 v = (t < p.pos_base)
                    ? ccg_ld_kv4(kc_h + (long)(t % p.cap) * 128 + d0 + 4 * d4)
                    : ccg_ld_kv4(kn_h + (RING_NEW ? ((long)(t % p.cap) * 128) : ((long)(t - p.pos_base) * p.kv_row)) + d0 + 4 * d4);
                stg.sK[0][4 * d4 + 0][k_idx] = v.x; stg.sK[0][4 * d4 + 1][k_idx] = v.y;
                stg.sK[0][4 * d4 + 2][k_idx] = v.z; stg.sK[0][4 * d4 + 3][k_idx] = v.w;
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int d = 0; d < 16; d++) {
                    const float q0 = sQ[wp][0][d0 + d], q1 = sQ[wp][1][d0 + d], q2 = sQ[wp][2][d0 + d];
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (jk < cnt_w) {
                            const float kv = stg.sK[0][d][k_off + jk];
                            a[0][c] += q0 * kv; a[1][c] += q1 * kv; a[2][c] += q2 * kv;
                        }
                    }
                }
            }
            __syncthreads();
        }

        const int d_min = max(0, n_first - b0 - 128), d_max = (n_last - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int jk = ln + 32 * c;
                    if (jk < cnt_w) {
                        const int dist = (n_w - 1) - b0 - jk;
                        float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                        if (dist < p.ext) {
                            const int ru = dist - d_min;
#pragma unroll
                            for (int j = 0; j < 16; j++) {
                                const float rv = stg.sRelp[j][ru];
                                b0_ += sR[wp][0][j] * rv; b1_ += sR[wp][1][j] * rv; b2_ += sR[wp][2][j] * rv;
                            }
                        }
                        a[0][c] = ts_w * (a[0][c] * p.scale + b0_);
                        a[1][c] = ts_w * (a[1][c] * p.scale + b1_);
                        a[2][c] = ts_w * (a[2][c] * p.scale + b2_);
                    } else { a[0][c] = a[1][c] = a[2][c] = -3.0e38f; }
                }
            }
            __syncthreads();
        } else if (active_w) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int jk = ln + 32 * c;
                if (jk < cnt_w) {
                    a[0][c] = ts_w * __fmaf_rn(a[0][c], p.scale, 0.f);
                    a[1][c] = ts_w * __fmaf_rn(a[1][c], p.scale, 0.f);
                    a[2][c] = ts_w * __fmaf_rn(a[2][c], p.scale, 0.f);
                } else { a[0][c] = a[1][c] = a[2][c] = -3.0e38f; }
            }
        }

        if (active_w) {
#pragma unroll
            for (int g = 0; g < 3; g++) {
                float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[g][0], a[g][2]), fmaxf(a[g][1], a[g][3])));
                const float mg = sML[wp][g], mn = fmaxf(mg, mx);
                a[g][0] = (ln      < cnt_w) ? expf(a[g][0] - mn) : 0.f;
                a[g][1] = (ln + 32 < cnt_w) ? expf(a[g][1] - mn) : 0.f;
                a[g][2] = (ln + 64 < cnt_w) ? expf(a[g][2] - mn) : 0.f;
                a[g][3] = (ln + 96 < cnt_w) ? expf(a[g][3] - mn) : 0.f;
                float sm = (a[g][0] + a[g][2]) + (a[g][1] + a[g][3]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
                sm = __shfl_sync(0xffffffffu, sm, 0);
                const float corr = expf(mg - mn);
                if (ln == 0) { sML[wp][g] = mn; sML[wp][3 + g] = sML[wp][3 + g] * corr + sm; }
                acc[g].x *= corr; acc[g].y *= corr; acc[g].z *= corr; acc[g].w *= corr;
            }
        }

        const int n_slabs = (n_keys + 15) >> 4;
        for (int sl = 0; sl < n_slabs; sl++) {
            const int u0 = sl * 16, nv = min(16, n_keys - u0);
            for (int e = tid; e < 512; e += NT) {
                const int u = e >> 5, d4 = e & 31;
                const bool ok = (u0 + u) < n_keys;
                const int t = t_min + (ok ? (u0 + u) : 0);
                const bool from_ring = (t < p.pos_base);
                const KT *sr = ok && from_ring ? (vc_h + (long)(t % p.cap) * 128 + 4 * d4) : vc;
                const float *sn = ok && !from_ring
                    ? (vn_h + (RING_NEW ? ((long)(t % p.cap) * 128) : ((long)(t - p.pos_base) * p.kv_row)) + 4 * d4)
                    : vn_h;
                ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sV[0][u])[d4], sr, sn, from_ring, ok);
            }
            ink2_cp_commit(); ink2_cp_wait<0>(); __syncthreads();
            if (active_w) {
                const int u_lo = max(0, k_off - u0), u_hi = min(nv, k_off + cnt_w - u0);
                for (int u = u_lo; u < u_hi; u++) {
                    const int j = (u0 + u) - k_off, sln = j & 31, seg = j >> 5;
                    const float e0 = seg == 0 ? a[0][0] : seg == 1 ? a[0][1] : seg == 2 ? a[0][2] : a[0][3];
                    const float e1 = seg == 0 ? a[1][0] : seg == 1 ? a[1][1] : seg == 2 ? a[1][2] : a[1][3];
                    const float e2 = seg == 0 ? a[2][0] : seg == 1 ? a[2][1] : seg == 2 ? a[2][2] : a[2][3];
                    const float w0 = __shfl_sync(0xffffffffu, e0, sln);
                    const float w1 = __shfl_sync(0xffffffffu, e1, sln);
                    const float w2 = __shfl_sync(0xffffffffu, e2, sln);
                    const float4 v = reinterpret_cast<const float4 *>(stg.sV[0][u])[ln];
                    acc[0].x += w0 * v.x; acc[0].y += w0 * v.y; acc[0].z += w0 * v.z; acc[0].w += w0 * v.w;
                    acc[1].x += w1 * v.x; acc[1].y += w1 * v.y; acc[1].z += w1 * v.z; acc[1].w += w1 * v.w;
                    acc[2].x += w2 * v.x; acc[2].y += w2 * v.y; acc[2].z += w2 * v.z; acc[2].w += w2 * v.w;
                }
            }
            __syncthreads();
        }
    }

    if (valid_w) {
#pragma unroll
        for (int g = 0; g < 3; g++) {
            const float lg = sML[wp][3 + g], inv = lg > 0.f ? 1.f / lg : 0.f;
            const long oidx = p.o_off + (long)s * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
            float4 out = make_float4(acc[g].x * inv, acc[g].y * inv, acc[g].z * inv, acc[g].w * inv);
            if (gate) {
                const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
            }
            *reinterpret_cast<float4 *>(o + oidx) = out;
        }
    }
}

/* the global and sliding attention on FP16 caches (KV16), bit-identical: two CTAs an SM (16 warps, at most 48.8 KiB
 * of shared memory, no spills); the past tiles (b0 + n_keys <= pos_base, nearly all of them in a long context) come
 * by 16-byte cp.async.cg straight into FP16 staging (sKh/sVh: 32 dimensions a K slab, 32 keys a V slab), the tail
 * tiles through exact FP32 staging */
template <bool LPT_GRID>
__global__ static void __launch_bounds__(256, 2)
ccg_relattn_pf_glob_h_k(const float *__restrict__ q, const __half *kc, const __half *vc,
                           float *__restrict__ o, const float *ks, const float *vs, const float *__restrict__ r,
                           const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate,
                           CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int MT = 16, NT = 256;
    union Stage {
        uint4  sKh[2][4][129];
        float4 sKf[2][2][130];
        float  sRelp[16][146];
        struct {
            union {
                uint4  sVh[2][32][16];
                float4 sVf[2][16][32];
            };
            float4 sP[16][17];
        } pv;
    };
    __shared__ __align__(16) float4 sQ[MT][3][32];
    __shared__ float sR[MT][3][16];
    __shared__ float sML[MT][6];
    __shared__ __align__(16) Stage stg;

    const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
    const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int s_first = qt * MT, s_last = min(p.S - 1, s_first + MT - 1);
    const int s0 = s_first + 2 * wp, s1 = s0 + 1;
    const bool v0 = s0 < p.S, v1 = s1 < p.S;

#pragma unroll
    for (int it = 0; it < 6; it++) {
        const int e = tid + it * NT;
        const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
        if (tok < p.S)
            sQ[m_][g][d4] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
    }
#pragma unroll
    for (int it = 0; it < 3; it++) {
        const int e = tid + it * NT;
        const int m_ = e / 48, rem = e - m_ * 48, g_ = rem >> 4, j_ = rem & 15, tok = s_first + m_;
        sR[m_][g_][j_] = (tok < p.S) ? r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g_) * 16 + j_] : 0.f;
    }
    if (ln < 6) {
        const int m = ln >= 3 ? 1 : 0, g = ln >= 3 ? (ln - 3) : ln;
        const int tok = m ? s1 : s0;
        const bool vld = m ? v1 : v0;
        sML[2 * wp + m][g]     = (vld && p.has_sink) ? tau[p.sink_off + tok * p.H + (3 * kvh + g)] : -3.0e38f;
        sML[2 * wp + m][3 + g] = (vld && p.has_sink) ? 1.f : 0.f;
    }
    __syncthreads();

    const int n_first = p.pos_base + s_first + 1, n_last = p.pos_base + s_last + 1;
    const int n_w0 = v0 ? (p.pos_base + s0 + 1) : 0, n_w1 = v1 ? (p.pos_base + s1 + 1) : 0;
    const float ts0 = v0 ? tau[p.tau_off + s0] : 1.f, ts1 = v1 ? tau[p.tau_off + s1] : 1.f;
    const __half *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const __half *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float  *ks_h = ks + p.ks_off + (long)kvh * 128;
    const float  *vs_h = vs + p.vs_off + (long)kvh * 128;
    const int cap_mask = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;

    float4 acc[2][3];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int g = 0; g < 3; g++) acc[m][g] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int b0 = 0; b0 < n_last; b0 += 128) {
        const int n_keys = min(128, n_last - b0);
        const int r_min = cap_mask >= 0 ? (b0 & cap_mask) : (b0 % p.cap);
        const bool past_h = (b0 + n_keys <= p.pos_base);
        const bool fast_lin = past_h && (r_min + n_keys <= p.cap);
        const bool act0 = v0 && b0 < n_w0, act1 = v1 && b0 < n_w1;
        const bool any_act = act0 || act1;
        const bool both_full = act0 && act1 && (b0 + 128 <= n_w0);

        float a[2][3][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int g = 0; g < 3; g++) a[m][g][0] = a[m][g][1] = a[m][g][2] = a[m][g][3] = 0.f;

        if (past_h) {
            #define CCG_V9_ISSUE_KH(BUF_, D0_) do { \
                _Pragma("unroll") \
                for (int it_ = 0; it_ < 2; it_++) { \
                    const int e_ = tid + it_ * NT, k_idx_ = e_ >> 2, d8_ = e_ & 3; \
                    const bool ok_ = k_idx_ < n_keys; \
                    const int rmod_ = fast_lin ? (r_min + k_idx_) \
                                               : (cap_mask >= 0 ? ((b0 + k_idx_) & cap_mask) : ((b0 + k_idx_) % p.cap)); \
                    const __half *src_ = ok_ ? (kc_h + (long)rmod_ * 128 + (D0_) + 8 * d8_) : kc; \
                    ink2_cp16_cg((unsigned)__cvta_generic_to_shared(&stg.sKh[BUF_][d8_][k_idx_]), src_, ok_); \
                } \
                ink2_cp_commit(); \
            } while (0)
            CCG_V9_ISSUE_KH(0, 0); ink2_cp_wait<0>(); __syncthreads();
#pragma unroll 1
            for (int s_d = 0; s_d < 4; s_d++) {
                const int cur = s_d & 1, d4_base = s_d * 8;
                if (s_d < 3) CCG_V9_ISSUE_KH(cur ^ 1, (s_d + 1) * 32);
                if (any_act) {
#pragma unroll
                    for (int d8 = 0; d8 < 4; d8++) {
                        const uint4 u0 = stg.sKh[cur][d8][ln],      u1 = stg.sKh[cur][d8][ln + 32],
                                    u2 = stg.sKh[cur][d8][ln + 64], u3 = stg.sKh[cur][d8][ln + 96];
                        {
                            const int d4 = d4_base + 2 * d8;
                            const float4 kc0 = ccg_h2_to_f4(u0.x, u0.y), kc1 = ccg_h2_to_f4(u1.x, u1.y),
                                         kc2 = ccg_h2_to_f4(u2.x, u2.y), kc3 = ccg_h2_to_f4(u3.x, u3.y);
                            const float4 q00 = sQ[2 * wp][0][d4],     q01 = sQ[2 * wp][1][d4],     q02 = sQ[2 * wp][2][d4];
                            const float4 q10 = sQ[2 * wp + 1][0][d4], q11 = sQ[2 * wp + 1][1][d4], q12 = sQ[2 * wp + 1][2][d4];
                            CCG_QK_M(0, q00, q01, q02, kc0, kc1, kc2, kc3);
                            CCG_QK_M(1, q10, q11, q12, kc0, kc1, kc2, kc3);
                        }
                        {
                            const int d4 = d4_base + 2 * d8 + 1;
                            const float4 kc0 = ccg_h2_to_f4(u0.z, u0.w), kc1 = ccg_h2_to_f4(u1.z, u1.w),
                                         kc2 = ccg_h2_to_f4(u2.z, u2.w), kc3 = ccg_h2_to_f4(u3.z, u3.w);
                            const float4 q00 = sQ[2 * wp][0][d4],     q01 = sQ[2 * wp][1][d4],     q02 = sQ[2 * wp][2][d4];
                            const float4 q10 = sQ[2 * wp + 1][0][d4], q11 = sQ[2 * wp + 1][1][d4], q12 = sQ[2 * wp + 1][2][d4];
                            CCG_QK_M(0, q00, q01, q02, kc0, kc1, kc2, kc3);
                            CCG_QK_M(1, q10, q11, q12, kc0, kc1, kc2, kc3);
                        }
                    }
                }
                if (s_d < 3) { ink2_cp_wait<0>(); __syncthreads(); }
            }
            #undef CCG_V9_ISSUE_KH
        } else {
            #define CCG_V9_ISSUE_KF(BUF_, D0_) do { \
                const int k_idx_ = tid >> 1, d4_ = tid & 1; \
                const bool ok_ = k_idx_ < n_keys; \
                const int t_ = b0 + (ok_ ? k_idx_ : 0); \
                const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                const bool fr_ = (t_ < p.pos_base); \
                const __half *sr_ = ok_ && fr_ ? (kc_h + (long)rmod_ * 128 + (D0_) + 4 * d4_) : kc; \
                const float  *sn_ = ok_ && !fr_ ? (ks_h + (long)(t_ - p.pos_base) * p.kv_row + (D0_) + 4 * d4_) : ks_h; \
                ccg_stage_kv4(&stg.sKf[BUF_][d4_][k_idx_], sr_, sn_, fr_, ok_); \
                ink2_cp_commit(); \
            } while (0)
            CCG_V9_ISSUE_KF(0, 0); ink2_cp_wait<0>(); __syncthreads();
#pragma unroll 1
            for (int s_d = 0; s_d < 16; s_d++) {
                const int cur = s_d & 1, d4_base = s_d * 2;
                if (s_d < 15) CCG_V9_ISSUE_KF(cur ^ 1, (s_d + 1) * 8);
                if (any_act) {
#pragma unroll
                    for (int d4 = 0; d4 < 2; d4++) {
                        const float4 kc0 = stg.sKf[cur][d4][ln],      kc1 = stg.sKf[cur][d4][ln + 32],
                                     kc2 = stg.sKf[cur][d4][ln + 64], kc3 = stg.sKf[cur][d4][ln + 96];
                        const float4 q00 = sQ[2 * wp][0][d4_base + d4],     q01 = sQ[2 * wp][1][d4_base + d4],     q02 = sQ[2 * wp][2][d4_base + d4];
                        const float4 q10 = sQ[2 * wp + 1][0][d4_base + d4], q11 = sQ[2 * wp + 1][1][d4_base + d4], q12 = sQ[2 * wp + 1][2][d4_base + d4];
                        CCG_QK_M(0, q00, q01, q02, kc0, kc1, kc2, kc3);
                        CCG_QK_M(1, q10, q11, q12, kc0, kc1, kc2, kc3);
                    }
                }
                if (s_d < 15) { ink2_cp_wait<0>(); __syncthreads(); }
            }
            #undef CCG_V9_ISSUE_KF
        }
        __syncthreads();

        const int d_min = max(0, n_first - b0 - 128), d_max = (n_last - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = m == 0 ? n_w0 : n_w1;
                    const float ts_w = m == 0 ? ts0 : ts1;
                    const int cnt = min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (jk < cnt) {
                            const int dist = (nw - 1) - b0 - jk;
                            float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                            if (dist < p.ext) {
                                const int ru = dist - d_min;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    const float rv = stg.sRelp[j][ru];
                                    b0_ += sR[row][0][j] * rv; b1_ += sR[row][1][j] * rv; b2_ += sR[row][2][j] * rv;
                                }
                            }
                            a[m][0][c] = ts_w * (a[m][0][c] * p.scale + b0_);
                            a[m][1][c] = ts_w * (a[m][1][c] * p.scale + b1_);
                            a[m][2][c] = ts_w * (a[m][2][c] * p.scale + b2_);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
            __syncthreads();
        } else if (both_full) {
#pragma unroll
            for (int c = 0; c < 4; c++) {
                a[0][0][c] = ts0 * __fmaf_rn(a[0][0][c], p.scale, 0.f);
                a[0][1][c] = ts0 * __fmaf_rn(a[0][1][c], p.scale, 0.f);
                a[0][2][c] = ts0 * __fmaf_rn(a[0][2][c], p.scale, 0.f);
                a[1][0][c] = ts1 * __fmaf_rn(a[1][0][c], p.scale, 0.f);
                a[1][1][c] = ts1 * __fmaf_rn(a[1][1][c], p.scale, 0.f);
                a[1][2][c] = ts1 * __fmaf_rn(a[1][2][c], p.scale, 0.f);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = m == 0 ? n_w0 : n_w1;
                    const float ts_w = m == 0 ? ts0 : ts1;
                    const int cnt = min(128, nw - b0);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (ln + 32 * c < cnt) {
                            a[m][0][c] = ts_w * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                            a[m][1][c] = ts_w * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                            a[m][2][c] = ts_w * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
        }

        #define CCG_V9_ISSUE_VH(BUF_, U0_) do { \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 2; it_++) { \
                const int e_ = tid + it_ * NT, u_ = e_ >> 4, d8_ = e_ & 15; \
                const bool ok_ = ((U0_) + u_) < n_keys; \
                const int k_idx_ = ok_ ? ((U0_) + u_) : 0; \
                const int rmod_ = fast_lin ? (r_min + k_idx_) \
                                           : (cap_mask >= 0 ? ((b0 + k_idx_) & cap_mask) : ((b0 + k_idx_) % p.cap)); \
                const __half *src_ = ok_ ? (vc_h + (long)rmod_ * 128 + 8 * d8_) : vc; \
                ink2_cp16_cg((unsigned)__cvta_generic_to_shared(&stg.pv.sVh[BUF_][u_][d8_]), src_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)
        #define CCG_V9_ISSUE_VF(BUF_, U0_) do { \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 2; it_++) { \
                const int e_ = tid + it_ * NT, u_ = e_ >> 5, d4_ = e_ & 31; \
                const bool ok_ = ((U0_) + u_) < n_keys; \
                const int k_idx_ = ok_ ? ((U0_) + u_) : 0; \
                const int t_ = b0 + k_idx_; \
                const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                const bool fr_ = (t_ < p.pos_base); \
                const __half *sr_ = ok_ && fr_ ? (vc_h + (long)rmod_ * 128 + 4 * d4_) : vc; \
                const float  *sn_ = ok_ && !fr_ ? (vs_h + (long)(t_ - p.pos_base) * p.kv_row + 4 * d4_) : vs_h; \
                ccg_stage_kv4(&stg.pv.sVf[BUF_][u_][d4_], sr_, sn_, fr_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)

        if (past_h) CCG_V9_ISSUE_VH(0, 0);
        else        CCG_V9_ISSUE_VF(0, 0);

#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 0 ? act0 : act1) {
                const int nw = m == 0 ? n_w0 : n_w1;
                const int cnt = both_full ? 128 : min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[m][g][0], a[m][g][2]), fmaxf(a[m][g][1], a[m][g][3])));
                    const float mg = sML[row][g], mn = fmaxf(mg, mx);
                    if (both_full) {
                        a[m][g][0] = expf(a[m][g][0] - mn); a[m][g][1] = expf(a[m][g][1] - mn);
                        a[m][g][2] = expf(a[m][g][2] - mn); a[m][g][3] = expf(a[m][g][3] - mn);
                    } else {
                        a[m][g][0] = (ln      < cnt) ? expf(a[m][g][0] - mn) : 0.f;
                        a[m][g][1] = (ln + 32 < cnt) ? expf(a[m][g][1] - mn) : 0.f;
                        a[m][g][2] = (ln + 64 < cnt) ? expf(a[m][g][2] - mn) : 0.f;
                        a[m][g][3] = (ln + 96 < cnt) ? expf(a[m][g][3] - mn) : 0.f;
                    }
                    float smv = (a[m][g][0] + a[m][g][2]) + (a[m][g][1] + a[m][g][3]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) smv += __shfl_down_sync(0xffffffffu, smv, off);
                    smv = __shfl_sync(0xffffffffu, smv, 0);
                    const float corr = expf(mg - mn);
                    __syncwarp();
                    if (ln == 0) { sML[row][g] = mn; sML[row][3 + g] = sML[row][3 + g] * corr + smv; }
                    acc[m][g].x *= corr; acc[m][g].y *= corr; acc[m][g].z *= corr; acc[m][g].w *= corr;
                }
            }
        }
        ink2_cp_wait<0>(); __syncthreads();

        if (past_h) {
            const int n_slabs = (n_keys + 31) >> 5;
#pragma unroll 1
            for (int sl = 0; sl < n_slabs; sl++) {
                const int cur = sl & 1, u0 = sl * 32, nv = min(32, n_keys - u0);
                if (sl + 1 < n_slabs) CCG_V9_ISSUE_VH(cur ^ 1, u0 + 32);
                if (any_act) {
#pragma unroll 1
                    for (int sub16 = 0; sub16 < 2; sub16++) {
                        const int u_off = sub16 * 16;
                        if (u_off >= nv) break;
                        const int nsub = min(16, nv - u_off);
                        if ((ln >> 4) == sub16) {
                            const int u = ln & 15;
                            const float p00 = sl == 0 ? a[0][0][0] : sl == 1 ? a[0][0][1] : sl == 2 ? a[0][0][2] : a[0][0][3];
                            const float p01 = sl == 0 ? a[0][1][0] : sl == 1 ? a[0][1][1] : sl == 2 ? a[0][1][2] : a[0][1][3];
                            const float p02 = sl == 0 ? a[0][2][0] : sl == 1 ? a[0][2][1] : sl == 2 ? a[0][2][2] : a[0][2][3];
                            const float p10 = sl == 0 ? a[1][0][0] : sl == 1 ? a[1][0][1] : sl == 2 ? a[1][0][2] : a[1][0][3];
                            const float p11 = sl == 0 ? a[1][1][0] : sl == 1 ? a[1][1][1] : sl == 2 ? a[1][1][2] : a[1][1][3];
                            const float p12 = sl == 0 ? a[1][2][0] : sl == 1 ? a[1][2][1] : sl == 2 ? a[1][2][2] : a[1][2][3];
                            stg.pv.sP[u][2 * wp]     = make_float4(p00, p01, p02, p10);
                            stg.pv.sP[u][2 * wp + 1] = make_float4(p11, p12, 0.f, 0.f);
                        }
                        __syncwarp();
                        if (both_full) {
                            const uint2 uv0 = reinterpret_cast<const uint2 *>(stg.pv.sVh[cur][u_off])[ln];
                            float4 vc_ = ccg_h2_to_f4(uv0.x, uv0.y);
                            float4 p0c = stg.pv.sP[0][2 * wp], p1c = stg.pv.sP[0][2 * wp + 1];
#pragma unroll
                            for (int u = 0; u < 16; u++) {
                                float4 vn_, p0n, p1n;
                                if (u < 15) {
                                    const uint2 uvn = reinterpret_cast<const uint2 *>(stg.pv.sVh[cur][u_off + u + 1])[ln];
                                    vn_ = ccg_h2_to_f4(uvn.x, uvn.y);
                                    p0n = stg.pv.sP[u + 1][2 * wp]; p1n = stg.pv.sP[u + 1][2 * wp + 1];
                                }
                                acc[0][0].x += p0c.x * vc_.x; acc[0][1].x += p0c.y * vc_.x; acc[0][2].x += p0c.z * vc_.x;
                                acc[1][0].x += p0c.w * vc_.x; acc[1][1].x += p1c.x * vc_.x; acc[1][2].x += p1c.y * vc_.x;
                                acc[0][0].y += p0c.x * vc_.y; acc[0][1].y += p0c.y * vc_.y; acc[0][2].y += p0c.z * vc_.y;
                                acc[1][0].y += p0c.w * vc_.y; acc[1][1].y += p1c.x * vc_.y; acc[1][2].y += p1c.y * vc_.y;
                                acc[0][0].z += p0c.x * vc_.z; acc[0][1].z += p0c.y * vc_.z; acc[0][2].z += p0c.z * vc_.z;
                                acc[1][0].z += p0c.w * vc_.z; acc[1][1].z += p1c.x * vc_.z; acc[1][2].z += p1c.y * vc_.z;
                                acc[0][0].w += p0c.x * vc_.w; acc[0][1].w += p0c.y * vc_.w; acc[0][2].w += p0c.z * vc_.w;
                                acc[1][0].w += p0c.w * vc_.w; acc[1][1].w += p1c.x * vc_.w; acc[1][2].w += p1c.y * vc_.w;
                                if (u < 15) { vc_ = vn_; p0c = p0n; p1c = p1n; }
                            }
                        } else {
                            for (int u = 0; u < nsub; u++) {
                                const uint2 uv = reinterpret_cast<const uint2 *>(stg.pv.sVh[cur][u_off + u])[ln];
                                const float4 v = ccg_h2_to_f4(uv.x, uv.y);
                                const float4 p0 = stg.pv.sP[u][2 * wp], p1 = stg.pv.sP[u][2 * wp + 1];
                                const int kg = b0 + u0 + u_off + u;
                                if (act0 && kg < n_w0) {
                                    acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                                    acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                                    acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                                }
                                if (act1 && kg < n_w1) {
                                    acc[1][0].x += p0.w * v.x; acc[1][0].y += p0.w * v.y; acc[1][0].z += p0.w * v.z; acc[1][0].w += p0.w * v.w;
                                    acc[1][1].x += p1.x * v.x; acc[1][1].y += p1.x * v.y; acc[1][1].z += p1.x * v.z; acc[1][1].w += p1.x * v.w;
                                    acc[1][2].x += p1.y * v.x; acc[1][2].y += p1.y * v.y; acc[1][2].z += p1.y * v.z; acc[1][2].w += p1.y * v.w;
                                }
                            }
                        }
                        if (sub16 == 0) __syncwarp();
                    }
                }
                if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
            }
        } else {
            const int n_slabs = (n_keys + 15) >> 4;
#pragma unroll 1
            for (int sl = 0; sl < n_slabs; sl++) {
                const int cur = sl & 1, u0 = sl * 16, nv = min(16, n_keys - u0);
                if (sl + 1 < n_slabs) CCG_V9_ISSUE_VF(cur ^ 1, u0 + 16);
                if (any_act) {
                    const int seg = sl >> 1, sub16 = sl & 1;
                    if ((ln >> 4) == sub16) {
                        const int u = ln & 15;
                        const float p00 = seg == 0 ? a[0][0][0] : seg == 1 ? a[0][0][1] : seg == 2 ? a[0][0][2] : a[0][0][3];
                        const float p01 = seg == 0 ? a[0][1][0] : seg == 1 ? a[0][1][1] : seg == 2 ? a[0][1][2] : a[0][1][3];
                        const float p02 = seg == 0 ? a[0][2][0] : seg == 1 ? a[0][2][1] : seg == 2 ? a[0][2][2] : a[0][2][3];
                        const float p10 = seg == 0 ? a[1][0][0] : seg == 1 ? a[1][0][1] : seg == 2 ? a[1][0][2] : a[1][0][3];
                        const float p11 = seg == 0 ? a[1][1][0] : seg == 1 ? a[1][1][1] : seg == 2 ? a[1][1][2] : a[1][1][3];
                        const float p12 = seg == 0 ? a[1][2][0] : seg == 1 ? a[1][2][1] : seg == 2 ? a[1][2][2] : a[1][2][3];
                        stg.pv.sP[u][2 * wp]     = make_float4(p00, p01, p02, p10);
                        stg.pv.sP[u][2 * wp + 1] = make_float4(p11, p12, 0.f, 0.f);
                    }
                    __syncwarp();
                    for (int u = 0; u < nv; u++) {
                        const float4 v = stg.pv.sVf[cur][u][ln];
                        const float4 p0 = stg.pv.sP[u][2 * wp], p1 = stg.pv.sP[u][2 * wp + 1];
                        if (act0 && b0 + u0 + u < n_w0) {
                            acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                            acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                            acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                        }
                        if (act1 && b0 + u0 + u < n_w1) {
                            acc[1][0].x += p0.w * v.x; acc[1][0].y += p0.w * v.y; acc[1][0].z += p0.w * v.z; acc[1][0].w += p0.w * v.w;
                            acc[1][1].x += p1.x * v.x; acc[1][1].y += p1.x * v.y; acc[1][1].z += p1.x * v.z; acc[1][1].w += p1.x * v.w;
                            acc[1][2].x += p1.y * v.x; acc[1][2].y += p1.y * v.y; acc[1][2].z += p1.y * v.z; acc[1][2].w += p1.y * v.w;
                        }
                    }
                }
                if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
            }
        }
        #undef CCG_V9_ISSUE_VH
        #undef CCG_V9_ISSUE_VF
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 2; m++) {
        const int s_tok = (m == 0) ? s0 : s1;
        if (m == 0 ? v0 : v1) {
            const int row = 2 * wp + m;
#pragma unroll
            for (int g = 0; g < 3; g++) {
                const float inv = sML[row][3 + g] > 0.f ? 1.f / sML[row][3 + g] : 0.f;
                const long oidx = p.o_off + (long)s_tok * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
                float4 out = make_float4(acc[m][g].x * inv, acc[m][g].y * inv, acc[m][g].z * inv, acc[m][g].w * inv);
                if (gate) {
                    const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                    out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
                }
                *reinterpret_cast<float4 *>(o + oidx) = out;
            }
        }
    }
}

template <bool LPT_GRID>
__global__ static void __launch_bounds__(256, 2)
ccg_relattn_pf_slid_h_k(const float *__restrict__ q, const __half *kc, const __half *vc,
                           float *__restrict__ o, const float *ks, const float *vs, const float *__restrict__ r,
                           const float *__restrict__ relp, const float *__restrict__ tau, const float *__restrict__ gate,
                           CcRelAttn p) {
    COLI_PDL_WAIT();
    constexpr int MT_T = 16, NT_T = 256;
    union Stage {
        uint4  sKh[2][4][146];
        float4 sKf[2][2][146];
        float  sRelp[16][146];
        struct {
            union {
                uint4  sVh[2][16][16];
                float4 sVf[2][16][32];
            };
            float4 sP[16][17];
        } pv;
    };
    __shared__ __align__(16) float4 sQ[MT_T][3][32];
    __shared__ float sR[MT_T][3][16];
    __shared__ float sML[MT_T][6];
    __shared__ int sBlk[6];
    __shared__ int sWpI[8][4];
    __shared__ float sWpF[8][2];
    __shared__ const __half *sPtrC[2];
    __shared__ const float *sPtrS[2];
    __shared__ __align__(16) Stage stg;

    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    {
        const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
        const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
        const int s_first = qt * MT_T, s_last = min(p.S - 1, s_first + MT_T - 1);
        const int s0 = s_first + 2 * wp, s1 = s0 + 1;
        const bool v0 = s0 < p.S, v1 = s1 < p.S;

#pragma unroll
        for (int it = 0; it < 6; it++) {
            const int e = tid + it * NT_T;
            const int m_ = e / 96, rem = e - m_ * 96, g = rem >> 5, d4 = rem & 31, tok = s_first + m_;
            if (tok < p.S)
                sQ[m_][g][d4] = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tok * p.q_row + (long)(3 * kvh + g) * 128 + 4 * d4);
        }
#pragma unroll
        for (int it = 0; it < 3; it++) {
            const int e = tid + it * NT_T;
            const int m_ = e / 48, rem = e - m_ * 48, g_ = rem >> 4, j_ = rem & 15, tok = s_first + m_;
            sR[m_][g_][j_] = (tok < p.S) ? r[p.r_off + (long)tok * p.r_row + (long)(3 * kvh + g_) * 16 + j_] : 0.f;
        }
        if (ln < 6) {
            const int m = ln >= 3 ? 1 : 0, g = ln >= 3 ? (ln - 3) : ln;
            const int tok = m ? s1 : s0;
            const bool vld = m ? v1 : v0;
            sML[2 * wp + m][g]     = (vld && p.has_sink) ? tau[p.sink_off + tok * p.H + (3 * kvh + g)] : -3.0e38f;
            sML[2 * wp + m][3 + g] = (vld && p.has_sink) ? 1.f : 0.f;
        }
        if (tid == 0) {
            const int qpf = p.pos_base + s_first, qpl = p.pos_base + s_last;
            const int t0f = p.window > 0 ? max(0, qpf - p.window + 1) : 0;
            const int t0l = p.window > 0 ? max(0, qpl - p.window + 1) : 0;
            sBlk[0] = qpl; sBlk[1] = t0f; sBlk[2] = t0l;
            sBlk[3] = qpf - t0f + 1; sBlk[4] = qpl - t0l + 1;
            sBlk[5] = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
            sPtrC[0] = kc + p.k_off + (long)kvh * p.cap * 128;
            sPtrS[0] = ks + p.ks_off + (long)kvh * 128;
            sPtrC[1] = vc + p.v_off + (long)kvh * p.cap * 128;
            sPtrS[1] = vs + p.vs_off + (long)kvh * 128;
        }
        __syncthreads();
        if (ln == 0) {
            const int qp0 = p.pos_base + s0, qp1 = p.pos_base + s1;
            const int t0_0 = p.window > 0 ? max(0, qp0 - p.window + 1) : 0;
            const int t0_1 = p.window > 0 ? max(0, qp1 - p.window + 1) : 0;
            sWpI[wp][0] = v0 ? (qp0 - t0_0 + 1) : 0;
            sWpI[wp][1] = v1 ? (qp1 - t0_1 + 1) : 0;
            sWpI[wp][2] = v0 ? (t0_0 - sBlk[1]) : 0;
            sWpI[wp][3] = v1 ? (t0_1 - sBlk[1]) : 0;
            sWpF[wp][0] = v0 ? tau[p.tau_off + s0] : 1.f;
            sWpF[wp][1] = v1 ? tau[p.tau_off + s1] : 1.f;
        }
        __syncwarp();
    }

    float4 acc[2][3];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int g = 0; g < 3; g++) acc[m][g] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int b0 = 0; b0 < sBlk[4]; b0 += 128) {
        const int t_min = sBlk[1] + b0;
        const int t_max = min(sBlk[2] + b0 + 127, sBlk[0]);
        const int n_keys = t_max - t_min + 1;
        const int cap_mask = sBlk[5];
        const bool past_h = (t_max < p.pos_base);
        const bool act0 = b0 < sWpI[wp][0], act1 = b0 < sWpI[wp][1];
        const bool any_act = act0 || act1;
        const bool both_full = act0 && act1 && (b0 + 128 <= sWpI[wp][0]) && (b0 + 128 <= sWpI[wp][1]);

        float a[2][3][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int g = 0; g < 3; g++) a[m][g][0] = a[m][g][1] = a[m][g][2] = a[m][g][3] = 0.f;

        if (past_h) {
            const int n_k4 = 4 * n_keys;
            #define CCG_S7_ISSUE_KH(BUF_, D0_) do { \
                const __half *kc_h_ = sPtrC[0]; \
                for (int e_ = tid; e_ < n_k4; e_ += NT_T) { \
                    const int k_idx_ = e_ >> 2, d8_ = e_ & 3, t_ = t_min + k_idx_; \
                    const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                    ink2_cp16_cg((unsigned)__cvta_generic_to_shared(&stg.sKh[BUF_][d8_][k_idx_]), kc_h_ + (long)rmod_ * 128 + (D0_) + 8 * d8_, true); \
                } \
                ink2_cp_commit(); \
            } while (0)
            CCG_S7_ISSUE_KH(0, 0); ink2_cp_wait<0>(); __syncthreads();
#pragma unroll 1
            for (int s_d = 0; s_d < 4; s_d++) {
                const int cur = s_d & 1, d4_base = s_d * 8;
                if (s_d < 3) CCG_S7_ISSUE_KH(cur ^ 1, (s_d + 1) * 32);
                if (any_act) {
                    const int kl0 = sWpI[wp][2] + ln, kl1 = sWpI[wp][3] + ln;
#pragma unroll
                    for (int d8 = 0; d8 < 4; d8++) {
                        uint4 u0 = stg.sKh[cur][d8][kl0],      u1 = stg.sKh[cur][d8][kl0 + 32],
                              u2 = stg.sKh[cur][d8][kl0 + 64], u3 = stg.sKh[cur][d8][kl0 + 96];
                        {
                            const int d4 = d4_base + 2 * d8;
                            float4 k0 = ccg_h2_to_f4(u0.x, u0.y), k1 = ccg_h2_to_f4(u1.x, u1.y),
                                   k2 = ccg_h2_to_f4(u2.x, u2.y), k3 = ccg_h2_to_f4(u3.x, u3.y);
#pragma unroll
                            for (int g = 0; g < 3; g++) {
                                const float4 qg = sQ[2 * wp][g][d4];
                                a[0][g][0] += qg.x * k0.x; a[0][g][1] += qg.x * k1.x; a[0][g][2] += qg.x * k2.x; a[0][g][3] += qg.x * k3.x;
                                a[0][g][0] += qg.y * k0.y; a[0][g][1] += qg.y * k1.y; a[0][g][2] += qg.y * k2.y; a[0][g][3] += qg.y * k3.y;
                                a[0][g][0] += qg.z * k0.z; a[0][g][1] += qg.z * k1.z; a[0][g][2] += qg.z * k2.z; a[0][g][3] += qg.z * k3.z;
                                a[0][g][0] += qg.w * k0.w; a[0][g][1] += qg.w * k1.w; a[0][g][2] += qg.w * k2.w; a[0][g][3] += qg.w * k3.w;
                            }
                            k0 = ccg_h2_to_f4(u0.z, u0.w); k1 = ccg_h2_to_f4(u1.z, u1.w);
                            k2 = ccg_h2_to_f4(u2.z, u2.w); k3 = ccg_h2_to_f4(u3.z, u3.w);
#pragma unroll
                            for (int g = 0; g < 3; g++) {
                                const float4 qg = sQ[2 * wp][g][d4 + 1];
                                a[0][g][0] += qg.x * k0.x; a[0][g][1] += qg.x * k1.x; a[0][g][2] += qg.x * k2.x; a[0][g][3] += qg.x * k3.x;
                                a[0][g][0] += qg.y * k0.y; a[0][g][1] += qg.y * k1.y; a[0][g][2] += qg.y * k2.y; a[0][g][3] += qg.y * k3.y;
                                a[0][g][0] += qg.z * k0.z; a[0][g][1] += qg.z * k1.z; a[0][g][2] += qg.z * k2.z; a[0][g][3] += qg.z * k3.z;
                                a[0][g][0] += qg.w * k0.w; a[0][g][1] += qg.w * k1.w; a[0][g][2] += qg.w * k2.w; a[0][g][3] += qg.w * k3.w;
                            }
                        }
                        if (kl1 != kl0) {
                            u0 = stg.sKh[cur][d8][kl1];      u1 = stg.sKh[cur][d8][kl1 + 32];
                            u2 = stg.sKh[cur][d8][kl1 + 64]; u3 = stg.sKh[cur][d8][kl1 + 96];
                        }
                        {
                            const int d4 = d4_base + 2 * d8;
                            float4 k0 = ccg_h2_to_f4(u0.x, u0.y), k1 = ccg_h2_to_f4(u1.x, u1.y),
                                   k2 = ccg_h2_to_f4(u2.x, u2.y), k3 = ccg_h2_to_f4(u3.x, u3.y);
#pragma unroll
                            for (int g = 0; g < 3; g++) {
                                const float4 qg = sQ[2 * wp + 1][g][d4];
                                a[1][g][0] += qg.x * k0.x; a[1][g][1] += qg.x * k1.x; a[1][g][2] += qg.x * k2.x; a[1][g][3] += qg.x * k3.x;
                                a[1][g][0] += qg.y * k0.y; a[1][g][1] += qg.y * k1.y; a[1][g][2] += qg.y * k2.y; a[1][g][3] += qg.y * k3.y;
                                a[1][g][0] += qg.z * k0.z; a[1][g][1] += qg.z * k1.z; a[1][g][2] += qg.z * k2.z; a[1][g][3] += qg.z * k3.z;
                                a[1][g][0] += qg.w * k0.w; a[1][g][1] += qg.w * k1.w; a[1][g][2] += qg.w * k2.w; a[1][g][3] += qg.w * k3.w;
                            }
                            k0 = ccg_h2_to_f4(u0.z, u0.w); k1 = ccg_h2_to_f4(u1.z, u1.w);
                            k2 = ccg_h2_to_f4(u2.z, u2.w); k3 = ccg_h2_to_f4(u3.z, u3.w);
#pragma unroll
                            for (int g = 0; g < 3; g++) {
                                const float4 qg = sQ[2 * wp + 1][g][d4 + 1];
                                a[1][g][0] += qg.x * k0.x; a[1][g][1] += qg.x * k1.x; a[1][g][2] += qg.x * k2.x; a[1][g][3] += qg.x * k3.x;
                                a[1][g][0] += qg.y * k0.y; a[1][g][1] += qg.y * k1.y; a[1][g][2] += qg.y * k2.y; a[1][g][3] += qg.y * k3.y;
                                a[1][g][0] += qg.z * k0.z; a[1][g][1] += qg.z * k1.z; a[1][g][2] += qg.z * k2.z; a[1][g][3] += qg.z * k3.z;
                                a[1][g][0] += qg.w * k0.w; a[1][g][1] += qg.w * k1.w; a[1][g][2] += qg.w * k2.w; a[1][g][3] += qg.w * k3.w;
                            }
                        }
                    }
                }
                if (s_d < 3) { ink2_cp_wait<0>(); __syncthreads(); }
            }
            #undef CCG_S7_ISSUE_KH
        } else {
            const int n_k2 = 2 * n_keys;
            #define CCG_S7_ISSUE_KF(BUF_, D0_) do { \
                const __half *kc_h_ = sPtrC[0]; const float *ks_h_ = sPtrS[0]; \
                for (int e_ = tid; e_ < n_k2; e_ += NT_T) { \
                    const int k_idx_ = e_ >> 1, d4_ = e_ & 1, t_ = t_min + k_idx_; \
                    const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                    const bool fr_ = (t_ < p.pos_base); \
                    const __half *sr_ = fr_ ? (kc_h_ + (long)rmod_ * 128 + (D0_) + 4 * d4_) : kc_h_; \
                    const float  *sn_ = !fr_ ? (ks_h_ + (long)(t_ - p.pos_base) * p.kv_row + (D0_) + 4 * d4_) : ks_h_; \
                    ccg_stage_kv4(&stg.sKf[BUF_][d4_][k_idx_], sr_, sn_, fr_, true); \
                } \
                ink2_cp_commit(); \
            } while (0)
            CCG_S7_ISSUE_KF(0, 0); ink2_cp_wait<0>(); __syncthreads();
#pragma unroll 1
            for (int s_d = 0; s_d < 16; s_d++) {
                const int cur = s_d & 1, d4_base = s_d * 2;
                if (s_d < 15) CCG_S7_ISSUE_KF(cur ^ 1, (s_d + 1) * 8);
                if (any_act) {
                    const int kl0 = sWpI[wp][2] + ln, kl1 = sWpI[wp][3] + ln;
#pragma unroll
                    for (int d4 = 0; d4 < 2; d4++) {
                        float4 k0 = stg.sKf[cur][d4][kl0],      k1 = stg.sKf[cur][d4][kl0 + 32],
                               k2 = stg.sKf[cur][d4][kl0 + 64], k3 = stg.sKf[cur][d4][kl0 + 96];
#pragma unroll
                        for (int g = 0; g < 3; g++) {
                            const float4 qg = sQ[2 * wp][g][d4_base + d4];
                            a[0][g][0] += qg.x * k0.x; a[0][g][1] += qg.x * k1.x; a[0][g][2] += qg.x * k2.x; a[0][g][3] += qg.x * k3.x;
                            a[0][g][0] += qg.y * k0.y; a[0][g][1] += qg.y * k1.y; a[0][g][2] += qg.y * k2.y; a[0][g][3] += qg.y * k3.y;
                            a[0][g][0] += qg.z * k0.z; a[0][g][1] += qg.z * k1.z; a[0][g][2] += qg.z * k2.z; a[0][g][3] += qg.z * k3.z;
                            a[0][g][0] += qg.w * k0.w; a[0][g][1] += qg.w * k1.w; a[0][g][2] += qg.w * k2.w; a[0][g][3] += qg.w * k3.w;
                        }
                        if (kl1 != kl0) {
                            k0 = stg.sKf[cur][d4][kl1];      k1 = stg.sKf[cur][d4][kl1 + 32];
                            k2 = stg.sKf[cur][d4][kl1 + 64]; k3 = stg.sKf[cur][d4][kl1 + 96];
                        }
#pragma unroll
                        for (int g = 0; g < 3; g++) {
                            const float4 qg = sQ[2 * wp + 1][g][d4_base + d4];
                            a[1][g][0] += qg.x * k0.x; a[1][g][1] += qg.x * k1.x; a[1][g][2] += qg.x * k2.x; a[1][g][3] += qg.x * k3.x;
                            a[1][g][0] += qg.y * k0.y; a[1][g][1] += qg.y * k1.y; a[1][g][2] += qg.y * k2.y; a[1][g][3] += qg.y * k3.y;
                            a[1][g][0] += qg.z * k0.z; a[1][g][1] += qg.z * k1.z; a[1][g][2] += qg.z * k2.z; a[1][g][3] += qg.z * k3.z;
                            a[1][g][0] += qg.w * k0.w; a[1][g][1] += qg.w * k1.w; a[1][g][2] += qg.w * k2.w; a[1][g][3] += qg.w * k3.w;
                        }
                    }
                }
                if (s_d < 15) { ink2_cp_wait<0>(); __syncthreads(); }
            }
            #undef CCG_S7_ISSUE_KF
        }
        __syncthreads();

        const int d_min = max(0, sBlk[3] - b0 - 128), d_max = (sBlk[4] - 1) - b0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT_T) {
                const int j = e / n_rel, u = e - j * n_rel;
                stg.sRelp[j][u] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = sWpI[wp][m];
                    const float ts_w = sWpF[wp][m];
                    const int cnt = both_full ? 128 : min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int jk = ln + 32 * c;
                        if (both_full || jk < cnt) {
                            const int dist = (nw - 1) - b0 - jk;
                            float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
                            if (dist < p.ext) {
                                const int ru = dist - d_min;
#pragma unroll
                                for (int j = 0; j < 16; j++) {
                                    const float rv = stg.sRelp[j][ru];
                                    b0_ += sR[row][0][j] * rv; b1_ += sR[row][1][j] * rv; b2_ += sR[row][2][j] * rv;
                                }
                            }
                            a[m][0][c] = ts_w * (a[m][0][c] * p.scale + b0_);
                            a[m][1][c] = ts_w * (a[m][1][c] * p.scale + b1_);
                            a[m][2][c] = ts_w * (a[m][2][c] * p.scale + b2_);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (m == 0 ? act0 : act1) {
                    const int nw = sWpI[wp][m];
                    const float ts_w = sWpF[wp][m];
                    const int cnt = both_full ? 128 : min(128, nw - b0);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (both_full || ln + 32 * c < cnt) {
                            a[m][0][c] = ts_w * __fmaf_rn(a[m][0][c], p.scale, 0.f);
                            a[m][1][c] = ts_w * __fmaf_rn(a[m][1][c], p.scale, 0.f);
                            a[m][2][c] = ts_w * __fmaf_rn(a[m][2][c], p.scale, 0.f);
                        } else { a[m][0][c] = a[m][1][c] = a[m][2][c] = -3.0e38f; }
                    }
                }
            }
        }

        const int n_slabs = (n_keys + 15) >> 4;
        #define CCG_S7_ISSUE_VH(BUF_, U0_) do { \
            const __half *vc_h_ = sPtrC[1]; \
            const int u_ = tid >> 4, d8_ = tid & 15; \
            const bool ok_ = ((U0_) + u_) < n_keys; \
            const int t_ = t_min + (ok_ ? ((U0_) + u_) : 0); \
            const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
            const __half *src_ = ok_ ? (vc_h_ + (long)rmod_ * 128 + 8 * d8_) : vc_h_; \
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(&stg.pv.sVh[BUF_][u_][d8_]), src_, ok_); \
            ink2_cp_commit(); \
        } while (0)
        #define CCG_S7_ISSUE_VF(BUF_, U0_) do { \
            const __half *vc_h_ = sPtrC[1]; const float *vs_h_ = sPtrS[1]; \
            _Pragma("unroll") \
            for (int it_ = 0; it_ < 2; it_++) { \
                const int e_ = tid + it_ * NT_T, u_ = e_ >> 5, d4_ = e_ & 31; \
                const bool ok_ = ((U0_) + u_) < n_keys; \
                const int t_ = t_min + (ok_ ? ((U0_) + u_) : 0); \
                const int rmod_ = cap_mask >= 0 ? (t_ & cap_mask) : (t_ % p.cap); \
                const bool fr_ = (t_ < p.pos_base); \
                const __half *sr_ = ok_ && fr_ ? (vc_h_ + (long)rmod_ * 128 + 4 * d4_) : vc_h_; \
                const float  *sn_ = ok_ && !fr_ ? (vs_h_ + (long)(t_ - p.pos_base) * p.kv_row + 4 * d4_) : vs_h_; \
                ccg_stage_kv4(&stg.pv.sVf[BUF_][u_][d4_], sr_, sn_, fr_, ok_); \
            } \
            ink2_cp_commit(); \
        } while (0)

        if (past_h) CCG_S7_ISSUE_VH(0, 0);
        else        CCG_S7_ISSUE_VF(0, 0);

#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m == 0 ? act0 : act1) {
                const int nw = sWpI[wp][m];
                const int cnt = both_full ? 128 : min(128, nw - b0), row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    float mx = ccg_warp_max_ord(fmaxf(fmaxf(a[m][g][0], a[m][g][2]), fmaxf(a[m][g][1], a[m][g][3])));
                    const float mg = sML[row][g], mn = fmaxf(mg, mx);
                    if (both_full) {
                        a[m][g][0] = expf(a[m][g][0] - mn); a[m][g][1] = expf(a[m][g][1] - mn);
                        a[m][g][2] = expf(a[m][g][2] - mn); a[m][g][3] = expf(a[m][g][3] - mn);
                    } else {
                        a[m][g][0] = (ln      < cnt) ? expf(a[m][g][0] - mn) : 0.f;
                        a[m][g][1] = (ln + 32 < cnt) ? expf(a[m][g][1] - mn) : 0.f;
                        a[m][g][2] = (ln + 64 < cnt) ? expf(a[m][g][2] - mn) : 0.f;
                        a[m][g][3] = (ln + 96 < cnt) ? expf(a[m][g][3] - mn) : 0.f;
                    }
                    float smv = (a[m][g][0] + a[m][g][2]) + (a[m][g][1] + a[m][g][3]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) smv += __shfl_down_sync(0xffffffffu, smv, off);
                    smv = __shfl_sync(0xffffffffu, smv, 0);
                    const float corr = expf(mg - mn);
                    __syncwarp();
                    if (ln == 0) { sML[row][g] = mn; sML[row][3 + g] = sML[row][3 + g] * corr + smv; }
                    acc[m][g].x *= corr; acc[m][g].y *= corr; acc[m][g].z *= corr; acc[m][g].w *= corr;
                }
            }
        }
        ink2_cp_wait<0>(); __syncthreads();

#pragma unroll 1
        for (int sl = 0; sl < n_slabs; sl++) {
            const int cur = sl & 1, u0 = sl * 16, nv = min(16, n_keys - u0);
            if (sl + 1 < n_slabs) {
                if (past_h) CCG_S7_ISSUE_VH(cur ^ 1, u0 + 16);
                else        CCG_S7_ISSUE_VF(cur ^ 1, u0 + 16);
            }
            if (any_act) {
                const int ko0_ = sWpI[wp][2], ko1_ = sWpI[wp][3];
                const int cnt0 = act0 ? min(128, sWpI[wp][0] - b0) : 0;
                const int cnt1 = act1 ? min(128, sWpI[wp][1] - b0) : 0;
                if (ln < 16) {
                    stg.pv.sP[ln][2 * wp]     = make_float4(0.f, 0.f, 0.f, 0.f);
                    stg.pv.sP[ln][2 * wp + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
                __syncwarp();
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int j = ln + 32 * c;
                    if (act0 && j < cnt0) {
                        const int u = j + ko0_ - u0;
                        if ((unsigned)u < 16u) stg.pv.sP[u][2 * wp]     = make_float4(a[0][0][c], a[0][1][c], a[0][2][c], 0.f);
                    }
                    if (act1 && j < cnt1) {
                        const int u = j + ko1_ - u0;
                        if ((unsigned)u < 16u) stg.pv.sP[u][2 * wp + 1] = make_float4(a[1][0][c], a[1][1][c], a[1][2][c], 0.f);
                    }
                }
                __syncwarp();
                const bool full16 = act0 && act1 && (u0 >= ko0_) && (u0 >= ko1_) &&
                                    (u0 + 16 <= ko0_ + cnt0) && (u0 + 16 <= ko1_ + cnt1);
                if (full16) {
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        float4 vc_;
                        if (past_h) {
                            const uint2 uv = reinterpret_cast<const uint2 *>(stg.pv.sVh[cur][u])[ln];
                            vc_ = ccg_h2_to_f4(uv.x, uv.y);
                        } else {
                            vc_ = stg.pv.sVf[cur][u][ln];
                        }
                        const float4 p0c = stg.pv.sP[u][2 * wp], p1c = stg.pv.sP[u][2 * wp + 1];
                        acc[0][0].x += p0c.x * vc_.x; acc[0][1].x += p0c.y * vc_.x; acc[0][2].x += p0c.z * vc_.x;
                        acc[1][0].x += p1c.x * vc_.x; acc[1][1].x += p1c.y * vc_.x; acc[1][2].x += p1c.z * vc_.x;
                        acc[0][0].y += p0c.x * vc_.y; acc[0][1].y += p0c.y * vc_.y; acc[0][2].y += p0c.z * vc_.y;
                        acc[1][0].y += p1c.x * vc_.y; acc[1][1].y += p1c.y * vc_.y; acc[1][2].y += p1c.z * vc_.y;
                        acc[0][0].z += p0c.x * vc_.z; acc[0][1].z += p0c.y * vc_.z; acc[0][2].z += p0c.z * vc_.z;
                        acc[1][0].z += p1c.x * vc_.z; acc[1][1].z += p1c.y * vc_.z; acc[1][2].z += p1c.z * vc_.z;
                        acc[0][0].w += p0c.x * vc_.w; acc[0][1].w += p0c.y * vc_.w; acc[0][2].w += p0c.z * vc_.w;
                        acc[1][0].w += p1c.x * vc_.w; acc[1][1].w += p1c.y * vc_.w; acc[1][2].w += p1c.z * vc_.w;
                    }
                } else {
                    const int u_lo = max(0, min(act0 ? ko0_ : 1000, act1 ? ko1_ : 1000) - u0);
                    const int u_hi = min(nv, max(act0 ? ko0_ + cnt0 : 0, act1 ? ko1_ + cnt1 : 0) - u0);
                    for (int u = u_lo; u < u_hi; u++) {
                        float4 v;
                        if (past_h) {
                            const uint2 uv = reinterpret_cast<const uint2 *>(stg.pv.sVh[cur][u])[ln];
                            v = ccg_h2_to_f4(uv.x, uv.y);
                        } else {
                            v = stg.pv.sVf[cur][u][ln];
                        }
                        const float4 p0 = stg.pv.sP[u][2 * wp], p1 = stg.pv.sP[u][2 * wp + 1];
                        if (act0 && (u0 + u >= ko0_) && (u0 + u < ko0_ + cnt0)) {
                            acc[0][0].x += p0.x * v.x; acc[0][0].y += p0.x * v.y; acc[0][0].z += p0.x * v.z; acc[0][0].w += p0.x * v.w;
                            acc[0][1].x += p0.y * v.x; acc[0][1].y += p0.y * v.y; acc[0][1].z += p0.y * v.z; acc[0][1].w += p0.y * v.w;
                            acc[0][2].x += p0.z * v.x; acc[0][2].y += p0.z * v.y; acc[0][2].z += p0.z * v.z; acc[0][2].w += p0.z * v.w;
                        }
                        if (act1 && (u0 + u >= ko1_) && (u0 + u < ko1_ + cnt1)) {
                            acc[1][0].x += p1.x * v.x; acc[1][0].y += p1.x * v.y; acc[1][0].z += p1.x * v.z; acc[1][0].w += p1.x * v.w;
                            acc[1][1].x += p1.y * v.x; acc[1][1].y += p1.y * v.y; acc[1][1].z += p1.y * v.z; acc[1][1].w += p1.y * v.w;
                            acc[1][2].x += p1.z * v.x; acc[1][2].y += p1.z * v.y; acc[1][2].z += p1.z * v.z; acc[1][2].w += p1.z * v.w;
                        }
                    }
                }
            }
            if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
        }
        #undef CCG_S7_ISSUE_VH
        #undef CCG_S7_ISSUE_VF
        __syncthreads();
    }

    {
        const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
        const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
        const int s_base = qt * MT_T + 2 * wp;
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const int s_tok = s_base + m;
            if (s_tok < p.S) {
                const int row = 2 * wp + m;
#pragma unroll
                for (int g = 0; g < 3; g++) {
                    const float inv = sML[row][3 + g] > 0.f ? 1.f / sML[row][3 + g] : 0.f;
                    const long oidx = p.o_off + (long)s_tok * p.o_row + (long)(3 * kvh + g) * 128 + 4 * ln;
                    float4 out = make_float4(acc[m][g].x * inv, acc[m][g].y * inv, acc[m][g].z * inv, acc[m][g].w * inv);
                    if (gate) {
                        const float4 gv = *reinterpret_cast<const float4 *>(gate + oidx);
                        out.x *= cc_sig(gv.x); out.y *= cc_sig(gv.y); out.z *= cc_sig(gv.z); out.w *= cc_sig(gv.w);
                    }
                    *reinterpret_cast<float4 *>(o + oidx) = out;
                }
            }
        }
    }
}

/* ---- the launchers ------------------------------------------------------------------------------- */

static unsigned g_cc_relattn_carve_set = 0;
static unsigned g_cc_relattn_glob_long_ok = 0;
static unsigned g_cc_relattn_glob_long_h_ok = 0;
static inline void cc_relattn_carve_init(CcCtx *c) {
    if (!c || c->major < 8) return;
    if (c->device >= 0 && c->device < 32 && !(g_cc_relattn_carve_set & (1u << c->device))) {
        cudaFuncSetAttribute(ccg_relattn_pf_glob_h_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_h_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_h_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<16, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<8,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<4,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<16, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<8,  __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_ink2_relattn_pf_k<4,  __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_ring_k<8, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_ring_k<4, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_ring_k<8, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_ring_k<4, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<false, false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<true,  false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_k<true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_k<8,  128, 3, 138, 9,  true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<false, float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sizeof(CcRelAttnGlobalLongSmem)) == cudaSuccess &&
            cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<false, float>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess &&
            cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<true, float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sizeof(CcRelAttnGlobalLongSmem)) == cudaSuccess &&
            cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<true, float>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess) {
            g_cc_relattn_glob_long_ok |= 1u << c->device;
        }
        if (cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<false, __half>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sizeof(CcRelAttnGlobalLongSmem)) == cudaSuccess &&
            cudaFuncSetAttribute(ccg_relattn_pf_glob_long_k<false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess) {
            g_cc_relattn_glob_long_h_ok |= 1u << c->device;
        }
        (void)cudaGetLastError();
        g_cc_relattn_carve_set |= 1u << c->device;
    }
}
#endif

static int cc_relattn_adec_ensure(CcCtx *c, size_t need) {
    if (need <= c->adec_bytes) return 1;
    if (c->adec) {
        if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "relattn scratch")) return 0; cc_adec_reap(c); }
        c->adec_old[c->adec_n_old++] = c->adec;
    }
    c->adec = nullptr; c->adec_bytes = 0;
    size_t want = need + need / 2;
    if (cudaMalloc((void **)&c->adec, want) == cudaSuccess) { c->adec_bytes = want; return 1; }
    c->adec = nullptr; (void)cudaGetLastError();
    return 0;
}

static int cc_relattn_impl(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *q8_out, CcBuf *kvs, CcBuf *r, CcBuf *relp,
                           CcBuf *tau, CcBuf *gate, CcBuf *pos_dev, const CcRelAttn *p, int force_split, int nc_grid) {
    CcCtx *c = live();
    if (!c || !p || p->hd > 256 || p->hd < 1 || p->d_rel > 64 || p->d_rel < 0 || p->KVH < 1 || p->H % p->KVH || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    const float *gp = gate ? fp(gate) : nullptr;
    const int *pdp = pos_dev ? (const int *)fp(pos_dev) : nullptr;
    const __half *kch = (const __half *)fp(kc), *vch = (const __half *)fp(vc);
    uint4 *q8p = nullptr;
    float *gdxp = nullptr;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (q8_out && p->S == 1 && p->hd == 128) {
        const size_t q8_need = (size_t)ccg_bd_xq_row(p->H * 128) * 16 + (size_t)(p->H * 4) * 4;
        if (q8_out->bytes >= q8_need) {
            q8p = (uint4 *)fpw(q8_out);
            gdxp = reinterpret_cast<float *>(q8p + (size_t)ccg_bd_xq_row(p->H * 128));
        }
    }
#endif
    const int split = cc_relattn_split();
    const int nmax_dev = p->window > 0 ? p->window : p->pos_base + p->S;
    const int nc_dev = (nmax_dev + 127) / 128;
    const int do_split = force_split >= 0 ? force_split : (split && p->S <= 8 && nc_dev >= 2);
    /* Tests can compare tiled GQA-3 attention with the plain GQA-3 kernels on the same card. */
    static int fast_on = -1, tiled = 1;
    if (fast_on < 0 || ink2_sw_test()) {
        fast_on = ink2_sw_on(getenv("COLI_CUDA_RELATTN_FAST"));
        tiled = ink2_sw_test() ? ink2_sw_on(getenv("COLI_CUDA_RELATTN_GQA3_TILES")) : 1;
    }
    int fast_gqa3 = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    fast_gqa3 = fast_on && c->major == 8 && c->minor == 9 && p->hd == 128 && p->d_rel == 16 &&
                p->H == p->KVH * 3 && p->ext > 0 &&
                (((p->q_off | p->q_row | p->o_off | p->o_row | p->k_off | p->v_off | p->ks_off | p->vs_off | p->kv_row) & 3) == 0) &&
                ((((uintptr_t)fp(q) | (uintptr_t)fp(kc) | (uintptr_t)fp(vc) | (uintptr_t)fp(kvs) | (uintptr_t)fpw(o) | (uintptr_t)gp) & 15) == 0);
    if (fast_gqa3) cc_relattn_carve_init(c);
#endif
    if (q8_out && (!fast_gqa3 || !q8p)) return -1;
    if (do_split) {
        const int nact = p->window > 0 && p->window < p->pos_base + p->S ? p->window : p->pos_base + p->S;
        const int nc = nc_grid > 0 ? nc_grid : (fast_on ? (nact > 0 ? (nact + 127) / 128 : 1) : nc_dev);
        const size_t need = (size_t)p->S * p->H * nc * (p->hd + 2) * sizeof(float);
        if (cc_relattn_adec_ensure(c, need) && c->adec) {
            if (g_cc_rel16)
                coli_launch(ccg_relattn_k<__half>, dim3((unsigned)p->H, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p, c->adec);
            else
                coli_launch(ccg_relattn_k<float>, dim3((unsigned)p->H, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                            fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p, c->adec);
            coli_launch(ccg_relattn_join_k, dim3((unsigned)p->H, (unsigned)p->S), p->hd <= 128 ? 128u : 256u, 0, c->stream,
                        (const float *)c->adec, fp(tau), fpw(o), gp, *p, nc);
            return launched(c, "relattn split");
        }
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (fast_gqa3) {
        if (tiled && p->S > 64) {
            const bool no_slide = (p->window <= 0) || (p->pos_base + p->S <= p->window);
            const bool lpt_grid = (p->pos_base == 0);
            if (no_slide) {
                const bool long_ok = c->device >= 0 && c->device < 32 &&
                                    ((g_cc_rel16 ? g_cc_relattn_glob_long_h_ok : g_cc_relattn_glob_long_ok) & (1u << c->device));
                if (long_ok && p->S > 512 && p->pos_base >= 2048) {
                    if (g_cc_rel16)
                        coli_launch((ccg_relattn_pf_glob_long_k<false, __half>), dim3((unsigned)((p->S + 35) / 36), (unsigned)p->KVH), 384,
                                    sizeof(CcRelAttnGlobalLongSmem), c->stream,
                                    fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    else
                        coli_launch((ccg_relattn_pf_glob_long_k<false, float>), dim3((unsigned)((p->S + 35) / 36), (unsigned)p->KVH), 384,
                                    sizeof(CcRelAttnGlobalLongSmem), c->stream,
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    return launched(c, "relattn pf glob long");
                }
                const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
                if (lpt_grid) {
                    if (g_cc_rel16)
                        coli_launch((ccg_relattn_pf_glob_k<true, false, __half>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                    fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    else
                        coli_launch((ccg_relattn_pf_glob_k<true, false, float>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                } else {
                    if (g_cc_rel16)
                        coli_launch((ccg_relattn_pf_glob_k<false, false, __half>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                    fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    else
                        coli_launch((ccg_relattn_pf_glob_k<false, false, float>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                }
                return launched(c, "relattn pf glob");
            }
            if (p->S <= 200) {
                const unsigned nqt8 = (unsigned)((p->S + 7) / 8);
                if (lpt_grid) {
                    if (g_cc_rel16)
                        coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, true, false, __half>), dim3((unsigned)p->KVH, nqt8), 128, 0, c->stream,
                                    fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    else
                        coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, true, false, float>), dim3((unsigned)p->KVH, nqt8), 128, 0, c->stream,
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                } else {
                    if (g_cc_rel16)
                        coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, false, false, __half>), dim3(nqt8, (unsigned)p->KVH), 128, 0, c->stream,
                                    fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                    else
                        coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, false, false, float>), dim3(nqt8, (unsigned)p->KVH), 128, 0, c->stream,
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                }
                return launched(c, "relattn pf slid mt8");
            }
            const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
            if (lpt_grid) {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true, false, __half>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true, false, float>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            } else {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, __half>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, float>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            }
            return launched(c, "relattn pf slid mt16");
        }
        if (p->S > 512) {
            if (g_cc_rel16) coli_launch((ccg_ink2_relattn_pf_k<16, __half>), dim3((unsigned)((p->S + 15) / 16), (unsigned)p->KVH), 512, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_ink2_relattn_pf_k<16, float>),  dim3((unsigned)((p->S + 15) / 16), (unsigned)p->KVH), 512, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
        } else if (p->S > 64) {
            if (g_cc_rel16) coli_launch((ccg_ink2_relattn_pf_k<8, __half>), dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_ink2_relattn_pf_k<8, float>),  dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
        } else {
            if (g_cc_rel16) coli_launch((ccg_ink2_relattn_pf_k<4, __half>), dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_ink2_relattn_pf_k<4, float>),  dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
        }
        return launched(c, "relattn pf gqa3");
    }
#endif
    if (g_cc_rel16)
        coli_launch(ccg_relattn_k<__half>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs),
                    fp(r), fp(relp), fp(tau), gp, *p, (float *)nullptr);
    else
        coli_launch(ccg_relattn_k<float>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs),
                    fp(r), fp(relp), fp(tau), gp, *p, (float *)nullptr);
    return launched(c, "relattn");
}

static int cc_relattn_gated(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *kvs, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p) {
    return cc_relattn_impl(q, kc, vc, o, nullptr, kvs, r, relp, tau, gate, nullptr, p, -1, 0);
}

static int cc_ink2_relattn_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                              CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !p || !q || !kc || !vc || !kc_new || !vc_new || !o || !r || !relp || !tau ||
        p->hd != 128 || p->d_rel != 16 || p->KVH < 1 || p->H != p->KVH * 3 || p->ext <= 0 || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    const float *gp = gate ? fp(gate) : nullptr;
    if ((((p->q_off | p->q_row | p->o_off | p->o_row | p->k_off | p->v_off) & 3) != 0) ||
        (g_cc_rel16 && (((p->ks_off | p->vs_off | p->kv_row) & 3) != 0)) ||
        ((((uintptr_t)fp(q) | (uintptr_t)fp(kc) | (uintptr_t)fp(vc) | (uintptr_t)fp(kc_new) |
           (uintptr_t)fp(vc_new) | (uintptr_t)fpw(o) | (uintptr_t)gp) & 15) != 0)) return 0;
    if (c->major >= 8) cc_relattn_carve_init(c);
    const bool no_slide = (p->window <= 0) || (p->pos_base + p->S <= p->window);
    const bool lpt_grid = (p->pos_base == 0);
    const bool use_tc = ink2_prefill_conv_kv_on();
    const __half *kch = (const __half *)fp(kc), *vch = (const __half *)fp(vc);
    auto maybe_disc4 = [&]() {
        const int d_on = ink2_prefill_moe_tiles_on() && ink2_prefill_visit_major_on();
        if (!d_on || !ink2_prefill_super_batch_on() || p->S < 1024 || c->major < 8) return;
        auto align_r = [](void *ptr, size_t bytes, char **po, size_t *no) {
            const uintptr_t a0 = ((uintptr_t)ptr + 127u) & ~(uintptr_t)127u;
            const uintptr_t a1 = ((uintptr_t)ptr + bytes) & ~(uintptr_t)127u;
            *po = reinterpret_cast<char *>(a0);
            *no = (a1 > a0) ? (size_t)((a1 - a0) >> 7) : 0u;
        };
        char *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
        size_t n0 = 0, n1 = 0, n2 = 0, n3 = 0;
        const size_t q_b = (size_t)p->S * (size_t)(p->H * p->hd) * sizeof(float);
        const size_t r_b = (size_t)p->S * (size_t)(p->H * p->d_rel) * sizeof(float);
        align_r((void *)(fp(q) + p->q_off), q_b, &p0, &n0);
        if (gate) align_r((void *)(fp(gate) + p->o_off), q_b, &p1, &n1);
        align_r((void *)(fp(r) + p->r_off), r_b, &p2, &n2);
        if (g_cc_rel16 && kc_new == vc_new) {
            const size_t kvs_b = ((size_t)p->vs_off + (size_t)p->S * (size_t)p->kv_row) * sizeof(float);
            align_r((void *)fp(kc_new), kvs_b, &p3, &n3);
        }
        const size_t tot = n0 + n1 + n2 + n3;
        if (tot > 0) {
            unsigned gx = (unsigned)((tot + 255u) >> 8);
            if (gx > 1024u) gx = 1024u;
            coli_launch(ccg_ink2_discard_l2_4_k, gx, 256, 0, c->stream, p0, n0, p1, n1, p2, n2, p3, n3);
        }
    };
    if (use_tc && p->S > 64 && c->major >= 8 && c->device >= 0 && c->device < 32) {
        const bool kv_stage = g_cc_rel16 && (((p->k_off | p->v_off) & 7) == 0) && ink2_prefill_fp16_stage_on();
        if (no_slide) {
            if (kv_stage && !lpt_grid) {
                const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
                coli_launch(ccg_relattn_pf_glob_h_k<false>, dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                maybe_disc4();
                return launched(c, "ink2 relattn pf glob h");
            }
            const bool long_ok = ((g_cc_rel16 ? g_cc_relattn_glob_long_h_ok : g_cc_relattn_glob_long_ok) & (1u << c->device)) != 0;
            if (long_ok && p->S > 512 && p->pos_base >= 2048) {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_glob_long_k<false, __half>), dim3((unsigned)((p->S + 35) / 36), (unsigned)p->KVH), 384,
                                sizeof(CcRelAttnGlobalLongSmem), c->stream,
                                fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_glob_long_k<true, float>), dim3((unsigned)((p->S + 35) / 36), (unsigned)p->KVH), 384,
                                sizeof(CcRelAttnGlobalLongSmem), c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                maybe_disc4();
                return launched(c, "ink2 relattn pf glob long");
            }
            const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
            if (lpt_grid) {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_glob_k<true, false, __half>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_glob_k<true, true, float>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            } else {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_glob_k<false, false, __half>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_glob_k<false, true, float>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            }
            maybe_disc4();
            return launched(c, "ink2 relattn pf glob");
        }
        if (p->S <= 200) {
            const unsigned nqt8 = (unsigned)((p->S + 7) / 8);
            if (lpt_grid) {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, true, false, __half>), dim3((unsigned)p->KVH, nqt8), 128, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, true, true, float>), dim3((unsigned)p->KVH, nqt8), 128, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            } else {
                if (g_cc_rel16)
                    coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, false, false, __half>), dim3(nqt8, (unsigned)p->KVH), 128, 0, c->stream,
                                fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
                else
                    coli_launch((ccg_relattn_pf_slid_k<8, 128, 3, 138, 9, false, true, float>), dim3(nqt8, (unsigned)p->KVH), 128, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            }
            maybe_disc4();
            return launched(c, "ink2 relattn pf slid mt8");
        }
        const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
        if (kv_stage) {
            if (lpt_grid)
                coli_launch(ccg_relattn_pf_slid_h_k<true>, dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            else
                coli_launch(ccg_relattn_pf_slid_h_k<false>, dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            maybe_disc4();
            return launched(c, "ink2 relattn pf slid h");
        }
        if (lpt_grid) {
            if (g_cc_rel16)
                coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true, false, __half>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            else
                coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, true, true, float>), dim3((unsigned)p->KVH, nqt16), 256, 0, c->stream,
                            fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
        } else {
            if (g_cc_rel16)
                coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, false, __half>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
            else
                coli_launch((ccg_relattn_pf_slid_k<16, 256, 2, 146, 17, false, true, float>), dim3(nqt16, (unsigned)p->KVH), 256, 0, c->stream,
                            fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
        }
        maybe_disc4();
        return launched(c, "ink2 relattn pf slid mt16");
    }
    if (p->S > 64) {
        if (g_cc_rel16)
            coli_launch((ccg_relattn_pf_ring_k<8, false, __half>), dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream,
                        fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
        else
            coli_launch((ccg_relattn_pf_ring_k<8, true, float>), dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream,
                        fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
    } else {
        if (g_cc_rel16)
            coli_launch((ccg_relattn_pf_ring_k<4, false, __half>), dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream,
                        fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
        else
            coli_launch((ccg_relattn_pf_ring_k<4, true, float>), dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream,
                        fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p);
    }
    return launched(c, "ink2 relattn pf ring");
#else
    (void)q; (void)kc; (void)vc; (void)kc_new; (void)vc_new; (void)o; (void)r; (void)relp; (void)tau; (void)gate; (void)p; return 0;
#endif
}

static int cc_ink2_relattn_qr_f16o_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                      CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                                      int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !p || !q || !kc || !vc || !kc_new || !vc_new || !o || !r || !relp || !tau ||
        qc_off < 0 || rc_off < 0 ||
        p->hd != 128 || p->d_rel != 16 || p->KVH < 1 || p->H != p->KVH * 3 || p->ext <= 0 || p->cap < 1) return 0;
    if (p->S <= 0) return 1;
    const float *gp = gate ? fp(gate) : nullptr;
    const bool align_ok = (((p->q_off | p->q_row | p->o_off | p->o_row | p->k_off | p->v_off) & 3) == 0) &&
                          (!g_cc_rel16 || (((p->ks_off | p->vs_off | p->kv_row) & 3) == 0)) &&
                          ((((uintptr_t)fp(q) | (uintptr_t)fp(kc) | (uintptr_t)fp(vc) | (uintptr_t)fp(kc_new) |
                             (uintptr_t)fp(vc_new) | (uintptr_t)fpw(o) | (uintptr_t)gp) & 15) == 0);
    if (!align_ok) return 0;
    return cc_ink2_qr_clip_pf(q, r, relp, p->S, p->H, qc_off, rc_off, qk_thr, rel_thr) &&
           cc_ink2_relattn_pf(q, kc, vc, kc_new, vc_new, o, r, relp, tau, gate, p);
#else
    (void)q; (void)kc; (void)vc; (void)kc_new; (void)vc_new; (void)o; (void)r; (void)relp; (void)tau; (void)gate; (void)p;
    (void)qc_off; (void)rc_off; (void)qk_thr; (void)rel_thr; (void)o_is_f16; return 0;
#endif
}

static int cc_ink2_relattn_qr_pf(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *kc_new, CcBuf *vc_new, CcBuf *o,
                                 CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate, const CcRelAttn *p,
                                 int qc_off, int rc_off, float qk_thr, float rel_thr) {
    return cc_ink2_relattn_qr_f16o_pf(q, kc, vc, kc_new, vc_new, o, r, relp, tau, gate, p, qc_off, rc_off, qk_thr, rel_thr, 0);
}
