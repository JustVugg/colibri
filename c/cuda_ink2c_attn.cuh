/* cuda_ink2c_attn.cuh -- Inkling-2's attention (relative positions, GQA-3, a sink), included by cuda_inkc.cuh
 * after the projections: the prompt's kernels (several tokens a warp, then one pass on the tensor cores), a
 * decode row's kernels (split over the positions and joined, or a single tile), and their launchers.
 * cc_relattn_impl picks the kernel; Inkling's cc_relattn, in cuda_inkc.cuh, calls it. */

/* ---- switches ------------------------------------------------------------------------------------ */

/* COLI_CUDA_INK2_DECODE_ATTN_TILES (12): a decode row's attention over at most this many tiles of 128 positions
 * runs as one block a head (head_s1's kernels), a longer one split over the positions and joined */
static inline int cc_ink2_decode_attn_tiles(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) {
        const char *e = getenv("COLI_CUDA_INK2_DECODE_ATTN_TILES");
        const int n = (e && *e) ? atoi(e) : 12;
        v = n < 0 ? 0 : n;
    }
    return v;
}
/* COLI_CUDA_INK2_DECODE_ATTN_BATCH=0: head_s1 loads a tile's rows one after another (ccg_relattn_head_s1_k, not
 * the batched ccg_relattn_head_s1_b_k) */
static inline int cc_ink2_decode_attn_batch_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_DECODE_ATTN_BATCH"));
    return v;
}
/* COLI_CUDA_INK2_DECODE_ATTN_PIPE=0: the split attention loads and converts a slab before computing it
 * (ccg_relattn_dec_gqa3_slab_k<__half>, not ccg_relattn_dec_gqa3_slab_pre_k with the next slab's loads in flight) */
static inline int cc_ink2_decode_attn_pipe_on(void) {
    static int v = -1;
    if (v < 0 || ink2_sw_test()) v = ink2_sw_on(getenv("COLI_CUDA_INK2_DECODE_ATTN_PIPE"));
    return v;
}

/* ---- the prompt's attention ---------------------------------------------------------------------- */

#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
template <int MT, typename KT = float>
__global__ static void __launch_bounds__(32 * MT, MT == 16 ? 2 : 3)
ccg_relattn_pf_k(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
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

/* the attention in one pass on the BF16 tensor cores (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32), for
 * Inkling-2 (hd = 128, G = H/KVH = 3, d_rel = 16): Q stays in registers across every key block; the relative-position
 * bias, tau, the sink, the online softmax and the output's sums in exact FP32; no spills */
template <bool IS_SLID, int NW, int MINB, bool LPT_GRID, bool RING_NEW = false, typename KT = __half>
__global__ static void __launch_bounds__(32 * NW, MINB)
ccg_relattn_pf_tc_bf16_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                         float *__restrict__ o, const float *ks, const float *vs,
                         const float *__restrict__ r_in, const float *__restrict__ relp,
                         const float *__restrict__ tau, const float *__restrict__ gate, CcRelAttn p) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int NT = 32 * NW, BR = 16 * NW, TPB = BR / 3, BC = 32, HD = 128, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    union StageU {
        uint16_t sQ[BR * HD];
        struct {
            uint16_t sK[BC * HD];
            uint16_t sV[BC * HD];
            float    sRelp[68][17];
        } kv;
    };
    __shared__ __align__(16) StageU u_sm;
    __shared__ float sR[BR][17];
    __shared__ float sTs[TPB];

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
    const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
    const int t0 = qt * TPB, tlast = min(t0 + TPB, p.S) - 1;

    for (int e = tid; e < BR * 16; e += NT) {
        const int r = e >> 4, d8 = (e & 15) << 3;
        const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr, h = 3 * kvh + gh;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (tk < p.S) u = ccg_ld8_bf16(q + p.q_off + (long)tk * p.q_row + (long)h * 128 + d8);
        *reinterpret_cast<uint4 *>(u_sm.sQ + ccg_tc_swz128(r, d8)) = u;
    }
    for (int e = tid; e < BR * 16; e += NT) {
        const int r = e >> 4, j = e & 15;
        const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr;
        sR[r][j] = (tk < p.S) ? r_in[p.r_off + (long)tk * p.r_row + (long)(3 * kvh + gh) * 16 + j] : 0.f;
    }
    if (tid < TPB) {
        const int tk = t0 + tid;
        sTs[tid] = (tk < p.S) ? tau[p.tau_off + tk] : 1.f;
    }
    __syncthreads();

    const int ar = (lane & 7) + (((lane >> 3) & 1) << 3), ac = (lane >> 4) << 3;
    const int br = (lane & 7) + ((lane >> 4) << 3),       bc = (((lane >> 3) & 1) << 3);
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    uint32_t qa[KS][4];
#pragma unroll
    for (int ks_i = 0; ks_i < KS; ks_i++)
        ccg_tc_ldm(qa[ks_i], u_sm.sQ + ccg_tc_swz128(warp * 16 + ar, ks_i * 16 + ac));
    __syncthreads();

    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int tr0 = r0 / 3, gh0 = r0 - tr0 * 3, tk0 = t0 + tr0;
    const int tr1 = r1 / 3, gh1 = r1 - tr1 * 3, tk1 = t0 + tr1;
    const bool v0 = (tk0 < p.S), v1 = (tk1 < p.S);
    const int qp0 = p.pos_base + (v0 ? tk0 : (p.S - 1));
    const int qp1 = p.pos_base + (v1 ? tk1 : (p.S - 1));
    const float ts0 = sTs[tr0], ts1 = sTs[tr1];
    const float ts0_sc = ts0 * p.scale, ts1_sc = ts1 * p.scale;

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    if (p.has_sink) {
        if (v0) { m0 = tau[p.sink_off + (long)tk0 * p.H + (3 * kvh + gh0)]; if (tig == 0) l0 = 1.f; }
        if (v1) { m1 = tau[p.sink_off + (long)tk1 * p.H + (3 * kvh + gh1)]; if (tig == 0) l1 = 1.f; }
    }
    float oa[NDT][4];
#pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;

    const int win = p.window, nt = p.pos_base + p.S;
    const int kb_lo = IS_SLID ? ((p.pos_base + t0 - win + 1 > 0) ? ((p.pos_base + t0 - win + 1) >> 5) : 0) : 0;
    const int kb_hi = (p.pos_base + tlast) >> 5;
    const int wt0 = (warp * 16) / 3, wt1 = (warp * 16 + 15) / 3;
    const int wlo = p.pos_base + min(t0 + wt0, p.S - 1);
    const int whi = p.pos_base + min(t0 + wt1, p.S - 1);
    const bool warp_vld = (t0 + wt0 < p.S);
    const int cap_mask = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
    const int qcta_lo = p.pos_base + t0, qcta_hi = p.pos_base + tlast;
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *ks_h = RING_NEW ? (ks + p.k_off + (long)kvh * p.cap * 128) : (ks + p.ks_off + (long)kvh * 128);
    const float *vs_h = RING_NEW ? (vs + p.v_off + (long)kvh * p.cap * 128) : (vs + p.vs_off + (long)kvh * 128);

    for (int kb = kb_lo; kb <= kb_hi; kb++) {
        const int k0 = kb << 5, n_keys = min(BC, nt - k0);
        for (int e = tid; e < 512; e += NT) {
            const int kl = e >> 4, d8 = (e & 15) << 3, key = k0 + kl;
            const int sw = ccg_tc_swz128(kl, d8);
            uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = uk;
            if (kl < n_keys) {
                const int rmod = cap_mask >= 0 ? (key & cap_mask) : (key % p.cap);
                if (key < p.pos_base) {
                    uk = ccg_ld8_bf16(kc_h + (long)rmod * 128 + d8);
                    uv = ccg_ld8_bf16(vc_h + (long)rmod * 128 + d8);
                } else {
                    const float *skp = RING_NEW ? (ks_h + (long)rmod * 128 + d8) : (ks_h + (long)(key - p.pos_base) * p.kv_row + d8);
                    const float *svp = RING_NEW ? (vs_h + (long)rmod * 128 + d8) : (vs_h + (long)(key - p.pos_base) * p.kv_row + d8);
                    uk = ccg_ld8_bf16(skp);
                    uv = ccg_ld8_bf16(svp);
                }
            }
            *reinterpret_cast<uint4 *>(u_sm.kv.sK + sw) = uk;
            *reinterpret_cast<uint4 *>(u_sm.kv.sV + sw) = uv;
        }
        const int d_min = max(0, qcta_lo - (k0 + n_keys - 1)), d_max = qcta_hi - k0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1, tot_rel = 16 * n_rel;
            for (int e = tid; e < tot_rel; e += NT) {
                const int j = e / n_rel, u = e - j * n_rel;
                u_sm.kv.sRelp[u][j] = relp[p.relp_off + (long)j * p.ext + d_min + u];
            }
        }
        __syncthreads();

        const bool active = warp_vld && (k0 <= whi) && (!IS_SLID || k0 + BC - 1 + win > wlo);
        if (active) {
            float sc[NKT][4];
#pragma unroll
            for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
            for (int ks_i = 0; ks_i < KS; ks_i++) {
#pragma unroll
                for (int j = 0; j < NKT; j += 2) {
                    uint32_t b[4];
                    ccg_tc_ldm(b, u_sm.kv.sK + ccg_tc_swz128(j * 8 + br, ks_i * 16 + bc));
                    ccg_bf16_mma(sc[j],     qa[ks_i], b[0], b[1]);
                    ccg_bf16_mma(sc[j + 1], qa[ks_i], b[2], b[3]);
                }
            }

            const bool edge = !(k0 + BC - 1 <= wlo && (!IS_SLID || k0 + win > whi));
            float x0 = -1e30f, x1 = -1e30f;
            if (d_min < p.ext) {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        if (!edge || (key <= qp0 && (!IS_SLID || key + win > qp0))) {
                            const int dist0 = qp0 - key;
                            float b0_ = 0.f;
                            if (dist0 < p.ext) {
                                const int ru0 = dist0 - d_min;
#pragma unroll
                                for (int d = 0; d < 16; d++) b0_ += sR[r0][d] * u_sm.kv.sRelp[ru0][d];
                            }
                            sc[j][u] = ts0 * (sc[j][u] * p.scale + b0_);
                        } else sc[j][u] = -1e30f;

                        if (!edge || (key <= qp1 && (!IS_SLID || key + win > qp1))) {
                            const int dist1 = qp1 - key;
                            float b1_ = 0.f;
                            if (dist1 < p.ext) {
                                const int ru1 = dist1 - d_min;
#pragma unroll
                                for (int d = 0; d < 16; d++) b1_ += sR[r1][d] * u_sm.kv.sRelp[ru1][d];
                            }
                            sc[j][2 + u] = ts1 * (sc[j][2 + u] * p.scale + b1_);
                        } else sc[j][2 + u] = -1e30f;

                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            } else if (!edge) {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
                    sc[j][0] *= ts0_sc; sc[j][1] *= ts0_sc;
                    sc[j][2] *= ts1_sc; sc[j][3] *= ts1_sc;
                    x0 = fmaxf(x0, fmaxf(sc[j][0], sc[j][1]));
                    x1 = fmaxf(x1, fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        sc[j][u]     = (key <= qp0 && (!IS_SLID || key + win > qp0)) ? (sc[j][u] * ts0_sc)     : -1e30f;
                        sc[j][2 + u] = (key <= qp1 && (!IS_SLID || key + win > qp1)) ? (sc[j][2 + u] * ts1_sc) : -1e30f;
                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            }

            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
            const float c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
            m0 = n0; m1 = n1;
            l0 *= c0; l1 *= c1;
#pragma unroll
            for (int dt = 0; dt < NDT; dt++) {
                oa[dt][0] *= c0; oa[dt][1] *= c0;
                oa[dt][2] *= c1; oa[dt][3] *= c1;
            }
            uint32_t pa[BC / 16][4];
#pragma unroll
            for (int j = 0; j < NKT; j++) {
                const float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f;
                const float p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                const float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f;
                const float p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j >> 1][(j & 1) * 2]     = ccg_bf16x2(p0, p1);
                pa[j >> 1][(j & 1) * 2 + 1] = ccg_bf16x2(p2, p3);
            }
#pragma unroll
            for (int kk = 0; kk < BC / 16; kk++) {
#pragma unroll
                for (int dt = 0; dt < NDT; dt += 2) {
                    uint32_t b[4];
                    ccg_tc_ldmt(b, u_sm.kv.sV + ccg_tc_swz128(kk * 16 + vr, dt * 8 + vcol));
                    ccg_bf16_mma(oa[dt],     pa[kk], b[0], b[1]);
                    ccg_bf16_mma(oa[dt + 1], pa[kk], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? (1.f / l0) : 0.f;
    const float inv1 = l1 > 0.f ? (1.f / l1) : 0.f;
    if (v0) {
        const long oidx = p.o_off + (long)tk0 * p.o_row + (long)(3 * kvh + gh0) * 128;
#pragma unroll
        for (int dt = 0; dt < NDT; dt++) {
            const int d = dt * 8 + tig * 2;
            float y0 = oa[dt][0] * inv0, y1 = oa[dt][1] * inv0;
            if (gate) {
                const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
            }
            *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
        }
    }
    if (v1) {
        const long oidx = p.o_off + (long)tk1 * p.o_row + (long)(3 * kvh + gh1) * 128;
#pragma unroll
        for (int dt = 0; dt < NDT; dt++) {
            const int d = dt * 8 + tig * 2;
            float y0 = oa[dt][2] * inv1, y1 = oa[dt][3] * inv1;
            if (gate) {
                const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
            }
            *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)ks; (void)vs; (void)r_in; (void)relp; (void)tau; (void)gate; (void)p;
#endif
}

struct CcInk2QrClipInl {
    int qc_off, rc_off, o_is_f16;
    float qk_thr, rel_thr;
    int disc_qg = 0;
};

/* bit-identical to the kernel above, with no spills in any of its specializations:
 *   1. Q's (hd = 128) and R's (dr = 16) L2 clip in the prologue: no qr_clip_pf launch, no Q or R written out;
 *   2. double-buffered 16-byte cp.async.cg staging of the FP16 caches, for the global layers with pb > 0 only (NB = 2
 *      when !IS_SLID && !LPT_GRID && NW = 6 && half, one barrier a fast tile); the sliding layers keep NB = 1, a
 *      direct LDG.E.128 -> BF16 -> STS.128 with no round trip through shared memory;
 *   3. sRelp4[68][5] loaded coalesced and without divisions, and the sR4 x sRelp4 dot product in float4 (LDS.128). */
template <bool IS_SLID, bool FUSE_QR, int NW, int MINB, bool LPT_GRID, bool RING_NEW = false, typename KT = __half>
__global__ static void __launch_bounds__(32 * NW, MINB)
ccg_relattn_pf_tc_bf16_qr_k(const float *__restrict__ q, const KT *kc, const KT *vc,
                       float *__restrict__ o, const float *ks, const float *vs,
                       const float *__restrict__ r_in, const float *__restrict__ relp,
                       const float *__restrict__ tau, const float *__restrict__ gate,
                       CcRelAttn p, CcInk2QrClipInl qr) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int NT = 32 * NW, BR = 16 * NW, TPB = BR / 3, BC = 32, HD = 128, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    constexpr bool USE_ASYNC = (!IS_SLID && !LPT_GRID && NW == 6 && sizeof(KT) == 2);
    constexpr int NB = USE_ASYNC ? 2 : 1;
    union StageU {
        uint16_t sQ[BR * HD];
        struct {
            uint16_t sK[NB][BC * HD];
            uint16_t sV[NB][BC * HD];
            float4   sRelp4[68][5];
        } kv;
    };
    __shared__ __align__(16) StageU u_sm;
    __shared__ __align__(16) float4 sR4[BR][4];
    __shared__ float sTs[TPB];

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int qt  = LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x);
    const int kvh = LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y;
    const int t0 = qt * TPB, tlast = min(t0 + TPB, p.S) - 1;

    if constexpr (FUSE_QR) {
        for (int r = warp; r < BR; r += NW) {
            const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr, h = 3 * kvh + gh;
            uint2 u2 = make_uint2(0u, 0u);
            if (tk < p.S) {
                const float4 qv = *reinterpret_cast<const float4 *>(q + p.q_off + (long)tk * p.q_row + (long)h * 128 + lane * 4);
                const float *qcp = relp + (long)qr.qc_off + (long)h * 128 + lane * 4;
                float a0 = qv.x * qcp[0], a1 = qv.y * qcp[1], a2 = qv.z * qcp[2], a3 = qv.w * qcp[3];
                float s0 = a0 * a0, s1 = a1 * a1, s2 = a2 * a2, s3 = a3 * a3;
                s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 16);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
#pragma unroll
                for (int xo = 4; xo >= 1; xo >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, xo);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, xo);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, xo);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, xo);
                }
                const float v_tot = __shfl_sync(0xffffffffu, (s0 + s2) + (s1 + s3), 0);
                const float fq = qr.qk_thr / (sqrtf(v_tot) + 1e-6f);
                if (fq < 1.f) { a0 *= fq; a1 *= fq; a2 *= fq; a3 *= fq; }
                u2 = make_uint2(ccg_bf16x2(a0, a1), ccg_bf16x2(a2, a3));
            }
            *reinterpret_cast<uint2 *>(u_sm.sQ + ccg_tc_swz128(r, lane * 4)) = u2;
        }
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, j = e & 15;
            const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr, h = 3 * kvh + gh;
            float a = 0.f, ss = 0.f;
            if (tk < p.S) {
                a = r_in[p.r_off + (long)tk * p.r_row + (long)h * 16 + j] * relp[(long)qr.rc_off + (long)h * 16 + j];
                ss = a * a;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off, 16);
            ss = __shfl_sync(0xffffffffu, ss, 0, 16);
            if (tk < p.S) {
                const float fr = qr.rel_thr / (sqrtf(ss) + 1e-6f);
                a = fr < 1.f ? a * fr : a;
            }
            reinterpret_cast<float *>(sR4[r])[j] = a;
        }
    } else {
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, d8 = (e & 15) << 3;
            const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr, h = 3 * kvh + gh;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (tk < p.S) u = ccg_ld8_bf16(q + p.q_off + (long)tk * p.q_row + (long)h * 128 + d8);
            *reinterpret_cast<uint4 *>(u_sm.sQ + ccg_tc_swz128(r, d8)) = u;
        }
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, j = e & 15;
            const int tr = r / 3, gh = r - tr * 3, tk = t0 + tr;
            reinterpret_cast<float *>(sR4[r])[j] = (tk < p.S) ? r_in[p.r_off + (long)tk * p.r_row + (long)(3 * kvh + gh) * 16 + j] : 0.f;
        }
    }
    if (tid < TPB) {
        const int tk = t0 + tid;
        sTs[tid] = (tk < p.S) ? tau[p.tau_off + tk] : 1.f;
    }
    __syncthreads();

    uint32_t qa[KS][4];
    {
        const int ar = (lane & 7) + (((lane >> 3) & 1) << 3), ac = (lane >> 4) << 3;
#pragma unroll
        for (int ks_i = 0; ks_i < KS; ks_i++)
            ccg_tc_ldm(qa[ks_i], u_sm.sQ + ccg_tc_swz128(warp * 16 + ar, ks_i * 16 + ac));
    }
    __syncthreads();

    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    int qp0, qp1;
    float ts0, ts1;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    {
        const int tr0 = r0 / 3, gh0 = r0 - tr0 * 3, tk0 = t0 + tr0;
        const int tr1 = r1 / 3, gh1 = r1 - tr1 * 3, tk1 = t0 + tr1;
        const bool v0 = (tk0 < p.S), v1 = (tk1 < p.S);
        qp0 = p.pos_base + (v0 ? tk0 : (p.S - 1));
        qp1 = p.pos_base + (v1 ? tk1 : (p.S - 1));
        ts0 = sTs[tr0];
        ts1 = sTs[tr1];
        if (p.has_sink) {
            if (v0) { m0 = tau[p.sink_off + (long)tk0 * p.H + (3 * kvh + gh0)]; if (tig == 0) l0 = 1.f; }
            if (v1) { m1 = tau[p.sink_off + (long)tk1 * p.H + (3 * kvh + gh1)]; if (tig == 0) l1 = 1.f; }
        }
    }
    const float ts0_sc = ts0 * p.scale, ts1_sc = ts1 * p.scale;
    float oa[NDT][4];
#pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;

    const int br = (lane & 7) + ((lane >> 4) << 3),       bc = (((lane >> 3) & 1) << 3);
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    const int win = p.window, nt = p.pos_base + p.S;
    const int kb_lo = IS_SLID ? ((p.pos_base + t0 - win + 1 > 0) ? ((p.pos_base + t0 - win + 1) >> 5) : 0) : 0;
    const int kb_hi = (p.pos_base + tlast) >> 5;
    const int wt0 = (warp * 16) / 3, wt1 = (warp * 16 + 15) / 3;
    const int wlo = p.pos_base + min(t0 + wt0, p.S - 1);
    const int whi = p.pos_base + min(t0 + wt1, p.S - 1);
    const bool warp_vld = (t0 + wt0 < p.S);
    const int cap_mask = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
    const int qcta_lo = p.pos_base + t0, qcta_hi = p.pos_base + tlast;
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;

    #define CCG_TC2_ISSUE_ASYNC(BUF_, K0_) do { \
        for (int e_ = tid; e_ < 512; e_ += NT) { \
            const int kl_ = e_ >> 4, d8_ = (e_ & 15) << 3, key_ = (K0_) + kl_; \
            const int rm_ = cap_mask >= 0 ? (key_ & cap_mask) : (key_ % p.cap); \
            const int sw_ = ccg_tc_swz128(kl_, d8_); \
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sK[BUF_] + sw_), kc_h + (long)rm_ * 128 + d8_, true); \
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sV[BUF_] + sw_), vc_h + (long)rm_ * 128 + d8_, true); \
        } \
        ink2_cp_commit(); \
    } while (0)

    if constexpr (USE_ASYNC) {
        if (kb_lo <= kb_hi && (((p.k_off | p.v_off) & 7) == 0) && ((kb_lo << 5) + BC <= p.pos_base)) {
            CCG_TC2_ISSUE_ASYNC(kb_lo & 1, kb_lo << 5);
        }
    }

    for (int kb = kb_lo; kb <= kb_hi; kb++) {
        const int cur = USE_ASYNC ? (kb & 1) : 0;
        const int k0 = kb << 5, n_keys = min(BC, nt - k0);
        const bool kv16_al = USE_ASYNC && (((p.k_off | p.v_off) & 7) == 0);
        const bool cur_async = USE_ASYNC && kv16_al && (k0 + BC <= p.pos_base);
        const bool nxt_async = USE_ASYNC && kv16_al && (kb + 1 <= kb_hi) && (((kb + 1) << 5) + BC <= p.pos_base);

        if constexpr (USE_ASYNC) {
            if (cur_async) {
                ink2_cp_wait<0>();
                for (int e = tid; e < 512; e += NT) {
                    const int sw = ccg_tc_swz128(e >> 4, (e & 15) << 3);
                    uint4 uk = *reinterpret_cast<const uint4 *>(u_sm.kv.sK[cur] + sw);
                    uint4 uv = *reinterpret_cast<const uint4 *>(u_sm.kv.sV[cur] + sw);
                    uk = make_uint4(ccg_f16x2_to_bf16x2(uk.x), ccg_f16x2_to_bf16x2(uk.y),
                                    ccg_f16x2_to_bf16x2(uk.z), ccg_f16x2_to_bf16x2(uk.w));
                    uv = make_uint4(ccg_f16x2_to_bf16x2(uv.x), ccg_f16x2_to_bf16x2(uv.y),
                                    ccg_f16x2_to_bf16x2(uv.z), ccg_f16x2_to_bf16x2(uv.w));
                    *reinterpret_cast<uint4 *>(u_sm.kv.sK[cur] + sw) = uk;
                    *reinterpret_cast<uint4 *>(u_sm.kv.sV[cur] + sw) = uv;
                }
            }
        }
        if (!cur_async) {
            const float *ks_h = RING_NEW ? (ks + p.k_off + (long)kvh * p.cap * 128) : (ks + p.ks_off + (long)kvh * 128);
            const float *vs_h = RING_NEW ? (vs + p.v_off + (long)kvh * p.cap * 128) : (vs + p.vs_off + (long)kvh * 128);
            for (int e = tid; e < 512; e += NT) {
                const int kl = e >> 4, d8 = (e & 15) << 3, key = k0 + kl;
                const int sw = ccg_tc_swz128(kl, d8);
                uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = uk;
                if (kl < n_keys) {
                    const int rmod = cap_mask >= 0 ? (key & cap_mask) : (key % p.cap);
                    if (key < p.pos_base) {
                        uk = ccg_ld8_bf16(kc_h + (long)rmod * 128 + d8);
                        uv = ccg_ld8_bf16(vc_h + (long)rmod * 128 + d8);
                    } else {
                        const float *skp = RING_NEW ? (ks_h + (long)rmod * 128 + d8) : (ks_h + (long)(key - p.pos_base) * p.kv_row + d8);
                        const float *svp = RING_NEW ? (vs_h + (long)rmod * 128 + d8) : (vs_h + (long)(key - p.pos_base) * p.kv_row + d8);
                        uk = ccg_ld8_bf16(skp);
                        uv = ccg_ld8_bf16(svp);
                    }
                }
                *reinterpret_cast<uint4 *>(u_sm.kv.sK[cur] + sw) = uk;
                *reinterpret_cast<uint4 *>(u_sm.kv.sV[cur] + sw) = uv;
            }
        }

        const int d_min = max(0, qcta_lo - (k0 + n_keys - 1)), d_max = qcta_hi - k0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1;
            for (int j = warp; j < 16; j += NW) {
                const float *rp = relp + p.relp_off + (long)j * p.ext + d_min;
                if (lane < n_rel)      reinterpret_cast<float *>(u_sm.kv.sRelp4[lane])[j] = rp[lane];
                if (lane + 32 < n_rel) reinterpret_cast<float *>(u_sm.kv.sRelp4[lane + 32])[j] = rp[lane + 32];
            }
        }
        __syncthreads();

        if constexpr (USE_ASYNC) {
            if (nxt_async) {
                CCG_TC2_ISSUE_ASYNC(cur ^ 1, (kb + 1) << 5);
            }
        }

        const bool active = warp_vld && (k0 <= whi) && (!IS_SLID || k0 + BC - 1 + win > wlo);
        if (active) {
            float sc[NKT][4];
#pragma unroll
            for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
            for (int ks_i = 0; ks_i < KS; ks_i++) {
#pragma unroll
                for (int j = 0; j < NKT; j += 2) {
                    uint32_t b[4];
                    ccg_tc_ldm(b, u_sm.kv.sK[cur] + ccg_tc_swz128(j * 8 + br, ks_i * 16 + bc));
                    ccg_bf16_mma(sc[j],     qa[ks_i], b[0], b[1]);
                    ccg_bf16_mma(sc[j + 1], qa[ks_i], b[2], b[3]);
                }
            }

            const bool edge = !(k0 + BC - 1 <= wlo && (!IS_SLID || k0 + win > whi));
            float x0 = -1e30f, x1 = -1e30f;
            if (d_min < p.ext) {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        if (!edge || (key <= qp0 && (!IS_SLID || key + win > qp0))) {
                            const int dist0 = qp0 - key;
                            float b0_ = 0.f;
                            if (dist0 < p.ext) {
                                const int ru0 = dist0 - d_min;
#pragma unroll
                                for (int g4 = 0; g4 < 4; g4++) {
                                    const float4 rv = sR4[r0][g4];
                                    const float4 pv = u_sm.kv.sRelp4[ru0][g4];
                                    b0_ += rv.x * pv.x; b0_ += rv.y * pv.y; b0_ += rv.z * pv.z; b0_ += rv.w * pv.w;
                                }
                            }
                            sc[j][u] = ts0 * (sc[j][u] * p.scale + b0_);
                        } else sc[j][u] = -1e30f;

                        if (!edge || (key <= qp1 && (!IS_SLID || key + win > qp1))) {
                            const int dist1 = qp1 - key;
                            float b1_ = 0.f;
                            if (dist1 < p.ext) {
                                const int ru1 = dist1 - d_min;
#pragma unroll
                                for (int g4 = 0; g4 < 4; g4++) {
                                    const float4 rv = sR4[r1][g4];
                                    const float4 pv = u_sm.kv.sRelp4[ru1][g4];
                                    b1_ += rv.x * pv.x; b1_ += rv.y * pv.y; b1_ += rv.z * pv.z; b1_ += rv.w * pv.w;
                                }
                            }
                            sc[j][2 + u] = ts1 * (sc[j][2 + u] * p.scale + b1_);
                        } else sc[j][2 + u] = -1e30f;

                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            } else if (!edge) {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
                    sc[j][0] *= ts0_sc; sc[j][1] *= ts0_sc;
                    sc[j][2] *= ts1_sc; sc[j][3] *= ts1_sc;
                    x0 = fmaxf(x0, fmaxf(sc[j][0], sc[j][1]));
                    x1 = fmaxf(x1, fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        sc[j][u]     = (key <= qp0 && (!IS_SLID || key + win > qp0)) ? (sc[j][u] * ts0_sc)     : -1e30f;
                        sc[j][2 + u] = (key <= qp1 && (!IS_SLID || key + win > qp1)) ? (sc[j][2 + u] * ts1_sc) : -1e30f;
                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            }

            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
            const float c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
            m0 = n0; m1 = n1;
            l0 *= c0; l1 *= c1;
#pragma unroll
            for (int dt = 0; dt < NDT; dt++) {
                oa[dt][0] *= c0; oa[dt][1] *= c0;
                oa[dt][2] *= c1; oa[dt][3] *= c1;
            }
            uint32_t pa[BC / 16][4];
#pragma unroll
            for (int j = 0; j < NKT; j++) {
                const float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f;
                const float p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                const float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f;
                const float p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j >> 1][(j & 1) * 2]     = ccg_bf16x2(p0, p1);
                pa[j >> 1][(j & 1) * 2 + 1] = ccg_bf16x2(p2, p3);
            }
#pragma unroll
            for (int kk = 0; kk < BC / 16; kk++) {
#pragma unroll
                for (int dt = 0; dt < NDT; dt += 2) {
                    uint32_t b[4];
                    ccg_tc_ldmt(b, u_sm.kv.sV[cur] + ccg_tc_swz128(kk * 16 + vr, dt * 8 + vcol));
                    ccg_bf16_mma(oa[dt],     pa[kk], b[0], b[1]);
                    ccg_bf16_mma(oa[dt + 1], pa[kk], b[2], b[3]);
                }
            }
        }
        if constexpr (USE_ASYNC) {
            if (!cur_async || !nxt_async || (qcta_lo - (k0 + 63) < p.ext)) {
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }
    #undef CCG_TC2_ISSUE_ASYNC

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? (1.f / l0) : 0.f;
    const float inv1 = l1 > 0.f ? (1.f / l1) : 0.f;
    {
        const int tr0 = r0 / 3, gh0 = r0 - tr0 * 3, tk0 = t0 + tr0;
        if (tk0 < p.S) {
            const long oidx = p.o_off + (long)tk0 * p.o_row + (long)(3 * kvh + gh0) * 128;
#pragma unroll
            for (int dt = 0; dt < NDT; dt++) {
                const int d = dt * 8 + tig * 2;
                float y0 = oa[dt][0] * inv0, y1 = oa[dt][1] * inv0;
                if (gate) {
                    const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                    y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
                }
                if (qr.o_is_f16)
                    *reinterpret_cast<__half2 *>(reinterpret_cast<__half *>(o) + oidx + d) =
                        __halves2half2(ccg_hcg_h(y0), ccg_hcg_h(y1));
                else
                    *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
            }
        }
    }
    {
        const int tr1 = r1 / 3, gh1 = r1 - tr1 * 3, tk1 = t0 + tr1;
        if (tk1 < p.S) {
            const long oidx = p.o_off + (long)tk1 * p.o_row + (long)(3 * kvh + gh1) * 128;
#pragma unroll
            for (int dt = 0; dt < NDT; dt++) {
                const int d = dt * 8 + tig * 2;
                float y0 = oa[dt][2] * inv1, y1 = oa[dt][3] * inv1;
                if (gate) {
                    const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                    y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
                }
                if (qr.o_is_f16)
                    *reinterpret_cast<__half2 *>(reinterpret_cast<__half *>(o) + oidx + d) =
                        __halves2half2(ccg_hcg_h(y0), ccg_hcg_h(y1));
                else
                    *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
            }
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)ks; (void)vs; (void)r_in; (void)relp; (void)tau; (void)gate; (void)p; (void)qr;
#endif
}

/* the one-pass attention, third version (BC = 32, NW = 6, MINB = 2: two CTAs an SM in 44,480 B of static shared
 * memory, no spills):
 *   1. FP16 HMMA.16816 straight on the FP16 caches (__half kc/vc keep a 10-bit mantissa where BF16 has 7, and there
 *      is no FP16 -> BF16 round trip through shared memory);
 *   2. double-buffered 16-byte cp.async.cg staging (NB = 2) for the global layers (pb == 0 and pb > 0) and the
 *      sliding ones alike;
 *   3. pa packed in place in sc[0..1][0..3] (eight registers fewer, so no stack and no spills), and with
 *      qr.o_is_f16 == 2 the context quantized to INT8 in blocks of 32, in registers, in the epilogue: no quantizer
 *      launch before O_proj. */
struct CcTc3BatchDesc {
    const __half *kc[4], *vc[4], *kn[4], *vn[4];
    int pb[4], tau_off[4], sink_off[4];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
namespace ccg_tc3 {
constexpr int NW = 6, NT = 192, BR = 96, TPB = 32, BC = 32, HD = 128, NKT = 4, NDT = 16, KS = 8, NB = 2;

/* Stage three query heads per token. Fused clipping must keep the original warp reduction order. */
template<bool FUSE_QR>
static __device__ __forceinline__ void stage_qr(const float *q_b, const float *r_b, const float *relp,
        const CcRelAttn &p, const CcInk2QrClipInl &qr, int t0_i, int kvh_i, uint16_t *sq, float4 (*sR4)[4]) {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (FUSE_QR) {
        for (int r = warp; r < BR; r += NW) {
            const int tr = r / 3, gh = r - tr * 3, tk = t0_i + tr, h = 3 * kvh_i + gh;
            uint2 u2 = make_uint2(0u, 0u);
            if (tk < p.S) {
                const float4 qv = *reinterpret_cast<const float4 *>(q_b + p.q_off + (long)tk * p.q_row + (long)h * 128 + lane * 4);
                const float *qcp = relp + (long)qr.qc_off + (long)h * 128 + lane * 4;
                float a0 = qv.x * qcp[0], a1 = qv.y * qcp[1], a2 = qv.z * qcp[2], a3 = qv.w * qcp[3];
                float s0 = a0 * a0, s1 = a1 * a1, s2 = a2 * a2, s3 = a3 * a3;
                s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 16);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
#pragma unroll
                for (int xo = 4; xo >= 1; xo >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, xo);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, xo);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, xo);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, xo);
                }
                const float v_tot = __shfl_sync(0xffffffffu, (s0 + s2) + (s1 + s3), 0);
                const float fq = qr.qk_thr / (sqrtf(v_tot) + 1e-6f);
                if (fq < 1.f) { a0 *= fq; a1 *= fq; a2 *= fq; a3 *= fq; }
                u2 = make_uint2(ccg_f16x2(a0, a1), ccg_f16x2(a2, a3));
            }
            *reinterpret_cast<uint2 *>(sq + ccg_tc_swz128(r, lane * 4)) = u2;
        }
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, j = e & 15;
            const int tr = r / 3, gh = r - tr * 3, tk = t0_i + tr, h = 3 * kvh_i + gh;
            float a = 0.f, ss = 0.f;
            if (tk < p.S) {
                a = r_b[p.r_off + (long)tk * p.r_row + (long)h * 16 + j] * relp[(long)qr.rc_off + (long)h * 16 + j];
                ss = a * a;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off, 16);
            ss = __shfl_sync(0xffffffffu, ss, 0, 16);
            if (tk < p.S) {
                const float fr = qr.rel_thr / (sqrtf(ss) + 1e-6f);
                a = fr < 1.f ? a * fr : a;
            }
            reinterpret_cast<float *>(sR4[r])[j] = a;
        }
    } else {
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, d8 = (e & 15) << 3;
            const int tr = r / 3, gh = r - tr * 3, tk = t0_i + tr, h = 3 * kvh_i + gh;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (tk < p.S) u = ccg_ld8_f16(q_b + p.q_off + (long)tk * p.q_row + (long)h * 128 + d8);
            *reinterpret_cast<uint4 *>(sq + ccg_tc_swz128(r, d8)) = u;
        }
        for (int e = tid; e < BR * 16; e += NT) {
            const int r = e >> 4, j = e & 15;
            const int tr = r / 3, gh = r - tr * 3, tk = t0_i + tr;
            reinterpret_cast<float *>(sR4[r])[j] = (tk < p.S) ? r_b[p.r_off + (long)tk * p.r_row + (long)(3 * kvh_i + gh) * 16 + j] : 0.f;
        }
    }
}

/* The dot products are complete. Reuse their shared storage only after the last reader;
 * output can be FP32, FP16, or packed int8 with one scale per 32 values. */
template<int O_MODE, bool BATCH_Z, class Inv>
static __device__ __forceinline__ void store_output(float *o, const float *gate, const CcRelAttn &p,
        const CcInk2QrClipInl &qr, const Inv &s_inv, void *stage, const float (&oa)[NDT][4], float l0, float l1) {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    asm volatile("" ::: "memory");
    const int t0 = s_inv.t0, kvh = s_inv.kvh, r0 = warp * 16 + gid, r1 = r0 + 8;
    const int z_ep = BATCH_Z ? s_inv.z_id : 0;
    const float *gate_ep = (BATCH_Z && gate) ? (gate + (size_t)z_ep * (size_t)p.S * (size_t)p.o_row) : gate;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? (1.f / l0) : 0.f;
    const float inv1 = l1 > 0.f ? (1.f / l1) : 0.f;
    const int o_mode = (O_MODE >= 0) ? O_MODE : qr.o_is_f16;
    if (O_MODE == 2 || (O_MODE < 0 && o_mode == 2)) {
        const size_t o_row_b = (size_t)p.o_row * 2u;
        char *o_base_b = reinterpret_cast<char *>(o) + ((size_t)p.o_off + (BATCH_Z ? (size_t)z_ep * (size_t)p.S * (size_t)p.o_row : 0u)) * 2u;
        const bool coal_i8 = (qr.disc_qg & 2) != 0;
        uint8_t (*s_qi8)[128] = reinterpret_cast<uint8_t (*)[128]>(stage);
        float (*s_qsc)[4] = reinterpret_cast<float (*)[4]>(reinterpret_cast<char *>(stage) + 12288);
        if (coal_i8) __syncthreads();
        #define CCG_TC3_QUANT_HEAD_I8(R_ROW_, INV_L_, P0_, P1_) do { \
            const int tr_ = (R_ROW_) / 3, gh_ = (R_ROW_) - tr_ * 3, tk_ = t0 + tr_, h_ = 3 * kvh + gh_; \
            const bool row_ok_ = (tk_ < p.S); \
            char *rptr_ = o_base_b + (size_t)tk_ * o_row_b; \
            const long gbase_ = p.o_off + (long)tk_ * p.o_row + (long)h_ * 128; \
            _Pragma("unroll") \
            for (int blk4_ = 0; blk4_ < 4; blk4_++) { \
                float amax_ = 0.f, yv0_[4], yv1_[4]; \
                _Pragma("unroll") \
                for (int sub_ = 0; sub_ < 4; sub_++) { \
                    const int dt_ = blk4_ * 4 + sub_; \
                    const int d_ = dt_ * 8 + tig * 2; \
                    float y0_ = row_ok_ ? (oa[dt_][P0_] * (INV_L_)) : 0.f; \
                    float y1_ = row_ok_ ? (oa[dt_][P1_] * (INV_L_)) : 0.f; \
                    if (row_ok_ && gate_ep) { \
                        const float2 gv_ = *reinterpret_cast<const float2 *>(gate_ep + gbase_ + d_); \
                        y0_ *= cc_sig(gv_.x); y1_ *= cc_sig(gv_.y); \
                    } \
                    yv0_[sub_] = y0_; yv1_[sub_] = y1_; \
                    amax_ = fmaxf(amax_, fmaxf(fabsf(y0_), fabsf(y1_))); \
                } \
                amax_ = fmaxf(amax_, __shfl_xor_sync(0xffffffffu, amax_, 1)); \
                amax_ = fmaxf(amax_, __shfl_xor_sync(0xffffffffu, amax_, 2)); \
                if (coal_i8) { \
                    if (tig == 0) s_qsc[R_ROW_][blk4_] = amax_ * (1.f / 127.f); \
                    const float inv_s_ = amax_ > 0.f ? __fdividef(127.f, amax_) : 0.f; \
                    _Pragma("unroll") \
                    for (int sub_ = 0; sub_ < 4; sub_++) { \
                        const int d_ = (blk4_ * 4 + sub_) * 8 + tig * 2; \
                        uint32_t b0_, b1_; \
                        const float q0_ = yv0_[sub_] * inv_s_, q1_ = yv1_[sub_] * inv_s_; \
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0_) : "f"(q0_)); \
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1_) : "f"(q1_)); \
                        *reinterpret_cast<uint16_t *>(&s_qi8[R_ROW_][d_]) = (uint16_t)__byte_perm(b0_, b1_, 0x1040u); \
                    } \
                } else if (row_ok_) { \
                    if (tig == 0) reinterpret_cast<float *>(rptr_ + p.o_row)[h_ * 4 + blk4_] = amax_ * (1.f / 127.f); \
                    const float inv_s_ = amax_ > 0.f ? __fdividef(127.f, amax_) : 0.f; \
                    _Pragma("unroll") \
                    for (int sub_ = 0; sub_ < 4; sub_++) { \
                        const int d_ = (blk4_ * 4 + sub_) * 8 + tig * 2; \
                        uint32_t b0_, b1_; \
                        const float q0_ = yv0_[sub_] * inv_s_, q1_ = yv1_[sub_] * inv_s_; \
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0_) : "f"(q0_)); \
                        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1_) : "f"(q1_)); \
                        *reinterpret_cast<uint16_t *>(rptr_ + h_ * 128 + d_) = (uint16_t)__byte_perm(b0_, b1_, 0x1040u); \
                    } \
                } \
            } \
        } while (0)
        CCG_TC3_QUANT_HEAD_I8(r0, inv0, 0, 1);
        CCG_TC3_QUANT_HEAD_I8(r1, inv1, 2, 3);
        #undef CCG_TC3_QUANT_HEAD_I8
        if (coal_i8) {
            __syncthreads();
            const size_t q_head_off = (size_t)(3 * kvh) * 128u;
            #pragma unroll
            for (int s_q = 0; s_q < 4; s_q++) {
                const int idx = s_q * NT + tid;
                const int tr = idx / 24, u4 = idx - tr * 24, tk = t0 + tr;
                if (tk < p.S) {
                    reinterpret_cast<uint4 *>(o_base_b + (size_t)tk * o_row_b + q_head_off)[u4] =
                        reinterpret_cast<const uint4 *>(&s_qi8[tr * 3][0])[u4];
                }
            }
            if (tid < 96) {
                const int tr = tid / 3, gh = tid - tr * 3, tk = t0 + tr;
                if (tk < p.S) {
                    reinterpret_cast<float4 *>(reinterpret_cast<float *>(o_base_b + (size_t)tk * o_row_b + p.o_row) + (3 * kvh) * 4)[gh] =
                        *reinterpret_cast<const float4 *>(&s_qsc[tid][0]);
                }
            }
        }
    } else if (O_MODE != 2) {
        {
            const int tr0 = r0 / 3, gh0 = r0 - tr0 * 3, tk0 = t0 + tr0;
            if (tk0 < p.S) {
                const long oidx = p.o_off + (long)tk0 * p.o_row + (long)(3 * kvh + gh0) * 128;
#pragma unroll
                for (int dt = 0; dt < NDT; dt++) {
                    const int d = dt * 8 + tig * 2;
                    float y0 = oa[dt][0] * inv0, y1 = oa[dt][1] * inv0;
                    if (gate) {
                        const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                        y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
                    }
                    if (O_MODE == 1 || (O_MODE < 0 && o_mode != 0))
                        *reinterpret_cast<__half2 *>(reinterpret_cast<__half *>(o) + oidx + d) =
                            __halves2half2(ccg_hcg_h(y0), ccg_hcg_h(y1));
                    else
                        *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
                }
            }
        }
        {
            const int tr1 = r1 / 3, gh1 = r1 - tr1 * 3, tk1 = t0 + tr1;
            if (tk1 < p.S) {
                const long oidx = p.o_off + (long)tk1 * p.o_row + (long)(3 * kvh + gh1) * 128;
#pragma unroll
                for (int dt = 0; dt < NDT; dt++) {
                    const int d = dt * 8 + tig * 2;
                    float y0 = oa[dt][2] * inv1, y1 = oa[dt][3] * inv1;
                    if (gate) {
                        const float2 gv = *reinterpret_cast<const float2 *>(gate + oidx + d);
                        y0 *= cc_sig(gv.x); y1 *= cc_sig(gv.y);
                    }
                    if (O_MODE == 1 || (O_MODE < 0 && o_mode != 0))
                        *reinterpret_cast<__half2 *>(reinterpret_cast<__half *>(o) + oidx + d) =
                            __halves2half2(ccg_hcg_h(y0), ccg_hcg_h(y1));
                    else
                        *reinterpret_cast<float2 *>(o + oidx + d) = make_float2(y0, y1);
                }
            }
        }
    }
    if ((qr.disc_qg & 1) && gate_ep != nullptr) {
        __syncthreads();
        const char *g_cta = reinterpret_cast<const char *>(gate_ep + p.o_off);
        const size_t h_off_b = (size_t)(3 * kvh) * 128u * sizeof(float);
        #pragma unroll
        for (int s_d = 0; s_d < 2; s_d++) {
            const int idx_d = s_d * NT + tid;
            const int tr_d = idx_d / 12, cl_d = idx_d - tr_d * 12, tk_d = t0 + tr_d;
            if (tk_d < p.S) {
                const char *ln_p = g_cta + (size_t)tk_d * (size_t)p.o_row * sizeof(float) + h_off_b + ((size_t)cl_d << 7);
                ink2_discard_128b(ln_p);
            }
        }
    }
}
} /* namespace ccg_tc3 */
#endif

template <bool IS_SLID, bool FUSE_QR, bool LPT_GRID, bool NEW_RING16 = false, int O_MODE = -1, bool RELP2 = false, bool BATCH_Z = false>
__device__ __forceinline__ static void
ccg_relattn_pf_tc_f16_body(const float *__restrict__ q, const __half *kc, const __half *vc,
                          float *__restrict__ o, const float *ks, const float *vs,
                          const float *__restrict__ r_in, const float *__restrict__ relp,
                          const float *__restrict__ tau, const float *__restrict__ gate,
                          CcRelAttn p, CcInk2QrClipInl qr, const CcTc3BatchDesc *bd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    using namespace ccg_tc3;
    union StageU {
        uint16_t sQ[BR * HD];
        struct {
            uint16_t sK[NB][BC * HD];
            uint16_t sV[NB][BC * HD];
            float4   sRelp4[RELP2 ? 64 : 68][RELP2 ? 9 : 5];
        } kv;
    };
    struct CcTc3Inv {
        const __half *kc_h, *vc_h, *kn_h, *vn_h;
        const float  *relp_b;
        int kb_lo, kb_hi, qcta_lo, qcta_hi, cap_mask, nt, t0, kvh, pb_z, z_id;
        int wlo[NW], whi[NW];
        uint8_t wvld[NW];
        uint8_t fast_ok;
    };
    __shared__ __align__(16) StageU u_sm;
    __shared__ __align__(16) float4 sR4[BR][4];
    __shared__ float sTs[TPB];
    __shared__ CcTc3Inv s_inv;

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int z_i   = BATCH_Z ? (int)(gridDim.x - 1u - blockIdx.x) : 0;
    const int qt_i  = BATCH_Z ? (int)(gridDim.y - 1u - blockIdx.y)
                              : (LPT_GRID ? (int)(gridDim.y - 1u - blockIdx.y) : (int)(gridDim.x - 1u - blockIdx.x));
    const int kvh_i = BATCH_Z ? (int)blockIdx.z
                              : (LPT_GRID ? (int)blockIdx.x : (int)blockIdx.y);
    const int pb_i  = BATCH_Z ? bd->pb[z_i] : p.pos_base;
    const int tau_o = BATCH_Z ? bd->tau_off[z_i] : p.tau_off;
    const int snk_o = BATCH_Z ? bd->sink_off[z_i] : p.sink_off;
    const float *q_b = BATCH_Z ? (q + (size_t)z_i * (size_t)p.S * (size_t)p.q_row) : q;
    const float *r_b = BATCH_Z ? (r_in + (size_t)z_i * (size_t)p.S * (size_t)p.r_row) : r_in;
    const int t0_i  = qt_i * TPB, tlast_i = min(t0_i + TPB, p.S) - 1;

    if (tid < NW) {
        const int wt0 = (tid * 16) / 3, wt1 = (tid * 16 + 15) / 3;
        s_inv.wlo[tid]  = pb_i + min(t0_i + wt0, p.S - 1);
        s_inv.whi[tid]  = pb_i + min(t0_i + wt1, p.S - 1);
        s_inv.wvld[tid] = (uint8_t)(t0_i + wt0 < p.S);
    }
    if (tid == 0) {
        const __half *kc_z = BATCH_Z ? bd->kc[z_i] : kc;
        const __half *vc_z = BATCH_Z ? bd->vc[z_i] : vc;
        const __half *kn_z = BATCH_Z ? bd->kn[z_i] : reinterpret_cast<const __half *>(ks);
        const __half *vn_z = BATCH_Z ? bd->vn[z_i] : reinterpret_cast<const __half *>(vs);
        s_inv.kc_h     = kc_z + p.k_off + (long)kvh_i * p.cap * 128;
        s_inv.vc_h     = vc_z + p.v_off + (long)kvh_i * p.cap * 128;
        s_inv.kn_h     = NEW_RING16 ? (kn_z + (long)kvh_i * p.cap * 128) : nullptr;
        s_inv.vn_h     = NEW_RING16 ? (vn_z + (long)kvh_i * p.cap * 128) : nullptr;
        s_inv.relp_b   = relp + p.relp_off;
        s_inv.kb_lo    = IS_SLID ? ((pb_i + t0_i - p.window + 1 > 0) ? ((pb_i + t0_i - p.window + 1) >> 5) : 0) : 0;
        s_inv.kb_hi    = (pb_i + tlast_i) >> 5;
        s_inv.qcta_lo  = pb_i + t0_i;
        s_inv.qcta_hi  = pb_i + tlast_i;
        const int cm_init = ((p.cap & (p.cap - 1)) == 0) ? (p.cap - 1) : -1;
        s_inv.cap_mask = cm_init;
        s_inv.nt       = pb_i + p.S;
        s_inv.t0       = t0_i;
        s_inv.kvh      = kvh_i;
        s_inv.pb_z     = pb_i;
        s_inv.z_id     = z_i;
        s_inv.fast_ok  = (uint8_t)(((qr.disc_qg & 4) != 0) && ((pb_i & 31) == 0) &&
                                   ((cm_init >= 0 && p.cap >= 32) || (pb_i + p.S <= p.cap)));
    }

    stage_qr<FUSE_QR>(q_b, r_b, relp, p, qr, t0_i, kvh_i, u_sm.sQ, sR4);
    if (tid < TPB) {
        const int tk = t0_i + tid;
        sTs[tid] = (tk < p.S) ? tau[tau_o + tk] : 1.f;
    }
    __syncthreads();

    uint32_t qa[KS][4];
    {
        const int ar = (lane & 7) + (((lane >> 3) & 1) << 3), ac = (lane >> 4) << 3;
#pragma unroll
        for (int ks_i = 0; ks_i < KS; ks_i++)
            ccg_tc_ldm(qa[ks_i], u_sm.sQ + ccg_tc_swz128(warp * 16 + ar, ks_i * 16 + ac));
    }
    if (qr.disc_qg & 1) {
        const char *q_cta = reinterpret_cast<const char *>(q_b + p.q_off);
        const size_t h_off_b = (size_t)(3 * s_inv.kvh) * 128u * sizeof(float);
        #pragma unroll
        for (int s_d = 0; s_d < 2; s_d++) {
            const int idx_d = s_d * NT + tid;
            const int tr_d = idx_d / 12, cl_d = idx_d - tr_d * 12, tk_d = s_inv.t0 + tr_d;
            if (tk_d < p.S) {
                const char *ln_p = q_cta + (size_t)tk_d * (size_t)p.q_row * sizeof(float) + h_off_b + ((size_t)cl_d << 7);
                ink2_discard_128b(ln_p);
            }
        }
    }
    __syncthreads();

    int qp0, qp1;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    {
        const int r0_i = warp * 16 + gid, r1_i = r0_i + 8;
        const int tr0 = r0_i / 3, gh0 = r0_i - tr0 * 3, tk0 = s_inv.t0 + tr0;
        const int tr1 = r1_i / 3, gh1 = r1_i - tr1 * 3, tk1 = s_inv.t0 + tr1;
        const bool v0 = (tk0 < p.S), v1 = (tk1 < p.S);
        qp0 = pb_i + (v0 ? tk0 : (p.S - 1));
        qp1 = pb_i + (v1 ? tk1 : (p.S - 1));
        if (p.has_sink) {
            if (v0) { m0 = tau[snk_o + (long)tk0 * p.H + (3 * s_inv.kvh + gh0)]; if (tig == 0) l0 = 1.f; }
            if (v1) { m1 = tau[snk_o + (long)tk1 * p.H + (3 * s_inv.kvh + gh1)]; if (tig == 0) l1 = 1.f; }
        }
    }
    float oa[NDT][4];
#pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;

    #define CCG_TC3_ISSUE_ASYNC_HIST(BUF_, K0_) do { \
        const int cm_ = s_inv.cap_mask; \
        for (int e_ = tid; e_ < 512; e_ += NT) { \
            const int kl_ = e_ >> 4, d8_ = (e_ & 15) << 3, key_ = (K0_) + kl_; \
            const int rm_ = cm_ >= 0 ? (key_ & cm_) : (key_ % p.cap); \
            const int sw_ = ccg_tc_swz128(kl_, d8_); \
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sK[BUF_] + sw_), s_inv.kc_h + (long)rm_ * 128 + d8_, true); \
            ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sV[BUF_] + sw_), s_inv.vc_h + (long)rm_ * 128 + d8_, true); \
        } \
        ink2_cp_commit(); \
    } while (0)

    const unsigned o0_f = (unsigned)(ccg_tc_swz128(tid >> 4, (tid & 15) << 3) * 2);
    const unsigned o1_f = (o0_f + 3072u) ^ 64u;
    const unsigned o2_f = o0_f + 6144u;

    #define CCG_TC3_ISSUE_ASYNC_R16(BUF_, K0_) do { \
        const int k0__ = (K0_), cm_ = s_inv.cap_mask, pb_cur_ = BATCH_Z ? s_inv.pb_z : p.pos_base; \
        if (s_inv.fast_ok && k0__ + BC <= s_inv.nt) { \
            const int rm0_ = (cm_ >= 0) ? (k0__ & cm_) : k0__; \
            const __half *sk_ = (k0__ < pb_cur_) ? s_inv.kc_h : s_inv.kn_h; \
            const __half *sv_ = (k0__ < pb_cur_) ? s_inv.vc_h : s_inv.vn_h; \
            const long g0_ = (long)rm0_ * 128 + (long)tid * 8; \
            const unsigned skb_ = (unsigned)__cvta_generic_to_shared(u_sm.kv.sK[BUF_]); \
            const unsigned svb_ = (unsigned)__cvta_generic_to_shared(u_sm.kv.sV[BUF_]); \
            ink2_cp16_cg(skb_ + o0_f, sk_ + g0_,        true); \
            ink2_cp16_cg(svb_ + o0_f, sv_ + g0_,        true); \
            ink2_cp16_cg(skb_ + o1_f, sk_ + g0_ + 1536, true); \
            ink2_cp16_cg(svb_ + o1_f, sv_ + g0_ + 1536, true); \
            if (tid < 128) { \
                ink2_cp16_cg(skb_ + o2_f, sk_ + g0_ + 3072, true); \
                ink2_cp16_cg(svb_ + o2_f, sv_ + g0_ + 3072, true); \
            } \
        } else { \
            const int nk_ = min(BC, s_inv.nt - k0__); \
            for (int e_ = tid; e_ < 512; e_ += NT) { \
                const int kl_ = e_ >> 4, d8_ = (e_ & 15) << 3, key_ = k0__ + kl_; \
                const bool ok_ = (kl_ < nk_); \
                const int rm_ = ok_ ? (cm_ >= 0 ? (key_ & cm_) : (key_ % p.cap)) : 0; \
                const __half *sk_ = (key_ < pb_cur_) ? s_inv.kc_h : s_inv.kn_h; \
                const __half *sv_ = (key_ < pb_cur_) ? s_inv.vc_h : s_inv.vn_h; \
                const int sw_ = ccg_tc_swz128(kl_, d8_); \
                ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sK[BUF_] + sw_), sk_ + (long)rm_ * 128 + d8_, ok_); \
                ink2_cp16_cg((unsigned)__cvta_generic_to_shared(u_sm.kv.sV[BUF_] + sw_), sv_ + (long)rm_ * 128 + d8_, ok_); \
            } \
        } \
        ink2_cp_commit(); \
    } while (0)

    if constexpr (NEW_RING16) {
        if (s_inv.kb_lo <= s_inv.kb_hi) {
            CCG_TC3_ISSUE_ASYNC_R16(s_inv.kb_lo & 1, s_inv.kb_lo << 5);
        }
    } else {
        const bool kv16_al_0 = (((p.k_off | p.v_off) & 7) == 0);
        if (s_inv.kb_lo <= s_inv.kb_hi && kv16_al_0 && ((s_inv.kb_lo << 5) + BC <= p.pos_base)) {
            CCG_TC3_ISSUE_ASYNC_HIST(s_inv.kb_lo & 1, s_inv.kb_lo << 5);
        }
    }

    int kb_start = s_inv.kb_lo;
    if constexpr (!IS_SLID && NEW_RING16 && RELP2) {
        /* a loop of its own for a global layer's far blocks (d_min >= p.ext, edge == false): no sRelp4 loads or dot
         * products, ts*scale and wvld_w computed once outside it; bit-identical */
        const int max_far_k0 = s_inv.qcta_lo - p.ext - (BC - 1);
        const int kb_far_end = (((qr.disc_qg & 8) != 0) && (max_far_k0 >= 0))
                               ? min(s_inv.kb_hi, max_far_k0 >> 5)
                               : (s_inv.kb_lo - 1);
        if (kb_start <= kb_far_end) {
            const bool wvld_w = (s_inv.wvld[warp] != 0);
            const int r0_f = warp * 16 + gid, r1_f = r0_f + 8;
            const float ts0_sc = sTs[r0_f / 3] * p.scale;
            const float ts1_sc = sTs[r1_f / 3] * p.scale;
#pragma unroll 1
            for (int kb = kb_start; kb <= kb_far_end; kb++) {
                const int cur = kb & 1;
                const bool nxt_async = (kb + 1 <= s_inv.kb_hi);
                ink2_cp_wait<0>();
                __syncthreads();
                if (nxt_async) CCG_TC3_ISSUE_ASYNC_R16(cur ^ 1, (kb + 1) << 5);
                if (wvld_w) {
                    float sc[NKT][4];
#pragma unroll
                    for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
                    {
                        const int br = (lane & 7) + ((lane >> 4) << 3), bc = (((lane >> 3) & 1) << 3);
#pragma unroll
                        for (int ks_i = 0; ks_i < KS; ks_i++) {
#pragma unroll
                            for (int j = 0; j < NKT; j += 2) {
                                uint32_t b[4];
                                ccg_tc_ldm(b, u_sm.kv.sK[cur] + ccg_tc_swz128(j * 8 + br, ks_i * 16 + bc));
                                ccg_f16_mma(sc[j],     qa[ks_i], b[0], b[1]);
                                ccg_f16_mma(sc[j + 1], qa[ks_i], b[2], b[3]);
                            }
                        }
                    }
                    float x0 = -1e30f, x1 = -1e30f;
#pragma unroll
                    for (int j = 0; j < NKT; j++) {
                        sc[j][0] *= ts0_sc; sc[j][1] *= ts0_sc;
                        sc[j][2] *= ts1_sc; sc[j][3] *= ts1_sc;
                        x0 = fmaxf(x0, fmaxf(sc[j][0], sc[j][1]));
                        x1 = fmaxf(x1, fmaxf(sc[j][2], sc[j][3]));
                    }
                    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
                    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
                    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
                    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
                    const float n0_m = fmaxf(m0, x0), n1_m = fmaxf(m1, x1);
                    const float c0 = __expf(m0 - n0_m), c1 = __expf(m1 - n1_m);
                    m0 = n0_m; m1 = n1_m;
                    l0 = __fmul_rn(l0, c0); l1 = __fmul_rn(l1, c1);
#pragma unroll
                    for (int dt = 0; dt < NDT; dt++) {
                        oa[dt][0] *= c0; oa[dt][1] *= c0;
                        oa[dt][2] *= c1; oa[dt][3] *= c1;
                    }
                    {
                        float dl0_a = 0.f, dl0_b = 0.f, dl1_a = 0.f, dl1_b = 0.f;
#pragma unroll
                        for (int kk = 0; kk < BC / 16; kk++) {
                            const int j0 = 2 * kk, j1 = 2 * kk + 1;
                            const float p0 = __expf(sc[j0][0] - m0);
                            const float p1 = __expf(sc[j0][1] - m0);
                            const float p2 = __expf(sc[j0][2] - m1);
                            const float p3 = __expf(sc[j0][3] - m1);
                            const uint32_t pk0 = ccg_f16x2(p0, p1), pk1 = ccg_f16x2(p2, p3);
                            const float s01 = p0 + p1, s23 = p2 + p3;
                            const float q0 = __expf(sc[j1][0] - m0);
                            const float q1 = __expf(sc[j1][1] - m0);
                            const float q2 = __expf(sc[j1][2] - m1);
                            const float q3 = __expf(sc[j1][3] - m1);
                            const uint32_t pk2 = ccg_f16x2(q0, q1), pk3 = ccg_f16x2(q2, q3);
                            if (kk == 0) { dl0_a = s01 + (q0 + q1); dl1_a = s23 + (q2 + q3); }
                            else         { dl0_b = s01 + (q0 + q1); dl1_b = s23 + (q2 + q3); }
                            sc[kk][0] = __uint_as_float(pk0);
                            sc[kk][1] = __uint_as_float(pk1);
                            sc[kk][2] = __uint_as_float(pk2);
                            sc[kk][3] = __uint_as_float(pk3);
                        }
                        l0 = __fadd_rn(l0, dl0_a); l0 = __fadd_rn(l0, dl0_b);
                        l1 = __fadd_rn(l1, dl1_a); l1 = __fadd_rn(l1, dl1_b);
                    }
                    {
                        const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
#pragma unroll
                        for (int kk = 0; kk < BC / 16; kk++) {
                            const uint32_t pk[4] = {
                                __float_as_uint(sc[kk][0]), __float_as_uint(sc[kk][1]),
                                __float_as_uint(sc[kk][2]), __float_as_uint(sc[kk][3])
                            };
#pragma unroll
                            for (int dt = 0; dt < NDT; dt += 2) {
                                uint32_t b[4];
                                ccg_tc_ldmt(b, u_sm.kv.sV[cur] + ccg_tc_swz128(kk * 16 + vr, dt * 8 + vcol));
                                ccg_f16_mma(oa[dt],     pk, b[0], b[1]);
                                ccg_f16_mma(oa[dt + 1], pk, b[2], b[3]);
                            }
                        }
                    }
                }
                if (!nxt_async) __syncthreads();
            }
            kb_start = kb_far_end + 1;
        }
    }

    for (int kb = kb_start; kb <= s_inv.kb_hi; kb++) {
        const int cur = kb & 1;
        const int k0 = kb << 5, n_keys = min(BC, s_inv.nt - k0);
        bool cur_async = true, nxt_async = false;

        if constexpr (NEW_RING16) {
            nxt_async = (kb + 1 <= s_inv.kb_hi);
            ink2_cp_wait<0>();
        } else {
            const bool kv16_al = (((p.k_off | p.v_off) & 7) == 0);
            cur_async = kv16_al && (k0 + BC <= p.pos_base);
            nxt_async = kv16_al && (kb + 1 <= s_inv.kb_hi) && (((kb + 1) << 5) + BC <= p.pos_base);
            if (cur_async) {
                ink2_cp_wait<0>();
            } else {
                const __half *kc_h = s_inv.kc_h, *vc_h = s_inv.vc_h;
                const float *ks_h = ks + p.ks_off + (long)s_inv.kvh * 128;
                const float *vs_h = vs + p.vs_off + (long)s_inv.kvh * 128;
                const int cm = s_inv.cap_mask;
                for (int e = tid; e < 512; e += NT) {
                    const int kl = e >> 4, d8 = (e & 15) << 3, key = k0 + kl;
                    const int sw = ccg_tc_swz128(kl, d8);
                    uint4 uk = make_uint4(0u, 0u, 0u, 0u), uv = uk;
                    if (kl < n_keys) {
                        if (key < p.pos_base) {
                            const int rm = cm >= 0 ? (key & cm) : (key % p.cap);
                            const uint2 k01 = *reinterpret_cast<const uint2 *>(kc_h + (long)rm * 128 + d8);
                            const uint2 k23 = *reinterpret_cast<const uint2 *>(kc_h + (long)rm * 128 + d8 + 4);
                            const uint2 v01 = *reinterpret_cast<const uint2 *>(vc_h + (long)rm * 128 + d8);
                            const uint2 v23 = *reinterpret_cast<const uint2 *>(vc_h + (long)rm * 128 + d8 + 4);
                            uk = make_uint4(k01.x, k01.y, k23.x, k23.y);
                            uv = make_uint4(v01.x, v01.y, v23.x, v23.y);
                        } else {
                            uk = ccg_ld8_f16(ks_h + (long)(key - p.pos_base) * p.kv_row + d8);
                            uv = ccg_ld8_f16(vs_h + (long)(key - p.pos_base) * p.kv_row + d8);
                        }
                    }
                    *reinterpret_cast<uint4 *>(u_sm.kv.sK[cur] + sw) = uk;
                    *reinterpret_cast<uint4 *>(u_sm.kv.sV[cur] + sw) = uv;
                }
            }
        }

        const int rb = RELP2 ? (cur << 2) : 0;
        const int d_min = max(0, s_inv.qcta_lo - (k0 + n_keys - 1)), d_max = s_inv.qcta_hi - k0;
        if (d_min < p.ext) {
            const int n_rel = min(d_max, p.ext - 1) - d_min + 1;
            const float *relp_b = s_inv.relp_b;
            for (int j = warp; j < 16; j += NW) {
                const float *rp = relp_b + (long)j * p.ext + d_min;
                if (lane < n_rel)      reinterpret_cast<float *>(&u_sm.kv.sRelp4[lane][rb])[j] = rp[lane];
                if (lane + 32 < n_rel) reinterpret_cast<float *>(&u_sm.kv.sRelp4[lane + 32][rb])[j] = rp[lane + 32];
            }
        }
        __syncthreads();

        if (nxt_async) {
            if constexpr (NEW_RING16) {
                CCG_TC3_ISSUE_ASYNC_R16(cur ^ 1, (kb + 1) << 5);
            } else {
                CCG_TC3_ISSUE_ASYNC_HIST(cur ^ 1, (kb + 1) << 5);
            }
        }

        const int wlo = s_inv.wlo[warp], whi = s_inv.whi[warp];
        const bool active = (s_inv.wvld[warp] != 0) && (k0 <= whi) && (!IS_SLID || k0 + BC - 1 + p.window > wlo);
        if (active) {
            float sc[NKT][4];
#pragma unroll
            for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            {
                const int br = (lane & 7) + ((lane >> 4) << 3), bc = (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int ks_i = 0; ks_i < KS; ks_i++) {
#pragma unroll
                    for (int j = 0; j < NKT; j += 2) {
                        uint32_t b[4];
                        ccg_tc_ldm(b, u_sm.kv.sK[cur] + ccg_tc_swz128(j * 8 + br, ks_i * 16 + bc));
                        ccg_f16_mma(sc[j],     qa[ks_i], b[0], b[1]);
                        ccg_f16_mma(sc[j + 1], qa[ks_i], b[2], b[3]);
                    }
                }
            }

            const int r0 = warp * 16 + gid, r1 = r0 + 8, win = p.window;
            const float ts0 = sTs[r0 / 3], ts1 = sTs[r1 / 3];
            const bool edge = !(k0 + BC - 1 <= wlo && (!IS_SLID || k0 + win > whi));
            float x0 = -1e30f, x1 = -1e30f;
            if (d_min < p.ext) {
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        if (!edge || (key <= qp0 && (!IS_SLID || key + win > qp0))) {
                            const int dist0 = qp0 - key;
                            float b0_ = 0.f;
                            if (dist0 < p.ext) {
                                const int ru0 = dist0 - d_min;
#pragma unroll
                                for (int g4 = 0; g4 < 4; g4++) {
                                    const float4 rv = sR4[r0][g4];
                                    const float4 pv = u_sm.kv.sRelp4[ru0][rb + g4];
                                    b0_ += rv.x * pv.x; b0_ += rv.y * pv.y; b0_ += rv.z * pv.z; b0_ += rv.w * pv.w;
                                }
                            }
                            sc[j][u] = ts0 * (sc[j][u] * p.scale + b0_);
                        } else sc[j][u] = -1e30f;

                        if (!edge || (key <= qp1 && (!IS_SLID || key + win > qp1))) {
                            const int dist1 = qp1 - key;
                            float b1_ = 0.f;
                            if (dist1 < p.ext) {
                                const int ru1 = dist1 - d_min;
#pragma unroll
                                for (int g4 = 0; g4 < 4; g4++) {
                                    const float4 rv = sR4[r1][g4];
                                    const float4 pv = u_sm.kv.sRelp4[ru1][rb + g4];
                                    b1_ += rv.x * pv.x; b1_ += rv.y * pv.y; b1_ += rv.z * pv.z; b1_ += rv.w * pv.w;
                                }
                            }
                            sc[j][2 + u] = ts1 * (sc[j][2 + u] * p.scale + b1_);
                        } else sc[j][2 + u] = -1e30f;

                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            } else if (!edge) {
                const float ts0_sc = ts0 * p.scale, ts1_sc = ts1 * p.scale;
#pragma unroll
                for (int j = 0; j < NKT; j++) {
                    sc[j][0] *= ts0_sc; sc[j][1] *= ts0_sc;
                    sc[j][2] *= ts1_sc; sc[j][3] *= ts1_sc;
                    x0 = fmaxf(x0, fmaxf(sc[j][0], sc[j][1]));
                    x1 = fmaxf(x1, fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                const float ts0_sc = ts0 * p.scale, ts1_sc = ts1 * p.scale;
#pragma unroll
                for (int j = 0; j < NKT; j++) {
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const int key = k0 + j * 8 + tig * 2 + u;
                        sc[j][u]     = (key <= qp0 && (!IS_SLID || key + win > qp0)) ? (sc[j][u] * ts0_sc)     : -1e30f;
                        sc[j][2 + u] = (key <= qp1 && (!IS_SLID || key + win > qp1)) ? (sc[j][2 + u] * ts1_sc) : -1e30f;
                        x0 = fmaxf(x0, sc[j][u]);
                        x1 = fmaxf(x1, sc[j][2 + u]);
                    }
                }
            }

            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0_m = fmaxf(m0, x0), n1_m = fmaxf(m1, x1);
            const float c0 = __expf(m0 - n0_m), c1 = __expf(m1 - n1_m);
            m0 = n0_m; m1 = n1_m;
            l0 *= c0; l1 *= c1;
#pragma unroll
            for (int dt = 0; dt < NDT; dt++) {
                oa[dt][0] *= c0; oa[dt][1] *= c0;
                oa[dt][2] *= c1; oa[dt][3] *= c1;
            }
            {
                float dl0_a = 0.f, dl0_b = 0.f, dl1_a = 0.f, dl1_b = 0.f;
                #pragma unroll
                for (int kk = 0; kk < BC / 16; kk++) {
                    const int j0 = 2 * kk, j1 = 2 * kk + 1;
                    const float p0 = sc[j0][0] > -1e29f ? __expf(sc[j0][0] - m0) : 0.f;
                    const float p1 = sc[j0][1] > -1e29f ? __expf(sc[j0][1] - m0) : 0.f;
                    const float p2 = sc[j0][2] > -1e29f ? __expf(sc[j0][2] - m1) : 0.f;
                    const float p3 = sc[j0][3] > -1e29f ? __expf(sc[j0][3] - m1) : 0.f;
                    const uint32_t pk0 = ccg_f16x2(p0, p1), pk1 = ccg_f16x2(p2, p3);
                    const float s01 = p0 + p1, s23 = p2 + p3;
                    const float q0 = sc[j1][0] > -1e29f ? __expf(sc[j1][0] - m0) : 0.f;
                    const float q1 = sc[j1][1] > -1e29f ? __expf(sc[j1][1] - m0) : 0.f;
                    const float q2 = sc[j1][2] > -1e29f ? __expf(sc[j1][2] - m1) : 0.f;
                    const float q3 = sc[j1][3] > -1e29f ? __expf(sc[j1][3] - m1) : 0.f;
                    const uint32_t pk2 = ccg_f16x2(q0, q1), pk3 = ccg_f16x2(q2, q3);
                    if (kk == 0) { dl0_a = s01 + (q0 + q1); dl1_a = s23 + (q2 + q3); }
                    else         { dl0_b = s01 + (q0 + q1); dl1_b = s23 + (q2 + q3); }
                    sc[kk][0] = __uint_as_float(pk0);
                    sc[kk][1] = __uint_as_float(pk1);
                    sc[kk][2] = __uint_as_float(pk2);
                    sc[kk][3] = __uint_as_float(pk3);
                }
                l0 += dl0_a; l0 += dl0_b;
                l1 += dl1_a; l1 += dl1_b;
            }
            {
                const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
#pragma unroll
                for (int kk = 0; kk < BC / 16; kk++) {
                    const uint32_t pk[4] = {
                        __float_as_uint(sc[kk][0]), __float_as_uint(sc[kk][1]),
                        __float_as_uint(sc[kk][2]), __float_as_uint(sc[kk][3])
                    };
#pragma unroll
                    for (int dt = 0; dt < NDT; dt += 2) {
                        uint32_t b[4];
                        ccg_tc_ldmt(b, u_sm.kv.sV[cur] + ccg_tc_swz128(kk * 16 + vr, dt * 8 + vcol));
                        ccg_f16_mma(oa[dt],     pk, b[0], b[1]);
                        ccg_f16_mma(oa[dt + 1], pk, b[2], b[3]);
                    }
                }
            }
        }
        if constexpr (NEW_RING16) {
            if (!nxt_async || (!RELP2 && (s_inv.qcta_lo - (k0 + 63) < p.ext))) {
                __syncthreads();
            }
        } else {
            if (!cur_async || !nxt_async || (s_inv.qcta_lo - (k0 + 63) < p.ext)) {
                __syncthreads();
            }
        }
    }
    #undef CCG_TC3_ISSUE_ASYNC_HIST
    #undef CCG_TC3_ISSUE_ASYNC_R16

    store_output<O_MODE, BATCH_Z>(o, gate, p, qr, s_inv, &u_sm, oa, l0, l1);
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)ks; (void)vs; (void)r_in; (void)relp; (void)tau; (void)gate; (void)p; (void)qr; (void)bd;
#endif
}

template <bool IS_SLID, bool FUSE_QR, bool LPT_GRID, bool NEW_RING16 = false, int O_MODE = -1, bool RELP2 = false>
__global__ static void __launch_bounds__(192, 2)
ccg_relattn_pf_tc_f16_k(const float *__restrict__ q, const __half *kc, const __half *vc,
                       float *__restrict__ o, const float *ks, const float *vs,
                       const float *__restrict__ r_in, const float *__restrict__ relp,
                       const float *__restrict__ tau, const float *__restrict__ gate,
                       CcRelAttn p, CcInk2QrClipInl qr) {
    COLI_PDL_WAIT();
    ccg_relattn_pf_tc_f16_body<IS_SLID, FUSE_QR, LPT_GRID, NEW_RING16, O_MODE, RELP2, false>(
        q, kc, vc, o, ks, vs, r_in, relp, tau, gate, p, qr, nullptr);
}

template <bool IS_SLID>
__global__ static void __launch_bounds__(192, 2)
ccg_relattn_pf_tc_f16_batch_k(const float *__restrict__ q, float *__restrict__ o,
                             const float *__restrict__ r_in, const float *__restrict__ relp,
                             const float *__restrict__ tau, const float *__restrict__ gate,
                             CcRelAttn p, CcInk2QrClipInl qr, CcTc3BatchDesc bd) {
    COLI_PDL_WAIT();
    ccg_relattn_pf_tc_f16_body<IS_SLID, true, false, true, 2, true, true>(
        q, nullptr, nullptr, o, nullptr, nullptr, r_in, relp, tau, gate, p, qr, &bd);
}

/* ---- a decode row's attention -------------------------------------------------------------------- */

template <typename KT = float>
__global__ static void __launch_bounds__(128, 4)
ccg_relattn_dec_gqa3_k(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
                       const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
                       const float *__restrict__ tau, CcRelAttn p, float *__restrict__ part) {
    COLI_PDL_WAIT();
    const int kvh = (int)blockIdx.x, s = (int)blockIdx.y, z = (int)blockIdx.z, tid = (int)threadIdx.x;
    const int qpos = p.pos_base + s;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const int b0 = z * 128;
    const int stride = 130;   /* p.hd + 2 */
    if (b0 >= n) {
#pragma unroll
        for (int g = 0; g < 3; g++) {
            float *pp = part + (((long)s * p.H + (3 * kvh + g)) * gridDim.z + z) * stride;
            if (tid == 0) { pp[0] = -3.0e38f; pp[1] = 0.f; }
            pp[2 + tid] = 0.f;
        }
        return;
    }

    union Stage {
        float sK[2][16][130];   /* (4 * 130) % 32 == 8: 0 bank conflicts on write and read */
        float sV[2][16][128];
    };
    __shared__ __align__(16) float sQ[3][128];
    __shared__ __align__(16) float sR[3][16];
    __shared__ __align__(16) float sPe[3][128];
    __shared__ float sRed[128];
    __shared__ __align__(16) Stage stg;

#pragma unroll
    for (int g = 0; g < 3; g++) {
        sQ[g][tid] = q[p.q_off + (long)s * p.q_row + (long)(3 * kvh + g) * 128 + tid];
    }
    if (tid < 48) {
        const int g = tid >> 4, j = tid & 15;
        sR[g][j] = r[p.r_off + (long)s * p.r_row + (long)(3 * kvh + g) * 16 + j];
    }
    __syncthreads();

    const int cnt = min(128, n - b0);
    const int n_k4 = 4 * cnt;
    const int t_min = t0 + b0;
    const float ts = tau[p.tau_off + s];
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *ks_h = kvs + p.ks_off + (long)kvh * 128;
    const float *vs_h = kvs + p.vs_off + (long)kvh * 128;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int e = tid; e < n_k4; e += 128) {
        const int k_idx = e >> 2, d4 = e & 3, t = t_min + k_idx;
        const float4 v = t < p.pos_base ? ccg_ld_kv4(kc_h + (long)(t % p.cap) * 128 + 4 * d4)
                                        : ccg_ld_kv4(ks_h + (long)(t - p.pos_base) * p.kv_row + 4 * d4);
        stg.sK[0][4 * d4 + 0][k_idx] = v.x; stg.sK[0][4 * d4 + 1][k_idx] = v.y;
        stg.sK[0][4 * d4 + 2][k_idx] = v.z; stg.sK[0][4 * d4 + 3][k_idx] = v.w;
    }
    __syncthreads();

    for (int s_d = 0; s_d < 8; s_d++) {
        const int cur = s_d & 1, d0 = s_d * 16;
        float4 pf[4];
        if (s_d < 7) {
            const int d_nxt = d0 + 16;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int e = tid + it * 128;
                if (e < n_k4) {
                    const int k_idx = e >> 2, d4 = e & 3, t = t_min + k_idx;
                    pf[it] = t < p.pos_base ? ccg_ld_kv4(kc_h + (long)(t % p.cap) * 128 + d_nxt + 4 * d4)
                                            : ccg_ld_kv4(ks_h + (long)(t - p.pos_base) * p.kv_row + d_nxt + 4 * d4);
                }
            }
        }
        if (tid < cnt) {
#pragma unroll
            for (int d = 0; d < 16; d++) {
                const float kv = stg.sK[cur][d][tid];
                a0 += sQ[0][d0 + d] * kv;
                a1 += sQ[1][d0 + d] * kv;
                a2 += sQ[2][d0 + d] * kv;
            }
        }
        if (s_d < 7) {
            const int nxt = cur ^ 1;
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int e = tid + it * 128;
                if (e < n_k4) {
                    const int k_idx = e >> 2, d4 = e & 3;
                    stg.sK[nxt][4 * d4 + 0][k_idx] = pf[it].x; stg.sK[nxt][4 * d4 + 1][k_idx] = pf[it].y;
                    stg.sK[nxt][4 * d4 + 2][k_idx] = pf[it].z; stg.sK[nxt][4 * d4 + 3][k_idx] = pf[it].w;
                }
            }
            __syncthreads();
        }
    }

    float sv[3];
    if (tid < cnt) {
        const int dist = qpos - (t_min + tid);
        float b0_ = 0.f, b1_ = 0.f, b2_ = 0.f;
        if (dist < p.ext) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const float rv = relp[p.relp_off + (long)j * p.ext + dist];
                b0_ += sR[0][j] * rv; b1_ += sR[1][j] * rv; b2_ += sR[2][j] * rv;
            }
        }
        sv[0] = ts * (a0 * p.scale + b0_);
        sv[1] = ts * (a1 * p.scale + b1_);
        sv[2] = ts * (a2 * p.scale + b2_);
    } else {
        sv[0] = sv[1] = sv[2] = -3.0e38f;
    }

    float m_g[3], l_g[3];
#pragma unroll
    for (int g = 0; g < 3; g++) {
        sRed[tid] = sv[g];
        __syncthreads();
        if (tid < 64) sRed[tid] = fmaxf(sRed[tid], sRed[tid + 64]);
        __syncthreads();
        if (tid < 32) {
            float v = fmaxf(sRed[tid], sRed[tid + 32]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            if (tid == 0) sRed[0] = v;
        }
        __syncthreads();
        const float mn = fmaxf(-3.0e38f, sRed[0]);
        __syncthreads();
        const float e = tid < cnt ? expf(sv[g] - mn) : 0.f;
        sPe[g][tid] = e; sRed[tid] = e;
        __syncthreads();
        if (tid < 64) sRed[tid] += sRed[tid + 64];
        __syncthreads();
        if (tid < 32) {
            float v = sRed[tid] + sRed[tid + 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (tid == 0) sRed[0] = v;
        }
        __syncthreads();
        const float corr = expf(-3.0e38f - mn);
        m_g[g] = mn;
        l_g[g] = 0.f * corr + sRed[0];
        __syncthreads();
    }

    /* Double-buffered cp.async.cg PV (sK is dead; softmax barriers already synchronized all threads) */
    const int n_slabs = (cnt + 15) >> 4;
    auto issue_v = [&](int buf, int u0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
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

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16, nv = min(16, cnt - u0);
        if (sl + 1 < n_slabs) issue_v(cur ^ 1, u0 + 16);
        for (int u = 0; u < nv; u++) {
            const float v = stg.sV[cur][u][tid];
            acc0 += sPe[0][u0 + u] * v;
            acc1 += sPe[1][u0 + u] * v;
            acc2 += sPe[2][u0 + u] * v;
        }
        if (sl + 1 < n_slabs) {
            ink2_cp_wait<0>();
            __syncthreads();
        }
    }

    float *pp0 = part + (((long)s * p.H + (3 * kvh + 0)) * gridDim.z + z) * stride;
    float *pp1 = part + (((long)s * p.H + (3 * kvh + 1)) * gridDim.z + z) * stride;
    float *pp2 = part + (((long)s * p.H + (3 * kvh + 2)) * gridDim.z + z) * stride;
    if (tid == 0) { pp0[0] = m_g[0]; pp0[1] = l_g[0]; pp1[0] = m_g[1]; pp1[1] = l_g[1]; pp2[0] = m_g[2]; pp2[1] = l_g[2]; }
    pp0[2 + tid] = acc0; pp1[2 + tid] = acc1; pp2[2 + tid] = acc2;
}

/* the one-row GQA-3 decode on a single tile (nc == 1, dim3(KVH, 1): K, V and relp read once, not three times).
 * K (XOR-swizzled) and V come by cp.async.cg in whole contiguous 512-byte rows, so GDDR6 with its inline ECC fetches
 * no more than they need; 19,456 B of shared memory (20,480 B with the driver's 1,024: five blocks an SM), an exact
 * softmax with three barriers and the warps in parallel, pos_dev when given, and ctx_q8 quantized in one pass by 12
 * threads in the shared memory of the dead Stage */
template <bool SPLIT_MATH, typename KT = float>
__global__ static void __launch_bounds__(128, 5)
ccg_relattn_dec1_gqa3_k(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
                        float *__restrict__ o, uint4 *__restrict__ q8_out, float *__restrict__ gdx_out,
                        const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
                        const float *__restrict__ tau, const float *__restrict__ gate, const int *__restrict__ pos_dev,
                        CcRelAttn p) {
    COLI_PDL_WAIT();
    const int kvh = (int)blockIdx.x, tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int pos_base = pos_dev ? *pos_dev : p.pos_base;
    const int qpos = pos_base;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int cnt = min(128, qpos - t0 + 1);
    union Stage {
        float sK[2][16][128];   /* 16 full 512B K rows x 2 buffers, XOR-swizzled by (u & 7) on float4 */
        float sV[2][16][128];   /* 16 full 512B V rows x 2 buffers */
        float sOut[12][33];     /* 3 heads x 4 Q8 blocks, stride-33 conflict-free SMEM quant staging */
    };
    union Qml {
        float sQ[3][128];
        float sML[3][2];
    };
    __shared__ __align__(16) Qml qml;
    __shared__ __align__(16) float sPe[3][128];
    __shared__ __align__(16) Stage stg;

#pragma unroll
    for (int g = 0; g < 3; g++) {
        qml.sQ[g][tid] = q[p.q_off + (long)(3 * kvh + g) * 128 + tid];
        sPe[g][tid] = -3.0e38f;
    }

    const int r_min = t0 % p.cap;
    const bool fast_lin = (t0 + cnt <= pos_base) && (r_min + cnt <= p.cap);
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const float *ks_h = kvs + p.ks_off + (long)kvh * 128;
    const float *r_h  = r + p.r_off + (long)(3 * kvh) * 16;
    const float ts    = tau[p.tau_off];
    const int n_slabs = (cnt + 15) >> 4;

    auto issue_k = [&](int buf, int u0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
            bool from_ring = true;
            const KT *sr = kc;
            const float *sn = ks_h;
            if (ok) {
                const int k_idx = u0 + u;
                if (fast_lin) sr = kc_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                else {
                    const int t = t0 + k_idx;
                    if (t < pos_base) {
                        int row = r_min + k_idx;
                        if (p.cap >= 128) { if (row >= p.cap) row -= p.cap; }
                        else row = t % p.cap;
                        sr = kc_h + (long)row * 128 + 4 * d4;
                    } else {
                        from_ring = false;
                        sn = ks_h + (long)(t - pos_base) * p.kv_row + 4 * d4;
                    }
                }
            }
            ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sK[buf][u])[d4 ^ (u & 7)], sr, sn, from_ring, ok);
        }
        ink2_cp_commit();
    };

    issue_k(0, 0);
    ink2_cp_wait<0>();
    __syncthreads();

    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16;
        if (sl + 1 < n_slabs) issue_k(cur ^ 1, u0 + 16);
        if (tid < 48) {
            const int g = tid >> 4, u = tid & 15, k_idx = u0 + u;
            if (k_idx < cnt) {
                float a = 0.f;
                const float *kr_sw = stg.sK[cur][u];
                const float *qg = qml.sQ[g];
#pragma unroll
                for (int d4 = 0; d4 < 32; d4++) {
                    const float4 kv = *reinterpret_cast<const float4 *>(kr_sw + 4 * (d4 ^ (u & 7)));
                    const float4 qv = *reinterpret_cast<const float4 *>(qg + 4 * d4);
                    a += qv.x * kv.x;
                    a += qv.y * kv.y;
                    a += qv.z * kv.z;
                    a += qv.w * kv.w;
                }
                const int dist = qpos - (t0 + k_idx);
                float bias = 0.f;
                if (dist < p.ext) {
                    const float *rg = r_h + g * 16;
#pragma unroll
                    for (int j = 0; j < 16; j++)
                        bias += __ldg(rg + j) * __ldg(relp + p.relp_off + (long)j * p.ext + dist);
                }
                sPe[g][k_idx] = ts * (a * p.scale + bias);
            }
        }
        if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();   /* sPe complete and sQ dead -> safe to write qml.sML */

    if (wp < 3) {
        float mx = fmaxf(fmaxf(sPe[wp][ln], sPe[wp][ln + 64]), fmaxf(sPe[wp][ln + 32], sPe[wp][ln + 96]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (ln == 0) {
            const float sink = p.has_sink ? tau[p.sink_off + (3 * kvh + wp)] : -3.0e38f;
            const float m_ref = SPLIT_MATH ? -3.0e38f : sink;
            qml.sML[wp][0] = fmaxf(m_ref, mx);
        }
    }
    __syncthreads();
    const float mn0 = qml.sML[0][0], mn1 = qml.sML[1][0], mn2 = qml.sML[2][0];
    sPe[0][tid] = tid < cnt ? expf(sPe[0][tid] - mn0) : 0.f;
    sPe[1][tid] = tid < cnt ? expf(sPe[1][tid] - mn1) : 0.f;
    sPe[2][tid] = tid < cnt ? expf(sPe[2][tid] - mn2) : 0.f;
    __syncthreads();
    if (wp < 3) {
        float sm = (sPe[wp][ln] + sPe[wp][ln + 64]) + (sPe[wp][ln + 32] + sPe[wp][ln + 96]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
        if (ln == 0) {
            const float sink = p.has_sink ? tau[p.sink_off + (3 * kvh + wp)] : -3.0e38f;
            const float m_ref = SPLIT_MATH ? -3.0e38f : sink;
            qml.sML[wp][1] = (SPLIT_MATH ? 0.f : (p.has_sink ? 1.f : 0.f)) * expf(m_ref - qml.sML[wp][0]) + sm;
        }
    }

    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *vs_h = kvs + p.vs_off + (long)kvh * 128;
    auto issue_v = [&](int buf, int u0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
            bool from_ring = true;
            const KT *sr = vc;
            const float *sn = vs_h;
            if (ok) {
                const int k_idx = u0 + u;
                if (fast_lin) sr = vc_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                else {
                    const int t = t0 + k_idx;
                    if (t < pos_base) {
                        int row = r_min + k_idx;
                        if (p.cap >= 128) { if (row >= p.cap) row -= p.cap; }
                        else row = t % p.cap;
                        sr = vc_h + (long)row * 128 + 4 * d4;
                    } else {
                        from_ring = false;
                        sn = vs_h + (long)(t - pos_base) * p.kv_row + 4 * d4;
                    }
                }
            }
            ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sV[buf][u])[d4], sr, sn, from_ring, ok);
        }
        ink2_cp_commit();
    };
    issue_v(0, 0);
    ink2_cp_wait<0>();
    __syncthreads();

    float acc[3] = {0.f, 0.f, 0.f};
    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16, nv = min(16, cnt - u0);
        if (sl + 1 < n_slabs) issue_v(cur ^ 1, u0 + 16);
        for (int u = 0; u < nv; u++) {
            const float v = stg.sV[cur][u][tid];
            acc[0] += sPe[0][u0 + u] * v;
            acc[1] += sPe[1][u0 + u] * v;
            acc[2] += sPe[2][u0 + u] * v;
        }
        if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
    }

    float outv[3];
#pragma unroll
    for (int g = 0; g < 3; g++) {
        const int h = 3 * kvh + g;
        const float mn = qml.sML[g][0], l0 = qml.sML[g][1];
        float v;
        if constexpr (SPLIT_MATH) {
            const float sink = p.has_sink ? tau[p.sink_off + h] : -3.0e38f;
            const float M = l0 > 0.f ? fmaxf(sink, mn) : sink;
            float L = p.has_sink ? expf(sink - M) : 0.f;
            float acc_o = 0.f;
            if (l0 > 0.f) {
                const float w0 = expf(mn - M);
                L += l0 * w0;
                acc_o += acc[g] * w0;
            }
            v = L > 0.f ? acc_o / L : 0.f;
        } else {
            const float inv = l0 > 0.f ? 1.f / l0 : 0.f;
            v = acc[g] * inv;
        }
        const long idx = p.o_off + (long)h * 128 + tid;
        if (gate) v = v * cc_sig(gate[idx]);
        o[idx] = v;
        outv[g] = v;
    }
    if (q8_out) {
        __syncthreads();   /* sV dead -> safe to overlay stg.sOut[12][33] */
        stg.sOut[0 * 4 + wp][ln] = outv[0];
        stg.sOut[1 * 4 + wp][ln] = outv[1];
        stg.sOut[2 * 4 + wp][ln] = outv[2];
        __syncthreads();
        if (tid < 12) ccg_quant_q8_smem32(stg.sOut[tid], 0, kvh * 12 + tid, p.H * 4, ccg_bd_xq_row(p.H * 128), q8_out, gdx_out);
    }
}

/* K (XOR-swizzled) and V by cp.async.cg in whole contiguous 512-byte rows, SLAB = 16: 19,456 B of shared memory
 * (20,480 B with the driver's 1,024: five blocks an SM, 40 KiB in flight an SM), and no K bytes fetched for nothing
 * by GDDR6's inline ECC, as smaller requests had; the exact softmax with three barriers, split ml/acc, pos_dev */
template <typename KT = float>
__global__ static void __launch_bounds__(128, 5)
ccg_relattn_dec_gqa3_slab_k(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
                          const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
                          const float *__restrict__ tau, const int *__restrict__ pos_dev, CcRelAttn p,
                          float2 *__restrict__ ml_part, float *__restrict__ acc_part) {
    COLI_PDL_WAIT();
    const int kvh = (int)blockIdx.x, s = (int)blockIdx.y, z = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int pos_base = pos_dev ? *pos_dev : p.pos_base;
    const int qpos = pos_base + s;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const int b0 = z * 128;
    if (b0 >= n) return;   /* the warp join scans only z < nc_live */

    union Stage {
        float sK[2][16][128];   /* 16 full 512B K rows x 2 buffers = 16,384 B, XOR-swizzled on float4 */
        float sV[2][16][128];   /* 16 full 512B V rows x 2 buffers = 16,384 B */
    };
    union Qml {
        float sQ[3][128];       /* 1,536 B */
        float sML[3][2];        /* overlaid after sQ is dead */
    };
    __shared__ __align__(16) Qml qml;
    __shared__ __align__(16) float sPe[3][128];   /* 1,536 B -> total user SMEM = 19,456 B exact */
    __shared__ __align__(16) Stage stg;

#pragma unroll
    for (int g = 0; g < 3; g++) {
        qml.sQ[g][tid] = q[p.q_off + (long)s * p.q_row + (long)(3 * kvh + g) * 128 + tid];
        sPe[g][tid] = -3.0e38f;
    }

    const int cnt = min(128, n - b0);
    const int t_min = t0 + b0;
    const int r_min = t_min % p.cap;
    const bool fast_lin = (t_min + cnt <= pos_base) && (r_min + cnt <= p.cap);
    const KT *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const float *ks_h = kvs + p.ks_off + (long)kvh * 128;
    const float *r_h  = r + p.r_off + (long)s * p.r_row + (long)(3 * kvh) * 16;
    const float ts    = tau[p.tau_off + s];
    const int n_slabs = (cnt + 15) >> 4;

    auto issue_k = [&](int buf, int u0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
            bool from_ring = true;
            const KT *sr = kc;
            const float *sn = ks_h;
            if (ok) {
                const int k_idx = u0 + u;
                if (fast_lin) sr = kc_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                else {
                    const int t = t_min + k_idx;
                    if (t < pos_base) {
                        int row = r_min + k_idx;
                        if (p.cap >= 128) { if (row >= p.cap) row -= p.cap; }
                        else row = t % p.cap;
                        sr = kc_h + (long)row * 128 + 4 * d4;
                    } else {
                        from_ring = false;
                        sn = ks_h + (long)(t - pos_base) * p.kv_row + 4 * d4;
                    }
                }
            }
            ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sK[buf][u])[d4 ^ (u & 7)], sr, sn, from_ring, ok);
        }
        ink2_cp_commit();
    };

    issue_k(0, 0);
    ink2_cp_wait<0>();
    __syncthreads();

    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16;
        if (sl + 1 < n_slabs) issue_k(cur ^ 1, u0 + 16);
        if (tid < 48) {
            const int g = tid >> 4, u = tid & 15, k_idx = u0 + u;
            if (k_idx < cnt) {
                float a = 0.f;
                const float *kr_sw = stg.sK[cur][u];
                const float *qg = qml.sQ[g];
#pragma unroll
                for (int d4 = 0; d4 < 32; d4++) {
                    const float4 kv = *reinterpret_cast<const float4 *>(kr_sw + 4 * (d4 ^ (u & 7)));
                    const float4 qv = *reinterpret_cast<const float4 *>(qg + 4 * d4);
                    a += qv.x * kv.x;
                    a += qv.y * kv.y;
                    a += qv.z * kv.z;
                    a += qv.w * kv.w;
                }
                const int dist = qpos - (t_min + k_idx);
                float bias = 0.f;
                if (dist < p.ext) {
                    const float *rg = r_h + g * 16;
#pragma unroll
                    for (int j = 0; j < 16; j++)
                        bias += __ldg(rg + j) * __ldg(relp + p.relp_off + (long)j * p.ext + dist);
                }
                sPe[g][k_idx] = ts * (a * p.scale + bias);
            }
        }
        if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();   /* sPe complete and sQ dead -> safe to write qml.sML */

    /* 3-barrier warp-parallel exact dev softmax (warps 0,1,2 each reduce one head in exact off=64..1 order) */
    if (wp < 3) {
        float mx = fmaxf(fmaxf(sPe[wp][ln], sPe[wp][ln + 64]), fmaxf(sPe[wp][ln + 32], sPe[wp][ln + 96]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (ln == 0) qml.sML[wp][0] = fmaxf(-3.0e38f, mx);
    }
    __syncthreads();
    const float mn0 = qml.sML[0][0], mn1 = qml.sML[1][0], mn2 = qml.sML[2][0];
    sPe[0][tid] = tid < cnt ? expf(sPe[0][tid] - mn0) : 0.f;
    sPe[1][tid] = tid < cnt ? expf(sPe[1][tid] - mn1) : 0.f;
    sPe[2][tid] = tid < cnt ? expf(sPe[2][tid] - mn2) : 0.f;
    __syncthreads();
    if (wp < 3) {
        float sm = (sPe[wp][ln] + sPe[wp][ln + 64]) + (sPe[wp][ln + 32] + sPe[wp][ln + 96]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
        if (ln == 0) qml.sML[wp][1] = 0.f * expf(-3.0e38f - qml.sML[wp][0]) + sm;
    }

    const KT *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *vs_h = kvs + p.vs_off + (long)kvh * 128;
    auto issue_v = [&](int buf, int u0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
            bool from_ring = true;
            const KT *sr = vc;
            const float *sn = vs_h;
            if (ok) {
                const int k_idx = u0 + u;
                if (fast_lin) sr = vc_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                else {
                    const int t = t_min + k_idx;
                    if (t < pos_base) {
                        int row = r_min + k_idx;
                        if (p.cap >= 128) { if (row >= p.cap) row -= p.cap; }
                        else row = t % p.cap;
                        sr = vc_h + (long)row * 128 + 4 * d4;
                    } else {
                        from_ring = false;
                        sn = vs_h + (long)(t - pos_base) * p.kv_row + 4 * d4;
                    }
                }
            }
            ccg_stage_kv4(&reinterpret_cast<float4 *>(stg.sV[buf][u])[d4], sr, sn, from_ring, ok);
        }
        ink2_cp_commit();
    };
    issue_v(0, 0);
    ink2_cp_wait<0>();
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16, nv = min(16, cnt - u0);
        if (sl + 1 < n_slabs) issue_v(cur ^ 1, u0 + 16);
        for (int u = 0; u < nv; u++) {
            const float v = stg.sV[cur][u][tid];
            acc0 += sPe[0][u0 + u] * v;
            acc1 += sPe[1][u0 + u] * v;
            acc2 += sPe[2][u0 + u] * v;
        }
        if (sl + 1 < n_slabs) { ink2_cp_wait<0>(); __syncthreads(); }
    }

    const long hbase = ((long)s * p.H + (3 * kvh)) * gridDim.z + z;
    const long hstep = (long)gridDim.z;
    if (tid == 0) {
        ml_part[hbase + 0 * hstep] = make_float2(qml.sML[0][0], qml.sML[0][1]);
        ml_part[hbase + 1 * hstep] = make_float2(qml.sML[1][0], qml.sML[1][1]);
        ml_part[hbase + 2 * hstep] = make_float2(qml.sML[2][0], qml.sML[2][1]);
    }
    acc_part[(hbase + 0 * hstep) * 128 + tid] = acc0;
    acc_part[(hbase + 1 * hstep) * 128 + tid] = acc1;
    acc_part[(hbase + 2 * hstep) * 128 + tid] = acc2;
}

/* dec_gqa3_slab<__half> with the fp16 ring rows of the next slab in registers while the
 * current slab is computed. ccg_stage_kv4<__half> loads them synchronously (LDG.64 -> HADD2.F32 -> STS.128 one
 * iteration after the other), so for the fp16 ring the double buffer overlapped nothing: 1 KB in flight per CTA.
 * fetch() issues a thread's 4 LDG.64 into h[4] (the current tokens' fp32 rows still by cp.async, the dead rows
 * zeroed, as before), the slab is computed, then commit() converts as ccg_ld_kv4 does and stores in the same place
 * (K with the d4 ^ (u & 7) swizzle). The shared tiles, the operands and the order of every sum are the old kernel's:
 * the same bits (micro-test: memcmp 0 over linear caches, wrapped rings, a ring under 128 rows, S 1-2, dead CTAs;
 * FP opcodes per source line as before). COLI_CUDA_INK2_DECODE_ATTN_PIPE=0 keeps ccg_relattn_dec_gqa3_slab_k<__half>. */
__global__ static void __launch_bounds__(128, 5)
ccg_relattn_dec_gqa3_slab_pre_k(const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
                           const float *__restrict__ kvs, const float *__restrict__ r, const float *__restrict__ relp,
                           const float *__restrict__ tau, const int *__restrict__ pos_dev, CcRelAttn p,
                           float2 *__restrict__ ml_part, float *__restrict__ acc_part) {
    COLI_PDL_WAIT();
    const int kvh = (int)blockIdx.x, s = (int)blockIdx.y, z = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, wp = tid >> 5, ln = tid & 31;
    const int pos_base = pos_dev ? *pos_dev : p.pos_base;
    const int qpos = pos_base + s;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const int b0 = z * 128;
    if (b0 >= n) return;   /* the warp join scans only z < nc_live */

    union Stage {
        float sK[2][16][128];
        float sV[2][16][128];
    };
    union Qml {
        float sQ[3][128];
        float sML[3][2];
    };
    __shared__ __align__(16) Qml qml;
    __shared__ __align__(16) float sPe[3][128];
    __shared__ __align__(16) Stage stg;

#pragma unroll
    for (int g = 0; g < 3; g++) {
        qml.sQ[g][tid] = q[p.q_off + (long)s * p.q_row + (long)(3 * kvh + g) * 128 + tid];
        sPe[g][tid] = -3.0e38f;
    }

    const int cnt = min(128, n - b0);
    const int t_min = t0 + b0;
    const int r_min = t_min % p.cap;
    const bool fast_lin = (t_min + cnt <= pos_base) && (r_min + cnt <= p.cap);
    const __half *kc_h = kc + p.k_off + (long)kvh * p.cap * 128;
    const float *ks_h = kvs + p.ks_off + (long)kvh * 128;
    const float *r_h  = r + p.r_off + (long)s * p.r_row + (long)(3 * kvh) * 16;
    const float ts    = tau[p.tau_off + s];
    const int n_slabs = (cnt + 15) >> 4;
    const __half *vc_h = vc + p.v_off + (long)kvh * p.cap * 128;
    const float *vs_h = kvs + p.vs_off + (long)kvh * 128;

    /* the fp16 ring rows of a slab into h[4] (bit it of rm set), the current token's fp32 rows by cp.async and the
     * dead rows zeroed straight into the buffer: ccg_stage_kv4<__half>'s three cases, the first one deferred */
    uint2 h[4];
    unsigned rm = 0;
    auto fetch = [&](float (*buf)[128], int u0, const __half *base_h, const float *base_n, bool swz) {
        rm = 0;
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int e = tid + it * 128;
            const int u = e >> 5, d4 = e & 31;
            const bool ok = (u0 + u) < cnt;
            bool from_ring = true;
            const __half *sr = base_h;
            const float *sn = base_n;
            if (ok) {
                const int k_idx = u0 + u;
                if (fast_lin) sr = base_h + (long)(r_min + k_idx) * 128 + 4 * d4;
                else {
                    const int t = t_min + k_idx;
                    if (t < pos_base) {
                        int row = r_min + k_idx;
                        if (p.cap >= 128) { if (row >= p.cap) row -= p.cap; }
                        else row = t % p.cap;
                        sr = base_h + (long)row * 128 + 4 * d4;
                    } else {
                        from_ring = false;
                        sn = base_n + (long)(t - pos_base) * p.kv_row + 4 * d4;
                    }
                }
            }
            float4 *dst = &reinterpret_cast<float4 *>(buf[u])[swz ? (d4 ^ (u & 7)) : d4];
            if (!ok) *dst = make_float4(0.f, 0.f, 0.f, 0.f);
            else if (from_ring) { h[it] = *reinterpret_cast<const uint2 *>(sr); rm |= 1u << it; }
            else ink2_cp16_cg((unsigned)__cvta_generic_to_shared(dst), sn, true);
        }
        ink2_cp_commit();
    };
    auto commit = [&](float (*buf)[128], bool swz) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            if (rm & (1u << it)) {
                const int e = tid + it * 128;
                const int u = e >> 5, d4 = e & 31;
                const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&h[it].x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&h[it].y));
                reinterpret_cast<float4 *>(buf[u])[swz ? (d4 ^ (u & 7)) : d4] = make_float4(a.x, a.y, b.x, b.y);
            }
        }
    };

    fetch(stg.sK[0], 0, kc_h, ks_h, true);
    commit(stg.sK[0], true);
    ink2_cp_wait<0>();
    __syncthreads();

    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16;
        if (sl + 1 < n_slabs) fetch(stg.sK[cur ^ 1], u0 + 16, kc_h, ks_h, true);
        if (tid < 48) {
            const int g = tid >> 4, u = tid & 15, k_idx = u0 + u;
            if (k_idx < cnt) {
                float a = 0.f;
                const float *kr_sw = stg.sK[cur][u];
                const float *qg = qml.sQ[g];
#pragma unroll
                for (int d4 = 0; d4 < 32; d4++) {
                    const float4 kv = *reinterpret_cast<const float4 *>(kr_sw + 4 * (d4 ^ (u & 7)));
                    const float4 qv = *reinterpret_cast<const float4 *>(qg + 4 * d4);
                    a += qv.x * kv.x;
                    a += qv.y * kv.y;
                    a += qv.z * kv.z;
                    a += qv.w * kv.w;
                }
                const int dist = qpos - (t_min + k_idx);
                float bias = 0.f;
                if (dist < p.ext) {
                    const float *rg = r_h + g * 16;
#pragma unroll
                    for (int j = 0; j < 16; j++)
                        bias += __ldg(rg + j) * __ldg(relp + p.relp_off + (long)j * p.ext + dist);
                }
                sPe[g][k_idx] = ts * (a * p.scale + bias);
            }
        }
        if (sl + 1 < n_slabs) { commit(stg.sK[cur ^ 1], true); ink2_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();   /* sPe complete and sQ dead -> safe to write qml.sML */

    if (wp < 3) {
        float mx = fmaxf(fmaxf(sPe[wp][ln], sPe[wp][ln + 64]), fmaxf(sPe[wp][ln + 32], sPe[wp][ln + 96]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (ln == 0) qml.sML[wp][0] = fmaxf(-3.0e38f, mx);
    }
    __syncthreads();
    const float mn0 = qml.sML[0][0], mn1 = qml.sML[1][0], mn2 = qml.sML[2][0];
    sPe[0][tid] = tid < cnt ? expf(sPe[0][tid] - mn0) : 0.f;
    sPe[1][tid] = tid < cnt ? expf(sPe[1][tid] - mn1) : 0.f;
    sPe[2][tid] = tid < cnt ? expf(sPe[2][tid] - mn2) : 0.f;
    __syncthreads();
    if (wp < 3) {
        float sm = (sPe[wp][ln] + sPe[wp][ln + 64]) + (sPe[wp][ln + 32] + sPe[wp][ln + 96]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
        if (ln == 0) qml.sML[wp][1] = 0.f * expf(-3.0e38f - qml.sML[wp][0]) + sm;
    }

    fetch(stg.sV[0], 0, vc_h, vs_h, false);
    commit(stg.sV[0], false);
    ink2_cp_wait<0>();
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int sl = 0; sl < n_slabs; sl++) {
        const int cur = sl & 1, u0 = sl * 16, nv = min(16, cnt - u0);
        if (sl + 1 < n_slabs) fetch(stg.sV[cur ^ 1], u0 + 16, vc_h, vs_h, false);
        for (int u = 0; u < nv; u++) {
            const float v = stg.sV[cur][u][tid];
            acc0 += sPe[0][u0 + u] * v;
            acc1 += sPe[1][u0 + u] * v;
            acc2 += sPe[2][u0 + u] * v;
        }
        if (sl + 1 < n_slabs) { commit(stg.sV[cur ^ 1], false); ink2_cp_wait<0>(); __syncthreads(); }
    }

    const long hbase = ((long)s * p.H + (3 * kvh)) * gridDim.z + z;
    const long hstep = (long)gridDim.z;
    if (tid == 0) {
        ml_part[hbase + 0 * hstep] = make_float2(qml.sML[0][0], qml.sML[0][1]);
        ml_part[hbase + 1 * hstep] = make_float2(qml.sML[1][0], qml.sML[1][1]);
        ml_part[hbase + 2 * hstep] = make_float2(qml.sML[2][0], qml.sML[2][1]);
    }
    acc_part[(hbase + 0 * hstep) * 128 + tid] = acc0;
    acc_part[(hbase + 1 * hstep) * 128 + tid] = acc1;
    acc_part[(hbase + 2 * hstep) * 128 + tid] = acc2;
}

/* Each CTA computes one head and one tile of 128 positions. The padded rows distribute
 * reads of the same key dimension across shared-memory banks. Reuse the tile for V
 * after all dot products have been computed.
 * The current token is still consumed in FP32 before the half KV cache is updated. */
template<bool PARTIAL, bool SPLIT_MATH>
__global__ static void __launch_bounds__(128)
ccg_relattn_head_s1_k(const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
                      const float *kvs, const float *r, const float *relp, const float *tau, const int *pos_dev,
                      CcRelAttn p, float2 *ml, float *parts, float *o, uint4 *qo, float *dx, const float *gate) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, z = blockIdx.z, t = threadIdx.x;
    const int pos = pos_dev ? *pos_dev : p.pos_base;
    const int start = (p.window > 0 ? max(0, pos - p.window + 1) : 0) + z * 128;
    const int n = min(128, pos - start + 1);
    if (n <= 0) return;
    const int kvh = h / 3;
    kc += p.k_off + (size_t)kvh * p.cap * 128;
    vc += p.v_off + (size_t)kvh * p.cap * 128;
    const float *kn = kvs + p.ks_off + kvh * 128, *vn = kvs + p.vs_off + kvh * 128;
    const int cached = min(n, pos - start);
    union Stage {
        __half key[128][130];
        __half val[128][128];
    };
    __shared__ __align__(16) Stage sm;
    __shared__ float query[128], rel[16], scores[128], max_score, sum_weights;
    __shared__ int row[128];
    query[t] = q[p.q_off + h * 128 + t];
    if (t < 16) rel[t] = r[p.r_off + h * 16 + t];
    if (t < cached) row[t] = (start + t) % p.cap;
    __syncthreads();
    for (int k = t; k < cached * 16; k += 128) {
        const int u = k >> 4, d = (k & 15) * 8;
        const uint4 v = *reinterpret_cast<const uint4 *>(kc + (size_t)row[u] * 128 + d);
        unsigned *dst = reinterpret_cast<unsigned *>(sm.key[u] + d);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();
    float score = -3.0e38f;
    if (t < n) {
        float a = 0.f, b = 0.f;
        if (t < cached) {
            #pragma unroll 8
            for (int d = 0; d < 128; d++) a = fmaf(query[d], __half2float(sm.key[t][d]), a);
        } else {
            #pragma unroll 8
            for (int d = 0; d < 128; d++) a = fmaf(query[d], kn[d], a);
        }
        const int dist = pos - (start + t);
        if (dist < p.ext) {
            #pragma unroll
            for (int j = 0; j < 16; j++) b = fmaf(rel[j], relp[p.relp_off + (size_t)j * p.ext + dist], b);
        }
        score = tau[p.tau_off] * (a * p.scale + b);
    }
    scores[t] = score;
    __syncthreads();
    for (int k = t; k < cached * 16; k += 128) {
        const int u = k >> 4, d = (k & 15) * 8;
        *reinterpret_cast<uint4 *>(sm.val[u] + d) = *reinterpret_cast<const uint4 *>(vc + (size_t)row[u] * 128 + d);
    }
    const float sink = p.has_sink ? tau[p.sink_off + h] : -3.0e38f;
    const float initial = SPLIT_MATH ? -3.0e38f : sink;
    if (t < 32) {
        float m = fmaxf(fmaxf(scores[t], scores[t + 64]), fmaxf(scores[t + 32], scores[t + 96]));
        #pragma unroll
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (!t) max_score = fmaxf(initial, m);
    }
    __syncthreads();
    const float mx = max_score;
    scores[t] = t < n ? expf(score - mx) : 0.f;
    __syncthreads();
    if (t < 32) {
        float sum = (scores[t] + scores[t + 64]) + (scores[t + 32] + scores[t + 96]);
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (!t) sum_weights = (!SPLIT_MATH && p.has_sink ? 1.f : 0.f) * expf(initial - mx) + sum;
    }
    float acc = 0.f;
    #pragma unroll 4
    for (int j = 0; j < cached; j++) acc = fmaf(scores[j], __half2float(sm.val[j][t]), acc);
    if (cached < n) acc = fmaf(scores[cached], vn[t], acc);
    __syncthreads();
    if constexpr (PARTIAL) {
        const size_t i = (size_t)h * gridDim.z + z;
        if (!t) ml[i] = make_float2(mx, sum_weights);
        parts[i * 128 + t] = acc;
    } else {
        const float total = sum_weights;
        float value;
        if constexpr (SPLIT_MATH) {
            const float m = total > 0.f ? fmaxf(sink, mx) : sink;
            float denom = p.has_sink ? expf(sink - m) : 0.f, a = 0.f;
            if (total > 0.f) {
                const float f = expf(mx - m);
                denom += total * f;
                a += acc * f;
            }
            value = denom > 0.f ? a / denom : 0.f;
        } else value = acc * (total > 0.f ? 1.f / total : 0.f);
        const size_t idx = (size_t)p.o_off + (size_t)h * 128 + t;
        if (gate) value *= cc_sig(gate[idx]);
        o[idx] = value;
        if (qo) ccg_quant_q8_warp(value, 0, h * 4 + t / 32, p.H * 4, ccg_bd_xq_row(p.H * 128), qo, dx);
    }
}

/* head_s1 with the K tile's loads in flight together (16 a thread, in registers, then
 * stored as head_s1 stores them), V by cp.async.cg (16 B, the rows are 256 B aligned) once the scores are in shared
 * memory, waited before the max's barrier, and the current token's kn and vn and the relp terms read before the
 * dot products. The shared tile, the operands and the order of every sum are head_s1's: the same results bit for
 * bit (micro-test: memcmp 0 over ring wraps, nc 1..16, sinks, pos from the device; FP opcodes as head_s1's).
 * head_s1 spent 69-74% of a CTA's time waiting for its loads one at a time. COLI_CUDA_INK2_DECODE_ATTN_BATCH=0: head_s1. */
template<bool PARTIAL, bool SPLIT_MATH>
__global__ static void __launch_bounds__(128)
ccg_relattn_head_s1_b_k(const float *__restrict__ q, const __half *__restrict__ kc, const __half *__restrict__ vc,
                        const float *kvs, const float *r, const float *relp, const float *tau, const int *pos_dev,
                        CcRelAttn p, float2 *ml, float *parts, float *o, uint4 *qo, float *dx, const float *gate) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, z = blockIdx.z, t = threadIdx.x;
    const float qv = q[p.q_off + h * 128 + t];
    const float rv = t < 16 ? r[p.r_off + h * 16 + t] : 0.f;
    const int pos = pos_dev ? *pos_dev : p.pos_base;
    const int start = (p.window > 0 ? max(0, pos - p.window + 1) : 0) + z * 128;
    const int n = min(128, pos - start + 1);
    if (n <= 0) return;
    const int kvh = h / 3;
    kc += p.k_off + (size_t)kvh * p.cap * 128;
    vc += p.v_off + (size_t)kvh * p.cap * 128;
    const float *kn = kvs + p.ks_off + kvh * 128, *vn = kvs + p.vs_off + kvh * 128;
    const int cached = min(n, pos - start);
    const bool cur = cached < n;
    const float vn_t = cur ? vn[t] : 0.f;
    union Stage {
        __half key[128][130];
        __half val[128][128];
    };
    __shared__ __align__(16) Stage sm;
    __shared__ float query[128], rel[16], scores[128], max_score, sum_weights, kn_s[128];
    __shared__ int row[128];
    query[t] = qv;
    if (t < 16) rel[t] = rv;
    if (t < cached) row[t] = (start + t) % p.cap;
    if (cur) kn_s[t] = kn[t];
    __syncthreads();
    const int u0 = t >> 4, c8 = (t & 15) * 8;   /* head_s1's k = t + 128 i: u = u0 + 8 i, d = c8 */
    {
        uint4 kr[16];
        #pragma unroll
        for (int i = 0; i < 16; i++)
            if (u0 + 8 * i < cached) kr[i] = *reinterpret_cast<const uint4 *>(kc + (size_t)row[u0 + 8 * i] * 128 + c8);
        #pragma unroll
        for (int i = 0; i < 16; i++)
            if (u0 + 8 * i < cached) {
                unsigned *dst = reinterpret_cast<unsigned *>(sm.key[u0 + 8 * i] + c8);
                dst[0] = kr[i].x; dst[1] = kr[i].y; dst[2] = kr[i].z; dst[3] = kr[i].w;
            }
    }
    __syncthreads();
    const int dist = pos - (start + t);
    float rp[16];
    if (t < n && dist < p.ext) {
        #pragma unroll
        for (int j = 0; j < 16; j++) rp[j] = relp[p.relp_off + (size_t)j * p.ext + dist];
    }
    float score = -3.0e38f;
    if (t < n) {
        float a = 0.f, b = 0.f;
        if (t < cached) {
            #pragma unroll 8
            for (int d = 0; d < 128; d++) a = fmaf(query[d], __half2float(sm.key[t][d]), a);
        } else {
            #pragma unroll 8
            for (int d = 0; d < 128; d++) a = fmaf(query[d], kn_s[d], a);
        }
        if (dist < p.ext) {
            #pragma unroll
            for (int j = 0; j < 16; j++) b = fmaf(rel[j], rp[j], b);
        }
        score = tau[p.tau_off] * (a * p.scale + b);
    }
    scores[t] = score;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; i++)
        if (u0 + 8 * i < cached) {
            const unsigned sa = (unsigned)__cvta_generic_to_shared(sm.val[u0 + 8 * i] + c8);
            ink2_cp16_cg_ordered(sa, vc + (size_t)row[u0 + 8 * i] * 128 + c8);
        }
    ink2_cp_commit_ordered();
    const float sink = p.has_sink ? tau[p.sink_off + h] : -3.0e38f;
    const float initial = SPLIT_MATH ? -3.0e38f : sink;
    if (t < 32) {
        float m = fmaxf(fmaxf(scores[t], scores[t + 64]), fmaxf(scores[t + 32], scores[t + 96]));
        #pragma unroll
        for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (!t) max_score = fmaxf(initial, m);
    }
    ink2_cp_wait_all_ordered();
    __syncthreads();
    const float mx = max_score;
    scores[t] = t < n ? expf(score - mx) : 0.f;
    __syncthreads();
    if (t < 32) {
        float sum = (scores[t] + scores[t + 64]) + (scores[t + 32] + scores[t + 96]);
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (!t) sum_weights = (!SPLIT_MATH && p.has_sink ? 1.f : 0.f) * expf(initial - mx) + sum;
    }
    float acc = 0.f;
    #pragma unroll 4
    for (int j = 0; j < cached; j++) acc = fmaf(scores[j], __half2float(sm.val[j][t]), acc);
    if (cached < n) acc = fmaf(scores[cached], vn_t, acc);
    __syncthreads();
    if constexpr (PARTIAL) {
        const size_t i = (size_t)h * gridDim.z + z;
        if (!t) ml[i] = make_float2(mx, sum_weights);
        parts[i * 128 + t] = acc;
    } else {
        const float total = sum_weights;
        float value;
        if constexpr (SPLIT_MATH) {
            const float m = total > 0.f ? fmaxf(sink, mx) : sink;
            float denom = p.has_sink ? expf(sink - m) : 0.f, a = 0.f;
            if (total > 0.f) {
                const float f = expf(mx - m);
                denom += total * f;
                a += acc * f;
            }
            value = denom > 0.f ? a / denom : 0.f;
        } else value = acc * (total > 0.f ? 1.f / total : 0.f);
        const size_t idx = (size_t)p.o_off + (size_t)h * 128 + t;
        if (gate) value *= cc_sig(gate[idx]);
        o[idx] = value;
        if (qo) ccg_quant_q8_warp(value, 0, h * 4 + t / 32, p.H * 4, ccg_bd_xq_row(p.H * 128), qo, dx);
    }
}

/* the join of the split ml/acc parts: dim3(H, 4, S) blocks of one warp, no shared memory, no barriers; the context
 * quantized to Q8_0 when asked */
__global__ static void __launch_bounds__(32)
ccg_relattn_join_warp_k(const float2 *__restrict__ ml_part, const float *__restrict__ acc_part,
                      const float *__restrict__ tau, float *__restrict__ o,
                      uint4 *__restrict__ q8_out, float *__restrict__ gdx_out,
                      const float *__restrict__ gate, const int *__restrict__ pos_dev,
                      CcRelAttn p, int nc_stride) {
    COLI_PDL_WAIT();
    const int h = (int)blockIdx.x, q4 = (int)blockIdx.y, s = (int)blockIdx.z, ln = (int)threadIdx.x;
    const int d = q4 * 32 + ln;
    const int pos_base = pos_dev ? *pos_dev : p.pos_base;
    const int qpos = pos_base + s;
    const int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    const int n = qpos - t0 + 1;
    const int nc_live = min(nc_stride, (n + 127) >> 7);

    const long head_off = ((long)s * p.H + h) * nc_stride;
    const float2 *mlp = ml_part + head_off;
    const float *ap = acc_part + head_off * 128 + d;
    const float sink = p.has_sink ? tau[p.sink_off + s * p.H + h] : -3.0e38f;

    float m_loc = (ln == 0 && p.has_sink) ? sink : -3.0e38f;
    for (int z = ln; z < nc_live; z += 32) {
        const float2 ml = mlp[z];
        if (ml.y > 0.f) m_loc = fmaxf(m_loc, ml.x);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, off));
    const float M = m_loc;

    float L = p.has_sink ? expf(sink - M) : 0.f, acc = 0.f;
    for (int z0 = 0; z0 < nc_live; z0 += 32) {
        const int chunk = min(32, nc_live - z0);
        const float2 ml_ln = (ln < chunk) ? mlp[z0 + ln] : make_float2(-3.0e38f, 0.f);
        const float lv_ln = ml_ln.y;
        const float w_ln = lv_ln > 0.f ? expf(ml_ln.x - M) : 0.f;
        int k = 0;
        for (; k + 4 <= chunk; k += 4) {
            const float v0 = ap[(long)(z0 + k + 0) * 128];
            const float v1 = ap[(long)(z0 + k + 1) * 128];
            const float v2 = ap[(long)(z0 + k + 2) * 128];
            const float v3 = ap[(long)(z0 + k + 3) * 128];
            const float l0 = __shfl_sync(0xffffffffu, lv_ln, k + 0), w0 = __shfl_sync(0xffffffffu, w_ln, k + 0);
            const float l1 = __shfl_sync(0xffffffffu, lv_ln, k + 1), w1 = __shfl_sync(0xffffffffu, w_ln, k + 1);
            const float l2 = __shfl_sync(0xffffffffu, lv_ln, k + 2), w2 = __shfl_sync(0xffffffffu, w_ln, k + 2);
            const float l3 = __shfl_sync(0xffffffffu, lv_ln, k + 3), w3 = __shfl_sync(0xffffffffu, w_ln, k + 3);
            if (l0 > 0.f) { L += l0 * w0; acc += v0 * w0; }
            if (l1 > 0.f) { L += l1 * w1; acc += v1 * w1; }
            if (l2 > 0.f) { L += l2 * w2; acc += v2 * w2; }
            if (l3 > 0.f) { L += l3 * w3; acc += v3 * w3; }
        }
        for (; k < chunk; k++) {
            const float lk = __shfl_sync(0xffffffffu, lv_ln, k), wk = __shfl_sync(0xffffffffu, w_ln, k);
            if (lk > 0.f) { L += lk * wk; acc += ap[(long)(z0 + k) * 128] * wk; }
        }
    }
    const long idx = p.o_off + (long)s * p.o_row + (long)h * 128 + d;
    float v = L > 0.f ? acc / L : 0.f;
    if (gate) v = v * cc_sig(gate[idx]);
    o[idx] = v;
    if (q8_out && p.S == 1) ccg_quant_q8_warp(v, 0, h * 4 + q4, p.H * 4, ccg_bd_xq_row(p.H * 128), q8_out, gdx_out);
}

/* ---- the launchers ------------------------------------------------------------------------------- */

static unsigned g_cc_relattn_carve_set = 0;
static unsigned g_cc_relattn_glob_long_ok = 0;
static unsigned g_cc_relattn_glob_long_h_ok = 0;
static inline void cc_relattn_carve_init(CcCtx *c) {
    if (!c || c->major < 8) return;
    if (c->device >= 0 && c->device < 32 && !(g_cc_relattn_carve_set & (1u << c->device))) {
        #define CCG_CARVE_TC(SL_, NW_, MB_) do { \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, true,  NW_, MB_, false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, true,  NW_, MB_, true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, true,  NW_, MB_, false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, true,  NW_, MB_, true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, false, false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, true,  false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, false, true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, true,  true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        } while (0)
        CCG_CARVE_TC(false, 6, 2); CCG_CARVE_TC(true, 6, 2);
        CCG_CARVE_TC(false, 3, 3); CCG_CARVE_TC(true, 3, 3);
        #undef CCG_CARVE_TC
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        #define CCG_CARVE_TC3_R16(OM_) do { \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true, false, true, OM_>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true, true,  true, OM_>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true, false, true, OM_>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
            cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true, true,  true, OM_>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        } while (0)
        CCG_CARVE_TC3_R16(0); CCG_CARVE_TC3_R16(1); CCG_CARVE_TC3_R16(2);
        #undef CCG_CARVE_TC3_R16
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true, false, true, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<false, true, true,  true, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true, false, true, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_k<true,  true, true,  true, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_batch_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_tc_f16_batch_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_glob_h_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_h_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_slid_h_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<16, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<8,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<4,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<16, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<8,  __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_pf_k<4,  __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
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
        cudaFuncSetAttribute(ccg_relattn_dec_gqa3_k<float>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec_gqa3_k<__half>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec_gqa3_slab_k<float>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec_gqa3_slab_k<__half>,cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec_gqa3_slab_pre_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec1_gqa3_k<false, float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec1_gqa3_k<true,  float>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec1_gqa3_k<false, __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ccg_relattn_dec1_gqa3_k<true,  __half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaGetLastError();
        g_cc_relattn_carve_set |= 1u << c->device;
    }
}
#endif

static int cc_relattn_adec_ensure(CcCtx *c, size_t need) {
    if (need <= c->adec_bytes) return 1;
    if (c->ink2_graph_pos) return 0;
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
    const int *pdp = pos_dev ? (const int *)fp(pos_dev) : c->ink2_graph_pos;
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
    const bool head_s1 = fast_gqa3 && tiled && g_cc_rel16 && p->S == 1 && p->pos_base >= 32 &&
                         !((p->k_off | p->v_off) & 7) && cc_ink2_l4_s1();
    if (fast_gqa3) cc_relattn_carve_init(c);
#endif
    if (q8_out && (!fast_gqa3 || !q8p)) return -1;
    /* Other kernels bake the host position into the launch arguments. */
    if (c->ink2_graph_pos && (!q8p || !fast_gqa3 || !tiled || !split || p->S != 1 ||
                              (!do_split && p->pos_base >= 128))) return 0;
    if (do_split) {
        const int nact = p->window > 0 && p->window < p->pos_base + p->S ? p->window : p->pos_base + p->S;
        const int nc = nc_grid > 0 ? nc_grid : (fast_on ? (nact > 0 ? (nact + 127) / 128 : 1) : nc_dev);
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
        if (fast_gqa3 && tiled && p->S == 1 && nc == 1) {
            if (head_s1)
                coli_launch(cc_ink2_decode_attn_batch_on() ? (ccg_relattn_head_s1_b_k<false, true>) : (ccg_relattn_head_s1_k<false, true>),
                            (unsigned)p->H, 128, 0, c->stream,
                            fp(q), kch, vch, fp(kvs), fp(r), fp(relp), fp(tau), pdp, *p, (float2 *)nullptr,
                            (float *)nullptr, fpw(o), q8p, gdxp, gp);
            else if (g_cc_rel16)
                coli_launch((ccg_relattn_dec1_gqa3_k<true, __half>), dim3((unsigned)p->KVH, 1u), 128, 0, c->stream,
                            fp(q), kch, vch, fpw(o), q8p, gdxp, fp(kvs), fp(r), fp(relp), fp(tau), gp, pdp, *p);
            else
                coli_launch((ccg_relattn_dec1_gqa3_k<true, float>), dim3((unsigned)p->KVH, 1u), 128, 0, c->stream,
                            fp(q), fp(kc), fp(vc), fpw(o), q8p, gdxp, fp(kvs), fp(r), fp(relp), fp(tau), gp, pdp, *p);
            return launched(c, "relattn dec1 split");
        }
        if (fast_gqa3 && tiled) {
            const size_t ml_bytes = ((size_t)p->S * p->H * nc * sizeof(float2) + 255u) & ~(size_t)255u;
            const size_t acc_bytes = (size_t)p->S * p->H * nc * 128 * sizeof(float);
            if (cc_relattn_adec_ensure(c, ml_bytes + acc_bytes) && c->adec) {
                float2 *ml_p = reinterpret_cast<float2 *>(c->adec);
                float *acc_p = reinterpret_cast<float *>((char *)c->adec + ml_bytes);
                if (head_s1 && nc <= cc_ink2_decode_attn_tiles())
                    coli_launch(cc_ink2_decode_attn_batch_on() ? (ccg_relattn_head_s1_b_k<true, true>) : (ccg_relattn_head_s1_k<true, true>),
                                dim3((unsigned)p->H, 1u, (unsigned)nc), 128, 0, c->stream,
                                fp(q), kch, vch, fp(kvs), fp(r), fp(relp), fp(tau), pdp, *p, ml_p, acc_p,
                                (float *)nullptr, (uint4 *)nullptr, (float *)nullptr, (const float *)nullptr);
                else if (g_cc_rel16)
                    coli_launch(cc_ink2_decode_attn_pipe_on() ? (ccg_relattn_dec_gqa3_slab_pre_k) : (ccg_relattn_dec_gqa3_slab_k<__half>),
                                dim3((unsigned)p->KVH, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                                fp(q), kch, vch, fp(kvs), fp(r), fp(relp), fp(tau), pdp, *p, ml_p, acc_p);
                else
                    coli_launch(ccg_relattn_dec_gqa3_slab_k<float>, dim3((unsigned)p->KVH, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fp(kvs), fp(r), fp(relp), fp(tau), pdp, *p, ml_p, acc_p);
                coli_launch(ccg_relattn_join_warp_k, dim3((unsigned)p->H, 4u, (unsigned)p->S), 32, 0, c->stream,
                            (const float2 *)ml_p, (const float *)acc_p, fp(tau), fpw(o), q8p, gdxp, gp, pdp, *p, nc);
                return launched(c, "relattn dec slab");
            }
            if (q8_out) return -1;
        }
        if (fast_gqa3 && !tiled) {
            const size_t need = (size_t)p->S * p->H * nc * (p->hd + 2) * sizeof(float);
            if (cc_relattn_adec_ensure(c, need) && c->adec) {
                if (g_cc_rel16)
                    coli_launch(ccg_relattn_dec_gqa3_k<__half>, dim3((unsigned)p->KVH, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                                fp(q), kch, vch, fp(kvs), fp(r), fp(relp), fp(tau), *p, c->adec);
                else
                    coli_launch(ccg_relattn_dec_gqa3_k<float>, dim3((unsigned)p->KVH, (unsigned)p->S, (unsigned)nc), 128, 0, c->stream,
                                fp(q), fp(kc), fp(vc), fp(kvs), fp(r), fp(relp), fp(tau), *p, c->adec);
                coli_launch(ccg_relattn_join_k, dim3((unsigned)p->H, (unsigned)p->S), 128u, 0, c->stream,
                            (const float *)c->adec, fp(tau), fpw(o), gp, *p, nc);
                return launched(c, "relattn split gqa3");
            }
        }
#endif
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
        if (tiled && p->S == 1 && (pdp ? (nc_grid <= 1) : ((p->pos_base + 1) <= 128))) {
            if (head_s1)
                coli_launch(cc_ink2_decode_attn_batch_on() ? (ccg_relattn_head_s1_b_k<false, false>) : (ccg_relattn_head_s1_k<false, false>),
                            (unsigned)p->H, 128, 0, c->stream,
                            fp(q), kch, vch, fp(kvs), fp(r), fp(relp), fp(tau), pdp, *p, (float2 *)nullptr,
                            (float *)nullptr, fpw(o), q8p, gdxp, gp);
            else if (g_cc_rel16)
                coli_launch((ccg_relattn_dec1_gqa3_k<false, __half>), dim3((unsigned)p->KVH, 1u), 128, 0, c->stream,
                            fp(q), kch, vch, fpw(o), q8p, gdxp, fp(kvs), fp(r), fp(relp), fp(tau), gp, pdp, *p);
            else
                coli_launch((ccg_relattn_dec1_gqa3_k<false, float>), dim3((unsigned)p->KVH, 1u), 128, 0, c->stream,
                            fp(q), fp(kc), fp(vc), fpw(o), q8p, gdxp, fp(kvs), fp(r), fp(relp), fp(tau), gp, pdp, *p);
            return launched(c, "relattn dec1 nonsplit");
        }
        if (q8_out) return -1;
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
            if (g_cc_rel16) coli_launch((ccg_relattn_pf_k<16, __half>), dim3((unsigned)((p->S + 15) / 16), (unsigned)p->KVH), 512, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_relattn_pf_k<16, float>),  dim3((unsigned)((p->S + 15) / 16), (unsigned)p->KVH), 512, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
        } else if (p->S > 64) {
            if (g_cc_rel16) coli_launch((ccg_relattn_pf_k<8, __half>), dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_relattn_pf_k<8, float>),  dim3((unsigned)((p->S + 7) / 8), (unsigned)p->KVH), 256, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
        } else {
            if (g_cc_rel16) coli_launch((ccg_relattn_pf_k<4, __half>), dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
            else            coli_launch((ccg_relattn_pf_k<4, float>),  dim3((unsigned)((p->S + 3) / 4), (unsigned)p->KVH), 128, 0, c->stream, fp(q), fp(kc), fp(vc), fpw(o), fp(kvs), fp(r), fp(relp), fp(tau), gp, *p);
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
static int cc_ink2_relattn_s1(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *q8_out, CcBuf *kvs, CcBuf *r, CcBuf *relp,
                              CcBuf *tau, CcBuf *gate, CcBuf *pos_dev, const CcRelAttn *p, int force_split, int nc_grid) {
    return cc_relattn_impl(q, kc, vc, o, q8_out, kvs, r, relp, tau, gate, pos_dev, p, force_split, nc_grid);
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
        if (ink2_prefill_flash_attn_on()) {
            const bool qr_clip = ink2_prefill_qr_clip_on();
            const CcInk2QrClipInl qr0 = {0, 0, 0, 0.f, 0.f};
            #define CCG_LAUNCH_TC(SL_, NW_, MB_, LPT_, GD_, TH_) do { \
                if (qr_clip) { \
                    if (g_cc_rel16) \
                        coli_launch((ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, LPT_, false, __half>), GD_, TH_, 0, c->stream, \
                                    fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0); \
                    else \
                        coli_launch((ccg_relattn_pf_tc_bf16_qr_k<SL_, false, NW_, MB_, LPT_, true, float>), GD_, TH_, 0, c->stream, \
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0); \
                } else { \
                    if (g_cc_rel16) \
                        coli_launch((ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, LPT_, false, __half>), GD_, TH_, 0, c->stream, \
                                    fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p); \
                    else \
                        coli_launch((ccg_relattn_pf_tc_bf16_k<SL_, NW_, MB_, LPT_, true, float>), GD_, TH_, 0, c->stream, \
                                    fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p); \
                } \
            } while (0)
            if (p->S <= 256) {
                const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
                const dim3 gd = lpt_grid ? dim3((unsigned)p->KVH, nqt16) : dim3(nqt16, (unsigned)p->KVH);
                if (no_slide) { if (lpt_grid) CCG_LAUNCH_TC(false, 3, 3, true, gd, 96); else CCG_LAUNCH_TC(false, 3, 3, false, gd, 96); }
                else          { if (lpt_grid) CCG_LAUNCH_TC(true,  3, 3, true, gd, 96); else CCG_LAUNCH_TC(true,  3, 3, false, gd, 96); }
            } else {
                const unsigned nqt32 = (unsigned)((p->S + 31) / 32);
                const dim3 gd = lpt_grid ? dim3((unsigned)p->KVH, nqt32) : dim3(nqt32, (unsigned)p->KVH);
                if (qr_clip && g_cc_rel16 && ink2_prefill_imma_on() && !ink2_gq_exact()) {
                    if (no_slide) {
                        if (lpt_grid) coli_launch((ccg_relattn_pf_tc_f16_k<false, false, true>),  gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0);
                        else          coli_launch((ccg_relattn_pf_tc_f16_k<false, false, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0);
                    } else {
                        if (lpt_grid) coli_launch((ccg_relattn_pf_tc_f16_k<true,  false, true>),  gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0);
                        else          coli_launch((ccg_relattn_pf_tc_f16_k<true,  false, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr0);
                    }
                } else {
                    if (no_slide) { if (lpt_grid) CCG_LAUNCH_TC(false, 6, 2, true, gd, 192); else CCG_LAUNCH_TC(false, 6, 2, false, gd, 192); }
                    else          { if (lpt_grid) CCG_LAUNCH_TC(true,  6, 2, true, gd, 192); else CCG_LAUNCH_TC(true,  6, 2, false, gd, 192); }
                }
            }
            #undef CCG_LAUNCH_TC
            maybe_disc4();
            return launched(c, "ink2 relattn pf tc bf16");
        }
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
    if (ink2_prefill_conv_kv_on() && ink2_prefill_flash_attn_on() && ink2_prefill_qr_clip_on() && p->S > 64 &&
        c->major >= 8 && c->device >= 0 && c->device < 32) {
        const int o_req = o_is_f16 & 3;
        const bool caller_disc = (o_is_f16 & 4) != 0;
        const bool use_f16 = g_cc_rel16 && ink2_prefill_imma_on() && !ink2_gq_exact() && p->S > 256;
        const int want_f16 = (o_req == 2 && use_f16 && ink2_prefill_f16_oproj_on()) ? 2
                           : ((o_req != 0 && ink2_prefill_f16_oproj_on()) ? 1 : 0);
        if (want_f16) {
            const size_t need_b = ((size_t)p->o_off + (size_t)(p->S - 1) * (size_t)p->o_row + (size_t)(p->H * p->hd)) * sizeof(__half);
            if (need_b > o->bytes) return 0;
        }
        const int d_on = ink2_prefill_moe_tiles_on() && ink2_prefill_visit_major_on();
        const bool ring16_new = use_f16 && ink2_prefill_kv16_direct_on() && !ink2_gq_exact() && (kc_new != vc_new) &&
                                (p->S <= p->cap) && ((p->k_off | p->v_off) == 0);
        const int disc_qg = (caller_disc && ring16_new && d_on && ink2_prefill_super_batch_on() && p->S >= 1024 &&
                             ((p->q_row | p->o_row) & 31) == 0 &&
                             (((uintptr_t)(fp(q) + p->q_off) | (uintptr_t)(gp ? (gp + p->o_off) : nullptr)) & 127u) == 0) ? 1 : 0;
        cc_relattn_carve_init(c);
        const bool no_slide = (p->window <= 0) || (p->pos_base + p->S <= p->window);
        const bool lpt_grid = (p->pos_base == 0);
        const __half *kch = (const __half *)fp(kc), *vch = (const __half *)fp(vc);
        const int coal_i8_flag = (want_f16 == 2 && ink2_prefill_coal_i8_on() && !ink2_gq_exact() && (((uintptr_t)fpw(o) + (size_t)p->o_off * 2u) & 15u) == 0 &&
                                  ((p->o_row * 2) & 15) == 0 && (p->o_row & 15) == 0) ? 2 : 0;
        const int fast_inv_flag = ink2_prefill_gemm_tiles_on() ? 4 : 0;
        const int far_end_flag = ink2_prefill_gemm_tiles_on() ? 8 : 0;
        const CcInk2QrClipInl qr = {qc_off, rc_off, want_f16, qk_thr, rel_thr, disc_qg | coal_i8_flag | fast_inv_flag | far_end_flag};
        #define CCG_LAUNCH_TC_QR(SL_, NW_, MB_, LPT_, GD_, TH_) do { \
            if (g_cc_rel16) \
                coli_launch((ccg_relattn_pf_tc_bf16_qr_k<SL_, true, NW_, MB_, LPT_, false, __half>), GD_, TH_, 0, c->stream, \
                            fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
            else \
                coli_launch((ccg_relattn_pf_tc_bf16_qr_k<SL_, true, NW_, MB_, LPT_, true, float>), GD_, TH_, 0, c->stream, \
                            fp(q), fp(kc), fp(vc), fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
        } while (0)
        if (p->S <= 256) {
            const unsigned nqt16 = (unsigned)((p->S + 15) / 16);
            const dim3 gd = lpt_grid ? dim3((unsigned)p->KVH, nqt16) : dim3(nqt16, (unsigned)p->KVH);
            if (no_slide) { if (lpt_grid) CCG_LAUNCH_TC_QR(false, 3, 3, true, gd, 96); else CCG_LAUNCH_TC_QR(false, 3, 3, false, gd, 96); }
            else          { if (lpt_grid) CCG_LAUNCH_TC_QR(true,  3, 3, true, gd, 96); else CCG_LAUNCH_TC_QR(true,  3, 3, false, gd, 96); }
        } else {
            const unsigned nqt32 = (unsigned)((p->S + 31) / 32);
            const dim3 gd = lpt_grid ? dim3((unsigned)p->KVH, nqt32) : dim3(nqt32, (unsigned)p->KVH);
            if (use_f16) {
                const bool relp2 = (want_f16 == 2) && ink2_prefill_gemm_tiles_on();
                #define CCG_LAUNCH_V3_R16(SL_, LPT_) do { \
                    if (want_f16 == 2 && relp2) \
                        coli_launch((ccg_relattn_pf_tc_f16_k<SL_, true, LPT_, true, 2, true>),  gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
                    else if (want_f16 == 2) \
                        coli_launch((ccg_relattn_pf_tc_f16_k<SL_, true, LPT_, true, 2, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
                    else if (want_f16 == 1) \
                        coli_launch((ccg_relattn_pf_tc_f16_k<SL_, true, LPT_, true, 1, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
                    else \
                        coli_launch((ccg_relattn_pf_tc_f16_k<SL_, true, LPT_, true, 0, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr); \
                } while (0)
                if (ring16_new) {
                    if (no_slide) { if (lpt_grid) CCG_LAUNCH_V3_R16(false, true); else CCG_LAUNCH_V3_R16(false, false); }
                    else          { if (lpt_grid) CCG_LAUNCH_V3_R16(true,  true); else CCG_LAUNCH_V3_R16(true,  false); }
                } else if (no_slide) {
                    if (lpt_grid) coli_launch((ccg_relattn_pf_tc_f16_k<false, true, true>),  gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr);
                    else          coli_launch((ccg_relattn_pf_tc_f16_k<false, true, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr);
                } else {
                    if (lpt_grid) coli_launch((ccg_relattn_pf_tc_f16_k<true,  true, true>),  gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr);
                    else          coli_launch((ccg_relattn_pf_tc_f16_k<true,  true, false>), gd, 192, 0, c->stream, fp(q), kch, vch, fpw(o), fp(kc_new), fp(vc_new), fp(r), fp(relp), fp(tau), gp, *p, qr);
                }
                #undef CCG_LAUNCH_V3_R16
            } else {
                if (no_slide) { if (lpt_grid) CCG_LAUNCH_TC_QR(false, 6, 2, true, gd, 192); else CCG_LAUNCH_TC_QR(false, 6, 2, false, gd, 192); }
                else          { if (lpt_grid) CCG_LAUNCH_TC_QR(true,  6, 2, true, gd, 192); else CCG_LAUNCH_TC_QR(true,  6, 2, false, gd, 192); }
            }
        }
        #undef CCG_LAUNCH_TC_QR
        if (d_on && ink2_prefill_super_batch_on() && p->S >= 1024 && !disc_qg) {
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
        }
        if (!launched(c, "ink2 relattn pf tc bf16 qr")) return 0;
        return want_f16 == 2 ? 3 : (want_f16 ? 2 : 1);
    }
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

static int cc_ink2_relattn_batch_pf_(CcBuf *q, CcBuf *o, CcBuf *r, CcBuf *relp, CcBuf *tau, CcBuf *gate,
                                     const CcRelAttn *p, const CcInk2RelAttnBatch *b,
                                     int qc_off, int rc_off, float qk_thr, float rel_thr, int o_is_f16) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = live();
    if (!c || !p || !b || !q || !o || !r || !relp || !tau ||
        b->G < 1 || b->G > 4 || qc_off < 0 || rc_off < 0 || !g_cc_rel16 || c->major < 8 ||
        c->device < 0 || c->device >= 32 ||
        p->S <= 256 || p->S > p->cap || p->hd != 128 || p->d_rel != 16 || p->KVH < 1 ||
        p->H != p->KVH * 3 || p->ext <= 0 || p->cap < 1 || (p->k_off | p->v_off) != 0)
        return 0;
    const int o_req = o_is_f16 & 3;
    const bool caller_disc = (o_is_f16 & 4) != 0;
    if (o_req != 2 || ink2_gq_exact() || !ink2_prefill_f16_oproj_on() || !ink2_prefill_imma_on() ||
        !ink2_prefill_kv16_direct_on() || !ink2_prefill_gemm_tiles_on()) return 0;
    const float *gp = gate ? fp(gate) : nullptr;
    const size_t q_need = (size_t)b->G * (size_t)p->S * (size_t)p->q_row * sizeof(float);
    const size_t r_need = (size_t)b->G * (size_t)p->S * (size_t)p->r_row * sizeof(float);
    const size_t o_need = (size_t)b->G * (size_t)p->S * (size_t)p->o_row * sizeof(__half);
    if (p->q_off != 0 || p->o_off != 0 || p->r_off != 0 ||
        q_need > q->bytes || r_need > r->bytes || o_need > o->bytes ||
        (gate && (size_t)b->G * (size_t)p->S * (size_t)p->o_row * sizeof(float) > gate->bytes))
        return 0;
    if (((p->q_row | p->o_row) & 31) != 0 ||
        ((((uintptr_t)fp(q) | (uintptr_t)fpw(o) | (uintptr_t)gp) & 127u) != 0))
        return 0;
    CcTc3BatchDesc bd{};
    for (int z = 0; z < b->G; z++) {
        if (!b->kc[z] || !b->vc[z] || !b->kn[z] || !b->vn[z] || b->kn[z] == b->vn[z]) return 0;
        if ((((uintptr_t)fp(b->kc[z]) | (uintptr_t)fp(b->vc[z]) |
              (uintptr_t)fp(b->kn[z]) | (uintptr_t)fp(b->vn[z])) & 15u) != 0)
            return 0;
        bd.kc[z] = (const __half *)fp(b->kc[z]);
        bd.vc[z] = (const __half *)fp(b->vc[z]);
        bd.kn[z] = (const __half *)fp(b->kn[z]);
        bd.vn[z] = (const __half *)fp(b->vn[z]);
        bd.pb[z] = b->pb[z];
        bd.tau_off[z] = b->tau_off[z];
        bd.sink_off[z] = b->sink_off[z];
    }
    const int d_on = ink2_prefill_moe_tiles_on() && ink2_prefill_visit_major_on();
    const int disc_qg = (caller_disc && d_on && ink2_prefill_super_batch_on() && p->S >= 1024) ? 1 : 0;
    const int coal_i8_flag = (ink2_prefill_coal_i8_on() && !ink2_gq_exact()) ? 2 : 0;
    const int fast_inv_flag = ink2_prefill_gemm_tiles_on() ? 4 : 0;
    const int far_end_flag = ink2_prefill_gemm_tiles_on() ? 8 : 0;
    const CcInk2QrClipInl qr = {qc_off, rc_off, 2, qk_thr, rel_thr, disc_qg | coal_i8_flag | fast_inv_flag | far_end_flag};
    cc_relattn_carve_init(c);
    const unsigned nqt32 = (unsigned)((p->S + 31) / 32);
    const dim3 gd((unsigned)b->G, nqt32, (unsigned)p->KVH);
    if (p->window <= 0)
        coli_launch(ccg_relattn_pf_tc_f16_batch_k<false>, gd, 192, 0, c->stream, fp(q), fpw(o), fp(r), fp(relp), fp(tau), gp, *p, qr, bd);
    else
        coli_launch(ccg_relattn_pf_tc_f16_batch_k<true>,  gd, 192, 0, c->stream, fp(q), fpw(o), fp(r), fp(relp), fp(tau), gp, *p, qr, bd);
    if (!launched(c, "ink2 relattn pf tc f16 batch")) return 0;
    return 3;
#else
    (void)q; (void)o; (void)r; (void)relp; (void)tau; (void)gate; (void)p; (void)b;
    (void)qc_off; (void)rc_off; (void)qk_thr; (void)rel_thr; (void)o_is_f16; return 0;
#endif
}
