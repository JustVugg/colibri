/* cuda_hy4mla.cuh -- Hy4-Flash's attention over a Q8_0 latent KV cache, included by cuda_chain.cu after cuda_hy4c.cuh
 * (its CcCtx, live(), fp(), fpw(), launched(), hy4c_turn, hy4c_dsum). The design the CUDA engines of GGUF files use for
 * absorbed MLA at decode:
 *   - the KV rows kept as Q8_0: each row's 512 latent values as int8 with an f16 scale a 32 (544 bytes), its 64 RoPE
 *     values as f16 in a second array (cc_hy4_kvq writes both, and each slot's position for a window layer's ring);
 *   - wk_b and wv_b as Q8_0 blocks of 34 bytes too, the activations quantised to int8 first and the products in dp4a;
 *   - the attention itself split-K over round-robin units of 64 slots: a block takes one row and 16 (or 32) heads,
 *     scores a tile of 16 keys on the tensor cores (mma m16n8k16, fp16 operands, fp32 sums; the key tile dequantised once
 *     to fp16 in shared memory, the query fragments held in registers), an online softmax, O += P C on the tensor cores;
 *     units with no visible slot are skipped; the chunks' (max, sum) merged after with the sink in the denominator.
 *     Devices without the mma instructions (AMD, compute capability below 7.5) take the same plan on an fp32 kernel.
 * A row's keys: its list (a sparse layer's selection: list[r l_row] its count, its slots after it) or a window over
 * the ring (slot j holds position kv_pos[j]; visible when it is at most the row's position and within the window). */
#ifndef CUDA_HY4MLA_CUH
#define CUDA_HY4MLA_CUH

#if !defined(COLI_GPU_PORTABLE_ONLY)
#define HY4M_T      256    /* threads a block */
#define HY4M_BN     16     /* slots a key tile */
#define HY4M_UNIT   64     /* slots a unit of the round-robin split */
#define HY4M_PRE    1024   /* slots of a block resolved up front (shared-memory table) */
#define HY4M_R      512    /* latent */
#define HY4M_P      64     /* rope */
#define HY4M_W      576
#define HY4M_MAXS   256    /* chunks a call (the merge's shared arrays) */
#define HY4M_CAP    64     /* the automatic split's cap below HY4M_LONG reserved slots */
#define HY4M_LONG   65536
#define HY4M_ROWB   544    /* a Q8_0 latent row: 512 int8 + 16 f16 scales */

#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#define hy4m_any(p) __any(p)
#else
#define hy4m_any(p) __any_sync(0xffffffffu, (p))
#endif

struct Hy4mArgs {
    const float *q_abs, *q_rope;
    long long qa_tok, qa_head, qr_tok, qr_head;
    const int8_t *lat; const __half *scales, *pe;
    long long lat_stride, scale_stride, pe_stride;   /* bytes; halves; halves */
    const int *st; int rb;                           /* row t's position: st[CC_HY4_ST_POS0] + rb + t */
    const int *kv_pos; int window, n_kv;             /* a window over a ring of n_kv slots */
    const int *sel; long long sel_tok; int n_sel;    /* a list: row t's count at sel[t sel_tok - 1], its slots from sel[t sel_tok] */
    float *out; long long out_tok, out_head; const float *sinks;
    float *part, *pmd;
    int H, T, nsplit, max_idx, direct, zero_empty;
    float scale;
};

__device__ __forceinline__ float hy4m_ninf() { return __int_as_float(static_cast<int>(0xff800000u)); }
__device__ __forceinline__ int hy4m_end(const Hy4mArgs &a, int t) {
    if (a.sel) { const int n = __ldg(a.sel + (long long)t * a.sel_tok - 1); return min(min(n, a.n_sel), a.max_idx); }
    return min(a.n_kv, a.max_idx);
}
/* the cache row of entry idx for row t, or -1 when it is not visible */
__device__ __forceinline__ int hy4m_row(const Hy4mArgs &a, int t, int qpos, int idx, int end) {
    if (idx >= end) return -1;
    if (a.sel) return __ldg(a.sel + (long long)t * a.sel_tok + idx);
    if (a.kv_pos) {
        const int p = __ldg(a.kv_pos + idx);
        if (p > qpos || (a.window > 0 && qpos - p >= a.window)) return -1;
    }
    return idx;
}
template <class F>
__device__ __forceinline__ bool hy4m_unit_any(const Hy4mArgs &a, F &&rowfn, int u0, int lane) {
    if (a.sel || !a.kv_pos) return true;
    const int p0 = rowfn(u0 + lane), p1 = rowfn(u0 + 32 + lane);
    return hy4m_any((p0 >= 0) | (p1 >= 0)) != 0;
}
/* turns a chunk's (max m, sum l) into the final factor, the sink in the denominator */
__device__ __forceinline__ float hy4m_final(float m, float l, const float *sinks, int h) {
    if (sinks) {
        const float sk = __ldg(sinks + h), m2 = fmaxf(m, sk);
        const float f = (m == hy4m_ninf()) ? 0.0f : expf(m - m2);
        return f / (l * f + expf(sk - m2));
    }
    return l > 0.0f ? 1.0f / l : 0.0f;
}
/* butterfly reduce-scatter: N values a lane, lane l ends with the sum of its output index */
template <int N, int MASK> struct Hy4mRs {
    static __device__ __forceinline__ void run(float *v, int lane) {
        constexpr int H2 = N / 2;
        const bool hi = (lane & MASK) != 0;
#pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float send = hi ? v[i] : v[i + H2], keep = hi ? v[i + H2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, MASK);
        }
        Hy4mRs<H2, MASK / 2>::run(v, lane);
    }
};
template <int MASK> struct Hy4mRs<1, MASK> {
    static __device__ __forceinline__ void run(float *v, int lane) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], MASK);
        Hy4mRs<1, MASK / 2>::run(v, lane);
    }
};
template <> struct Hy4mRs<1, 0> { static __device__ __forceinline__ void run(float *, int) {} };

__device__ __forceinline__ float hy4m_q8(uint32_t w, int i, float sc) { return (float)(int8_t)((w >> (8 * i)) & 0xffu) * sc; }

/* a tile of 16 slots x 576 values: 16 int8 blocks of 32 and 8 f16 RoPE pieces of 8 a slot, global -> registers ->
 * shared memory (fp16 for the tensor cores, fp32 for the scalar kernel); prow the 16 rows, -1 zero filled */
template <int CS> struct Hy4mLoad {
    static constexpr int NU = 2;   /* 16 keys x 24 pieces / 256 threads */
    uint4 q0[NU], q1[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const Hy4mArgs &a, const int *prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + HY4M_T * u;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            float s = 0.0f;
            if (idx < HY4M_BN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const int8_t *src = a.lat + (long long)pr * a.lat_stride + c * 32;
                        v0 = __ldg(reinterpret_cast<const uint4 *>(src));
                        v1 = __ldg(reinterpret_cast<const uint4 *>(src) + 1);
                        s = __half2float(a.scales[(long long)pr * a.scale_stride + c]);
                    } else {
                        v0 = __ldg(reinterpret_cast<const uint4 *>(a.pe + (long long)pr * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            q0[u] = v0; q1[u] = v1; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half *Cs, int tid) {   /* one fp16 plane: fp16(int8 * scale) */
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + HY4M_T * u;
            if (idx < HY4M_BN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    uint4 *dst = reinterpret_cast<uint4 *>(Cs + key * CS + c * 32);
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
                    const __half2 s2 = __half2half2(__float2half_rn(sc[u])), bias = __float2half2_rn(1152.0f);
                    auto dq2 = [&](uint32_t x, uint32_t sel) {   /* two bytes of x (already + 128) -> half2 (b0 s, b1 s) */
                        const uint32_t hb = __byte_perm(x, 0x64646464u, sel);   /* halves 1024 + b0, 1024 + b1 */
                        const __half2 v = __hsub2(*reinterpret_cast<const __half2 *>(&hb), bias);
                        const __half2 r = __hmul2(v, s2);
                        return *reinterpret_cast<const uint32_t *>(&r);
                    };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t x = w[2 * j] ^ 0x80808080u, y = w[2 * j + 1] ^ 0x80808080u;
                        uint4 o;
                        o.x = dq2(x, 0x5140u); o.y = dq2(x, 0x5342u);
                        o.z = dq2(y, 0x5140u); o.w = dq2(y, 0x5342u);
                        dst[j] = o;
                    }
                } else {
                    *reinterpret_cast<uint4 *>(Cs + key * CS + HY4M_R + (c - 16) * 8) = q0[u];   /* the RoPE key is fp16 already */
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float *Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + HY4M_T * u;
            if (idx < HY4M_BN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float4 *dst = reinterpret_cast<float4 *>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = make_float4(hy4m_q8(w[i], 0, s), hy4m_q8(w[i], 1, s), hy4m_q8(w[i], 2, s), hy4m_q8(w[i], 3, s));
                } else {
                    const uint4 v = q0[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2 *>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2 *>(&v.w));
                    float4 *dst = reinterpret_cast<float4 *>(Cs + key * CS + HY4M_R + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

/* ---- the scalar kernel: one row x RM heads a block, fp32 key tiles in shared memory -------------------------- */
static constexpr size_t hy4m_fast_smem(int rm) {
    return ((size_t)rm * HY4M_W + (size_t)HY4M_BN * HY4M_W + (size_t)rm * HY4M_BN * 2 + rm) * 4 + 2 * HY4M_BN * 4 + 20 + HY4M_PRE * 4;
}
template <int RM, int SR>
__global__ void __launch_bounds__(HY4M_T) hy4m_fast_k(const Hy4mArgs a) {
    extern __shared__ __align__(16) unsigned char hy4m_sm[];
    float *Qs = reinterpret_cast<float *>(hy4m_sm);   /* [RM][W] */
    float *Cs = Qs + RM * HY4M_W;                     /* [16][W] */
    float *Ss = Cs + HY4M_BN * HY4M_W;                /* [RM][16] scores, then (l, m) */
    float *Ps = Ss + RM * HY4M_BN;                    /* [16][RM] */
    float *Corr = Ps + HY4M_BN * RM;                  /* [RM] */
    int *Prow = reinterpret_cast<int *>(Corr + RM);   /* [2][16] */
    int *Pany = Prow + 2 * HY4M_BN;                   /* [2] */
    int *Pnext = Pany + 2;                            /* [3] */
    int *PreRow = Pnext + 3;                          /* [HY4M_PRE] */
    constexpr int RP = RM / 4, NV = SR * 4;
    COLI_PDL_WAIT();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, h0 = hb * RM;
    const int qpos = a.st[CC_HY4_ST_POS0] + a.rb + t;
    const int end = hy4m_end(a, t);
    auto tile_start = [&](int tau) { return (s + (tau / (HY4M_UNIT / HY4M_BN)) * a.nsplit) * HY4M_UNIT + (tau % (HY4M_UNIT / HY4M_BN)) * HY4M_BN; };
    const bool nonempty = tile_start(0) < end;
    const int units_total = (end + HY4M_UNIT - 1) / HY4M_UNIT;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel) && n_blk_units * HY4M_UNIT <= HY4M_PRE;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return hy4m_row(a, t, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * HY4M_UNIT + (idx & (HY4M_UNIT - 1))];
    };
    float acc[RP][8];
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    float m_run = hy4m_ninf(), l_run = 0.0f;
    if (nonempty) {
        for (int idx = tid; idx < RM * (HY4M_W / 4); idx += HY4M_T) {
            const int r = idx / (HY4M_W / 4), c = idx - r * (HY4M_W / 4), h = h0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < a.H) {
                const float *src = c < 128 ? a.q_abs + t * a.qa_tok + (long long)h * a.qa_head + c * 4
                                           : a.q_rope + t * a.qr_tok + (long long)h * a.qr_head + (c - 128) * 4;
                v = *reinterpret_cast<const float4 *>(src);
            }
            *reinterpret_cast<float4 *>(Qs + r * HY4M_W + c * 4) = v;
        }
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * HY4M_UNIT; e += HY4M_T)
                PreRow[e] = hy4m_row(a, t, qpos, (s + (e >> 6) * a.nsplit) * HY4M_UNIT + (e & (HY4M_UNIT - 1)), end);
            __syncthreads();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !hy4m_unit_any(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < HY4M_BN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < HY4M_BN) Prow[tid] = pr;
            const bool any = hy4m_any(pr >= 0) != 0;
            if (tid == 0) { Pany[0] = any ? 1 : 0; Pnext[2] = tau0; }
        }
        __syncthreads();
    }
    Hy4mLoad<HY4M_W> ld;
    if (nonempty) { ld.issue(a, Prow, tid); ld.commit(Cs, tid); }
    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {   /* warp 0: the next tile with a visible slot, its rows */
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !hy4m_unit_any(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < HY4M_BN ? rowv(jn + tid) : -1;
                if (tid < HY4M_BN) Prow[(buf ^ 1) * HY4M_BN + tid] = pr;
                const bool any = hy4m_any(pr >= 0) != 0;
                if (tid == 0) Pany[buf ^ 1] = any ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * HY4M_BN, tid);
        if (cur_valid) {
            {   /* scores: warp w -> rows [rgi SR, +SR) x keys [kgi 4, +4), the lanes split the 576 */
                const int rgi = w >> 2, kgi = w & 3;
                float v[NV];
#pragma unroll
                for (int i = 0; i < NV; ++i) v[i] = 0.0f;
                const float *qp = Qs + rgi * SR * HY4M_W, *cp = Cs + kgi * 4 * HY4M_W;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k = 4 * lane + 128 * i;
                    float4 qv[SR], cv[4];
#pragma unroll
                    for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float4 *>(qp + r * HY4M_W + k);
#pragma unroll
                    for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float4 *>(cp + c * HY4M_W + k);
#pragma unroll
                    for (int r = 0; r < SR; ++r)
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            float x = v[r * 4 + c];
                            x = fmaf(qv[r].x, cv[c].x, x); x = fmaf(qv[r].y, cv[c].y, x);
                            x = fmaf(qv[r].z, cv[c].z, x); x = fmaf(qv[r].w, cv[c].w, x);
                            v[r * 4 + c] = x;
                        }
                }
                {
                    float2 qv[SR], cv[4];
#pragma unroll
                    for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float2 *>(qp + r * HY4M_W + HY4M_R + 2 * lane);
#pragma unroll
                    for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float2 *>(cp + c * HY4M_W + HY4M_R + 2 * lane);
#pragma unroll
                    for (int r = 0; r < SR; ++r)
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            float x = v[r * 4 + c];
                            x = fmaf(qv[r].x, cv[c].x, x); x = fmaf(qv[r].y, cv[c].y, x);
                            v[r * 4 + c] = x;
                        }
                }
                Hy4mRs<NV, 16>::run(v, lane);
                int row_l, key_l;
                bool writer;
                if (NV == 32) { row_l = lane >> 2; key_l = lane & 3; writer = true; }
                else { row_l = lane >> 3; key_l = (lane >> 1) & 3; writer = (lane & 1) == 0; }
                if (writer) {
                    const int key = kgi * 4 + key_l;
                    Ss[(rgi * SR + row_l) * HY4M_BN + key] = Prow[buf * HY4M_BN + key] >= 0 ? v[0] * a.scale : hy4m_ninf();
                }
            }
            __syncthreads();
            if (tid < RM * HY4M_BN) {   /* online softmax: thread -> (row, key) */
                const int row = tid >> 4, key = tid & 15;
                const float sv = Ss[row * HY4M_BN + key];
                float cm = sv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
                const float mn = fmaxf(m_run, cm);
                float p, corr;
                if (mn == hy4m_ninf()) { p = 0.0f; corr = 1.0f; }
                else { p = (sv == hy4m_ninf()) ? 0.0f : expf(sv - mn); corr = (m_run == hy4m_ninf()) ? 0.0f : expf(m_run - mn); }
                float ps = p;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
                l_run = l_run * corr + ps;
                m_run = mn;
                Ps[key * RM + row] = p;
                if (key == 0) Corr[row] = corr;
            }
            __syncthreads();
            {   /* O += P C: thread -> RP rows x 8 columns */
                const int rg = tid >> 6, c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    const float cr = Corr[rg * RP + r];
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r][e] *= cr;
                }
#pragma unroll
                for (int key = 0; key < HY4M_BN; ++key) {
                    float p[RP];
                    if (RP == 4) { const float4 pv = *reinterpret_cast<const float4 *>(Ps + key * RM + rg * RP); p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w; }
                    else { const float2 pv = *reinterpret_cast<const float2 *>(Ps + key * RM + rg * RP); p[0] = pv.x; p[1] = pv.y; }
                    const float4 x = *reinterpret_cast<const float4 *>(Cs + key * HY4M_W + c0), y = *reinterpret_cast<const float4 *>(Cs + key * HY4M_W + c1);
#pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        acc[r][0] = fmaf(p[r], x.x, acc[r][0]); acc[r][1] = fmaf(p[r], x.y, acc[r][1]);
                        acc[r][2] = fmaf(p[r], x.z, acc[r][2]); acc[r][3] = fmaf(p[r], x.w, acc[r][3]);
                        acc[r][4] = fmaf(p[r], y.x, acc[r][4]); acc[r][5] = fmaf(p[r], y.y, acc[r][5]);
                        acc[r][6] = fmaf(p[r], y.z, acc[r][6]); acc[r][7] = fmaf(p[r], y.w, acc[r][7]);
                    }
                }
            }
        }
        __syncthreads();
        if (nxt_valid) ld.commit(Cs, tid);
        tau = tau_nx;
    }
    __syncthreads();
    if (tid < RM * HY4M_BN && (tid & 15) == 0) { Ss[tid >> 4] = l_run; Ss[RM + (tid >> 4)] = m_run; }
    __syncthreads();
    {
        const int rg = tid >> 6, c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = rg * RP + r, h = h0 + row;
            if (h >= a.H) continue;
            const float l = Ss[row], m = Ss[RM + row];
            if (a.direct) {
                const float mult = hy4m_final(m, l, a.sinks, h);
                float *o = a.out + t * a.out_tok + (long long)h * a.out_head;
                *reinterpret_cast<float4 *>(o + c0) = make_float4(acc[r][0] * mult, acc[r][1] * mult, acc[r][2] * mult, acc[r][3] * mult);
                *reinterpret_cast<float4 *>(o + c1) = make_float4(acc[r][4] * mult, acc[r][5] * mult, acc[r][6] * mult, acc[r][7] * mult);
            } else {
                const long long base = ((long long)h * a.T + t) * a.nsplit + s;
                float *o = a.part + base * HY4M_R;
                if (nonempty || a.zero_empty) {
                    *reinterpret_cast<float4 *>(o + c0) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    *reinterpret_cast<float4 *>(o + c1) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                }
                if (c0 == 0) { a.pmd[base * 2] = m; a.pmd[base * 2 + 1] = l; }
            }
        }
    }
}

/* ---- the tensor-core kernel: one row x 16 MT heads a block, 8 warps; scores S[16 x 16 keys] = Q . C^T with warp w
 * on K-slice w & 3 (9 steps of 16) and key half w >> 2, the four slices' sums added in a fixed order; PV O[16 x 512]
 * += P C with warp w on columns [64 w, 64 w + 64). Every operand fp16 (one plane), the sums fp32. P is stored with
 * the keys of a 16-key step permuted (slot 2t, 2t+1, 2t+8, 2t+9 hold keys t, t+4, t+8, t+12) so the PV B fragments
 * need no transposed load. */
#define HY4M_TCS (HY4M_W + 8)   /* the key tile's row stride (halves): 4 mod 32 words */
#define HY4M_PS  24             /* P's row stride (halves) */
static constexpr size_t hy4m_tc_smem(int mt) {
    return (size_t)16 * HY4M_TCS * 2 + 4 * (size_t)(16 * mt) * 16 * 4 + (size_t)(16 * mt) * HY4M_PS * 2 + (size_t)(16 * mt) * 4 +
           2 * (size_t)(16 * mt) * 4 + 2 * HY4M_BN * 4 + 20 + HY4M_PRE * 4;
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define HY4M_TC 1
__device__ __forceinline__ uint32_t hy4m_h2(__half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ void hy4m_mma(float (&c)[4], const uint32_t *a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750   /* two m16n8k8 steps on the same sums */
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
__device__ __forceinline__ int hy4m_pslot(int key) { return (key & 8) + ((key & 3) << 1) + ((key >> 2) & 1); }
template <int MT>
__global__ void __launch_bounds__(HY4M_T, (MT > 1 ? 1 : 2)) hy4m_tc_k(const Hy4mArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int RO = 16 * MT;
    extern __shared__ __align__(16) unsigned char hy4m_sm[];
    __half *Cs = reinterpret_cast<__half *>(hy4m_sm);                                        /* [16][TCS] */
    float *Sp = reinterpret_cast<float *>(hy4m_sm + (size_t)16 * HY4M_TCS * sizeof(__half));  /* [4][RO][16] */
    __half *Ph = reinterpret_cast<__half *>(Sp + 4 * RO * 16);                               /* [RO][PS] */
    float *Corr = reinterpret_cast<float *>(Ph + RO * HY4M_PS);                              /* [RO] */
    float *Fin = Corr + RO;                                                                  /* [2 RO] */
    int *Prow = reinterpret_cast<int *>(Fin + 2 * RO);                                       /* [2][16] */
    int *Pany = Prow + 2 * HY4M_BN;
    int *Pnext = Pany + 2;
    int *PreRow = Pnext + 3;
    COLI_PDL_WAIT();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, kg = w & 3, kh = w >> 2, h0 = hb * RO;
    const int qpos = a.st[CC_HY4_ST_POS0] + a.rb + t;
    const int end = hy4m_end(a, t);
    auto tile_start = [&](int tau) { return (s + (tau / (HY4M_UNIT / HY4M_BN)) * a.nsplit) * HY4M_UNIT + (tau % (HY4M_UNIT / HY4M_BN)) * HY4M_BN; };
    const bool nonempty = tile_start(0) < end;
    const int units_total = (end + HY4M_UNIT - 1) / HY4M_UNIT;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel) && n_blk_units * HY4M_UNIT <= HY4M_PRE;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return hy4m_row(a, t, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * HY4M_UNIT + (idx & (HY4M_UNIT - 1))];
    };
    float acc[MT][8][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    float m_run[MT], l_run[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { m_run[m] = hy4m_ninf(); l_run[m] = 0.0f; }
    uint32_t qh[MT][9][4];
    Hy4mLoad<HY4M_TCS> ld;
    if (nonempty) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int ks = 0; ks < 9; ++ks) {
                const int k0 = 16 * (9 * kg + ks);
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int r = g + ((part & 1) ? 8 : 0) + 16 * m, k = k0 + 2 * tq + ((part & 2) ? 8 : 0), h = h0 + r;
                    float2 v = make_float2(0.f, 0.f);
                    if (h < a.H) {
                        const float *src = k < HY4M_R ? a.q_abs + t * a.qa_tok + (long long)h * a.qa_head + k
                                                      : a.q_rope + t * a.qr_tok + (long long)h * a.qr_head + (k - HY4M_R);
                        v = *reinterpret_cast<const float2 *>(src);
                    }
                    qh[m][ks][part] = hy4m_h2(__floats2half2_rn(v.x, v.y));
                }
            }
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * HY4M_UNIT; e += HY4M_T)
                PreRow[e] = hy4m_row(a, t, qpos, (s + (e >> 6) * a.nsplit) * HY4M_UNIT + (e & (HY4M_UNIT - 1)), end);
            __syncthreads();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !hy4m_unit_any(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < HY4M_BN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < HY4M_BN) Prow[tid] = pr;
            const bool any = hy4m_any(pr >= 0) != 0;
            if (tid == 0) { Pany[0] = any ? 1 : 0; Pnext[2] = tau0; }
        }
        __syncthreads();
        ld.issue(a, Prow, tid);
        ld.commit_half(Cs, tid);
    }
    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !hy4m_unit_any(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < HY4M_BN ? rowv(jn + tid) : -1;
                if (tid < HY4M_BN) Prow[(buf ^ 1) * HY4M_BN + tid] = pr;
                const bool any = hy4m_any(pr >= 0) != 0;
                if (tid == 0) Pany[buf ^ 1] = any ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * HY4M_BN, tid);
        if (cur_valid) {
            {   /* scores: this warp's K-slice for 8 keys */
                float c1[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int i = 0; i < 4; ++i) c1[m][i] = 0.f;
                const __half *brow = Cs + (8 * kh + g) * HY4M_TCS;
#pragma unroll
                for (int ks = 0; ks < 9; ++ks) {
                    const int k0 = 16 * (9 * kg + ks);
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(brow + k0 + 2 * tq);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(brow + k0 + 8 + 2 * tq);
#pragma unroll
                    for (int m = 0; m < MT; ++m) hy4m_mma(c1[m], qh[m][ks], bh0, bh1);
                }
                float *sp = Sp + kg * RO * 16;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    *reinterpret_cast<float2 *>(sp + (g + 16 * m) * 16 + 8 * kh + 2 * tq) = make_float2(c1[m][0], c1[m][1]);
                    *reinterpret_cast<float2 *>(sp + (g + 8 + 16 * m) * 16 + 8 * kh + 2 * tq) = make_float2(c1[m][2], c1[m][3]);
                }
            }
            __syncthreads();
            {   /* online softmax: thread -> key (tid & 15) of rows (tid >> 4) + 16 j */
                const int key = tid & 15;
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const int row = (tid >> 4) + 16 * j, idx = row * 16 + key;
                    const float ssum = ((Sp[idx] + Sp[RO * 16 + idx]) + Sp[2 * RO * 16 + idx]) + Sp[3 * RO * 16 + idx];
                    const float sv = Prow[buf * HY4M_BN + key] >= 0 ? ssum * a.scale : hy4m_ninf();
                    float cm = sv;
#pragma unroll
                    for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
                    const float mn = fmaxf(m_run[j], cm);
                    float p, corr;
                    if (mn == hy4m_ninf()) { p = 0.0f; corr = 1.0f; }
                    else { p = (sv == hy4m_ninf()) ? 0.0f : expf(sv - mn); corr = (m_run[j] == hy4m_ninf()) ? 0.0f : expf(m_run[j] - mn); }
                    float ps = p;
#pragma unroll
                    for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
                    l_run[j] = l_run[j] * corr + ps;
                    m_run[j] = mn;
                    Ph[row * HY4M_PS + hy4m_pslot(key)] = __float2half(p);
                    if (key == 0) Corr[row] = corr;
                }
            }
            __syncthreads();
            {   /* O += P C: warp w, columns [64 w, 64 w + 64) */
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float c0 = Corr[g + 16 * m], c1v = Corr[g + 8 + 16 * m];
#pragma unroll
                    for (int n = 0; n < 8; ++n) { acc[m][n][0] *= c0; acc[m][n][1] *= c0; acc[m][n][2] *= c1v; acc[m][n][3] *= c1v; }
                }
                uint32_t ah[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    ah[m][0] = *reinterpret_cast<const uint32_t *>(Ph + (g + 16 * m) * HY4M_PS + 2 * tq);
                    ah[m][1] = *reinterpret_cast<const uint32_t *>(Ph + (g + 8 + 16 * m) * HY4M_PS + 2 * tq);
                    ah[m][2] = *reinterpret_cast<const uint32_t *>(Ph + (g + 16 * m) * HY4M_PS + 2 * tq + 8);
                    ah[m][3] = *reinterpret_cast<const uint32_t *>(Ph + (g + 8 + 16 * m) * HY4M_PS + 2 * tq + 8);
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const __half *cb = Cs + 64 * w + 8 * n + g;
                    const unsigned short k0 = __half_as_ushort(cb[tq * HY4M_TCS]), k1 = __half_as_ushort(cb[(tq + 4) * HY4M_TCS]);
                    const unsigned short k2 = __half_as_ushort(cb[(tq + 8) * HY4M_TCS]), k3 = __half_as_ushort(cb[(tq + 12) * HY4M_TCS]);
                    const uint32_t bh0 = (uint32_t)k0 | ((uint32_t)k1 << 16), bh1 = (uint32_t)k2 | ((uint32_t)k3 << 16);
#pragma unroll
                    for (int m = 0; m < MT; ++m) hy4m_mma(acc[m][n], ah[m], bh0, bh1);
                }
            }
        }
        __syncthreads();
        if (nxt_valid) ld.commit_half(Cs, tid);
        tau = tau_nx;
    }
    __syncthreads();
    if ((tid & 15) == 0) {
#pragma unroll
        for (int j = 0; j < MT; ++j) { Fin[(tid >> 4) + 16 * j] = l_run[j]; Fin[RO + (tid >> 4) + 16 * j] = m_run[j]; }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = g + 8 * rr + 16 * m, h = h0 + r;
            if (h >= a.H) continue;
            const float l = Fin[r], mx = Fin[RO + r];
            if (a.direct) {
                const float mult = hy4m_final(mx, l, a.sinks, h);
                float *o = a.out + t * a.out_tok + (long long)h * a.out_head;
#pragma unroll
                for (int n = 0; n < 8; ++n)
                    *reinterpret_cast<float2 *>(o + 64 * w + 8 * n + 2 * tq) = make_float2(acc[m][n][2 * rr] * mult, acc[m][n][2 * rr + 1] * mult);
            } else {
                const long long base = ((long long)h * a.T + t) * a.nsplit + s;
                if (nonempty || a.zero_empty) {
                    float *o = a.part + base * HY4M_R;
#pragma unroll
                    for (int n = 0; n < 8; ++n) *reinterpret_cast<float2 *>(o + 64 * w + 8 * n + 2 * tq) = make_float2(acc[m][n][2 * rr], acc[m][n][2 * rr + 1]);
                }
                if (w == 0 && tq == 0) { a.pmd[base * 2] = mx; a.pmd[base * 2 + 1] = l; }
            }
        }
#endif
}
#endif

/* ---- the chunks merged, the sink in the denominator: block = (head, row) ------------------------------------- */
__global__ void __launch_bounds__(128) hy4m_merge_k(const Hy4mArgs a) {
    __shared__ float wsh[HY4M_MAXS], lsh[HY4M_MAXS];
    COLI_PDL_WAIT();
    const int row = blockIdx.x, h = row / a.T, t = row - h * a.T, tid = threadIdx.x, ns = a.nsplit;
    const long long base = (long long)row * ns;
    float M = hy4m_ninf();
    for (int k = 0; k < ns; ++k) M = fmaxf(M, a.pmd[(base + k) * 2]);
    float sk = hy4m_ninf();
    if (a.sinks) { sk = __ldg(a.sinks + h); M = fmaxf(M, sk); }
    for (int k = tid; k < ns; k += 128) {
        const float mk = a.pmd[(base + k) * 2];
        wsh[k] = (mk == hy4m_ninf()) ? 0.0f : expf(mk - M);
        lsh[k] = a.pmd[(base + k) * 2 + 1];
    }
    __syncthreads();
    float L = (a.sinks && sk != hy4m_ninf()) ? expf(sk - M) : 0.0f;
    for (int k = 0; k < ns; ++k) L += wsh[k] * lsh[k];
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    for (int i = tid * 4; i < HY4M_R; i += 128 * 4) {
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int k = 0; k < ns; ++k) {
            const float wk = wsh[k];
            if (wk == 0.0f) continue;   /* an empty chunk adds nothing (its partial may be unwritten) */
            const float4 v = *reinterpret_cast<const float4 *>(a.part + (base + k) * HY4M_R + i);
            o.x = fmaf(wk, v.x, o.x); o.y = fmaf(wk, v.y, o.y); o.z = fmaf(wk, v.z, o.z); o.w = fmaf(wk, v.w, o.w);
        }
        float *dst = a.out + t * a.out_tok + (long long)h * a.out_head + i;
        dst[0] = o.x * inv; dst[1] = o.y * inv; dst[2] = o.z * inv; dst[3] = o.w * inv;
    }
}

/* ---- wk_b and wv_b: rows of Q8_0 blocks of 34 bytes (the f16 scale, then 32 int8), wk_b turned to [H][K] rows of Q,
 * wv_b [H][V] rows of K; the activations quantised first to int8, a column a (head, row): its n int8, then a float scale
 * a 32 (hy4m_qcol_k, a warp a block: the max, round half away from zero, the scale max / 127). The product: 4 warps a
 * block, R rows a warp, two lanes a block of 32 (16 quants each, dp4a), 16 blocks a pass; a head's columns (the rows of
 * the group) share the weight loads, up to NC at once ---- */
#define HY4M_MVW 4
__device__ __forceinline__ int hy4m_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    return __dp4a(a, b, c);
#elif (defined(__GFX11__) || defined(__GFX12__)) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) || \
       defined(__gfx1036__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)) && \
      __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c + (int)(signed char)a * (int)(signed char)b + (int)(signed char)(a >> 8) * (int)(signed char)(b >> 8) +
           (int)(signed char)(a >> 16) * (int)(signed char)(b >> 16) + (int)(signed char)(a >> 24) * (int)(signed char)(b >> 24);
#endif
}
__host__ __device__ inline size_t hy4m_qrow(int n) { return (size_t)n + (((size_t)n / 32 * 4 + 15) & ~(size_t)15); }

/* column c = h gn + s of n values (src + s src_tok + h src_head), gn*H*(n/32) blocks; pe_dst: the rows' RoPE parts copied
 * there too (pe_src + s src_tok + h src_head, R values to pe_dst + (s H + h) pe_row) */
__global__ void __launch_bounds__(128) hy4m_qcol_k(const float *src, long long src_tok, long long src_head, char *out, int n, int H, int gn,
                                                   const float *pe_src, float *pe_dst, long long pe_row, int R) {
    COLI_PDL_WAIT();
    const int nb = n / 32, lane = threadIdx.x & 31;
    if (pe_dst) {
        const long long tot = (long long)gn * H * R;
        for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < tot; j += (long long)gridDim.x * blockDim.x) {
            const int d = (int)(j % R); const long long c = j / R; const int h = (int)(c % H), s = (int)(c / H);
            pe_dst[(long long)(s * H + h) * pe_row + d] = pe_src[s * src_tok + h * src_head + d];
        }
    }
    const long long i = ((long long)blockIdx.x << 2) + (threadIdx.x >> 5), n_blocks = (long long)gn * H * nb;
    if (i >= n_blocks) return;
    const long long c = i / nb;
    const int b = (int)(i - c * nb), h = (int)(c / gn), s = (int)(c - (long long)h * gn);
    const float v = src[s * src_tok + h * src_head + 32 * b + lane];
    float amax = fabsf(v);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, cc_shfl_xor(amax, o));
    const bool live = amax >= 1e-30f;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f, x = __fmul_rn(v, id);
    float r = x >= 0.0f ? floorf(__fadd_rn(x, 0.5f)) : -floorf(__fadd_rn(-x, 0.5f));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    char *dst = out + (size_t)c * hy4m_qrow(n);
    dst[32 * b + lane] = (char)(int)r;
    if (!lane) reinterpret_cast<float *>(dst + n)[b] = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
}

struct Hy4mMv {
    const char *w; size_t ws;          /* a head's matrix */
    const char *x; size_t xs, rowb;    /* a head's columns, a column's bytes */
    float *y; long long y_col, y_head; /* y + column y_col + head y_head + row */
    int n_in, n_out, ncols, items;
};
/* S weight rows' block b, a lane's 16 quants (part 0 or 1): the scale and four words (the quants 2-byte aligned: the
 * aligned words below and a shift) */
template <int S>
__device__ __forceinline__ void hy4m_q8w(float (&dw)[S], unsigned (&v)[S][4], const char *const (&wr)[S], int b, int part) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const char *wp = wr[s] + 34 * b;
        dw[s] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short *>(wp)));
        const char *a = wp + 2 + 16 * part;
        const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
        const unsigned *base = reinterpret_cast<const unsigned *>(ua & ~(uintptr_t)3);
        const unsigned w0 = base[0], w1 = base[1], w2 = base[2], w3 = base[3];
        if (ua & 2u) {
            const unsigned tl = *reinterpret_cast<const unsigned short *>(a + 14);
            v[s][0] = (w0 >> 16) | (w1 << 16); v[s][1] = (w1 >> 16) | (w2 << 16);
            v[s][2] = (w2 >> 16) | (w3 << 16); v[s][3] = (w3 >> 16) | (tl << 16);
        } else { v[s][0] = w0; v[s][1] = w1; v[s][2] = w2; v[s][3] = w3; }
    }
}
template <int NC, int S>
struct Hy4mQ8Tile { float dw[S]; unsigned v[S][4]; float da[NC]; int4 a[NC]; };
template <int NC, int S>
__device__ __forceinline__ void hy4m_q8load(Hy4mQ8Tile<NC, S> &t, const char *const (&wr)[S], const char *xb, size_t cs, int K, int nc, int b, int part) {
    hy4m_q8w<S>(t.dw, t.v, wr, b, part);
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (j < nc) {
            const char *xc = xb + j * cs;
            t.da[j] = reinterpret_cast<const float *>(xc + K)[b];
            t.a[j] = *reinterpret_cast<const int4 *>(xc + 32 * (size_t)b + 16 * part);
        }
}
template <int S>
__device__ __forceinline__ float hy4m_q8dot(const unsigned (&v)[4], int4 a, float dw, float da, float acc) {
    int sum = hy4m_dp4a((int)v[0], a.x, 0);
    sum = hy4m_dp4a((int)v[1], a.y, sum);
    sum = hy4m_dp4a((int)v[2], a.z, sum);
    sum = hy4m_dp4a((int)v[3], a.w, sum);
    return __fmaf_rn((float)sum, __fmul_rn(dw, da), acc);
}
template <int NC, int S>
__device__ __forceinline__ void hy4m_q8row(const char *const (&wr)[S], int nb, const char *xb, size_t cs, int K, int nc, int lane, float (&acc)[S][NC]) {
    const int part = lane & 1, bl = lane >> 1;
    if constexpr (NC <= 2) {   /* the next pass's loads before this one's products */
        Hy4mQ8Tile<NC, S> cur, nxt;
        if (bl < nb) hy4m_q8load<NC, S>(cur, wr, xb, cs, K, nc, bl, part);
        for (int b0 = 0; b0 < nb; b0 += 16) {
            if (b0 + 16 + bl < nb) hy4m_q8load<NC, S>(nxt, wr, xb, cs, K, nc, b0 + 16 + bl, part);
            if (b0 + bl < nb) {
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (j < nc)
#pragma unroll
                        for (int s = 0; s < S; ++s) acc[s][j] = hy4m_q8dot<S>(cur.v[s], cur.a[j], cur.dw[s], cur.da[j], acc[s][j]);
            }
            cur = nxt;
        }
    } else {   /* the columns one at a time (registers) */
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                float dw[S];
                unsigned v[S][4];
                hy4m_q8w<S>(dw, v, wr, b, part);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (j < nc) {
                        const char *xc = xb + j * cs;
                        const float da = reinterpret_cast<const float *>(xc + K)[b];
                        const int4 a = *reinterpret_cast<const int4 *>(xc + 32 * (size_t)b + 16 * part);
#pragma unroll
                        for (int s = 0; s < S; ++s) acc[s][j] = hy4m_q8dot<S>(v[s], a, dw[s], da, acc[s][j]);
                    }
            }
        }
    }
}
/* block x: (row block, chunk of NC columns), the chunks of a row block adjacent (the second read of the same rows from L2);
 * y: the heads. M: NC + 16 R (one template argument: coli_launch may be a macro) */
template <int M>
__global__ void __launch_bounds__(HY4M_MVW * 32, 1) hy4m_mv_k(const Hy4mMv a) {
    constexpr int NC = M & 15, R = M >> 4;
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, nchunk = (a.ncols + NC - 1) / NC;
    const int chunk = (int)(blockIdx.x % nchunk), rblk = (int)(blockIdx.x / nchunk);
    const int row0 = (rblk * HY4M_MVW + (int)(threadIdx.x >> 5)) * R;
    if (row0 >= a.n_out) return;
    const size_t wrow = (size_t)(a.n_in / 32) * 34;
    for (int g = blockIdx.y; g < a.items; g += gridDim.y) {
        const int c0 = chunk * NC, nc = min(NC, a.ncols - c0);
        const char *xb = a.x + (size_t)g * a.xs + (size_t)c0 * a.rowb;
        const char *wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = a.w + (size_t)g * a.ws + (size_t)min(row0 + r, a.n_out - 1) * wrow;
        float acc[R][NC];
#pragma unroll
        for (int s = 0; s < R; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;
        hy4m_q8row<NC, R>(wr, a.n_in / 32, xb, a.rowb, a.n_in, nc, lane, acc);
#pragma unroll
        for (int s = 0; s < R; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j)
                for (int o = 16; o; o >>= 1) acc[s][j] = __fadd_rn(acc[s][j], cc_shfl_xor(acc[s][j], o));
        if (!lane)
#pragma unroll
            for (int s = 0; s < R; ++s)
                if (row0 + s < a.n_out)
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        if (j < nc) a.y[(long long)(c0 + j) * a.y_col + (long long)g * a.y_head + row0 + s] = acc[s][j];
    }
}

/* ---- a latent KV row into its Q8_0 slot (its position into kv_pos when a ring's), the host's fp32 copy ---- */
__global__ void __launch_bounds__(256) hy4m_kv_k(const float *x, const float *prm, const int *st, int8_t *kq, __half *pe, int *kpos, float *down, CcHy4Kv p) {
    COLI_PDL_WAIT();
    __shared__ double rd[256];
    __shared__ float row[1024 + 128];
    const int s = blockIdx.x, tid = threadIdx.x, K = p.K, R = p.R, lane = tid & 31, warp = tid >> 5;
    const float *xr = x + p.x_off + (size_t)s * p.x_row;
    const int pos = st[CC_HY4_ST_POS0] + p.rb + s, slot = p.cap ? pos % p.cap : pos;
    double a = 0.0;
    for (int k = tid; k < K; k += 256) { const double v = xr[k]; a += v * v; }
    const float inv = (float)(1.0 / sqrt(hy4c_dsum(a, rd, tid) / (double)K + (double)p.eps));
    for (int k = tid; k < K; k += 256) row[k] = xr[k] * inv * prm[p.nw_off + k];
    const int *ps = st + CC_HY4_ST_ROW + 4 * (p.rb + s);
    for (int i = tid; i < R / 2; i += 256) hy4c_turn(row + K, xr + K, ps, prm + p.f_off, i, p.sec1, p.sec2);
    __syncthreads();
    int8_t *lr = kq + (size_t)slot * HY4M_ROWB;
    __half *sr = reinterpret_cast<__half *>(lr + K);
    for (int b = warp; b < K / 32; b += 8) {   /* a warp a block of 32: d = max |v| / 127, q = round(v / d) */
        const float v = row[b * 32 + lane];
        float am = fabsf(v);
        for (int o = 16; o; o >>= 1) am = fmaxf(am, cc_shfl_xor(am, o));
        const float d = am / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        lr[b * 32 + lane] = (int8_t)__float2int_rn(v * id);
        if (!lane) sr[b] = __float2half_rn(d);
    }
    for (int i = tid; i < R; i += 256) pe[(size_t)slot * R + i] = __float2half_rn(row[K + i]);
    if (kpos && !tid) kpos[slot] = pos;
    if (down) {
        float *dn = down + p.d_off + (size_t)s * p.d_row;
        for (int k = tid; k < K + R; k += 256) dn[k] = row[k];
    }
}
static int cc_hy4_kvq(CcBuf *x, CcBuf *prm, CcBuf *st, void *kq, void *pe, void *kpos, CcBuf *down, const CcHy4Kv *p) {
    CcCtx *c = live();
    if (!c || !p || !x || !prm || !st || !kq || !pe || p->S < 1 || p->K != HY4M_R || p->R != HY4M_P) return 0;
    coli_launch(hy4m_kv_k, (unsigned)p->S, 256, 0, c->stream, fp(x), fp(prm), reinterpret_cast<const int *>(fp(st)), (int8_t *)kq,
                (__half *)pe, (int *)kpos, down ? fpw(down) : nullptr, *p);
    return launched(c, "hy4 kv q8");
}

/* ---- the plan of a call: the kernel, heads a block, chunks ---------------------------------------------------- */
static int hy4m_sms(CcCtx *c, int *smem) {
    static int sm[16], so[16], known[16];
    const int d = c->device >= 0 && c->device < 16 ? c->device : 0;
    if (!known[d]) {
        cudaDeviceGetAttribute(&sm[d], cudaDevAttrMultiProcessorCount, c->device);
        cudaDeviceGetAttribute(&so[d], cudaDevAttrMaxSharedMemoryPerBlockOptin, c->device);
        (void)cudaGetLastError();
        known[d] = 1;
    }
    *smem = so[d];
    return sm[d] > 0 ? sm[d] : 1;
}
/* a block with n chunks does ceil(units / n) units of 64 slots plus a fixed cost (its queries, about 0.8 of a unit);
 * a call takes waves(n) block times, each extra chunk adds merge traffic (0.05 of a unit) */
static int hy4m_splits_tc(long tiles, long resident, int units, int cap) {
    const int hi = units < cap ? units : cap;
    int best = 1;
    double best_cost = 1e30;
    for (int n = 1; n <= hi; ++n) {
        const long waves = (tiles * n + resident - 1) / resident;
        const double cost = (double)waves * (0.8 + (double)((units + n - 1) / n)) + 0.05 * n;
        if (cost < best_cost) { best_cost = cost; best = n; }
    }
    return best;
}
typedef struct { int tc, rm, ns; } Hy4mPlan;   /* tc: the tensor-core kernel; rm: heads a block (16, 32; 8 the scalar's small one) */
static Hy4mPlan hy4m_plan(CcCtx *c, int H, int T, int max_idx) {
    int so = 0;
    const int sm = hy4m_sms(c, &so);
    Hy4mPlan pl = {0, 16, 1};
#if defined(HY4M_TC)
    const char *e = getenv("COLI_HY4_ATTN_MMA");
    if (!(e && *e == '0') && c->major * 10 + c->minor >= 75) pl.tc = 1;
#endif
    if (pl.tc) pl.rm = H % 32 == 0 && (long)T * (H / 32) >= 16 ? 32 : 16;
    else pl.rm = so >= (int)hy4m_fast_smem(16) ? 16 : 8;
    const long tiles = (long)T * ((H + pl.rm - 1) / pl.rm);
    const int units = (max_idx + HY4M_UNIT - 1) / HY4M_UNIT, cap = max_idx >= HY4M_LONG ? HY4M_MAXS : HY4M_CAP;
    int ns;
    if (pl.tc) ns = hy4m_splits_tc(tiles, (long)sm * (pl.rm == 32 ? 1 : 2), units, cap);
    else {
        ns = (int)((2L * sm + tiles - 1) / tiles);
        if (ns > cap) ns = cap;
        if (ns > units) ns = units;
    }
    pl.ns = ns < 1 ? 1 : ns;
    return pl;
}
static int hy4m_smem_set(const void *k, size_t bytes) {
    if (bytes <= 48 * 1024) return 1;
    const int ok = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
    (void)cudaGetLastError();
    return ok;
}

/* the floats of a call's scratch for G rows: the absorbed queries, the attended latents, the chunks (at most ns_max a
 * row at G rows, more at fewer rows within the same floats) */
static size_t hy4m_scratch_floats(int G, int H, int K, int R, int ns_max) {
    const size_t gh = (size_t)G * H;
    return gh * (size_t)(K + R) + gh * (size_t)K + gh * (size_t)ns_max * (size_t)(K + 2) + 64;
}

/* y = W x for every head: n_in -> n_out, ncols columns a head (hy4m_qcol_k's, head-major), 2 rows a warp unless that
 * leaves fewer than 1024 warps, the columns of a head NC at once */
static void hy4m_mv(CcCtx *c, const char *w, size_t ws, const char *x, int n_in, int ncols, float *y, long long y_col, long long y_head,
                    int n_out, int heads) {
    Hy4mMv a;
    a.w = w; a.ws = ws; a.rowb = hy4m_qrow(n_in); a.x = x; a.xs = a.rowb * (size_t)ncols;
    a.y = y; a.y_col = y_col; a.y_head = y_head; a.n_in = n_in; a.n_out = n_out; a.ncols = ncols; a.items = heads;
    const int ncm = ncols < 8 ? ncols : 8, NC = ncm <= 1 ? 1 : ncm <= 2 ? 2 : ncm <= 4 ? 4 : 8, nchunk = (ncols + NC - 1) / NC;
    int R = 2;
    if ((long)((n_out + 1) / 2) * heads * nchunk < 1024) R = 1;
    const dim3 grid((unsigned)(nchunk * ((n_out + HY4M_MVW * R - 1) / (HY4M_MVW * R))), (unsigned)(heads < 65535 ? heads : 65535));
#define HY4M_MV(N)                                                                  \
    do {                                                                            \
        if (R == 2) coli_launch(hy4m_mv_k<N + 32>, grid, HY4M_MVW * 32, 0, c->stream, a); \
        else coli_launch(hy4m_mv_k<N + 16>, grid, HY4M_MVW * 32, 0, c->stream, a);       \
    } while (0)
    if (NC == 1) HY4M_MV(1);
    else if (NC == 2) HY4M_MV(2);
    else if (NC == 4) HY4M_MV(4);
    else HY4M_MV(8);
#undef HY4M_MV
}

/* the attention of S rows in groups of G: absorb (Q8_0 wk_b), the split-K attention over the Q8_0 cache, the merge,
 * the output (Q8_0 wv_b) */
static int cc_hy4_attq(CcBuf *q, const void *wq8, const void *kq, const void *kpe, const void *kpos, const void *sinks, CcBuf *st,
                       CcBuf *list, CcBuf *scr, CcBuf *o, const CcHy4Attn *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !wq8 || !kq || !kpe || !sinks || !st || !scr || !o || (!p->win && !list) || p->S < 1 || p->G < 1 ||
        p->H < 1 || p->K != HY4M_R || p->R != HY4M_P || p->Q < 1 || p->Q > 256 || p->Q % 32 || p->V < 1 || p->lcap < 1) return 0;
    const int K = p->K, R = p->R, KR = K + R, H = p->H, Q = p->Q, V = p->V;
    const int *sp = reinterpret_cast<const int *>(fp(st)), *lp = list ? reinterpret_cast<const int *>(fp(list)) : nullptr;
    const char *wk = (const char *)wq8, *wv = wk + (size_t)H * K * (Q / 32) * 34;
    const float *qp = fp(q), *snk = (const float *)sinks;
    float *op = fpw(o), *base = fpw(scr);
    const size_t avail = scr->bytes / sizeof(float);
    const int max_idx = p->win ? p->cap : p->lcap;
    for (int r0 = 0; r0 < p->S; r0 += p->G) {
        const int gn = p->S - r0 < p->G ? p->S - r0 : p->G;
        const size_t gh = (size_t)gn * H;
        Hy4mPlan pl = hy4m_plan(c, H, gn, max_idx);
        const size_t fixed = gh * (size_t)KR + gh * (size_t)K + 64;
        if (avail < fixed + gh * (size_t)(K + 2)) return 0;
        const size_t most = (avail - fixed) / (gh * (size_t)(K + 2));
        if ((size_t)pl.ns > most) pl.ns = (int)most;
        float *qa = base, *cl = qa + gh * KR, *part = cl + gh * K, *pmd = part + gh * (size_t)pl.ns * K;
        /* the queries' nope parts to int8 (in the chunks' room, free until the attention), their RoPE parts beside qa */
        char *q8 = reinterpret_cast<char *>(part);
        const unsigned qb = (unsigned)((gh * (size_t)(Q / 32) + 3) / 4);
        coli_launch(hy4m_qcol_k, qb, 128, 0, c->stream, qp + p->q_off + (size_t)r0 * p->q_row, (long long)p->q_row, (long long)(Q + R), q8, Q, H, gn,
                    qp + p->q_off + (size_t)r0 * p->q_row + Q, qa + K, (long long)KR, R);
        hy4m_mv(c, wk, (size_t)K * (Q / 32) * 34, q8, Q, gn, qa, (long long)H * KR, KR, K, H);
        Hy4mArgs a;
        memset(&a, 0, sizeof a);
        a.q_abs = qa; a.q_rope = qa + K; a.qa_tok = (long long)H * KR; a.qa_head = KR; a.qr_tok = (long long)H * KR; a.qr_head = KR;
        a.lat = (const int8_t *)kq; a.scales = reinterpret_cast<const __half *>((const int8_t *)kq + K);
        a.pe = (const __half *)kpe; a.lat_stride = HY4M_ROWB; a.scale_stride = HY4M_ROWB / 2; a.pe_stride = R;
        a.st = sp; a.rb = r0;
        if (p->win) { a.kv_pos = (const int *)kpos; a.window = p->win; a.n_kv = p->cap; }
        else { a.sel = lp + (size_t)r0 * p->l_row + 1; a.sel_tok = p->l_row; a.n_sel = p->lcap; }
        a.out = cl; a.out_tok = (long long)H * K; a.out_head = K; a.sinks = snk;
        a.part = part; a.pmd = pmd;
        a.H = H; a.T = gn; a.nsplit = pl.ns; a.max_idx = max_idx; a.direct = pl.ns == 1; a.zero_empty = 0;
        a.scale = p->scale;
        const dim3 grid((unsigned)gn, (unsigned)((H + pl.rm - 1) / pl.rm), (unsigned)pl.ns);
#if defined(HY4M_TC)
        if (pl.tc) {
            if (pl.rm == 32) coli_launch(hy4m_tc_k<2>, grid, HY4M_T, hy4m_tc_smem(2), c->stream, a);
            else coli_launch(hy4m_tc_k<1>, grid, HY4M_T, hy4m_tc_smem(1), c->stream, a);
        } else
#endif
        if (pl.rm == 16) {
            static int set16;
            if (!set16) set16 = hy4m_smem_set((const void *)hy4m_fast_k<16, 8>, hy4m_fast_smem(16)) ? 1 : -1;
            coli_launch(hy4m_fast_k<16, 8>, grid, HY4M_T, hy4m_fast_smem(16), c->stream, a);
        } else {
            static int set8;
            if (!set8) set8 = hy4m_smem_set((const void *)hy4m_fast_k<8, 4>, hy4m_fast_smem(8)) ? 1 : -1;
            coli_launch(hy4m_fast_k<8, 4>, grid, HY4M_T, hy4m_fast_smem(8), c->stream, a);
        }
        if (pl.ns > 1) coli_launch(hy4m_merge_k, (unsigned)(H * gn), 128, 0, c->stream, a);
        /* the attended latents to int8 (the chunks' room again, the merge done), then wv_b */
        coli_launch(hy4m_qcol_k, (unsigned)((gh * (size_t)(K / 32) + 3) / 4), 128, 0, c->stream, (const float *)cl, (long long)H * K, (long long)K,
                    q8, K, H, gn, (const float *)nullptr, (float *)nullptr, 0LL, 0);
        hy4m_mv(c, wv, (size_t)V * (K / 32) * 34, q8, K, gn, op + p->o_off + (size_t)r0 * p->o_row, (long long)p->o_row, V, V, H);
        if (!launched(c, "hy4 attention q8")) return 0;
    }
    return 1;
}
#else
static int cc_hy4_kvq(CcBuf *, CcBuf *, CcBuf *, void *, void *, void *, CcBuf *, const CcHy4Kv *) { return 0; }
static int cc_hy4_attq(CcBuf *, const void *, const void *, const void *, const void *, const void *, CcBuf *, CcBuf *, CcBuf *, CcBuf *,
                       const CcHy4Attn *) { return 0; }
#endif
#endif
