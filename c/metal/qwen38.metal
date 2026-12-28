// Qwen4 / Qwen3.8 (qwen38 engine) Metal kernels: the prompt's matrix products on the GPU.
//
// The block decoders and the GEMM below are qwen36.metal's fast-mode prompt kernels
// (q36_gq_four, q36_gq_mm_step, q36_dot_gq_mm), copied as they are: a GGUF matrix is read
// in place as the file holds its ggml blocks (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) and
// multiplied on the 8x8 SIMD-group matrix units. qwen38_metal.m drives them.
#include <metal_stdlib>
using namespace metal;

static inline ushort2 q36_lane_place(ushort lane) {
    ushort qid = lane / 4;
    return ushort2((qid & 2) * 2 + (lane % 2) * 2, (qid & 4) + (lane / 2) % 4);   // (sn, sm)
}

inline float4 q36_load4(device const float *p) { return float4(*(device const packed_float4 *)p); }

// ggml_quants.h's type ids
constant uint Q36_GQ_Q8_0 = 8, Q36_GQ_Q4_K = 12, Q36_GQ_Q5_K = 13, Q36_GQ_Q6_K = 14, Q36_GQ_IQ4_NL = 20,
              Q36_GQ_IQ4_XS = 23;
constant uint Q36_BDT_IQ4NL = 214;  // blockdec_table.h's BDT_IQ4NL: kvalues_iq4nl, as int

struct q36_gq_args { uint rows, in, out, type, row_bytes; float scale; uint lpr; };

inline float4 q36_gq_kv4(device const int *tab, uint4 i, float d) {
    return d * float4(tab[Q36_BDT_IQ4NL + i.x], tab[Q36_BDT_IQ4NL + i.y], tab[Q36_BDT_IQ4NL + i.z],
                      tab[Q36_BDT_IQ4NL + i.w]);
}

inline uint4 q36_gq_bytes4(device const uchar *p) { return uint4(uchar4(*(device const packed_uchar4 *)p)); }


// The i-quants of 256-weight blocks (ggml_quants.h gq_blk_iq*: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M),
// group k (0..31) of 8 weights of block b into o, the CPU decoder's arithmetic. Their grids are constant arrays
// (q38_g_iq2xxs ... q38_g_ksigns) that qwen38_metal.m writes ahead of this source from ggml_grids.h: this file
// alone does not build.
constant uint Q38_GQ_IQ2_XXS = 16, Q38_GQ_IQ2_XS = 17, Q38_GQ_IQ3_XXS = 18, Q38_GQ_IQ3_S = 21, Q38_GQ_IQ2_S = 22,
              Q38_GQ_IQ1_M = 29;
inline bool q38_is_iq(uint t) {
    return t == Q38_GQ_IQ2_XXS || t == Q38_GQ_IQ2_XS || t == Q38_GQ_IQ2_S || t == Q38_GQ_IQ3_XXS || t == Q38_GQ_IQ3_S ||
           t == Q38_GQ_IQ1_M;
}
inline uint q38_iq_bytes(uint t) {
    return t == Q38_GQ_IQ2_XXS ? 66 : t == Q38_GQ_IQ2_XS ? 74 : t == Q38_GQ_IQ2_S ? 82 : t == Q38_GQ_IQ3_XXS ? 98
         : t == Q38_GQ_IQ3_S ? 110 : 56;
}
inline uint q38_rd16(device const uchar *p) { return uint(p[0]) | (uint(p[1]) << 8); }
inline uint q38_rd32(device const uchar *p) { return q38_rd16(p) | (q38_rd16(p + 2) << 16); }
inline float q38_f16(uint h) { return float(as_type<half>(ushort(h))); }
// a grid entry's 4 bytes (a uint of the constant grids) times db, negated where bits sh .. sh + 3 of signs are set
inline float4 q38_iq_s4(uint g4, float db, uint signs, uint sh) {
    const float4 v = db * float4(as_type<uchar4>(g4));
    const uint4 m = (uint4(signs >> sh) >> uint4(0, 1, 2, 3)) & 1u;
    return select(v, -v, bool4(m));
}
inline void q38_iq_put(thread float *o, float4 a, float4 b) {
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
inline void q38_iq_group8(uint t, device const uchar *b, uint k, device const int *tab, thread float *o) {
#pragma clang fp contract(off)
    if (t == Q38_GQ_IQ1_M) {
        device const uchar *qs = b, *qh = b + 32, *scp = b + 48;
        uint sc0 = q38_rd16(scp), sc1 = q38_rd16(scp + 2), sc2 = q38_rd16(scp + 4), sc3 = q38_rd16(scp + 6);
        uint dh = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const float d = q38_f16(dh);
        uint s16 = k >> 1, scw = (s16 >> 2) == 0 ? sc0 : (s16 >> 2) == 1 ? sc1 : (s16 >> 2) == 2 ? sc2 : sc3;
        uint s = (scw >> (3 * (s16 & 3))) & 7u;
        const float dl = d * float(2 * s + 1);
        uint h = (qh[k >> 1] >> (4 * (k & 1))) & 15u, idx = uint(qs[k]) | ((h & 7u) << 8);
        const float delta = (h & 8u) ? -0.125f : 0.125f;
        const uint2 g = q38_g_iq1s[idx];
        q38_iq_put(o, dl * (float4(as_type<char4>(g.x)) + delta), dl * (float4(as_type<char4>(g.y)) + delta));
        return;
    }
    const float d = q38_f16(q38_rd16(b));
    if (t == Q38_GQ_IQ2_XXS) {
        device const uchar *qs = b + 2;
        uint ib = k >> 2, l = k & 3, a1 = q38_rd32(qs + 8 * ib + 4);
        const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
        const uint2 g = q38_g_iq2xxs[qs[8 * ib + l]];
        const uint signs = q38_g_ksigns[(a1 >> (7 * l)) & 127u];
        q38_iq_put(o, q38_iq_s4(g.x, db, signs, 0), q38_iq_s4(g.y, db, signs, 4));
    } else if (t == Q38_GQ_IQ2_XS) {
        device const uchar *qs = b + 2, *sc = b + 66;
        uint q = q38_rd16(qs + 2 * k), si = k >> 1, s = (sc[si >> 1] >> (4 * (si & 1))) & 15u;
        const float db = d * (0.5f + float(s)) * 0.25f;
        const uint2 g = q38_g_iq2xs[q & 511u];
        const uint signs = q38_g_ksigns[q >> 9];
        q38_iq_put(o, q38_iq_s4(g.x, db, signs, 0), q38_iq_s4(g.y, db, signs, 4));
    } else if (t == Q38_GQ_IQ2_S) {
        device const uchar *qs = b + 2, *sg = b + 34, *qh = b + 66, *sc = b + 74;
        uint si = k >> 1, s = (sc[si >> 1] >> (4 * (si & 1))) & 15u;
        const float db = d * (0.5f + float(s)) * 0.25f;
        uint idx = uint(qs[k]) | (((qh[k >> 2] >> (2 * (k & 3))) & 3u) << 8), signs = sg[k];
        const uint2 g = q38_g_iq2s[idx];
        q38_iq_put(o, q38_iq_s4(g.x, db, signs, 0), q38_iq_s4(g.y, db, signs, 4));
    } else if (t == Q38_GQ_IQ3_XXS) {
        device const uchar *qs = b + 2, *ss = b + 66;
        uint ib = k >> 2, l = k & 3, a = q38_rd32(ss + 4 * ib);
        const float db = d * (0.5f + float(a >> 28)) * 0.5f;
        const uint signs = q38_g_ksigns[(a >> (7 * l)) & 127u];
        q38_iq_put(o, q38_iq_s4(q38_g_iq3xxs[qs[8 * ib + 2 * l]], db, signs, 0),
                   q38_iq_s4(q38_g_iq3xxs[qs[8 * ib + 2 * l + 1]], db, signs, 4));
    } else {   // IQ3_S
        device const uchar *qs = b + 2, *qh = b + 66, *sg = b + 74, *sc = b + 106;
        uint ib = k >> 2, s = (sc[ib >> 1] >> (4 * (ib & 1))) & 15u, signs = sg[k], h = qh[k >> 2] >> (2 * (k & 3));
        const float db = d * float(1 + 2 * s);
        uint i0 = uint(qs[2 * k]) | ((h & 1u) << 8), i1 = uint(qs[2 * k + 1]) | (((h >> 1) & 1u) << 8);
        q38_iq_put(o, q38_iq_s4(q38_g_iq3s[i0], db, signs, 0), q38_iq_s4(q38_g_iq3s[i1], db, signs, 4));
    }
}

inline float4 q36_gq_four(uint t, device const uchar *r, uint q, uint m, device const int *tab) {
#pragma clang fp contract(off)
    if (q38_is_iq(t)) {   // weights 32 q + 4 m: half m % 2 of group 4 (q % 8) + m / 2
        float o[8];
        q38_iq_group8(t, r + q38_iq_bytes(t) * ulong(q >> 3), 4 * (q & 7) + (m >> 1), tab, o);
        return (m & 1) ? float4(o[4], o[5], o[6], o[7]) : float4(o[0], o[1], o[2], o[3]);
    }
    // qwen38: float rows (F32 0, F16 1, BF16 30), weights 32 q + 4 m .. + 3
    if (t == 0) return float4(*(device const packed_float4 *)(r + 4 * (32 * ulong(q) + 4 * m)));
    if (t == 1) return float4(*(device const packed_half4 *)(r + 2 * (32 * ulong(q) + 4 * m)));
    if (t == 30) {
        uint2 v = *(device const packed_uint2 *)(r + 2 * (32 * ulong(q) + 4 * m));
        return float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xffff0000u), as_type<float>(v.y << 16),
                      as_type<float>(v.y & 0xffff0000u));
    }
    if (t == Q36_GQ_Q8_0) {
        device const uchar *b = r + 34 * ulong(q);
        return float4(char4(*(device const packed_char4 *)(b + 2 + 4 * m))) * float(*(device const half *)b);
    }
    if (t == Q36_GQ_Q4_K || t == Q36_GQ_Q5_K) {
        uint g = q & 7;
        device const uchar *b = r + (t == Q36_GQ_Q4_K ? 144 : 176) * ulong(q >> 3), *s = b + 4;
        float d = float(*(device const half *)b), dmin = float(*(device const half *)(b + 2));
        uint sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 2) & 0x30);
        uint mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 2) & 0x30);
        float d1 = d * float(sc), m1 = dmin * float(mn);
        device const uchar *qs = b + (t == Q36_GQ_Q4_K ? 16 : 48) + 32 * (g >> 1) + 4 * m;
        uint4 v = (q36_gq_bytes4(qs) >> (4 * (g & 1))) & 15u;
        if (t == Q36_GQ_Q5_K) v |= ((q36_gq_bytes4(b + 16 + 4 * m) >> g) & 1u) << 4;
        return d1 * float4(v) - m1;
    }
    if (t == Q36_GQ_Q6_K) {
        uint j = q & 7, n = j >> 2, mm = j & 3;
        device const uchar *b = r + 210 * ulong(q >> 3), *ql = b + 64 * n + 32 * (mm & 1), *qh = b + 128 + 32 * n;
        device const char *sc = (device const char *)(b + 192 + 2 * j);
        float s = float(*(device const half *)(b + 208)) * float(sc[m >> 2]);
        uint4 v = ((q36_gq_bytes4(ql + 4 * m) >> (4 * (mm >> 1))) & 15u) |
                  (((q36_gq_bytes4(qh + 4 * m) >> (2 * mm)) & 3u) << 4);
        return s * float4(int4(v) - 32);
    }
    device const uchar *qs;
    float d;
    if (t == Q36_GQ_IQ4_NL) {
        device const uchar *b = r + 18 * ulong(q);
        d = float(*(device const half *)b);
        qs = b + 2;
    } else {
        uint ib = q & 7;
        device const uchar *b = r + 136 * ulong(q >> 3);
        uint shi = *(device const ushort *)(b + 2);
        int ls = int(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((shi >> (2 * ib)) & 3) << 4));
        d = float(*(device const half *)b) * float(ls - 32);
        qs = b + 8 + 16 * ib;
    }
    uint4 v = q36_gq_bytes4(qs + 4 * (m & 3));
    return q36_gq_kv4(tab, m < 4 ? v & 15u : v >> 4, d);
}

// A lane's decoder of one weight row in the experts' prompt kernels: q36_gq_four's 4 weights a step, Q4_K and Q5_K
// taking a block's d, dmin, scale bytes and (Q5_K) the fifth bits of the lane's inputs in every group (qh's bytes
// 4 m .. 4 m + 3) once for its 8 steps (q36_gq_rowdec_block at each step 8 b) instead of at every step. The same

// One step of the prompt kernels below: the x tile (32 rows, a step of 32 inputs, staged by the threadgroup into
// threadgroup memory in q36_dot_i8_mm's order: 8x8 blocks [sub-step j][row block][row][m] for input 4 m + j) times
// the lane's weights wv (q36_gq_four of its 8 output rows: 8 cb + sn and + 1 for cb = 0..3), into the SIMD group's
// 16 accumulators. Accumulators live as float2 and become matrices only around each operation, as q36_dot_i8_mm
// keeps them.
inline void q36_gq_mm_step(threadgroup const float *xs, thread const float4 *wv, thread float2 *acc) {
    for (uint j = 0; j < 4; j++) {
        simdgroup_float8x8 a[4];
        for (uint rb = 0; rb < 4; rb++) simdgroup_load(a[rb], xs + (j * 4 + rb) * 64, 8);
        float2 bf[4];
        for (uint cb = 0; cb < 4; cb++) bf[cb] = float2(wv[2 * cb][j], wv[2 * cb + 1][j]);
        for (uint rb = 0; rb < 4; rb++)
            for (uint cb = 0; cb < 4; cb++) {
                simdgroup_float8x8 bm, cm;
                reinterpret_cast<thread float2 &>(bm.thread_elements()) = bf[cb];
                reinterpret_cast<thread float2 &>(cm.thread_elements()) = acc[4 * rb + cb];
                simdgroup_multiply_accumulate(cm, a[rb], bm, cm);
                acc[4 * rb + cb] = reinterpret_cast<thread float2 &>(cm.thread_elements());
            }
    }
}

inline void q36_gq_mm_stage(threadgroup float *xs, uint xrow, uint xc, thread const float *xv, uint n) {
    for (uint i = 0; i < n; i++) {
        uint c = xc + i;
        xs[(c % 4 * 4 + xrow / 8) * 64 + 8 * (xrow % 8) + c / 4] = xv[i];
    }
}

// Prompt batches in fast mode, on the 8x8 matrix operations, as q36_dot_i8_mm: a threadgroup of 4 SIMD groups
// computes 32 rows x 128 outputs, each SIMD group all 32 rows of its own 32 outputs, a step of 32 inputs at a time;
// every lane decodes its weights from the blocks straight into the matrix operands, and only the x tile goes
// through threadgroup memory. Outputs past out decode the last row and are not stored; rows past rows read the
// last one. Float, but not q36_dot_gq_exact's order of additions.
kernel void q36_dot_gq_mm(device const uchar *w [[buffer(0)]],
                          device const int *tab [[buffer(1)]],
                          device const float *x [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          constant q36_gq_args &p [[buffer(4)]],
                          threadgroup float *shared [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x * 32, o0 = tg.y * 128 + 32 * sg, nr = min(32u, p.rows - r0);
    const ushort2 pl = q36_lane_place(lane);
    const ushort sn = pl.x, sm = pl.y;
    device const uchar *wr[8];
    for (uint k = 0; k < 8; k++) wr[k] = w + ulong(min(o0 + 8 * (k / 2) + sn + k % 2, p.out - 1)) * p.row_bytes;
    const uint xrow = tid / 4, xc = 8 * (tid % 4);
    device const float *xp = x + ulong(r0 + min(xrow, nr - 1)) * p.in + xc;
    float2 acc[16];
    for (uint i = 0; i < 16; i++) acc[i] = float2(0.f);
    for (uint q = 0; q < p.in / 32; q++) {
        float4 xv[2] = {q36_load4(xp + 32 * q), q36_load4(xp + 32 * q + 4)}, wv[8];
        for (uint k = 0; k < 8; k++) wv[k] = q36_gq_four(p.type, wr[k], q, sm, tab);
        threadgroup_barrier(mem_flags::mem_threadgroup);     // the last step's tile is read
        q36_gq_mm_stage(shared, xrow, xc, (thread const float *)xv, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q36_gq_mm_step(shared, wv, acc);
    }
    for (uint rb = 0; rb < 4; rb++) {
        uint row = 8 * rb + sm;
        if (row >= nr) continue;
        device float *yr = y + ulong(r0 + row) * p.out;
        for (uint cb = 0; cb < 4; cb++) {
            uint o = o0 + 8 * cb + sn;
            float2 s = p.scale != 1.f ? acc[4 * rb + cb] * p.scale : acc[4 * rb + cb];
            if (o < p.out) yr[o] = s.x;
            if (o + 1 < p.out) yr[o + 1] = s.y;
        }
    }
}

// y[row][o] = sum_i w[o][i] * x[row][i] for a float matrix (a GGUF's F32 router): dot_f32_lanes of
// matmul_f32.h, the CPU's product. Lane j chains inputs j, j + 32, ... with fma, then the lanes are

// h[i] = silu(g[i]) * u[i], as qwen38's CPU MoE computes it (q38_silu: x * sigmoid(x)).
kernel void q38m_silu_mul(device float *g [[buffer(0)]],
                          device const float *u [[buffer(1)]],
                          constant uint &n [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = g[i];
    float s = x >= 0 ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x));
    g[i] = x * s * u[i];
}

// ---------------------------------------------------------------------------
// DeltaNet: the delta rule over a prompt chunk, one token after the other, as qwen38's CPU loop
// (q38_deltanet) computes it: per token the state decays, u = k . S, delta = (v - u) * beta,
// S += k delta, y = q . S.
//   qk     [rows][2][kh][kd]  q (normalized, scaled) then k (normalized), by key head
//   conv   [rows][cd]         the conv output; v of value head h at voff + h * vd
//   alpha, beta [rows][vh]    state [vh][kd][vd]    out [rows][vh][vd]
struct q38m_dn_args { uint rows, vh, kh, kd, vd, tiled, cd, voff; };

kernel void q38m_dn_rec(device const float *qk [[buffer(0)]],
                        device const float *conv [[buffer(1)]],
                        device const float *alpha [[buffer(2)]],
                        device const float *beta [[buffer(3)]],
                        device float *state [[buffer(4)]],
                        device float *out [[buffer(5)]],
                        constant q38m_dn_args &p [[buffer(6)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    // A SIMD group owns 4 value columns of one head; lane l holds keys l, l + 32, l + 64, l + 96
    // of them (kd <= 128, a multiple of 32), and each token's two sums over the keys are SIMD sums:
    // the CPU's operations, but its serial sums become lane sums (float, not the same bits).
    const uint c0 = group.x * 16 + sg * 4, h = group.y, nk = p.kd / 32;
    if (h >= p.vh || c0 >= p.vd) return;
    uint kh = p.tiled ? h % p.kh : h / (p.vh / p.kh);
    float S[4][4];
    for (uint i = 0; i < nk; i++)
        for (uint c = 0; c < 4; c++) S[i][c] = state[(ulong(h) * p.kd + lane + 32 * i) * p.vd + c0 + c];
    for (uint row = 0; row < p.rows; row++) {
        device const float *q = qk + (ulong(row) * 2 * p.kh + kh) * p.kd, *kk = q + ulong(p.kh) * p.kd;
        float qv[4], kv[4];
        for (uint i = 0; i < nk; i++) { qv[i] = q[lane + 32 * i]; kv[i] = kk[lane + 32 * i]; }
        float a = alpha[ulong(row) * p.vh + h], b = beta[ulong(row) * p.vh + h];
        device const float *v = conv + ulong(row) * p.cd + p.voff + h * p.vd + c0;
        float y[4];
        for (uint c = 0; c < 4; c++) {
            float u = 0.f;
            for (uint i = 0; i < nk; i++) { S[i][c] *= a; u = fma(kv[i], S[i][c], u); }
            u = simd_sum(u);
            float delta = (v[c] - u) * b, yc = 0.f;
            for (uint i = 0; i < nk; i++) { S[i][c] = fma(kv[i], delta, S[i][c]); yc = fma(qv[i], S[i][c], yc); }
            y[c] = simd_sum(yc);
        }
        if (lane < 4) out[(ulong(row) * p.vh + h) * p.vd + c0 + lane] = y[lane];
    }
    for (uint i = 0; i < nk; i++)
        for (uint c = 0; c < 4; c++) state[(ulong(h) * p.kd + lane + 32 * i) * p.vd + c0 + c] = S[i][c];
}

// ---------------------------------------------------------------------------
// QSA attention of a prompt chunk over each row's selected positions (q38_attention's phase C):
// one threadgroup of 256 lanes per (row, query head). Scores q . K[sel] / sqrt(d), softmax,
// the weighted sum of V[sel], times sigmoid(the query's gate half).
//   q     [rows][qh][d]   normed and roped        qraw [rows][qh][2d]: the gate at + d
//   K, V  [kvh][npos][d]  sel [rows][maxsel], nsel [rows]     out [rows][qh][d]
struct q38m_attn_args { uint rows, qh, kvh, d, npos, maxsel; };

kernel void q38m_attn(device const float *q [[buffer(0)]],
                      device const float *qraw [[buffer(1)]],
                      device const float *K [[buffer(2)]],
                      device const float *V [[buffer(3)]],
                      device const int *sel [[buffer(4)]],
                      device const int *nsel [[buffer(5)]],
                      device float *out [[buffer(6)]],
                      constant q38m_attn_args &p [[buffer(7)]],
                      threadgroup float *sc [[threadgroup(0)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    uint s = tg.x, h = tg.y, kv = h / (p.qh / p.kvh);
    int ns = nsel[s];
    device const float *qs = q + (ulong(s) * p.qh + h) * p.d;
    device const int *sl = sel + ulong(s) * p.maxsel;
    device const float *Kh = K + ulong(kv) * p.npos * p.d, *Vh = V + ulong(kv) * p.npos * p.d;
    float rs = sqrt(float(p.d));
    for (int j = sg; j < ns; j += 8) {
        device const float *k = Kh + ulong(sl[j]) * p.d;
        float a = 0.f;
        for (uint i = lane; i < p.d; i += 32) a = fma(qs[i], k[i], a);
        a = simd_sum(a);
        if (lane == 0) sc[j] = a / rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (int j = tid; j < ns; j += 256) mx = max(mx, sc[j]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint i = 1; i < 8; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (int j = tid; j < ns; j += 256) { float e = exp(sc[j] - mx); sc[j] = e; sum += e; }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0.f;
    for (uint i = 0; i < 8; i++) den += red[i];
    device const float *gate = qraw + (ulong(s) * p.qh + h) * 2 * p.d + p.d;
    for (uint d = tid; d < p.d; d += 256) {
        float acc = 0.f;
        for (int j = 0; j < ns; j++) acc = fma(sc[j] / den, Vh[ulong(sl[j]) * p.d + d], acc);
        float g = gate[d];
        float sig = g >= 0 ? 1.0f / (1.0f + exp(-g)) : exp(g) / (1.0f + exp(g));
        out[(ulong(s) * p.qh + h) * p.d + d] = acc * sig;
    }
}

// ---------------------------------------------------------------------------
// Decode: qwen36.metal's fast matrix-vector kernels (q36_gq_step, q36_gqf_*, q36_dot_gq_vec), copied as they are.
// Step q of the row at r, of ggml type t: w[k] = weights 32q + 4k .. 32q + 4k + 3.
inline void q36_gq_step(uint t, device const uchar *r, uint q, device const int *tab, thread float4 *w) {
#pragma clang fp contract(off)
    if (q38_is_iq(t)) {   // step q % 8 of block q / 8: its four groups of 8
        device const uchar *b = r + q38_iq_bytes(t) * ulong(q >> 3);
        for (uint l = 0; l < 4; l++) {
            float o[8];
            q38_iq_group8(t, b, 4 * (q & 7) + l, tab, o);
            w[2 * l] = float4(o[0], o[1], o[2], o[3]);
            w[2 * l + 1] = float4(o[4], o[5], o[6], o[7]);
        }
        return;
    }
    if (t == Q36_GQ_Q8_0) {             // d, then 32 int8
        device const uchar *b = r + 34 * ulong(q);
        float d = float(*(device const half *)b);
        for (uint k = 0; k < 8; k++) w[k] = float4(char4(*(device const packed_char4 *)(b + 2 + 4 * k))) * d;
        return;
    }
    if (t == Q36_GQ_Q4_K || t == Q36_GQ_Q5_K) {
        // d, dmin, 12 bytes of 6-bit scales and mins (gq_scale_min_k4), Q5_K's high bits (32
        // bytes: bit g of byte j for weight j of group g), then the nibbles, 32 bytes for each
        // pair of groups (the low nibbles the first group, the high the second)
        uint g = q & 7;
        device const uchar *b = r + (t == Q36_GQ_Q4_K ? 144 : 176) * ulong(q >> 3), *s = b + 4;
        float d = float(*(device const half *)b), dmin = float(*(device const half *)(b + 2));
        uint sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 2) & 0x30);
        uint mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 2) & 0x30);
        float d1 = d * float(sc), m1 = dmin * float(mn);
        device const uchar *qs = b + (t == Q36_GQ_Q4_K ? 16 : 48) + 32 * (g >> 1);
        uint sh = 4 * (g & 1);
        for (uint k = 0; k < 8; k++) {
            uint4 v = (q36_gq_bytes4(qs + 4 * k) >> sh) & 15u;
            if (t == Q36_GQ_Q5_K) v |= ((q36_gq_bytes4(b + 16 + 4 * k) >> g) & 1u) << 4;
            w[k] = d1 * float4(v) - m1;
        }
        return;
    }
    if (t == Q36_GQ_Q6_K) {
        // ql (128 bytes), qh (64), 16 int8 scales, d. Step j of the block is half n = j / 4 of
        // it, run m = j % 4 of that half: the low (m < 2) or high nibbles of ql[64n + 32(m % 2)
        // ..], bits 2m of qh[32n ..], scales 2j and 2j + 1 (16 weights each)
        uint j = q & 7, n = j >> 2, m = j & 3;
        device const uchar *b = r + 210 * ulong(q >> 3), *ql = b + 64 * n + 32 * (m & 1), *qh = b + 128 + 32 * n;
        device const char *sc = (device const char *)(b + 192 + 2 * j);
        float d = float(*(device const half *)(b + 208)), s0 = d * float(sc[0]), s1 = d * float(sc[1]);
        uint sh = 4 * (m >> 1), hs = 2 * m;
        for (uint k = 0; k < 8; k++) {
            uint4 v = ((q36_gq_bytes4(ql + 4 * k) >> sh) & 15u) | (((q36_gq_bytes4(qh + 4 * k) >> hs) & 3u) << 4);
            w[k] = (k < 4 ? s0 : s1) * float4(int4(v) - 32);
        }
        return;
    }
    // IQ4_NL: d, then 16 bytes, the low nibbles weights 0..15, the high 16..31. IQ4_XS: d, the
    // scales' high bits (2 a step), their low nibbles (4 bytes), then 16 bytes a step as IQ4_NL's,
    // with a 6-bit scale each.
    device const uchar *qs;
    float d;
    if (t == Q36_GQ_IQ4_NL) {
        device const uchar *b = r + 18 * ulong(q);
        d = float(*(device const half *)b);
        qs = b + 2;
    } else {
        uint ib = q & 7;
        device const uchar *b = r + 136 * ulong(q >> 3);
        uint shi = *(device const ushort *)(b + 2);
        int ls = int(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((shi >> (2 * ib)) & 3) << 4));
        d = float(*(device const half *)b) * float(ls - 32);
        qs = b + 8 + 16 * ib;
    }
    for (uint k = 0; k < 4; k++) {
        uint4 v = q36_gq_bytes4(qs + 4 * k);
        w[k] = q36_gq_kv4(tab, v & 15u, d);
        w[k + 4] = q36_gq_kv4(tab, v >> 4, d);
    }
}


// Fast mode's matrix-vector products (up to 8 rows of x: decode, a verify; the experts of a decode step): lpr lanes
// of a SIMD group on a row of weights, a power of two, spread over its blocks as llama.cpp's matrix-vector kernels
// spread them (Q8_0: 4 lanes a block, 8 weights each; Q4_K and Q5_K: 8 lanes a block, 4 runs of 8 weights; Q6_K: 16
// lanes a block, 4 runs of 4), the scales applied to the integer sums (d * sc * sum(q x) - dmin * m * sum(x)) rather
// than to each weight. IQ4_NL and IQ4_XS take whole steps, lane at on steps at, at + lpr, ... A lane returns its part
// of the row's dot product with x; q36_gq_lanes_sum adds a row's parts. Float, not the CPU's order of additions.
inline float q36_gqf_q8_0(device const uchar *r, device const float *x, uint nb, uint at, uint lpr) {
    uint il = at % 4;
    float acc = 0;
    for (uint b = at / 4; b < nb; b += lpr / 4) {
        // blocks are 34 bytes: the lane's 8 int8 sit at a 2-byte boundary, one load of halves' alignment
        device const uchar *blk = r + 34 * ulong(b);
        ushort4 u = ushort4(*(device const packed_ushort4 *)(blk + 2 + 8 * il));
        float4 q0 = float4(float2(as_type<char2>(u.x)), float2(as_type<char2>(u.y)));
        float4 q1 = float4(float2(as_type<char2>(u.z)), float2(as_type<char2>(u.w)));
        device const float *xp = x + 32 * b + 8 * il;
        acc = fma(float(*(device const half *)blk), dot(q0, q36_load4(xp)) + dot(q1, q36_load4(xp + 4)), acc);
    }
    return acc;
}

// Q4_K and Q5_K: lane it of a block takes weights 8 ir .. 8 ir + 7 of groups g = 2 iq and g + 1 (the low and high
// nibbles of the 8 bytes at qs + 32 iq + 8 ir) and of g + 4 and g + 5 (the 8 bytes 64 on); Q5_K's fifth bits are
// the groups' bits of qh's bytes 8 ir .. 8 ir + 7.
inline float q36_gqf_q45_k(uint t, device const uchar *r, device const float *x, uint nb, uint at, uint lpr) {
    uint it = at % 8, iq = it / 4, ir = it % 4, g = 2 * iq, five = t == Q36_GQ_Q5_K;
    float acc = 0;
    for (uint b = at / 8; b < nb; b += lpr / 8) {
        device const uchar *blk = r + (five ? 176 : 144) * ulong(b), *s = blk + 4;
        device const uchar *qs = blk + (five ? 48 : 16) + 32 * iq + 8 * ir;
        uint s0 = s[g], s1 = s[g + 1], s4 = s[g + 4], s5 = s[g + 5], s8 = s[g + 8], s9 = s[g + 9];
        float4 sc = float4(uint4(s0 & 63u, s1 & 63u, (s8 & 15u) | ((s0 >> 2) & 0x30u),
                                 (s9 & 15u) | ((s1 >> 2) & 0x30u)));
        float4 mn = float4(uint4(s4 & 63u, s5 & 63u, (s8 >> 4) | ((s4 >> 2) & 0x30u), (s9 >> 4) | ((s5 >> 2) & 0x30u)));
        uint4 l0 = q36_gq_bytes4(qs), l1 = q36_gq_bytes4(qs + 4);
        uint4 h0 = q36_gq_bytes4(qs + 64), h1 = q36_gq_bytes4(qs + 68);
        uint4 v[8] = {l0 & 15u, l1 & 15u, l0 >> 4, l1 >> 4, h0 & 15u, h1 & 15u, h0 >> 4, h1 >> 4};
        if (five) {
            uint4 e0 = q36_gq_bytes4(blk + 16 + 8 * ir), e1 = q36_gq_bytes4(blk + 20 + 8 * ir);
            for (uint k = 0; k < 4; k++) {
                uint gk = g + (k & 1) + 4 * (k >> 1);    // run k's group: g, g + 1, g + 4, g + 5
                v[2 * k] |= ((e0 >> gk) & 1u) << 4;
                v[2 * k + 1] |= ((e1 >> gk) & 1u) << 4;
            }
        }
        device const float *xp = x + 256 * b + 64 * iq + 8 * ir;
        float4 dq, sx;
        for (uint k = 0; k < 4; k++) {
            device const float *xk = xp + 32 * (k & 1) + 128 * (k >> 1);
            float4 x0 = q36_load4(xk), x1 = q36_load4(xk + 4);
            dq[k] = dot(float4(v[2 * k]), x0) + dot(float4(v[2 * k + 1]), x1);
            sx[k] = dot(x0 + x1, float4(1));
        }
        acc += float(*(device const half *)blk) * dot(sc, dq) - float(*(device const half *)(blk + 2)) * dot(mn, sx);
    }
    return acc;
}

// Q6_K: lane tid of a block takes weights l0 .. l0 + 3 of the four runs (32 apart) of half ip: ql's low nibbles of
// the run's bytes for the first two runs and high for the last two, qh's bits 0-1, 2-3, 4-5, 6-7, a scale each.
inline float q36_gqf_q6_k(device const uchar *r, device const float *x, uint nb, uint at, uint lpr) {
    uint tid = at % 16, ip = tid / 8, l0 = 4 * (tid % 8);
    float acc = 0;
    for (uint b = at / 16; b < nb; b += lpr / 16) {
        device const uchar *blk = r + 210 * ulong(b), *ql = blk + 64 * ip + l0;
        device const char *sc = (device const char *)(blk + 192 + 8 * ip + l0 / 16);
        uint4 a = q36_gq_bytes4(ql), c = q36_gq_bytes4(ql + 32), h = q36_gq_bytes4(blk + 128 + 32 * ip + l0);
        float4 v0 = float4(int4((a & 15u) | ((h & 3u) << 4)) - 32);
        float4 v1 = float4(int4((c & 15u) | (((h >> 2) & 3u) << 4)) - 32);
        float4 v2 = float4(int4((a >> 4) | (((h >> 4) & 3u) << 4)) - 32);
        float4 v3 = float4(int4((c >> 4) | ((h >> 6) << 4)) - 32);
        device const float *xp = x + 256 * b + 128 * ip + l0;
        float4 dq = float4(dot(v0, q36_load4(xp)), dot(v1, q36_load4(xp + 32)), dot(v2, q36_load4(xp + 64)),
                           dot(v3, q36_load4(xp + 96)));
        acc = fma(float(*(device const half *)(blk + 208)),
                  dot(dq, float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6]))), acc);
    }
    return acc;
}

// The i-quants a group of 8 weights a lane (q38_iq_group8): a down projection of 512 inputs keeps all 32 lanes busy
// (64 groups), where steps of 32 weights left half of them idle.
inline float q38_gqf_iq(uint t, device const uchar *r, device const float *x, uint in, uint at, uint lpr,
                        device const int *tab) {
    const uint bb = q38_iq_bytes(t), ng = in / 8;
    float4 acc = 0;
    for (uint g = at; g < ng; g += lpr) {
        float o[8];
        q38_iq_group8(t, r + bb * ulong(g >> 5), g & 31, tab, o);
        device const float *xp = x + 8 * g;
        acc = fma(float4(o[0], o[1], o[2], o[3]), q36_load4(xp), acc);
        acc = fma(float4(o[4], o[5], o[6], o[7]), q36_load4(xp + 4), acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}
inline float q36_gqf_steps(uint t, device const uchar *r, device const float *x, uint steps, uint at, uint lpr,
                           device const int *tab) {
    float4 acc = 0;
    for (uint q = at; q < steps; q += lpr) {
        float4 w[8];
        q36_gq_step(t, r, q, tab, w);
        for (uint k = 0; k < 8; k++) acc = fma(w[k], q36_load4(x + 32 * q + 4 * k), acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// A lane's part of row r's dot product with x (in inputs); lpr is at least the type's lanes a block (the host's
// q36_gq_lanes).
inline float q36_gqf_part(uint t, device const uchar *r, device const float *x, uint in, uint at, uint lpr,
                          device const int *tab) {
    if (t == Q36_GQ_Q8_0) return q36_gqf_q8_0(r, x, in / 32, at, lpr);
    if (t == Q36_GQ_Q4_K || t == Q36_GQ_Q5_K) return q36_gqf_q45_k(t, r, x, in / 256, at, lpr);
    if (t == Q36_GQ_Q6_K) return q36_gqf_q6_k(r, x, in / 256, at, lpr);
    if (q38_is_iq(t)) return q38_gqf_iq(t, r, x, in, at, lpr, tab);
    return q36_gqf_steps(t, r, x, in / 32, at, lpr, tab);
}

inline float q36_gq_lanes_sum(float a, uint lpr) {
    for (ushort d = ushort(lpr / 2); d > 0; d >>= 1) a += simd_shuffle_down(a, d);
    return a;
}

// y[row][o] = scale * sum_i w[o][i] * x[row][i] in fast mode for up to 8 rows: 32 / lpr outputs a SIMD group, each
// row of x on its own, so a row gets its bits alone in a batch. Lanes past the last output read it again, as every
// lane reaches the shuffles. LPR > 0 fixes the lanes a row at compile time (q36_dot_gq_row32: one row of x and 32
// lanes, the decode of every matrix of the 35B model), which an M1 runs 4-12% faster than p.lpr.
template <uint LPR>
inline void q36_dot_gq_lanes(device const uchar *w, device const int *tab, device const float *x, device float *y,
                             constant q36_gq_args &p, uint rows, uint tg, ushort lane) {
    uint lpr = LPR ? LPR : p.lpr, sh = ctz(lpr), o = (tg << (5 - sh)) + (lane >> sh), at = lane & (lpr - 1);
    device const uchar *wr = w + ulong(min(o, p.out - 1)) * p.row_bytes;
    for (uint r = 0; r < rows; r++) {
        float sum = q36_gq_lanes_sum(q36_gqf_part(p.type, wr, x + ulong(r) * p.in, p.in, at, lpr, tab), lpr);
        if (o < p.out && at == 0) y[ulong(r) * p.out + o] = p.scale != 1.f ? sum * p.scale : sum;
    }
}

kernel void q36_dot_gq_vec(device const uchar *w [[buffer(0)]],
                           device const int *tab [[buffer(1)]],
                           device const float *x [[buffer(2)]],
                           device float *y [[buffer(3)]],
                           constant q36_gq_args &p [[buffer(4)]],
                           uint tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    q36_dot_gq_lanes<0>(w, tab, x, y, p, p.rows, tg, lane);
}

// ---------------------------------------------------------------------------
// DeltaNet by chunks of 32 tokens (the gated delta rule's chunked form): with G_t the cumulative
// log decay inside the chunk and S0 the state at its start,
//   delta_i = beta_i (v_i - e^{G_i} k_i.S0 - sum_{j<i} e^{G_i-G_j} (k_i.k_j) delta_j)   (a triangular solve)
//   o_t     = e^{G_t} q_t.S0 + sum_{i<=t} e^{G_t-G_i} (q_t.k_i) delta_i
//   S       = e^{G_n} S0 + sum_i e^{G_n-G_i} k_i delta_i^T
// the same values as the token loop up to float rounding. A threadgroup of 256 lanes owns 32 value
// columns of one head: lane t is column t / 8 and keys t % 8 + 8 m (m < 16), its 16 state cells in
// registers; the 8 lanes of a column sum over the keys with SIMD shuffles. glog: the log of the decay.
#define Q38M_DNC 16
kernel void q38m_dn_chunk(device const float *qk [[buffer(0)]],
                          device const float *conv [[buffer(1)]],
                          device const float *glog [[buffer(2)]],
                          device const float *beta [[buffer(3)]],
                          device float *state [[buffer(4)]],
                          device float *out [[buffer(5)]],
                          constant q38m_dn_args &p [[buffer(6)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float Qs[Q38M_DNC][128], Ks[Q38M_DNC][128];
    threadgroup float A[Q38M_DNC][Q38M_DNC], QK[Q38M_DNC][Q38M_DNC], D[Q38M_DNC][32], QS[Q38M_DNC][32];
    threadgroup float G[Q38M_DNC], B[Q38M_DNC];
    const uint h = group.y, cl = tid / 8, dp = tid % 8, col = group.x * 32 + cl;
    const uint kh = p.tiled ? h % p.kh : h / (p.vh / p.kh), nm = p.kd / 8;
    float S[16];
    for (uint m = 0; m < nm; m++) S[m] = state[(ulong(h) * p.kd + dp + 8 * m) * p.vd + col];
    for (uint r0 = 0; r0 < p.rows; r0 += Q38M_DNC) {
        const uint n = min((uint)Q38M_DNC, p.rows - r0);
        // the chunk's q and k of this key head into threadgroup memory, coalesced
        for (uint e = tid; e < n * p.kd; e += 256) {
            uint i = e / p.kd, d = e % p.kd;
            device const float *qi = qk + (ulong(r0 + i) * 2 * p.kh + kh) * p.kd;
            Qs[i][d] = qi[d];
            Ks[i][d] = qi[ulong(p.kh) * p.kd + d];
        }
        if (tid < n) {
            B[tid] = beta[ulong(r0 + tid) * p.vh + h];
            G[tid] = glog[ulong(r0 + tid) * p.vh + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) for (uint i = 1; i < n; i++) G[i] += G[i - 1];   // cumulative log decay
        // k.k and q.k of the chunk, one entry a lane
        float kk = 0.f, qkv = 0.f;
        const uint ei = tid / Q38M_DNC, ej = tid % Q38M_DNC;
        if (ei < n && ej <= ei)
            for (uint d = 0; d < p.kd; d++) { kk = fma(Ks[ei][d], Ks[ej][d], kk); qkv = fma(Qs[ei][d], Ks[ej][d], qkv); }
        // e^{G_i} k_i.S0 and q_i.S0, this lane's column
        float pk[Q38M_DNC], pq[Q38M_DNC];
        for (uint i = 0; i < n; i++) {
            float a = 0.f, b = 0.f;
            for (uint m = 0; m < nm; m++) { a = fma(Ks[i][dp + 8 * m], S[m], a); b = fma(Qs[i][dp + 8 * m], S[m], b); }
            pk[i] = a; pq[i] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // G complete
        if (ei < n) {
            float dec = ej <= ei ? exp(G[ei] - G[ej]) : 0.f;
            A[ei][ej] = ej < ei ? B[ei] * dec * kk : 0.f;
            QK[ei][ej] = dec * qkv;
        }
        for (uint i = 0; i < n; i++) {
            float a = pk[i], b = pq[i];
            a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 4);
            b += simd_shuffle_xor(b, 1); b += simd_shuffle_xor(b, 2); b += simd_shuffle_xor(b, 4);
            if (dp == 0) {
                float gi = exp(G[i]);
                QS[i][cl] = gi * b;
                D[i][cl] = gi * a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // the triangular solve, a row at a time; the 8 lanes of a column split the sum over j
        for (uint i = 0; i < n; i++) {
            float part = 0.f;
            for (uint j = dp; j < i; j += 8) part = fma(A[i][j], D[j][cl], part);
            part += simd_shuffle_xor(part, 1); part += simd_shuffle_xor(part, 2); part += simd_shuffle_xor(part, 4);
            if (dp == 0) {
                float v = conv[ulong(r0 + i) * p.cd + p.voff + h * p.vd + col];
                D[i][cl] = B[i] * (v - D[i][cl]) - part;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = dp; i < n; i += 8) {
            float o = QS[i][cl];
            for (uint j = 0; j <= i; j++) o = fma(QK[i][j], D[j][cl], o);
            out[(ulong(r0 + i) * p.vh + h) * p.vd + col] = o;
        }
        float gn = G[n - 1], eg = exp(gn);
        for (uint m = 0; m < nm; m++) S[m] *= eg;
        for (uint i = 0; i < n; i++) {
            float w = exp(gn - G[i]) * D[i][cl];
            for (uint m = 0; m < nm; m++) S[m] = fma(Ks[i][dp + 8 * m], w, S[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint m = 0; m < nm; m++) state[(ulong(h) * p.kd + dp + 8 * m) * p.vd + col] = S[m];
}

// ---------------------------------------------------------------------------
// A DeltaNet layer of a prompt chunk on the GPU (qwen38_metal.m q38m_dn_layer): the kernels
// around the recurrence, each as q38_deltanet's CPU loop computes it.
struct q38m_dnl_args { uint rows, cd, ck, vh, kh, kd, vd, tiled, adirect; float eps; };

// Causal depthwise conv of the qkv projection, then SiLU. One thread a channel walks the rows in
// order, its history ring advancing row by row.
kernel void q38m_dnl_conv(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device float *ring [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          constant q38m_dnl_args &p [[buffer(4)]],
                          uint c [[thread_position_in_grid]]) {
    if (c >= p.cd) return;
    device float *hist = ring + ulong(c) * (p.ck - 1);
    device const float *wc = w + ulong(c) * p.ck;
    float hv[8];
    for (uint t = 0; t + 1 < p.ck; t++) hv[t] = hist[t];
    for (uint row = 0; row < p.rows; row++) {
        float raw = x[ulong(row) * p.cd + c], v = wc[p.ck - 1] * raw;
        for (uint t = 0; t + 1 < p.ck; t++) v += wc[t] * hv[t];
        y[ulong(row) * p.cd + c] = v * (v >= 0 ? 1.0f / (1.0f + exp(-v)) : exp(v) / (1.0f + exp(v)));
        for (uint t = 0; t + 2 < p.ck; t++) hv[t] = hv[t + 1];
        hv[p.ck - 2] = raw;
    }
    for (uint t = 0; t + 1 < p.ck; t++) hist[t] = hv[t];
}

// q and k of each key head L2-normalized (q also by 1 / sqrt(kd)) into qk [rows][2][kh][kd]:
// a SIMD group a (row, key head).
kernel void q38m_dnl_l2(device const float *conv [[buffer(0)]],
                        device float *qk [[buffer(1)]],
                        constant q38m_dnl_args &p [[buffer(2)]],
                        uint z [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    if (z >= p.rows * p.kh) return;
    uint row = z / p.kh, h = z % p.kh;
    device const float *qi = conv + ulong(row) * p.cd + h * p.kd, *ki = qi + ulong(p.kh) * p.kd;
    float qs = 0.f, ks = 0.f;
    for (uint d = lane; d < p.kd; d += 32) { qs = fma(qi[d], qi[d], qs); ks = fma(ki[d], ki[d], ks); }
    qs = simd_sum(qs) + 1e-6f;
    ks = simd_sum(ks) + 1e-6f;
    float qscale = 1.f / sqrt(qs) / sqrt(float(p.kd)), kscale = 1.f / sqrt(ks);
    device float *qo = qk + (ulong(row) * 2 * p.kh + h) * p.kd, *ko = qo + ulong(p.kh) * p.kd;
    for (uint d = lane; d < p.kd; d += 32) { qo[d] = qi[d] * qscale; ko[d] = ki[d] * kscale; }
}

// The decay and beta of each (row, value head) from the b and a projections.
kernel void q38m_dnl_gates(device const float *bb [[buffer(0)]],
                           device const float *aa [[buffer(1)]],
                           device const float *alog [[buffer(2)]],
                           device const float *dtbias [[buffer(3)]],
                           device float *alpha [[buffer(4)]],
                           device float *beta [[buffer(5)]],
                           constant q38m_dnl_args &p [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.vh) return;
    uint h = i % p.vh;
    float x = aa[i] + dtbias[h], sp = x > 20.f ? x : log(1.f + exp(x));   // q38_softplus
    float A = p.adirect ? alog[h] : -exp(alog[h]);
    alpha[i] = exp(A * sp);
    float b = bb[i];
    beta[i] = b >= 0 ? 1.0f / (1.0f + exp(-b)) : exp(b) / (1.0f + exp(b));
}

// The gated norm (q38_rmsg with a sigmoid gate): out = x / rms(x) * w * sigmoid(z), a SIMD group
// a (row, value head).
kernel void q38m_dnl_rmsg(device const float *x [[buffer(0)]],
                          device const float *zg [[buffer(1)]],
                          device const float *w [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant q38m_dnl_args &p [[buffer(4)]],
                          uint z [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    if (z >= p.rows * p.vh) return;
    device const float *xr = x + ulong(z) * p.vd, *zr = zg + ulong(z) * p.vd;
    float ss = 0.f;
    for (uint d = lane; d < p.vd; d += 32) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    float r = 1.f / sqrt(ss / float(p.vd) + p.eps);
    for (uint d = lane; d < p.vd; d += 32) {
        float g = zr[d], sg = g >= 0 ? 1.0f / (1.0f + exp(-g)) : exp(g) / (1.0f + exp(g));
        out[ulong(z) * p.vd + d] = xr[d] * r * w[d] * sg;
    }
}

// ---------------------------------------------------------------------------
// A layer's routed experts, one matrix of all of them a dispatch (qwen38_metal.m q38m_moe_run): the
// threadgroup at (z, y) multiplies tile z's rows (up to 32 rows of x, all of one expert) by its
// expert's 64 weight rows 64 y .. 64 y + 63. Each thread decodes 16 weights of one row a step
// (q38m_dec16: a block's scales once for the 16) into threadgroup memory beside the x tile, and the
// four SIMD groups multiply both on the 8x8 matrix units (each 16 rows x 32 outputs). act 1: y
// already holds the gate's product of the same rows, and becomes silu(gate) * this product (the
// up projection and the SwiGLU, as q38_moe_prefill computes them).
#define Q38M_NO 64
#define Q38M_NR 32
#define Q38M_SW 36
#define Q38M_SX 36

// 16 weights of row r, inputs 32 q + 16 h .. + 15
template <uint T>
inline void q38m_dec16(device const uchar *r, uint q, uint h, device const int *tab, thread float *o) {
    if (T == Q36_GQ_Q8_0) {
        device const uchar *b = r + 34 * ulong(q);
        float d = float(*(device const half *)b);
        for (uint i = 0; i < 4; i++) {
            float4 f = float4(char4(*(device const packed_char4 *)(b + 2 + 16 * h + 4 * i))) * d;
            o[4 * i] = f.x; o[4 * i + 1] = f.y; o[4 * i + 2] = f.z; o[4 * i + 3] = f.w;
        }
    } else if (T == Q36_GQ_Q4_K || T == Q36_GQ_Q5_K) {
        uint g = q & 7;
        device const uchar *b = r + (T == Q36_GQ_Q4_K ? 144 : 176) * ulong(q >> 3), *s = b + 4;
        float d = float(*(device const half *)b), dmin = float(*(device const half *)(b + 2));
        uint sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 2) & 0x30);
        uint mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 2) & 0x30);
        float d1 = d * float(sc), m1 = dmin * float(mn);
        device const uchar *qs = b + (T == Q36_GQ_Q4_K ? 16 : 48) + 32 * (g >> 1) + 16 * h;
        uint sh = 4 * (g & 1);
        for (uint i = 0; i < 4; i++) {
            uint4 v = (q36_gq_bytes4(qs + 4 * i) >> sh) & 15u;
            if (T == Q36_GQ_Q5_K) v |= ((q36_gq_bytes4(b + 16 + 16 * h + 4 * i) >> g) & 1u) << 4;
            float4 f = d1 * float4(v) - m1;
            o[4 * i] = f.x; o[4 * i + 1] = f.y; o[4 * i + 2] = f.z; o[4 * i + 3] = f.w;
        }
    } else if (T == Q36_GQ_Q6_K) {
        uint j = q & 7, n = j >> 2, mm = j & 3;
        device const uchar *b = r + 210 * ulong(q >> 3), *ql = b + 64 * n + 32 * (mm & 1) + 16 * h,
                           *qh = b + 128 + 32 * n + 16 * h;
        float s = float(*(device const half *)(b + 208)) * float(((device const char *)(b + 192 + 2 * j))[h]);
        for (uint i = 0; i < 4; i++) {
            uint4 v = ((q36_gq_bytes4(ql + 4 * i) >> (4 * (mm >> 1))) & 15u) |
                      (((q36_gq_bytes4(qh + 4 * i) >> (2 * mm)) & 3u) << 4);
            float4 f = s * float4(int4(v) - 32);
            o[4 * i] = f.x; o[4 * i + 1] = f.y; o[4 * i + 2] = f.z; o[4 * i + 3] = f.w;
        }
    }
}
inline void q38m_dec16_any(uint t, device const uchar *r, uint q, uint h, device const int *tab, thread float *o) {
    switch (t) {
    case Q36_GQ_Q8_0: q38m_dec16<Q36_GQ_Q8_0>(r, q, h, tab, o); break;
    case Q36_GQ_Q4_K: q38m_dec16<Q36_GQ_Q4_K>(r, q, h, tab, o); break;
    case Q36_GQ_Q5_K: q38m_dec16<Q36_GQ_Q5_K>(r, q, h, tab, o); break;
    case Q36_GQ_Q6_K: q38m_dec16<Q36_GQ_Q6_K>(r, q, h, tab, o); break;
    default:   // the other types q36_gq_four reads, 4 at a time
        for (uint i = 0; i < 4; i++) {
            float4 f = q36_gq_four(t, r, q, 4 * h + i, tab);
            o[4 * i] = f.x; o[4 * i + 1] = f.y; o[4 * i + 2] = f.z; o[4 * i + 3] = f.w;
        }
    }
}

struct q38m_mex { device const uchar *w; uint type, rb, pad; };   // one matrix of an expert
struct q38m_mtile { uint ex, row, n, pad; };                        // its expert, first row, rows
struct q38m_moe_args { uint in, out, act; };

kernel void q38m_moe_mm(device const q38m_mex *ex [[buffer(0)]],
                        device const int *tab [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        device const q38m_mtile *tiles [[buffer(4)]],
                        constant q38m_moe_args &p [[buffer(5)]],
                        threadgroup float *sh [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const q38m_mtile tl = tiles[tg.x];
    const q38m_mex e = ex[tl.ex];
    const uint o0 = tg.y * Q38M_NO;
    threadgroup float *sw = sh, *sx = sh + Q38M_NO * Q38M_SW;
    const uint wrow = tid / 2, wh = tid % 2;   // the weights this thread decodes
    device const uchar *wr = e.w + ulong(min(o0 + wrow, p.out - 1)) * e.rb;
    const uint xrow = tid / 4, xc = 8 * (tid % 4);   // the x it stages
    device const float *xp = x + ulong(tl.row + min(xrow, tl.n - 1)) * p.in + xc;
    const uint ob = (sg % 2) * 32, tb = (sg / 2) * 16;
    simdgroup_float8x8 acc[8];
    for (uint i = 0; i < 8; i++) acc[i] = simdgroup_float8x8(0.f);
    for (uint q = 0; q < p.in / 32; q++) {
        float wv[16];
        q38m_dec16_any(e.type, wr, q, wh, tab, wv);
        float4 x0 = q36_load4(xp + 32 * q), x1 = q36_load4(xp + 32 * q + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the last step's tiles are read
        for (uint i = 0; i < 16; i++) sw[wrow * Q38M_SW + 16 * wh + i] = wv[i];
        threadgroup float *xs = sx + xrow * Q38M_SX + xc;
        xs[0] = x0.x; xs[1] = x0.y; xs[2] = x0.z; xs[3] = x0.w;
        xs[4] = x1.x; xs[5] = x1.y; xs[6] = x1.z; xs[7] = x1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 a[2], b[4];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], sx + (tb + 8 * i) * Q38M_SX + 8 * kk, Q38M_SX);
            for (uint j = 0; j < 4; j++)
                simdgroup_load(b[j], sw + (ob + 8 * j) * Q38M_SW + 8 * kk, Q38M_SW, ulong2(0, 0), true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[4 * i + j], a[i], b[j], acc[4 * i + j]);
        }
    }
    const ushort2 pl = q36_lane_place(lane);
    for (uint i = 0; i < 2; i++) {
        uint row = tb + 8 * i + pl.y;
        if (row >= tl.n) continue;
        device float *yr = y + ulong(tl.row + row) * p.out;
        for (uint j = 0; j < 4; j++) {
            uint o = o0 + ob + 8 * j + pl.x;
            float2 s = reinterpret_cast<thread float2 &>(acc[4 * i + j].thread_elements());
            for (uint c = 0; c < 2; c++) {
                if (o + c >= p.out) continue;
                float v = s[c];
                if (p.act) {
                    float g = yr[o + c], sg2 = g >= 0 ? 1.0f / (1.0f + exp(-g)) : exp(g) / (1.0f + exp(g));
                    v = g * sg2 * v;
                }
                yr[o + c] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The hyper-connections' read of a prompt chunk (qwen38_metal.m q38m_gr_read: q38_gr_read's steps).
struct q38m_gr_args { uint rows, h, c, r; float eps; };

// norm[s][b H ..] = x / rms(x) * (1 + w[b H ..]) for each row s and stream b (q38_rms0): a SIMD group each
kernel void q38m_gr_rms(device const float *hyper [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device float *norm [[buffer(2)]],
                        constant q38m_gr_args &p [[buffer(3)]],
                        uint z [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    if (z >= p.rows * p.c) return;
    uint b = z % p.c;
    device const float *x = hyper + ulong(z) * p.h;
    float ss = 0.f;
    for (uint i = lane; i < p.h; i += 32) ss = fma(x[i], x[i], ss);
    ss = simd_sum(ss);
    float r = 1.f / sqrt(ss / float(p.h) + p.eps);
    device float *o = norm + ulong(z) * p.h;
    device const float *wb = w + ulong(b) * p.h;
    for (uint i = lane; i < p.h; i += 32) o[i] = x[i] * r * (1.f + wb[i]);
}

inline float q38m_sigm(float x) {
    if (x >= 0.f) { float z = exp(-x); return 1.f / (1.f + z); }
    float z = exp(x); return z / (1.f + z);
}

// low = silu(low / c)
kernel void q38m_gr_silu(device float *low [[buffer(0)]],
                         constant q38m_gr_args &p [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.r) return;
    float v = low[i] / float(p.c);
    low[i] = v * q38m_sigm(v);
}

// mixed[s][d] = sum over b of sigmoid(mix[s][b H + d]) * norm[s][b H + d], / c
kernel void q38m_gr_mix(device const float *mix [[buffer(0)]],
                        device const float *norm [[buffer(1)]],
                        device float *mixed [[buffer(2)]],
                        constant q38m_gr_args &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.h) return;
    uint s = i / p.h, d = i % p.h;
    ulong base = ulong(s) * p.c * p.h + d;
    float v = 0.f;
    for (uint b = 0; b < p.c; b++) v += q38m_sigm(mix[base + ulong(b) * p.h]) * norm[base + ulong(b) * p.h];
    mixed[i] = v / float(p.c);
}

// inject = 2 sigmoid(inject / c)
kernel void q38m_gr_inj(device float *inj [[buffer(0)]],
                        constant q38m_gr_args &p [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.c) return;
    inj[i] = 2.f * q38m_sigm(inj[i] / float(p.c));
}

// ---------------------------------------------------------------------------
// Decode on the GPU (qwen38_metal.m q38m_dec_*: a decode step's layers in a few command buffers).

// hyper[s][b H + d] += inj[s][b] * block[s][d] (q38_gr_apply)
kernel void q38m_gr_apply(device float *hyper [[buffer(0)]],
                          device const float *block [[buffer(1)]],
                          device const float *inj [[buffer(2)]],
                          constant q38m_gr_args &p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.c * p.h) return;
    uint d = i % p.h, sb = i / p.h, s = sb / p.c;
    hyper[i] += inj[sb] * block[ulong(s) * p.h + d];
}

// A decode step's routed experts, one matrix of all of them a dispatch: a SIMD group an output row of
// one expert (q36_gqf_part's lanes, 32 a row), its assignments' rows in turn. Tile tg.y: expert ex,
// assignments first .. first + n - 1; assignment a reads row xrow[a] of x (gather) or row a, and
// writes row a of y. act 1: y holds the gate's product and becomes silu(gate) * this product.
struct q38m_vtile { uint ex, first, n, pad; };
struct q38m_vargs { uint in, out, act, gather; };
kernel void q38m_moe_vec(device const q38m_mex *ex [[buffer(0)]],
                         device const int *tab [[buffer(1)]],
                         device const float *x [[buffer(2)]],
                         device float *y [[buffer(3)]],
                         device const q38m_vtile *tiles [[buffer(4)]],
                         constant q38m_vargs &p [[buffer(5)]],
                         device const uint *xrow [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint o = tg.x * 4 + sg;
    const q38m_vtile t = tiles[tg.y];
    const q38m_mex e = ex[t.ex];
    if (o >= p.out) return;
    device const uchar *wr = e.w + ulong(o) * e.rb;
    for (uint r = 0; r < t.n; r++) {
        const uint a = t.first + r, xr = p.gather ? xrow[a] : a;
        float sum = q36_gq_lanes_sum(q36_gqf_part(e.type, wr, x + ulong(xr) * p.in, p.in, lane, 32, tab), 32);
        if (lane == 0) {
            const ulong yi = ulong(a) * p.out + o;
            if (p.act) { float g = y[yi]; y[yi] = g * q38m_sigm(g) * sum; }
            else y[yi] = sum;
        }
    }
}

// block[s] = (acc ? block[s] : 0) + sum over ranks z of gate[s][z] * eo[pos[s][z]] (pos < 0: none),
// then + sigmoid(sgl[s]) * shared[s] (q38_moe_decode_grouped's sum, in its order)
struct q38m_sum_args { uint rows, h, k, shared, acc; };
kernel void q38m_moe_sum(device const float *eo [[buffer(0)]],
                         device const float *shared [[buffer(1)]],
                         device const float *sgl [[buffer(2)]],
                         device float *block [[buffer(3)]],
                         constant int *pos [[buffer(4)]],
                         constant float *gate [[buffer(5)]],
                         constant q38m_sum_args &p [[buffer(6)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.h) return;
    const uint s = i / p.h, d = i % p.h;
    float v = p.acc ? block[i] : 0.f;
    for (uint z = 0; z < p.k; z++) {
        const int q = pos[s * p.k + z];
        if (q >= 0) v += gate[s * p.k + z] * eo[ulong(q) * p.h + d];
    }
    if (p.shared) v += q38m_sigm(sgl[s]) * shared[i];
    block[i] = v;
}

// The router on the GPU (qwen38_metal.m q38m_dec_route, Q38_METAL_ROUTE), one threadgroup for the
// step: for each row s the softmax of its e logits, its k best in the CPU loop's order (the highest,
// ties to the lower id; no finite best: rank z's own id, route_trace.h rt_router_pick), gate = value
// / (norm ? the k values' sum : the whole sum) into idx and gate [rows][k]; then q38_metal_decode's
// grouping of the rows * k assignments by expert, in its order: the distinct experts in order of
// first use, tile j = {expert, first, count} (count 0 past them), pos[p] the slot of assignment p,
// xrow[slot] its row.
struct q38m_route_args { uint rows, e, k, norm; };
#define Q38M_RT_MAXE 512
// a SIMD group a row (rows <= 8, e <= 512: lane l holds ids l, l + 32, ...), no barrier in the top k
kernel void q38m_route(device const float *logits [[buffer(0)]],
                       device int *idx [[buffer(1)]],
                       device float *gate [[buffer(2)]],
                       constant q38m_route_args &p [[buffer(3)]],
                       device q38m_vtile *tiles [[buffer(4)]],
                       device int *pos [[buffer(5)]],
                       device uint *xrow [[buffer(6)]],
                       device uint *disp [[buffer(7)]],   // the experts' indirect grids: {(I+3)/4, nu, 1}, {(H+3)/4, nu, 1}
                       constant uint2 &io [[buffer(8)]],  // I, H
                       uint t [[thread_position_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int pk[64];
    threadgroup int first[64];
    const uint E = p.e, K = p.k, np = p.rows * K, nv = (E + 31) / 32;
    if (sg < p.rows) {
        const uint s = sg;
        device const float *l = logits + ulong(s) * E;
        float v[Q38M_RT_MAXE / 32];
        float mx = -INFINITY;
        for (uint j = 0; j < nv; j++) {
            const uint e = j * 32 + lane;
            v[j] = e < E ? l[e] : -INFINITY;
            mx = max(mx, v[j]);
        }
        mx = simd_max(mx);
        float all = 0.f;
        for (uint j = 0; j < nv; j++) {
            const uint e = j * 32 + lane;
            v[j] = e < E ? exp(v[j] - mx) : -2.f;   // -2: never picked (a taken id too)
            if (e < E) all += v[j];
        }
        all = simd_sum(all);
        // this lane's best (the lowest id on a tie: j increasing, strict >)
        float bv = -1.f;
        int bi = -1;
        for (uint j = 0; j < nv; j++) if (v[j] > bv) { bv = v[j]; bi = int(j * 32 + lane); }
        float top = 0.f, myval = 0.f;
        int myid = 0;
        for (uint z = 0; z < K; z++) {
            const float m = simd_max(bi >= 0 ? bv : -1.f);
            const int cand = bi >= 0 && bv == m ? bi : 0x7fffffff;
            int w = simd_min(cand);
            float wv;
            if (w == 0x7fffffff) {   // no finite best: rank z's own id (rt_router_pick)
                w = z < E ? int(z) : 0;
                const uint ol = uint(w) % 32, oj = uint(w) / 32;
                float x = 0.f;
                for (uint j = 0; j < nv; j++) if (j == oj) x = v[j];
                wv = simd_shuffle(x, ushort(ol));
            } else wv = m;
            top += wv;
            if (lane == z) { myval = wv; myid = w; }
            if (uint(w) % 32 == lane) {   // the owner takes it out and finds its next best
                const uint oj = uint(w) / 32;
                for (uint j = 0; j < nv; j++) if (j == oj) v[j] = -2.f;
                bv = -1.f; bi = -1;
                for (uint j = 0; j < nv; j++) if (v[j] > bv) { bv = v[j]; bi = int(j * 32 + lane); }
            }
        }
        if (lane < K) {
            const float den = p.norm ? top : all;
            idx[s * K + lane] = myid;
            gate[s * K + lane] = myval / den;
            pk[s * K + lane] = myid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the grouping, an assignment a thread: first[q] = its expert's first assignment
    if (t < np) {
        int f = int(t);
        for (uint q = 0; q < t; q++) if (pk[q] == pk[t]) { f = int(q); break; }
        first[t] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < np) {
        const int f = first[t], e = pk[t];
        uint before = 0, rank = 0, cnt = 0, j = 0;   // slots of earlier experts, earlier of its own, its count, its tile
        for (uint q = 0; q < np; q++) {
            if (first[q] < f) before++;
            if (pk[q] == e) { cnt++; if (q < t) rank++; }
            if (q < uint(f) && first[q] == int(q)) j++;
        }
        const uint w = before + rank;
        pos[t] = int(w);
        xrow[w] = t / K;
        if (f == int(t)) tiles[j] = q38m_vtile{uint(e), before, cnt, 0};
        // the empty tiles past the distinct experts: thread t clears tile t when t >= their number
        uint nu = 0;
        for (uint q = 0; q < np; q++) if (first[q] == int(q)) nu++;
        if (t >= nu) tiles[t] = q38m_vtile{0, 0, 0, 0};
        if (t == 0) {
            disp[0] = (io.x + 3) / 4; disp[1] = nu; disp[2] = 1;
            disp[3] = (io.y + 3) / 4; disp[4] = nu; disp[5] = 1;
        }
    }
}

// q38m_dnl_conv with the ring each of the first sn.n rows leaves copied to sn.p[row] (an MTP
// verify's rollback copies, q38_deltanet's snap_conv)
struct q38m_snap { device float *p[4]; uint n, pad[3]; };
kernel void q38m_dnl_conv_snap(device const float *x [[buffer(0)]],
                               device const float *w [[buffer(1)]],
                               device float *ring [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant q38m_dnl_args &p [[buffer(4)]],
                               constant q38m_snap &sn [[buffer(5)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= p.cd) return;
    device float *hist = ring + ulong(c) * (p.ck - 1);
    device const float *wc = w + ulong(c) * p.ck;
    float hv[8];
    for (uint t = 0; t + 1 < p.ck; t++) hv[t] = hist[t];
    for (uint row = 0; row < p.rows; row++) {
        float raw = x[ulong(row) * p.cd + c], v = wc[p.ck - 1] * raw;
        for (uint t = 0; t + 1 < p.ck; t++) v += wc[t] * hv[t];
        y[ulong(row) * p.cd + c] = v * (v >= 0 ? 1.0f / (1.0f + exp(-v)) : exp(v) / (1.0f + exp(v)));
        for (uint t = 0; t + 2 < p.ck; t++) hv[t] = hv[t + 1];
        hv[p.ck - 2] = raw;
        if (row < sn.n)
            for (uint t = 0; t + 1 < p.ck; t++) sn.p[row][ulong(c) * (p.ck - 1) + t] = hv[t];
    }
    for (uint t = 0; t + 1 < p.ck; t++) hist[t] = hv[t];
}

// q38m_dn_rec with the state each of the first sn.n rows leaves copied to sn.p[row] (snap_rec)
kernel void q38m_dn_rec_snap(device const float *qk [[buffer(0)]],
                             device const float *conv [[buffer(1)]],
                             device const float *alpha [[buffer(2)]],
                             device const float *beta [[buffer(3)]],
                             device float *state [[buffer(4)]],
                             device float *out [[buffer(5)]],
                             constant q38m_dn_args &p [[buffer(6)]],
                             constant q38m_snap &sn [[buffer(7)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint c0 = group.x * 16 + sg * 4, h = group.y, nk = p.kd / 32;
    if (h >= p.vh || c0 >= p.vd) return;
    uint kh = p.tiled ? h % p.kh : h / (p.vh / p.kh);
    float S[4][4];
    for (uint i = 0; i < nk; i++)
        for (uint c = 0; c < 4; c++) S[i][c] = state[(ulong(h) * p.kd + lane + 32 * i) * p.vd + c0 + c];
    for (uint row = 0; row < p.rows; row++) {
        device const float *q = qk + (ulong(row) * 2 * p.kh + kh) * p.kd, *kk = q + ulong(p.kh) * p.kd;
        float qv[4], kv[4];
        for (uint i = 0; i < nk; i++) { qv[i] = q[lane + 32 * i]; kv[i] = kk[lane + 32 * i]; }
        float a = alpha[ulong(row) * p.vh + h], b = beta[ulong(row) * p.vh + h];
        device const float *v = conv + ulong(row) * p.cd + p.voff + h * p.vd + c0;
        float y[4];
        for (uint c = 0; c < 4; c++) {
            float u = 0.f;
            for (uint i = 0; i < nk; i++) { S[i][c] *= a; u = fma(kv[i], S[i][c], u); }
            u = simd_sum(u);
            float delta = (v[c] - u) * b, yc = 0.f;
            for (uint i = 0; i < nk; i++) { S[i][c] = fma(kv[i], delta, S[i][c]); yc = fma(qv[i], S[i][c], yc); }
            y[c] = simd_sum(yc);
        }
        if (lane < 4) out[(ulong(row) * p.vh + h) * p.vd + c0 + lane] = y[lane];
        if (row < sn.n)
            for (uint i = 0; i < nk; i++)
                for (uint c = 0; c < 4; c++) sn.p[row][(ulong(h) * p.kd + lane + 32 * i) * p.vd + c0 + c] = S[i][c];
    }
    for (uint i = 0; i < nk; i++)
        for (uint c = 0; c < 4; c++) state[(ulong(h) * p.kd + lane + 32 * i) * p.vd + c0 + c] = S[i][c];
}

// decode's matrix-vector products' arguments (q38m_vec_mr); type 200: int8 rows scaled by sc[o]
struct q38m_vs_args { uint rows, in, out, type, rb, ns; };

// Decode's matrix-vector products over NR rows of x at once (a verify's rows): each lane decodes its
// weights once (q36_gqf_q8_0 / q45_k / q6_k's lanes and steps) and multiplies them by every row, instead
// of decoding them again for each row. lpr lanes a row of weights: 32 (a SIMD group), or 32 ns spread over
// ns SIMD groups for the matrices of few outputs and long rows (their parts summed in threadgroup memory).
template <uint NR>
inline void q38m_mr_q8_0(device const uchar *r, device const float *x, uint in, uint at, uint lpr, thread float *acc) {
    uint il = at % 4, nb = in / 32;
    for (uint b = at / 4; b < nb; b += lpr / 4) {
        device const uchar *blk = r + 34 * ulong(b);
        ushort4 u = ushort4(*(device const packed_ushort4 *)(blk + 2 + 8 * il));
        float4 q0 = float4(float2(as_type<char2>(u.x)), float2(as_type<char2>(u.y)));
        float4 q1 = float4(float2(as_type<char2>(u.z)), float2(as_type<char2>(u.w)));
        float d = float(*(device const half *)blk);
        for (uint s = 0; s < NR; s++) {
            device const float *xp = x + ulong(s) * in + 32 * b + 8 * il;
            acc[s] = fma(d, dot(q0, q36_load4(xp)) + dot(q1, q36_load4(xp + 4)), acc[s]);
        }
    }
}
template <uint NR>
inline void q38m_mr_q45_k(uint t, device const uchar *r, device const float *x, uint in, uint at, uint lpr, thread float *acc) {
    uint it = at % 8, iq = it / 4, ir = it % 4, g = 2 * iq, five = t == Q36_GQ_Q5_K, nb = in / 256;
    for (uint b = at / 8; b < nb; b += lpr / 8) {
        device const uchar *blk = r + (five ? 176 : 144) * ulong(b), *s = blk + 4;
        device const uchar *qs = blk + (five ? 48 : 16) + 32 * iq + 8 * ir;
        uint s0 = s[g], s1 = s[g + 1], s4 = s[g + 4], s5 = s[g + 5], s8 = s[g + 8], s9 = s[g + 9];
        float4 sc = float4(uint4(s0 & 63u, s1 & 63u, (s8 & 15u) | ((s0 >> 2) & 0x30u), (s9 & 15u) | ((s1 >> 2) & 0x30u)));
        float4 mn = float4(uint4(s4 & 63u, s5 & 63u, (s8 >> 4) | ((s4 >> 2) & 0x30u), (s9 >> 4) | ((s5 >> 2) & 0x30u)));
        uint4 l0 = q36_gq_bytes4(qs), l1 = q36_gq_bytes4(qs + 4);
        uint4 h0 = q36_gq_bytes4(qs + 64), h1 = q36_gq_bytes4(qs + 68);
        uint4 v[8] = {l0 & 15u, l1 & 15u, l0 >> 4, l1 >> 4, h0 & 15u, h1 & 15u, h0 >> 4, h1 >> 4};
        if (five) {
            uint4 e0 = q36_gq_bytes4(blk + 16 + 8 * ir), e1 = q36_gq_bytes4(blk + 20 + 8 * ir);
            for (uint k = 0; k < 4; k++) {
                uint gk = g + (k & 1) + 4 * (k >> 1);
                v[2 * k] |= ((e0 >> gk) & 1u) << 4;
                v[2 * k + 1] |= ((e1 >> gk) & 1u) << 4;
            }
        }
        float4 fv[8];
        for (uint k = 0; k < 8; k++) fv[k] = float4(v[k]);
        float d = float(*(device const half *)blk), dm = float(*(device const half *)(blk + 2));
        for (uint s = 0; s < NR; s++) {
            device const float *xp = x + ulong(s) * in + 256 * b + 64 * iq + 8 * ir;
            float4 dq, sx;
            for (uint k = 0; k < 4; k++) {
                device const float *xk = xp + 32 * (k & 1) + 128 * (k >> 1);
                float4 x0 = q36_load4(xk), x1 = q36_load4(xk + 4);
                dq[k] = dot(fv[2 * k], x0) + dot(fv[2 * k + 1], x1);
                sx[k] = dot(x0 + x1, float4(1));
            }
            acc[s] += d * dot(sc, dq) - dm * dot(mn, sx);
        }
    }
}
template <uint NR>
inline void q38m_mr_q6_k(device const uchar *r, device const float *x, uint in, uint at, uint lpr, thread float *acc) {
    uint tid = at % 16, ip = tid / 8, l0 = 4 * (tid % 8), nb = in / 256;
    for (uint b = at / 16; b < nb; b += lpr / 16) {
        device const uchar *blk = r + 210 * ulong(b), *ql = blk + 64 * ip + l0;
        device const char *sc = (device const char *)(blk + 192 + 8 * ip + l0 / 16);
        uint4 a = q36_gq_bytes4(ql), c = q36_gq_bytes4(ql + 32), h = q36_gq_bytes4(blk + 128 + 32 * ip + l0);
        float4 v0 = float4(int4((a & 15u) | ((h & 3u) << 4)) - 32);
        float4 v1 = float4(int4((c & 15u) | (((h >> 2) & 3u) << 4)) - 32);
        float4 v2 = float4(int4((a >> 4) | (((h >> 4) & 3u) << 4)) - 32);
        float4 v3 = float4(int4((c >> 4) | ((h >> 6) << 4)) - 32);
        float4 scf = float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6]));
        float d = float(*(device const half *)(blk + 208));
        for (uint s = 0; s < NR; s++) {
            device const float *xp = x + ulong(s) * in + 256 * b + 128 * ip + l0;
            float4 dq = float4(dot(v0, q36_load4(xp)), dot(v1, q36_load4(xp + 32)), dot(v2, q36_load4(xp + 64)),
                               dot(v3, q36_load4(xp + 96)));
            acc[s] = fma(d, dot(dq, scf), acc[s]);
        }
    }
}
template <uint NR>
inline void q38m_mr_float(uint t, device const uchar *r, device const float *x, uint in, uint at, uint lpr, thread float *acc) {
    for (uint i = 4 * at; i < in; i += 4 * lpr) {
        float4 w;
        if (t == 0) w = q36_load4((device const float *)r + i);
        else if (t == 1) w = float4(*(device const packed_half4 *)((device const half *)r + i));
        else if (t == 30) w = as_type<float4>(uint4(*(device const packed_ushort4 *)((device const ushort *)r + i)) << 16);
        else w = float4(*(device const packed_char4 *)((device const char *)r + i));
        for (uint s = 0; s < NR; s++) acc[s] += dot(w, q36_load4(x + ulong(s) * in + i));
    }
}
template <uint NR>
inline void q38m_mr_rows(uint t, device const uchar *r, device const float *x, uint in, uint at, uint lpr,
                         device const int *tab, thread float *acc) {
    for (uint s = 0; s < NR; s++) acc[s] = 0.f;
    if (t == Q36_GQ_Q8_0) q38m_mr_q8_0<NR>(r, x, in, at, lpr, acc);
    else if (t == Q36_GQ_Q4_K || t == Q36_GQ_Q5_K) q38m_mr_q45_k<NR>(t, r, x, in, at, lpr, acc);
    else if (t == Q36_GQ_Q6_K) q38m_mr_q6_k<NR>(r, x, in, at, lpr, acc);
    else if (t == 0 || t == 1 || t == 30 || t == 200) q38m_mr_float<NR>(t, r, x, in, at, lpr, acc);
    else if (q38_is_iq(t)) {   // a group of 8 decoded once for the NR rows
        const uint bb = q38_iq_bytes(t), ng = in / 8;
        for (uint g = at; g < ng; g += lpr) {
            float o[8];
            q38_iq_group8(t, r + bb * ulong(g >> 5), g & 31, tab, o);
            const float4 w0 = float4(o[0], o[1], o[2], o[3]), w1 = float4(o[4], o[5], o[6], o[7]);
            for (uint s = 0; s < NR; s++) {
                device const float *xp = x + ulong(s) * in + 8 * g;
                acc[s] += dot(w0, q36_load4(xp)) + dot(w1, q36_load4(xp + 4));
            }
        }
    }
    else for (uint s = 0; s < NR; s++) acc[s] = q36_gqf_steps(t, r, x + ulong(s) * in, in / 32, at, lpr, tab);
}
// y[s][o] for s < NR (x and y offset by the caller). ns 1: a SIMD group per output row, 4 a threadgroup;
// ns > 1: a threadgroup of ns SIMD groups per output row.
template <uint NR>
kernel void q38m_vec_mr(device const uchar *w [[buffer(0)]],
                        device const int *tab [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        constant q38m_vs_args &p [[buffer(4)]],
                        device const float *sc [[buffer(5)]],
                        threadgroup float *part [[threadgroup(0)]],
                        uint tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint o = p.ns > 1 ? tg : tg * 4 + sg;
    if (o >= p.out) return;
    float acc[NR];
    if (p.ns > 1) q38m_mr_rows<NR>(p.type, w + ulong(o) * p.rb, x, p.in, tid, 32 * p.ns, tab, acc);
    else q38m_mr_rows<NR>(p.type, w + ulong(o) * p.rb, x, p.in, lane, 32, tab, acc);
    const float k = p.type == 200 ? sc[o] : 1.f;
    if (p.ns == 1) {
        for (uint s = 0; s < NR; s++) {
            float v = simd_sum(acc[s]);
            if (lane == 0) y[ulong(s) * p.out + o] = v * k;
        }
        return;
    }
    for (uint s = 0; s < NR; s++) {
        float v = simd_sum(acc[s]);
        if (lane == 0) part[s * 16 + sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NR) {
        float t = 0.f;
        for (uint j = 0; j < p.ns; j++) t += part[tid * 16 + j];
        y[ulong(tid) * p.out + o] = t * k;
    }
}
template [[host_name("q38m_vec_mr1")]] kernel void q38m_vec_mr<1>(device const uchar *, device const int *, device const float *,
    device float *, constant q38m_vs_args &, device const float *, threadgroup float *, uint, ushort, ushort, ushort);
template [[host_name("q38m_vec_mr2")]] kernel void q38m_vec_mr<2>(device const uchar *, device const int *, device const float *,
    device float *, constant q38m_vs_args &, device const float *, threadgroup float *, uint, ushort, ushort, ushort);
template [[host_name("q38m_vec_mr3")]] kernel void q38m_vec_mr<3>(device const uchar *, device const int *, device const float *,
    device float *, constant q38m_vs_args &, device const float *, threadgroup float *, uint, ushort, ushort, ushort);
template [[host_name("q38m_vec_mr4")]] kernel void q38m_vec_mr<4>(device const uchar *, device const int *, device const float *,
    device float *, constant q38m_vs_args &, device const float *, threadgroup float *, uint, ushort, ushort, ushort);

// Decode's QSA attention, split over the selections (q38m_dec_attn): threadgroup (c, s * kvh + kv) takes
// chunk c (Q38M_ACH selected positions) of row s and the g = qh / kvh query heads that share KV head kv,
// each K and V row read once for the g heads: their scores q . K / sqrt(d), the chunk's max and sum of
// exponentials, and its exponential-weighted sum of V rows. q38m_attn_merge adds the chunks (their
// softmax statistics) and applies the gate, as q38m_attn's single pass computes it.
#define Q38M_ACH 64
struct q38m_adec_args { uint rows, qh, kvh, d, cap, maxsel, nch; };
kernel void q38m_attn_part(device const float *q [[buffer(0)]],
                           device const float *K [[buffer(1)]],
                           device const float *V [[buffer(2)]],
                           device const int *sel [[buffer(3)]],
                           constant int *nsel [[buffer(4)]],
                           device float *po [[buffer(5)]],      // [rows][qh][nch][d]
                           device float *pst [[buffer(6)]],     // [rows][qh][nch][2]: max, sum
                           constant q38m_adec_args &p [[buffer(7)]],
                           threadgroup float *tm [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint c = tg.x, s = tg.y / p.kvh, kv = tg.y % p.kvh, G = p.qh / p.kvh, D = p.d;
    const int ns = nsel[s], j0 = int(c * Q38M_ACH), j1 = min(ns, j0 + Q38M_ACH);
    threadgroup float *qs = tm, *sc = tm + G * D;           // q of the g heads, then scores [g][ACH]
    for (uint i = tid; i < G * D; i += 256) qs[i] = q[(ulong(s) * p.qh + kv * G) * D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const int *sl = sel + ulong(s) * p.maxsel;
    device const float *Kh = K + ulong(kv) * p.cap * D, *Vh = V + ulong(kv) * p.cap * D;
    const float rs = sqrt(float(D));
    for (int j = j0 + int(sg); j < j1; j += 8) {
        device const float *k = Kh + ulong(sl[j]) * D;
        for (uint g = 0; g < G; g++) {
            float a = 0.f;
            for (uint i = lane; i < D; i += 32) a = fma(qs[g * D + i], k[i], a);
            a = simd_sum(a);
            if (lane == 0) sc[g * Q38M_ACH + (j - j0)] = a / rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n = j1 - j0;
    // each head's max and sum over the chunk (SIMD group g % 8 takes head g)
    for (uint g = sg; g < G; g += 8) {
        float mx = -INFINITY;
        for (int j = lane; j < n; j += 32) mx = max(mx, sc[g * Q38M_ACH + j]);
        mx = simd_max(mx);
        float sum = 0.f;
        for (int j = lane; j < n; j += 32) { float e = n > 0 ? exp(sc[g * Q38M_ACH + j] - mx) : 0.f; sc[g * Q38M_ACH + j] = e; sum += e; }
        sum = simd_sum(sum);
        if (lane == 0) {
            device float *st = pst + ((ulong(s) * p.qh + kv * G + g) * p.nch + c) * 2;
            st[0] = n > 0 ? mx : -INFINITY;
            st[1] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < D; d += 256) {
        float acc[16];
        for (uint g = 0; g < G; g++) acc[g] = 0.f;
        for (int j = 0; j < n; j++) {
            float v = Vh[ulong(sl[j0 + j]) * D + d];
            for (uint g = 0; g < G; g++) acc[g] = fma(sc[g * Q38M_ACH + j], v, acc[g]);
        }
        for (uint g = 0; g < G; g++) po[((ulong(s) * p.qh + kv * G + g) * p.nch + c) * D + d] = acc[g];
    }
}

kernel void q38m_attn_merge(device const float *po [[buffer(0)]],
                            device const float *pst [[buffer(1)]],
                            device const float *qraw [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant q38m_adec_args &p [[buffer(4)]],
                            uint z [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint s = z / p.qh, h = z % p.qh, D = p.d;
    device const float *st = pst + ulong(z) * p.nch * 2;
    float M = -INFINITY;
    for (uint c = 0; c < p.nch; c++) M = max(M, st[2 * c]);
    float den = 0.f;
    for (uint c = 0; c < p.nch; c++) if (st[2 * c] > -INFINITY) den += exp(st[2 * c] - M) * st[2 * c + 1];
    device const float *gate = qraw + (ulong(s) * p.qh + h) * 2 * D + D;
    for (uint d = tid; d < D; d += 256) {
        float acc = 0.f;
        for (uint c = 0; c < p.nch; c++)
            if (st[2 * c] > -INFINITY) acc += exp(st[2 * c] - M) * po[(ulong(z) * p.nch + c) * D + d];
        out[ulong(z) * D + d] = acc / den * q38m_sigm(gate[d]);
    }
}

// ---------------------------------------------------------------------------
// QSA on the GPU in a decode step (qwen38_metal.m q38m_dec_qsa, Q38_METAL_QSA): q38_attn_core's work
// between the projections and the attention. Rows (s) at positions pos0 + s. A vector of n floats is
// held by a SIMD group, lane l its elements l, l + 32, ...: the rotation's pairs (i, i + hf, hf a
// multiple of 32) stay in one lane. precise:: everywhere the CPU calls libm.
struct q38m_qsa_args {
    uint rows, qh, kvh, d, iq, id, cap, hf, pos0, r, budget, maxsel, kv16, maxblocks;
    float eps;
};
#define Q38M_QV 16   // the most elements a lane holds: d, id <= 512

// x (n floats, a lane's v[]) RMS-normed by (1 + w) as q38_rms0, then turned by the position pos on its
// first 2 hf elements as q38_rope (base[i] the CPU's powf)
static inline void q38m_norm_rope(thread float *v, uint n, device const float *w, float eps, uint hf,
                                  constant float *base, uint pos, ushort lane) {
    const uint nj = n / 32;
    float ss = 0.f;
    for (uint j = 0; j < nj; j++) ss += v[j] * v[j];
    ss = simd_sum(ss);
    const float r = 1.f / precise::sqrt(ss / float(n) + eps);
    for (uint j = 0; j < nj; j++) v[j] = v[j] * r * (1.f + w[j * 32 + lane]);
    const uint hj = hf / 32;
    for (uint j = 0; j < hj; j++) {
        const uint i = j * 32 + lane;
        const float ang = precise::divide(float(pos), base[i]);
        const float co = precise::cos(ang), si = precise::sin(ang), a = v[j], b = v[j + hj];
        v[j] = a * co - b * si;
        v[j + hj] = b * co + a * si;
    }
}
static inline float q38m_kv16(float x) {
    x = clamp(x, -65504.f, 65504.f);
    return float(half(x));
}

// a SIMD group an item of a row: item < kvh the key and value rows h (written to the caches), then the
// qh query heads (into qn), the iq index query heads (into qidx), and the row's index key (to IK)
kernel void q38m_qsa_prep(device const float *qp [[buffer(0)]],
                          device const float *kp [[buffer(1)]],
                          device const float *vp [[buffer(2)]],
                          device const float *ip [[buffer(3)]],
                          device float *Kc [[buffer(4)]],
                          device float *Vc [[buffer(5)]],
                          device float *IKc [[buffer(6)]],
                          device float *qn [[buffer(7)]],
                          device float *qidx [[buffer(8)]],
                          device const float *wk [[buffer(9)]],
                          device const float *wq [[buffer(10)]],
                          device const float *wi [[buffer(11)]],
                          constant float *base [[buffer(12)]],
                          constant q38m_qsa_args &p [[buffer(13)]],
                          uint g [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint items = p.kvh + p.qh + p.iq + 1, s = g / items, it = g % items, pos = p.pos0 + s;
    if (s >= p.rows) return;
    float v[Q38M_QV];
    if (it < p.kvh) {
        const uint h = it, nj = p.d / 32;
        device const float *k = kp + (ulong(s) * p.kvh + h) * p.d, *vv = vp + (ulong(s) * p.kvh + h) * p.d;
        for (uint j = 0; j < nj; j++) v[j] = k[j * 32 + lane];
        q38m_norm_rope(v, p.d, wk, p.eps, p.hf, base, pos, lane);
        device float *kr = Kc + (ulong(h) * p.cap + pos) * p.d, *vr = Vc + (ulong(h) * p.cap + pos) * p.d;
        for (uint j = 0; j < nj; j++) {
            const uint e = j * 32 + lane;
            const float x = vv[e];
            kr[e] = p.kv16 ? q38m_kv16(v[j]) : v[j];
            vr[e] = p.kv16 ? q38m_kv16(x) : x;
        }
    } else if (it < p.kvh + p.qh) {
        const uint h = it - p.kvh, nj = p.d / 32;
        device const float *q = qp + (ulong(s) * p.qh + h) * 2 * p.d;
        for (uint j = 0; j < nj; j++) v[j] = q[j * 32 + lane];
        q38m_norm_rope(v, p.d, wq, p.eps, p.hf, base, pos, lane);
        device float *o = qn + (ulong(s) * p.qh + h) * p.d;
        for (uint j = 0; j < nj; j++) o[j * 32 + lane] = v[j];
    } else if (it < p.kvh + p.qh + p.iq) {
        const uint h = it - p.kvh - p.qh, nj = p.id / 32;
        device const float *q = ip + (ulong(s) * (p.iq + 1) + h) * p.id;
        for (uint j = 0; j < nj; j++) v[j] = q[j * 32 + lane];
        q38m_norm_rope(v, p.id, wi, p.eps, p.hf, base, pos, lane);
        device float *o = qidx + (ulong(s) * p.iq + h) * p.id;
        for (uint j = 0; j < nj; j++) o[j * 32 + lane] = v[j];
    } else {
        device const float *k = ip + (ulong(s) * (p.iq + 1) + p.iq) * p.id;
        device float *o = IKc + ulong(pos) * p.id;
        for (uint e = lane; e < p.id; e += 32) o[e] = k[e];
    }
}

// a SIMD group a context block b: its r index keys pooled (the mean, in the CPU's order), normed and
// turned at its first row's position, scored against every row that sees it:
// score[s][b] = sum over the index heads of max(q . key, 0), / sqrt(id)
kernel void q38m_qsa_score(device const float *IKc [[buffer(0)]],
                           device const float *qidx [[buffer(1)]],
                           device const float *wk [[buffer(2)]],
                           constant float *base [[buffer(3)]],
                           device float *score [[buffer(4)]],
                           constant q38m_qsa_args &p [[buffer(5)]],
                           uint g [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = g * 4 + sg, nj = p.id / 32;
    if (b >= p.maxblocks) return;
    float v[Q38M_QV];
    for (uint j = 0; j < nj; j++) v[j] = 0.f;
    for (uint r = 0; r < p.r; r++) {
        device const float *raw = IKc + (ulong(b) * p.r + r) * p.id;
        for (uint j = 0; j < nj; j++) v[j] += precise::divide(raw[j * 32 + lane], float(p.r));
    }
    q38m_norm_rope(v, p.id, wk, p.eps, p.hf, base, b * p.r, lane);
    const float rs = precise::sqrt(float(p.id));
    for (uint s = 0; s < p.rows; s++) {
        if (b >= (p.pos0 + s + 1) / p.r) continue;
        float sc = 0.f;
        for (uint h = 0; h < p.iq; h++) {
            device const float *q = qidx + (ulong(s) * p.iq + h) * p.id;
            float a = 0.f;
            for (uint j = 0; j < nj; j++) a += q[j * 32 + lane] * v[j];
            a = simd_sum(a);
            if (a > 0.f) sc += a;
        }
        if (lane == 0) score[ulong(s) * p.maxblocks + b] = precise::divide(sc, rs);
    }
}

// a threadgroup a row: its budget / r best blocks (the highest scores, ties to the lower block, as
// q38_block_desc's sort) by a radix select over the scores' ordered bits, written in block order
// (their r rows each), then the rows past the last whole block. sel [rows][maxsel].
static inline uint q38m_okey(float f) {
    uint u = as_type<uint>(f == 0.f ? 0.f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
kernel void q38m_qsa_select(device const float *score [[buffer(0)]],
                            device int *sel [[buffer(1)]],
                            constant q38m_qsa_args &p [[buffer(2)]],
                            uint s [[threadgroup_position_in_grid]],
                            uint t [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint pre_s, want_s;
    threadgroup uint sgt[32], seq[32];
    const uint pos = p.pos0 + s, visible = pos + 1, nb = visible / p.r, tail = nb * p.r;
    const uint take = min(nb, p.budget / p.r);
    device int *o = sel + ulong(s) * p.maxsel;
    device const float *sc = score + ulong(s) * p.maxblocks;
    if (take == nb) {   // every position
        for (uint i = t; i < visible; i += nt) o[i] = int(i);
        return;
    }
    uint prefix = 0, mask = 0, want = take;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = t; i < 256; i += nt) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = t; b < nb; b += nt) {
            const uint u = q38m_okey(sc[b]);
            if ((u & mask) == prefix) atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint cum = 0, d = 255;
            for (;; d--) {
                const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + c >= want || d == 0) break;
                cum += c;
            }
            pre_s = prefix | (d << shift);
            want_s = want - cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = pre_s;
        want = want_s;
        mask |= 255u << shift;
    }
    // prefix: the take-th key; want: how many of the keys equal to it are taken (the lowest blocks)
    const uint chunk = (nb + nt - 1) / nt, b0 = min(nb, t * chunk), b1 = min(nb, b0 + chunk);
    uint ngt = 0, neq = 0;
    for (uint b = b0; b < b1; b++) {
        const uint u = q38m_okey(sc[b]);
        ngt += u > prefix;
        neq += u == prefix;
    }
    // exclusive prefix sums over the threads, in thread (block) order
    const uint xg = simd_prefix_exclusive_sum(ngt), xe = simd_prefix_exclusive_sum(neq);
    if (lane == 31) { sgt[sg] = xg + ngt; seq[sg] = xe + neq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bg = xg, be = xe;
    for (uint k = 0; k < sg; k++) { bg += sgt[k]; be += seq[k]; }
    for (uint b = b0; b < b1; b++) {
        const uint u = q38m_okey(sc[b]);
        const bool in = u > prefix || (u == prefix && be < want);
        if (in) {
            const uint w = bg + min(be, want);
            for (uint r = 0; r < p.r; r++) o[w * p.r + r] = int(b * p.r + r);
        }
        bg += u > prefix;
        be += u == prefix;
    }
    for (uint i = tail + t; i < visible; i += nt) o[take * p.r + (i - tail)] = int(i);
}

kernel void colibri_keepalive(device float4 *result [[buffer(0)]], constant uint &iterations [[buffer(1)]], uint lane [[thread_position_in_grid]]) {
    float4 value = float4(0.1f + float(lane)*0.001f, 0.2f, 0.3f, 0.4f);
    for (uint i=0; i<iterations; i++) value = fma(value,float4(0.999999f),float4(0.000001f));
    result[lane] = value;
}
