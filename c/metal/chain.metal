// The Vulkan chain's ops on Metal (vk_metal.c): shaders/chain_*.comp in the Metal Shading Language, one kernel a
// shader, the same arithmetic in the same order. A shader's push constants are its argument struct at buffer 15
// (the same fields in the same order as vk_chain.h's), its bindings buffers 0, 1, ...; a workgroup is a
// threadgroup of the same size. Compiled at the first use (qwen36_metal.m, q36_chain_run), IEEE float without
// fast-math shortcuts.
#include <metal_stdlib>
using namespace metal;

// ---- chain_ew.comp: the element-wise steps, one thread an output element -------------------------------------
struct vkc_ew_args {
    int op, n, D, C, flags, e_row;
    int y_off, a_off, b_off, c_off, e_off;
    float fc;
};

static inline float vkc_sig(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float vkc_th(float x) { return 1.0f - 2.0f / (exp(2.0f * x) + 1.0f); }

kernel void vkc_ew(device float *y [[buffer(0)]], device const float *a [[buffer(1)]],
                   device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
                   device const float *e [[buffer(4)]], constant vkc_ew_args &p [[buffer(15)]],
                   uint gid [[thread_position_in_grid]]) {
    int i = int(gid);
    if (i >= p.n) return;
    if (p.op == 0) {
        y[p.y_off + i] = a[p.a_off + i] + b[p.b_off + i];
    } else if (p.op == 1) {
        int r = i / p.D, d = i - r * p.D;
        float t = (p.flags & 1) != 0 ? b[p.b_off + r * p.D + d] : 0.0f;
        if ((p.flags & 2) != 0) {
            float g = (p.flags & 4) != 0 ? vkc_sig(e[p.e_off + r * p.e_row]) : 1.0f;
            t = t + g * c[p.c_off + r * p.D + d];
        }
        y[p.y_off + i] = (p.flags & 8) != 0 ? t : a[p.a_off + i] + t;
    } else if (p.op == 2) {
        float g = a[p.a_off + i];
        y[p.y_off + i] = (g / (1.0f + exp(-g))) * b[p.b_off + i];
    } else if (p.op == 3) {
        float v = a[p.a_off + i] / p.fc;
        y[p.y_off + i] = v * vkc_sig(v);
    } else if (p.op == 4) {
        int r = i / p.D, d = i - r * p.D, W = p.C * p.D;
        float v = 0.0f;
        for (int k = 0; k < p.C; k++) {
            int j = r * W + k * p.D + d;
            v += vkc_sig(a[p.a_off + j]) * b[p.b_off + j];
        }
        y[p.y_off + i] = v / p.fc;
    } else if (p.op == 5) {
        y[p.y_off + i] = 2.0f * vkc_sig(a[p.a_off + i] / p.fc);
    } else if (p.op == 6) {
        int W = p.C * p.D;
        int r = i / W, rem = i - r * W, k = rem / p.D, d = rem - k * p.D;
        y[p.y_off + i] += a[p.a_off + r * p.C + k] * b[p.b_off + r * p.D + d];
    } else if (p.op == 7) {
        y[p.y_off + i] = a[p.a_off + i] * p.fc;
    } else if (p.op == 8) {
        y[p.y_off + i] = a[p.a_off + i] + e[p.e_off + i % p.D] * b[p.b_off + i];
    } else if (p.op == 9) {
        y[p.y_off + i] = a[p.a_off + i] * vkc_sig(b[p.b_off + i]);
    } else if (p.op == 10) {
        int d = i % p.D;
        y[p.y_off + i] = e[p.e_off + d] * a[p.a_off + i] + c[p.c_off + d] * b[p.b_off + i];
    } else if (p.op == 11) {
        float x = a[p.a_off + i];
        if (x > 65504.0f) x = 65504.0f; else if (x < -65504.0f) x = -65504.0f;   // a NaN passes both
        uint u = as_type<uint>(x), s = u & 0x80000000u, m = u & 0x7fffffffu;
        if (m > 0x7f800000u) u = u | 0x400000u;                                 // a NaN stays one
        else if (m >= 0x38800000u) u = s | ((m + 0xfffu + ((m >> 13) & 1u)) & 0xffffe000u);
        else {                                                                  // float16's subnormals: n * 2^-24
            uint ex = m >> 23, mm = (m & 0x7fffffu) | 0x800000u;
            if (ex < 102u) u = s;
            else {
                uint sh = 126u - ex;
                uint n = (mm + (1u << (sh - 1u)) - 1u + ((mm >> sh) & 1u)) >> sh;
                u = s | as_type<uint>(float(n) * 5.9604644775390625e-8f);
            }
        }
        y[p.y_off + i] = as_type<float>(u);
    } else if (p.op == 12) {
        y[p.y_off + i] = a[p.a_off + i] * vkc_sig(b[p.b_off + i / p.D]);
    } else if (p.op == 13) {
        int hr = i / p.D, r = hr / p.C, h = hr - r * p.C;
        y[p.y_off + i] = a[p.a_off + i] * fma(e[p.e_off + h], c[p.c_off + r], e[p.e_off + p.C + h]);
    } else if (p.op == 14) {
        float h = c[p.c_off + i];
        y[p.y_off + i] = (1.0f - vkc_th(a[p.a_off + i])) * h + vkc_th(b[p.b_off + i]) * e[p.e_off + i];
    } else if (p.op == 15) {
        float u = a[p.a_off + i];
        float r = u > 0.0f ? u : 0.0f;
        y[p.y_off + i] = r * r;
    }
}

// ---- chain_norm.comp: RMSNorm, a threadgroup of 256 a segment ----------------------------------------------
// Thread t adds the squares of elements t, t + 256, ... in turn, then the 256 partials pairwise (the tree of
// chain_norm.comp, so its bits); the scaling as there.
struct vkc_norm_args {
    int nseg, D, per_row;
    int x_off, x_row, x_seg;
    int y_off, y_row, y_seg;
    int w_off, w_mod, flags;
    float eps, post;
};

kernel void vkc_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *y [[buffer(2)]], constant vkc_norm_args &p [[buffer(15)]],
                     uint2 wg [[threadgroup_position_in_grid]], uint2 nwg [[threadgroups_per_grid]],
                     uint tid_ [[thread_index_in_threadgroup]]) {
    threadgroup float red[256];
    int g = int(wg.x + wg.y * nwg.x);
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    int tid = int(tid_);
    bool pre = (p.flags & 8) != 0;
    float acc = 0.0f;
    for (int i = tid; i < p.D; i += 256) { float v = pre ? x[xb + i] * w[wb + i] : x[xb + i]; acc += v * v; }
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = (p.flags & 4) != 0 ? 1.0f / sqrt(red[0] + p.eps) : 1.0f / sqrt(red[0] / float(p.D) + p.eps);
    // every element was read for the sum before the barrier: y may be x (in place)
    for (int i = tid; i < p.D; i += 256) {
        float wv = (p.flags & 2) != 0 ? 1.0f : ((p.flags & 1) != 0 ? 1.0f + w[wb + i] : w[wb + i]);
        float xv = x[xb + i];
        y[yb + i] = xv * (pre ? w[wb + i] : wv) * r * p.post;
    }
}

// ---- chain_rope.comp: rotate-half RoPE in place, the host's cosines and sines ---------------------------------
struct vkc_rope_args {
    int nseg, per_row;
    int x_off, x_row, x_seg;
    int half_;
    int cs_off, cs_row;
};

kernel void vkc_rope(device float *x [[buffer(0)]], device const float *cs [[buffer(1)]],
                     constant vkc_rope_args &p [[buffer(15)]], uint gid_ [[thread_position_in_grid]]) {
    int gid = int(gid_);
    if (gid >= p.nseg * p.half_) return;
    int seg = gid / p.half_, j = gid - seg * p.half_;
    int row = seg / p.per_row, hh = seg - row * p.per_row;
    int base = p.x_off + row * p.x_row + hh * p.x_seg;
    int cb = p.cs_off + row * p.cs_row + 2 * j;
    float c = cs[cb], s = cs[cb + 1];
    float a = x[base + j], b = x[base + j + p.half_];
    x[base + j] = a * c - b * s;
    x[base + j + p.half_] = b * c + a * s;
}

// ---- chain_attn.comp: grouped-query attention over the device's KV cache, a threadgroup of 128 a (head, row) -----
// Online softmax over tiles of 128 positions; a selection list (QSA), a window, a ring, position-major rows and a
// sink as there. KV16: K and V float16, two a word (vkc_attn_h).
struct vkc_attn_args {
    int S, H, KVH, hd, pos_base, cap;
    int q_off, q_row, q_seg;
    int g_off, g_row, g_seg, has_gate;
    int o_off, o_row;
    int sel_off, sel_row;
    float scale;
    int k_off, v_off;
    int win, ring, vd, kv_pm, sink, sink_off;
};

template <bool KV16>
static inline float vkc_kv(device const float *f, int i) {
    if (KV16) return float(((device const half *)f)[i]);
    return f[i];
}

template <bool KV16>
static void vkc_attn_body(device const float *q, device const float *kc, device const float *vc, device float *o,
                          device const float *gt, device const int *sel, device const float *snk,
                          constant vkc_attn_args &p, uint2 wg, int tid, threadgroup float *qs, threadgroup float *pe,
                          threadgroup int *pt, threadgroup float *red) {
    int h = int(wg.x), s = int(wg.y);
    int kvh = h / (p.H / p.KVH);
    int qb = p.q_off + s * p.q_row + h * p.q_seg;
    for (int d = tid; d < p.hd; d += 128) qs[d] = q[qb + d];
    int first = p.win > 0 ? max(0, p.pos_base + s - p.win + 1) : 0;
    int n = p.pos_base + s + 1 - first;
    bool list = false;
    int lb = 0;
    if (p.sel_row > 0) {
        lb = p.sel_off + s * p.sel_row;
        int c = sel[lb];
        if (c >= 0) { n = c; list = true; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = p.sink != 0 ? snk[p.sink_off + h] : -3.0e38f, l = p.sink != 0 ? 1.0f : 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    int kbase = kvh * p.cap;
    for (int t0 = 0; t0 < n; t0 += 128) {
        int i = t0 + tid;
        float sv = -3.0e38f;
        if (i < n) {
            int t = list ? sel[lb + 1 + i] : first + i;
            int r = p.ring > 0 ? t % p.ring : t;
            pt[tid] = r;
            int kb = p.k_off + (p.kv_pm != 0 ? r * p.KVH + kvh : kbase + r) * p.hd;
            float a = 0.0f;
            for (int d = 0; d < p.hd; d++) a += qs[d] * vkc_kv<KV16>(kc, kb + d);
            sv = a * p.scale;
        }
        red[tid] = sv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] = max(red[tid], red[tid + off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mn = max(m, red[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e = i < n ? exp(sv - mn) : 0.0f;
        pe[tid] = e;
        red[tid] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float corr = exp(m - mn);
        l = l * corr + red[0];
        acc0 *= corr; acc1 *= corr;
        int cnt = min(128, n - t0);
        int d0 = tid, d1 = tid + 128;
        for (int j = 0; j < cnt; j++) {
            int vb = p.v_off + (p.kv_pm != 0 ? pt[j] * p.KVH + kvh : kbase + pt[j]) * p.vd;
            float w = pe[j];
            if (d0 < p.vd) acc0 += w * vkc_kv<KV16>(vc, vb + d0);
            if (d1 < p.vd) acc1 += w * vkc_kv<KV16>(vc, vb + d1);
        }
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    int ob = p.o_off + s * p.o_row + h * p.vd;
    int gb = p.g_off + s * p.g_row + h * p.g_seg;
    for (int k = 0; k < 2; k++) {
        int d = tid + 128 * k;
        if (d >= p.vd) break;
        float v = (k == 0 ? acc0 : acc1) * inv;
        if (p.has_gate != 0) v *= 1.0f / (1.0f + exp(-gt[gb + d]));
        o[ob + d] = v;
    }
}

#define VKC_ATTN_KERNEL(name, KV16) \
    kernel void name(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]], \
                     device const float *vc [[buffer(2)]], device float *o [[buffer(3)]], \
                     device const float *gt [[buffer(4)]], device const int *sel [[buffer(5)]], \
                     device const float *snk [[buffer(6)]], constant vkc_attn_args &p [[buffer(15)]], \
                     uint2 wg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
        threadgroup float qs[256], pe[128], red[128]; \
        threadgroup int pt[128]; \
        vkc_attn_body<KV16>(q, kc, vc, o, gt, sel, snk, p, wg, int(tid), qs, pe, pt, red); \
    }
VKC_ATTN_KERNEL(vkc_attn, false)
VKC_ATTN_KERNEL(vkc_attn_h, true)

// float32 regions into a float16 cache (vkc_copy_regions_h): region r's n halves, each the float rounded to the
// nearest float16 (ties to even, as the CPU's conversion), one thread a half
struct vkc_reg { uint dst, src, n; };
kernel void vkc_copy_h(device half *dst [[buffer(0)]], device const float *src [[buffer(1)]],
                       device const uint *reg [[buffer(2)]], constant uint &nreg [[buffer(15)]],
                       uint2 at [[thread_position_in_grid]]) {
    if (at.y >= nreg) return;
    uint d = reg[3 * at.y], s = reg[3 * at.y + 1], n = reg[3 * at.y + 2];
    if (at.x >= n) return;
    dst[d + at.x] = half(src[s + at.x]);
}

// ---- chain_dnconv.comp: Gated DeltaNet's causal depthwise convolution, a thread a channel ------------------------
struct vkc_dnconv_args {
    int S, CD, CK;
    int in_off, in_row, out_off, out_row;
    int snap_row, order;
    int w_off, ring_off, snap_off;
};
kernel void vkc_dnconv(device const float *xin [[buffer(0)]], device const float *w [[buffer(1)]],
                       device float *ring [[buffer(2)]], device float *o [[buffer(3)]], device float *snap [[buffer(4)]],
                       constant vkc_dnconv_args &p [[buffer(15)]], uint gid [[thread_position_in_grid]]) {
    int c = int(gid);
    if (c >= p.CD) return;
    int nh = p.CK - 1;
    float hist[8];
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.0f;
    int wb = p.w_off + c * p.CK;
    float wl = w[wb + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        int ib = p.in_off + s * p.in_row;
        float cur = p.order == 2 ? xin[ib + c] * xin[ib + c + 2 * p.CD] : xin[ib + c];
        float acc;
        if (p.order != 1) {
            acc = 0.0f;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
            acc += wl * cur;
        } else {
            acc = wl * cur;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
        }
        o[p.out_off + s * p.out_row + c] = p.order == 2 ? xin[ib + c + p.CD] * acc : acc / (1.0f + exp(-acc));
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        if (s == p.snap_row)
            for (int k = 0; k < 8; k++) if (k < nh) snap[p.snap_off + c * nh + k] = hist[k];
    }
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

// ---- chain_dnrec.comp: Gated DeltaNet's recurrence and gated RMSNorm, a threadgroup of 128 * NSPL a value head -----
struct vkc_dnrec_args {
    int S, VH, KH, VD, Ktot;
    int cv_off, cv_row;
    int b_off, b_row, a_off, a_row;
    int z_off, z_row, y_off, y_row;
    int snap_row, flags;
    float eps, qscale;
    int st_off, snap_off, prm_off;
};
static inline float vkc_softplus(float x) {
    if (x > 20.0f) return x;
    float e = exp(x);
    return e < 1e-4f ? e - 0.5f * e * e : log(1.0f + e);
}
template <int KD, int NSPL>
kernel void vkc_dnrec(device const float *cv [[buffer(0)]], device const float *ab [[buffer(1)]],
                      device const float *z [[buffer(2)]], device float *st [[buffer(3)]],
                      device const float *prm [[buffer(4)]], device float *y [[buffer(5)]], device float *snap [[buffer(6)]],
                      constant vkc_dnrec_args &p [[buffer(15)]], uint wg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]], uint tps [[threads_per_simdgroup]]) {
    constexpr int HK = KD / NSPL;
    const uint nsg = (tpg + tps - 1) / tps;   // the SIMD groups the partials come from
    threadgroup float qn[KD], kn[KD], red[32], red2[32], red3[32];
    int h = int(wg);
    int t = int(tid), v = t / NSPL, hk = t % NSPL;
    bool own = v < p.VD;
    int kh = (p.flags & 4) != 0 ? h % p.KH : h / (p.VH / p.KH);
    float col[HK];
    int k0 = hk * HK;
    int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    for (int j = 0; j < HK; j++) col[j] = own ? st[sb + (k0 + j) * p.VD + v] : 0.0f;
    float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    float nw = own ? prm[p.prm_off + 2 * p.VH + v] : 0.0f;
    for (int s = 0; s < p.S; s++) {
        int cb = p.cv_off + s * p.cv_row;
        float qa = 0.0f, ka = 0.0f;
        for (int k = t; k < KD; k += 128 * NSPL) {
            float qv = cv[cb + kh * KD + k], kv = cv[cb + p.Ktot + kh * KD + k];
            qn[k] = qv; kn[k] = kv;
            qa += qv * qv; ka += kv * kv;
        }
        qa = simd_sum(qa); ka = simd_sum(ka);
        if (simd_is_first()) { red[sgid] = qa; red2[sgid] = ka; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float qt = 0.0f, kt = 0.0f;
        for (uint i = 0u; i < nsg; i++) { qt += red[i]; kt += red2[i]; }
        float qsc = 1.0f / sqrt(qt + 1e-6f) * p.qscale;
        float ksc = 1.0f / sqrt(kt + 1e-6f);
        for (int k = t; k < KD; k += 128 * NSPL) { qn[k] *= qsc; kn[k] *= ksc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        float beta = 1.0f / (1.0f + exp(-bv));
        float decay = exp(((p.flags & 2) != 0 ? alog : -exp(alog)) * vkc_softplus(av + dtb));
        float vin = own ? cv[cb + 2 * p.Ktot + h * p.VD + v] : 0.0f;
        float kvs = 0.0f;
        for (int j = 0; j < HK; j++) { col[j] *= decay; kvs += kn[k0 + j] * col[j]; }
        for (ushort m = 1; m < ushort(NSPL); m <<= 1) kvs += simd_shuffle_xor(kvs, m);
        float delta = (vin - kvs) * beta;
        for (int j = 0; j < HK; j++) col[j] += kn[k0 + j] * delta;
        float o = 0.0f;
        for (int j = 0; j < HK; j++) o += qn[k0 + j] * col[j];
        for (ushort m = 1; m < ushort(NSPL); m <<= 1) o += simd_shuffle_xor(o, m);
        float oo = simd_sum(own && hk == 0 ? o * o : 0.0f);
        if (simd_is_first()) red3[sgid] = oo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ot = 0.0f;
        for (uint i = 0u; i < nsg; i++) ot += red3[i];
        float r = 1.0f / sqrt(ot / float(p.VD) + p.eps);
        if (own) {
            if (hk == 0) {
                float zv = z[p.z_off + s * p.z_row + h * p.VD + v];
                float g = (p.flags & 1) != 0 ? 1.0f / (1.0f + exp(-zv)) : zv / (1.0f + exp(-zv));
                y[p.y_off + s * p.y_row + h * p.VD + v] = o * r * nw * g;
            }
            if (s == p.snap_row)
                for (int j = 0; j < HK; j++) snap[nb + (k0 + j) * p.VD + v] = col[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (own) for (int j = 0; j < HK; j++) st[sb + (k0 + j) * p.VD + v] = col[j];
}
typedef decltype(vkc_dnrec<128, 8>) vkc_dnrec_t;
#define VKC_DNREC(KD, NSPL) template [[host_name("vkc_dnrec_" #KD "_" #NSPL)]] kernel vkc_dnrec_t vkc_dnrec<KD, NSPL>;
VKC_DNREC(128, 8)
VKC_DNREC(128, 4)
VKC_DNREC(128, 2)
VKC_DNREC(64, 4)
VKC_DNREC(64, 2)
VKC_DNREC(256, 8)
VKC_DNREC(256, 4)
VKC_DNREC(32, 8)
VKC_DNREC(32, 4)
VKC_DNREC(32, 2)
VKC_DNREC(16, 8)
VKC_DNREC(16, 4)
VKC_DNREC(16, 2)
VKC_DNREC(8, 8)
VKC_DNREC(8, 4)
VKC_DNREC(8, 2)
VKC_DNREC(4, 4)
VKC_DNREC(4, 2)
VKC_DNREC(128, 1)
VKC_DNREC(64, 1)
VKC_DNREC(32, 1)
VKC_DNREC(16, 1)
VKC_DNREC(8, 1)
VKC_DNREC(4, 1)

// ---- chain_qsa.comp: Qwen3.8's QSA indexer (mode 0 the block keys, 1 the scores, 2 the blocks taken) -----------
struct vkc_qsa_args {
    int mode, ID, R;
    int b0, half_;
    int S, pos_base, budget, IQ;
    int q_off, q_row, nbmax, sel_row;
    float eps;
    int src_off, w_off, pk_off, nb;
};
constant int QSA_WG = 128;
constant int QSA_BINS = 256;
constant int QSA_PASSES = 4;
constant int QSA_BPT = QSA_BINS / QSA_WG;

static uint vkc_scan(uint v, int tid, threadgroup uint *sums) {
    sums[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 1; off < QSA_WG; off <<= 1) {
        uint a = tid >= off ? sums[tid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] += a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sums[tid];
}

kernel void vkc_qsa(device const float *src [[buffer(0)]], device const float *w [[buffer(1)]],
                    device float *pk [[buffer(2)]], device const float *cs [[buffer(3)]], device float *sc [[buffer(4)]],
                    device int *sel [[buffer(5)]], constant vkc_qsa_args &p [[buffer(15)]],
                    uint2 wg [[threadgroup_position_in_grid]], uint tid_ [[thread_index_in_threadgroup]]) {
    threadgroup float pool[256], red[QSA_WG];
    threadgroup atomic_uint hist[QSA_BINS];
    threadgroup uint sums[QSA_WG];
    threadgroup uint picked_digit, picked_to_take;
    int tid = int(tid_);
    if (p.mode == 0) {
        int b = p.b0 + int(wg.x);
        float ss = 0.0f;
        for (int d = tid; d < p.ID; d += QSA_WG) {
            float v = 0.0f;
            for (int r = 0; r < p.R; r++) v += src[p.src_off + (b * p.R + r) * p.ID + d] / float(p.R);
            pool[d] = v;
            ss += v * v;
        }
        red[tid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = QSA_WG / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float rr = 1.0f / sqrt(red[0] / float(p.ID) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int d = tid; d < p.ID; d += QSA_WG) pool[d] = pool[d] * rr * (1.0f + w[p.w_off + d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cb = int(wg.x) * 2 * p.half_;
        for (int d = tid; d < p.ID; d += QSA_WG) {
            float v = pool[d];
            if (d < p.half_) {
                float c = cs[cb + 2 * d], s = cs[cb + 2 * d + 1];
                v = pool[d] * c - pool[d + p.half_] * s;
            } else if (d < 2 * p.half_) {
                int j = d - p.half_;
                float c = cs[cb + 2 * j], s = cs[cb + 2 * j + 1];
                v = pool[d] * c + pool[j] * s;
            }
            pk[p.pk_off + b * p.ID + d] = v;
        }
        return;
    }
    int s = int(wg.x);
    int visible = p.pos_base + s + 1, blocks = visible / p.R;
    int scores_at = s * p.nbmax, list_at = s * p.sel_row, take = min(blocks, p.budget / p.R);
    if (take >= blocks) {
        if (p.mode == 2 && tid == 0) sel[list_at] = -1;
        return;
    }
    if (p.mode == 2) {
        // the score of the last block taken (a radix select a byte at a time from the top), then each block's place
        uint cutoff_bits = 0u, found_mask = 0u, to_take = uint(take);
        for (int pass = 0; pass < QSA_PASSES; pass++) {
            int shift = (QSA_PASSES - 1 - pass) * 8;
            for (int bin = tid; bin < QSA_BINS; bin += QSA_WG) atomic_store_explicit(&hist[bin], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = tid; b < blocks; b += QSA_WG) {
                uint bits = as_type<uint>(sc[scores_at + b]);
                if ((bits & found_mask) == cutoff_bits)
                    atomic_fetch_add_explicit(&hist[(bits >> shift) & uint(QSA_BINS - 1)], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int top_bin = QSA_BINS - 1 - tid * QSA_BPT;
            uint in_bins = 0u;
            for (int i = 0; i < QSA_BPT; i++) in_bins += atomic_load_explicit(&hist[top_bin - i], memory_order_relaxed);
            uint above = vkc_scan(in_bins, tid, sums) - in_bins;
            for (int i = 0; i < QSA_BPT; i++) {
                uint count = atomic_load_explicit(&hist[top_bin - i], memory_order_relaxed);
                if (above < to_take && to_take <= above + count) {
                    picked_digit = uint(top_bin - i);
                    picked_to_take = to_take - above;
                }
                above += count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cutoff_bits |= picked_digit << shift;
            found_mask |= uint(QSA_BINS - 1) << shift;
            to_take = picked_to_take;
        }
        int per = (blocks + QSA_WG - 1) / QSA_WG;
        int fb = tid * per, eb = min(blocks, fb + per);
        uint higher = 0u, ties = 0u;
        for (int b = fb; b < eb; b++) {
            uint bits = as_type<uint>(sc[scores_at + b]);
            higher += bits > cutoff_bits ? 1u : 0u;
            ties += bits == cutoff_bits ? 1u : 0u;
        }
        uint ties_before = vkc_scan(ties, tid, sums) - ties;
        uint ties_taken = to_take > ties_before ? min(ties, to_take - ties_before) : 0u;
        uint slot = vkc_scan(higher + ties_taken, tid, sums) - higher - ties_taken;
        for (int b = fb; b < eb; b++) {
            uint bits = as_type<uint>(sc[scores_at + b]);
            bool tie_taken = bits == cutoff_bits && ties_taken > 0u;
            if (tie_taken) ties_taken--;
            if (bits > cutoff_bits || tie_taken) {
                for (int r = 0; r < p.R; r++) sel[list_at + 1 + int(slot) * p.R + r] = b * p.R + r;
                slot++;
            }
        }
        int tail = visible - blocks * p.R;
        for (int t = tid; t < tail; t += QSA_WG) sel[list_at + 1 + take * p.R + t] = blocks * p.R + t;
        if (tid == 0) sel[list_at] = take * p.R + tail;
        return;
    }
    int b = int(wg.y) * QSA_WG + tid;
    if (b >= blocks) return;
    int qb = p.q_off + s * p.q_row;
    float score = 0.0f;
    for (int h = 0; h < p.IQ; h++) {
        float a = 0.0f;
        for (int d = 0; d < p.ID; d++) a += src[qb + h * p.ID + d] * pk[p.pk_off + b * p.ID + d];
        if (a > 0.0f) score += a;
    }
    sc[scores_at + b] = score / sqrt(float(p.ID));
}

// ---- chain_ple.comp: Qwen3.8's per-layer n-gram embedding (mode 0 the gate, mode 1 the dilated convolution) -------
struct vkc_ple_args {
    int mode, S, C, H, CK, NG;
    int keys_off, hyp_off, val_off;
    int snap_row, snap_off;
    float eps;
    int prm_off, conv_off, ring_off;
};
static void vkc_reduce2(int tid, threadgroup float *r1, threadgroup float *r2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { r1[tid] += r1[tid + off]; r2[tid] += r2[tid + off]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void vkc_ple(device const float *keys [[buffer(0)]], device float *hyp [[buffer(1)]],
                    device const float *val [[buffer(2)]], device const float *prm [[buffer(3)]],
                    device float *gated [[buffer(4)]], device float *normv [[buffer(5)]],
                    device const float *conv [[buffer(6)]], device float *ring [[buffer(7)]],
                    constant vkc_ple_args &p [[buffer(15)]], uint wg [[threadgroup_position_in_grid]],
                    uint tid_ [[thread_index_in_threadgroup]], uint gid [[thread_position_in_grid]]) {
    threadgroup float r1[256], r2[256];
    int W = p.C * p.H;
    int tid = int(tid_);
    if (p.mode == 0) {
        int g = int(wg), s = g / p.C, k = g - s * p.C;
        int kb = p.keys_off + s * W + k * p.H, hb = p.hyp_off + s * W + k * p.H, vb = p.val_off + s * p.H;
        int wk = p.prm_off + k * p.H, wq = p.prm_off + W + k * p.H, wc = p.prm_off + 2 * W + k * p.H;
        float a = 0.0f, b = 0.0f;
        for (int d = tid; d < p.H; d += 256) { float u = keys[kb + d], v = hyp[hb + d]; a += u * u; b += v * v; }
        r1[tid] = a; r2[tid] = b;
        vkc_reduce2(tid, r1, r2);
        float rk = 1.0f / sqrt(r1[0] / float(p.H) + p.eps), rq = 1.0f / sqrt(r2[0] / float(p.H) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dt = 0.0f;
        for (int d = tid; d < p.H; d += 256)
            dt += (keys[kb + d] * rk * (1.0f + prm[wk + d])) * (hyp[hb + d] * rq * (1.0f + prm[wq + d]));
        r1[tid] = dt; r2[tid] = 0.0f;
        vkc_reduce2(tid, r1, r2);
        float dot = r1[0] / sqrt(float(p.H));
        float shaped = sign(dot) * sqrt(max(fabs(dot), 1e-6f));
        float gt = 1.0f / (1.0f + exp(-shaped));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float c3 = 0.0f;
        for (int d = tid; d < p.H; d += 256) {
            float u = gt * val[vb + d];
            gated[s * W + k * p.H + d] = u;
            c3 += u * u;
        }
        r1[tid] = c3; r2[tid] = 0.0f;
        vkc_reduce2(tid, r1, r2);
        float rc = 1.0f / sqrt(r1[0] / float(p.H) + p.eps);
        for (int d = tid; d < p.H; d += 256)
            normv[s * W + k * p.H + d] = gated[s * W + k * p.H + d] * rc * (1.0f + prm[wc + d]);
        return;
    }
    int d = int(gid);
    if (d >= W) return;
    int SL = (p.CK - 1) * p.NG;
    float rg[32];
    for (int t = 0; t < 32; t++) rg[t] = t < SL ? ring[p.ring_off + d * SL + t] : 0.0f;
    int cw = p.conv_off + d * p.CK;
    float wl = conv[cw + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        float nv = normv[s * W + d];
        float a = wl * nv;
        for (int t = 0; t < 31; t++)
            if (t < p.CK - 1) a += conv[cw + t] * rg[t * p.NG < 32 ? t * p.NG : 0];
        hyp[p.hyp_off + s * W + d] += gated[s * W + d] + a * (1.0f / (1.0f + exp(-a)));
        for (int t = 0; t < 31; t++) if (t + 1 < SL) rg[t] = rg[t + 1];
        for (int t = 0; t < 32; t++) if (t == SL - 1) rg[t] = nv;
        if (s == p.snap_row)
            for (int t = 0; t < 32; t++) if (t < SL) ring[p.snap_off + d * SL + t] = rg[t];
    }
    for (int t = 0; t < 32; t++) if (t < SL) ring[p.ring_off + d * SL + t] = rg[t];
}

// ---- the per-row formats of qmatmul.comp: y[s][o] = sum_i x[s][i] * dequant(W[o][i]) (* scale) ------------------
// A SIMD group a row of output, its lanes over the row's inputs. fmt 1 int8 and 2 int4 (two a byte, the low nibble the
// even column, value - 8) times the row's scale; 4 int4 and 13 int8 times a scale a group of gs inputs; 10 f32, 11
// bf16, 14 f16 (no scale), 7 MXFP4 (E2M1 nibbles packed as int4's) and 12 FP8 E4M3 times a scale a group. A row of W
// is rb bytes (the engine's rows, one after the other).
struct vkc_qmv_args { int fmt, S, I, O, rb, gs, x_off, y_off; };
// FP8 E4M3 (qmatmul.comp's e4m3): bias 7, 0x7F / 0xFF NaN, subnormals m * 2^-9
inline float vkc_e4m3(uint b) {
    if ((b & 0x7fu) == 0x7fu) return as_type<float>(0x7fc00000u);
    uint e = (b >> 3) & 0xfu, m = b & 7u;
    float v = e == 0u ? float(m) * 0.001953125f : ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    return (b & 0x80u) != 0u ? -v : v;
}
// MXFP4's E2M1 nibble (qmatmul.comp's mx4): bit 3 the sign, 0 0.5 1 1.5 2 3 4 6
inline float vkc_mx4(uint n) {
    const float v = (n & 7u) < 4u ? float(n & 7u) * 0.5f : (n & 7u) == 4u ? 2.0f : (n & 7u) == 5u ? 3.0f : (n & 7u) == 6u ? 4.0f : 6.0f;
    return (n & 8u) != 0u ? -v : v;
}
kernel void vkc_qmv(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device const float *sc [[buffer(2)]], device float *y [[buffer(3)]],
                    constant vkc_qmv_args &p [[buffer(15)]], uint2 wg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint nsg [[simdgroups_per_threadgroup]]) {
    int o = int(wg.x * nsg + sg), s = int(wg.y);
    if (o >= p.O || s >= p.S) return;
    device const uchar *row = w + ulong(o) * ulong(p.rb);
    device const float *xr = x + p.x_off + ulong(s) * ulong(p.I);
    int ng = p.gs > 0 ? (p.I + p.gs - 1) / p.gs : 1;
    float sum = 0.0f;
    for (int i = int(lane); i < p.I; i += 32) {
        float v;
        if (p.fmt == 1 || p.fmt == 13) v = float(as_type<char>(row[i]));
        else if (p.fmt == 12) v = vkc_e4m3(row[i]);
        else if (p.fmt == 2 || p.fmt == 4) { uchar b = row[i >> 1]; v = float(int((i & 1) ? (b >> 4) : (b & 15)) - 8); }
        else if (p.fmt == 7) { uchar b = row[i >> 1]; v = vkc_mx4((i & 1) ? (b >> 4) : (b & 15)); }
        else if (p.fmt == 10) v = ((device const float *)row)[i];
        else if (p.fmt == 11) v = as_type<float>(uint(((device const ushort *)row)[i]) << 16);
        else v = float(((device const half *)row)[i]);
        if (p.fmt == 4 || p.fmt == 7 || p.fmt == 12 || p.fmt == 13) v *= sc[ulong(o) * ulong(ng) + ulong(i / p.gs)];
        sum += xr[i] * v;
    }
    float tot = simd_sum(sum);
    if (lane == 0) y[p.y_off + ulong(s) * ulong(p.O) + o] = (p.fmt == 1 || p.fmt == 2) ? tot * sc[o] : tot;
}

// ---- chain_sconv.comp: Inkling's depthwise causal short convolution, residual inside, in place, its ring carried
// (mode 0, a thread a channel; with n > 0 the ring after each row s also at ring_off + (s+1)*n), x *= fc (mode 1),
// x /= fc (mode 2) over n floats
struct vkc_sconv_args { int mode, S, C, CK, x_off, x_row, w_off, ring_off, n; float fc; };
kernel void vkc_sconv(device float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *ring [[buffer(2)]],
                      constant vkc_sconv_args &p [[buffer(15)]], uint gid [[thread_position_in_grid]]) {
    int c = int(gid);
    if (p.mode != 0) {
        if (c >= p.n) return;
        float v = x[p.x_off + c];
        x[p.x_off + c] = p.mode == 1 ? v * p.fc : v / p.fc;
        return;
    }
    if (c >= p.C) return;
    int nh = p.CK - 1;
    float hist[8];
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.0f;
    int wb = p.w_off + c * p.CK;
    float wl = w[wb + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        int xi = p.x_off + s * p.x_row + c;
        float cur = x[xi];
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
        acc += wl * cur;
        x[xi] = acc + cur;
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        if (p.n > 0) for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + (s + 1) * p.n + c * nh + k] = hist[k];
    }
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}

// ---- chain_ink2.comp: Inkling-2's attention residuals' mix (mode 0, a threadgroup of 256 a row), the L2 clip of
// segments in place (mode 1, a threadgroup a segment), a global layer's dynamic short convolution in place (mode 2, a
// thread a channel). Its push constants: 13 ints (vk_chain.c's pc), the floats as their bits.
struct vkc_ink2_args { int v[13]; };
kernel void vkc_ink2(device float *xv [[buffer(0)]], device const float *bv [[buffer(1)]],
                     device const float *wv [[buffer(2)]], device float *yv [[buffer(3)]],
                     constant vkc_ink2_args &p [[buffer(15)]], uint wgx [[threadgroup_position_in_grid]],
                     uint tidu [[thread_index_in_threadgroup]], uint gid [[thread_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ns [[simdgroups_per_threadgroup]]) {
    threadgroup float rms[256], pms[64 * 16], pdt[64 * 16], sc[16], rr[16];
    const int mode = p.v[0], tid = int(tidu);
    if (mode == 0) {
        const int S = p.v[1], D = p.v[2], NB = p.v[3], s = int(wgx);
        if (s >= S) return;
        const int xb = p.v[4] + s * p.v[5], bb = p.v[6] + s * p.v[7], W = p.v[8], yb = p.v[9] + s * p.v[10];
        const float eps = as_type<float>(p.v[11]), scale = as_type<float>(p.v[12]);
        float ms[16], dt[16];
        for (int e = 0; e < 16; e++) { ms[e] = 0.0f; dt[e] = 0.0f; }
        for (int d = tid; d < D; d += 256) {
            float q = wv[W + d];
            for (int e = 0; e < 16; e++) {
                if (e > NB) break;
                float x = e < NB ? bv[bb + e * D + d] : xv[xb + d];
                ms[e] += x * x;
                dt[e] += x * q;
            }
        }
        for (int e = 0; e < 16; e++) {
            if (e > NB) break;
            float a = simd_sum(ms[e]), b = simd_sum(dt[e]);
            if (simd_is_first()) { pms[sg * 16 + e] = a; pdt[sg * 16 + e] = b; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid <= NB) {
            float a = 0.0f, b = 0.0f;
            for (int g = 0; g < int(ns); g++) { a += pms[g * 16 + tid]; b += pdt[g * 16 + tid]; }
            float r = 1.0f / sqrt(a / float(D) + eps);
            rr[tid] = r;
            sc[tid] = (b * r) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {   // the CPU's softmax, in order
            float m = sc[0];
            for (int e = 1; e <= NB; e++) if (sc[e] > m) m = sc[e];
            float sum = 0.0f;
            for (int e = 0; e <= NB; e++) { sc[e] = exp(sc[e] - m); sum += sc[e]; }
            for (int e = 0; e <= NB; e++) sc[e] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int d = tid; d < D; d += 256) {
            float a = 0.0f;
            for (int e = 0; e < NB; e++) a += sc[e] * (bv[bb + e * D + d] * rr[e]);
            a += sc[NB] * (xv[xb + d] * rr[NB]);
            yv[yb + d] = a;
        }
        return;
    }
    if (mode == 1) {
        const int NSEG = p.v[1], N = p.v[2], PER = p.v[3], HASW = p.v[6], W = p.v[8], g = int(wgx);
        const float thr = as_type<float>(p.v[11]);
        if (g >= NSEG) return;
        int j = g % PER, base = p.v[4] + (g / PER) * p.v[5] + j * N;
        float ss = 0.0f;
        for (int i = tid; i < N; i += 256) {
            float v = xv[base + i];
            if (HASW != 0) v *= wv[W + j * N + i];
            ss += v * v;
        }
        rms[tid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) rms[tid] += rms[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float f = thr / (sqrt(rms[0]) + 1e-6f);
        for (int i = tid; i < N; i += 256) {
            float v = xv[base + i];
            if (HASW != 0) v *= wv[W + j * N + i];
            xv[base + i] = f < 1.0f ? v * f : v;
        }
        return;
    }
    const int S = p.v[1], C = p.v[2], K = p.v[3], X_OFF = p.v[4], X_ROW = p.v[5], B_OFF = p.v[6], B_ROW = p.v[7];
    const int W_OFF = p.v[8], Y_OFF = p.v[9], HD = p.v[10], SNAP = p.v[12];
    const float FC = as_type<float>(p.v[11]);
    int c = int(gid);
    if (c >= C) return;
    int nh = K - 1, h = c / HD;
    float hist[8];
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? yv[Y_OFF + c * nh + k] : 0.0f;
    for (int s = 0; s < S; s++) {
        int xi = X_OFF + s * X_ROW + c;
        float cur = xv[xi];
        int db = B_OFF + s * B_ROW + h * K;
        float acc = cur * (wv[W_OFF + c] + bv[db]);   // lag 0
        for (int lag = 1; lag < 9; lag++)
            if (lag < K) acc += hist[nh - lag] * (wv[W_OFF + lag * C + c] + bv[db + lag]);
        xv[xi] = (acc + cur) / FC;
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        if (SNAP > 0) for (int k = 0; k < 8; k++) if (k < nh) yv[Y_OFF + (s + 1) * SNAP + c * nh + k] = hist[k];
    }
    for (int k = 0; k < 8; k++) if (k < nh) yv[Y_OFF + c * nh + k] = hist[k];
}

// ---- chain_relattn.comp: Inkling's attention with a relative-position bias bank, a per-row scale tau, a sliding
// window over a ring cache and the step's own rows from kvs; a threadgroup of 128 a (head, row). mode 0 every
// position, online over tiles of 128; mode 1 one tile (WorkGroupID.z) into the partials [m, l, acc[hd]] at binding 3;
// mode 2 the partials (binding 4) joined. KV16: the ring's K and V float16.
struct vkc_relattn_args {
    int S, H, KVH, hd, pos_base, cap, window, ext, d_rel;
    int q_off, q_row, o_off, o_row;
    int k_off, v_off, ks_off, vs_off, kv_row;
    int r_off, r_row, relp_off, tau_off;
    float scale;
    int has_sink, sink_off;
    int s0, mode, nc;
};
template <bool KV16>
kernel void vkc_relattn(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                        device const float *vc [[buffer(2)]], device float *o [[buffer(3)]],
                        device const float *kvs [[buffer(4)]], device const float *r [[buffer(5)]],
                        device const float *relp [[buffer(6)]], device const float *tau [[buffer(7)]],
                        constant vkc_relattn_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                        uint tidu [[thread_index_in_threadgroup]]) {
    threadgroup float qs[256], rs[64], pe[128], red[128];
    threadgroup int pt[128];
    int h = int(wg.x), s = int(wg.y), tid = int(tidu);
    if (p.mode == 2) {   // the chunks combined: the max, then the sums rescaled to it
        int pr = p.hd + 2, base = ((p.s0 + s) * p.H + h) * p.nc * pr;
        float M = p.has_sink != 0 ? tau[p.sink_off + s * p.H + h] : -3.0e38f;
        for (int c = 0; c < p.nc; c++) M = max(M, kvs[base + c * pr]);
        float L = p.has_sink != 0 ? exp(tau[p.sink_off + s * p.H + h] - M) : 0.0f, a0 = 0.0f, a1 = 0.0f;
        int d0 = tid, d1 = tid + 128;
        for (int c = 0; c < p.nc; c++) {
            int b = base + c * pr;
            float w = exp(kvs[b] - M);
            L += w * kvs[b + 1];
            if (d0 < p.hd) a0 += w * kvs[b + 2 + d0];
            if (d1 < p.hd) a1 += w * kvs[b + 2 + d1];
        }
        float inv = L > 0.0f ? 1.0f / L : 0.0f;
        int ob = p.o_off + s * p.o_row + h * p.hd;
        if (d0 < p.hd) o[ob + d0] = a0 * inv;
        if (d1 < p.hd) o[ob + d1] = a1 * inv;
        return;
    }
    int kvh = h / (p.H / p.KVH);
    int qb = p.q_off + s * p.q_row + h * p.hd;
    for (int d = tid; d < p.hd; d += 128) qs[d] = q[qb + d];
    for (int j = tid; j < p.d_rel; j += 128) rs[j] = r[p.r_off + s * p.r_row + h * p.d_rel + j];
    int qpos = p.pos_base + p.s0 + s;
    int t0 = p.window > 0 ? max(0, qpos - p.window + 1) : 0;
    int n = qpos - t0 + 1;
    float ts = tau[p.tau_off + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -3.0e38f, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    if (p.has_sink != 0 && p.mode == 0) { m = tau[p.sink_off + s * p.H + h]; l = 1.0f; }
    int c = int(wg.z);   // mode 1: this threadgroup's chunk, its only tile
    for (int b0 = p.mode == 1 ? 128 * c : 0; b0 < (p.mode == 1 ? min(n, 128 * c + 1) : n); b0 += 128) {
        int i = b0 + tid;
        float sv = -3.0e38f;
        if (i < n) {
            int t = t0 + i;
            pt[tid] = t;
            int kb = t < p.pos_base ? p.k_off + (kvh * p.cap + t % p.cap) * p.hd
                                    : p.ks_off + (t - p.pos_base) * p.kv_row + kvh * p.hd;
            float a = 0.0f;
            if (t < p.pos_base) for (int d = 0; d < p.hd; d++) a += qs[d] * vkc_kv<KV16>(kc, kb + d);
            else                for (int d = 0; d < p.hd; d++) a += qs[d] * kvs[kb + d];
            int dist = qpos - t;
            float bias = 0.0f;
            if (dist < p.ext)
                for (int j = 0; j < p.d_rel; j++) bias += rs[j] * relp[p.relp_off + j * p.ext + dist];
            sv = ts * (a * p.scale + bias);
        }
        red[tid] = sv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] = max(red[tid], red[tid + off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mn = max(m, red[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e = i < n ? exp(sv - mn) : 0.0f;
        pe[tid] = e;
        red[tid] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float corr = exp(m - mn);
        l = l * corr + red[0];
        acc0 *= corr; acc1 *= corr;
        int cnt = min(128, n - b0);
        int d0 = tid, d1 = tid + 128;
        for (int j = 0; j < cnt; j++) {
            int t = pt[j];
            float w = pe[j];
            if (t < p.pos_base) {
                int vb = p.v_off + (kvh * p.cap + t % p.cap) * p.hd;
                if (d0 < p.hd) acc0 += w * vkc_kv<KV16>(vc, vb + d0);
                if (d1 < p.hd) acc1 += w * vkc_kv<KV16>(vc, vb + d1);
            } else {
                int vb = p.vs_off + (t - p.pos_base) * p.kv_row + kvh * p.hd;
                if (d0 < p.hd) acc0 += w * kvs[vb + d0];
                if (d1 < p.hd) acc1 += w * kvs[vb + d1];
            }
        }
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.mode == 1) {   // the chunk's [m, l, acc]: m -inf and l 0 for a chunk past the row's positions
        int pr = p.hd + 2, b = (((p.s0 + s) * p.H + h) * p.nc + c) * pr;
        if (tid == 0) { o[b] = m; o[b + 1] = l; }
        if (tid < p.hd) o[b + 2 + tid] = acc0;
        if (tid + 128 < p.hd) o[b + 2 + tid + 128] = acc1;
        return;
    }
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    int ob = p.o_off + s * p.o_row + h * p.hd;
    if (tid < p.hd) o[ob + tid] = acc0 * inv;
    if (tid + 128 < p.hd) o[ob + tid + 128] = acc1 * inv;
}
typedef decltype(vkc_relattn<false>) vkc_relattn_t;
template [[host_name("vkc_relattn")]] kernel vkc_relattn_t vkc_relattn<false>;
template [[host_name("vkc_relattn_h")]] kernel vkc_relattn_t vkc_relattn<true>;

// ---- chain_relattn_tile.comp: chain_relattn's mode 0 for a prompt chunk's rows, a threadgroup of 256 a KV head
// and a block of rb rows with the G query heads of that KV head, each K and V row of a tile read once for all of
// them, the arithmetic mode 0's in its order (the same bits); SPLIT 1 is mode 1 (a decode step's partials) the same
// way. G 1 to 4, ND 1 (hd <= 128) or 2 (hd <= 256), KV16 the ring in float16: an instance each (vkc_rtile_G_ND_S_H).
struct vkc_rtile_args {
    int S, H, KVH, hd, pos_base, cap, window, ext, d_rel;
    int q_off, q_row, o_off, o_row;
    int k_off, v_off, ks_off, vs_off, kv_row;
    int r_off, r_row, relp_off, tau_off;
    float scale;
    int has_sink, sink_off;
    int s0, rb, jc, nc;
};
static inline int rt_t0(constant vkc_rtile_args &p, int qpos) { return p.window > 0 ? max(0, qpos - p.window + 1) : 0; }
template <bool KV16>
static inline float rt_k(device const float *kc, device const float *kvs, constant vkc_rtile_args &p, int t, int kvh, int d) {
    return t < p.pos_base ? vkc_kv<KV16>(kc, p.k_off + (kvh * p.cap + t % p.cap) * p.hd + d)
                          : kvs[p.ks_off + (t - p.pos_base) * p.kv_row + kvh * p.hd + d];
}
template <bool KV16>
static inline float rt_v(device const float *vc, device const float *kvs, constant vkc_rtile_args &p, int t, int kvh, int d) {
    return t < p.pos_base ? vkc_kv<KV16>(vc, p.v_off + (kvh * p.cap + t % p.cap) * p.hd + d)
                          : kvs[p.vs_off + (t - p.pos_base) * p.kv_row + kvh * p.hd + d];
}
#define RT_BAR threadgroup_barrier(mem_flags::mem_threadgroup)
template <int G, int ND, int SPLIT, bool KV16>
kernel void vkc_rtile(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                      device const float *vc [[buffer(2)]], device float *o [[buffer(3)]],
                      device const float *kvs [[buffer(4)]], device const float *r [[buffer(5)]],
                      device const float *relp [[buffer(6)]], device const float *tau [[buffer(7)]],
                      constant vkc_rtile_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                      uint tidu [[thread_index_in_threadgroup]]) {
    constexpr int PM = 24, RBM = PM / G, NA = (RBM + 7) / 8, NB = (RBM + 1) / 2, DC = 16, KVN = 4096, NU = PM / 2;
    threadgroup float kv[KVN], qsh[PM * DC], sc[PM * 128], sm[PM], sl[PM], sn[PM], scr[PM];
    const int tid = int(tidu), kvh = int(wg.x);
    if (SPLIT != 0) {
        int c = int(wg.z);
        int rb = p.rb, sb = int(wg.y) * rb, nrows = min(rb, p.S - sb), P = nrows * G;
        int qb0 = p.pos_base + p.s0 + sb, qlast = qb0 + nrows - 1;
        int tb0 = rt_t0(p, qb0);
        int span = 128 + rt_t0(p, qlast) - tb0;
        int tb = tb0 + 128 * c, tend = min(tb + span, qlast + 1);
        int i = tid & 127, hp = tid >> 7;
        float sa[NU];
        for (int u = 0; u < NU; u++) sa[u] = 0.0f;
        for (int dc = 0; dc < p.hd; dc += DC) {
            RT_BAR;
            for (int idx = tid; idx < span * DC; idx += 256) {
                int uu = idx / DC, dd = idx - uu * DC, t = tb + uu, d = dc + dd;
                kv[uu * (DC + 1) + dd] = t < tend && d < p.hd ? rt_k<KV16>(kc, kvs, p, t, kvh, d) : 0.0f;
            }
            for (int idx = tid; idx < P * DC; idx += 256) {
                int pp = idx / DC, dd = idx - pp * DC, d = dc + dd;
                qsh[pp * DC + dd] = d < p.hd ? q[p.q_off + (sb + pp / G) * p.q_row + (kvh * G + pp % G) * p.hd + d] : 0.0f;
            }
            RT_BAR;
            int dn = min(DC, p.hd - dc);
            for (int u = 0; u < NU; u++) {
                int pp = hp + 2 * u;
                if (pp >= P) continue;
                int ko = (rt_t0(p, qb0 + pp / G) - tb0 + i) * (DC + 1);
                for (int dd = 0; dd < dn; dd++) sa[u] += qsh[pp * DC + dd] * kv[ko + dd];
            }
        }
        RT_BAR;
        float sv[NU];
        for (int u = 0; u < NU; u++) {
            int pp = hp + 2 * u;
            sv[u] = -3.0e38f;
            if (pp >= P) continue;
            int rr = pp / G, s = sb + rr, h = kvh * G + pp % G, qpos = qb0 + rr, t0 = rt_t0(p, qpos);
            int ii = 128 * c + i;
            if (ii < qpos - t0 + 1) {
                int dist = qpos - (t0 + ii);
                float bias = 0.0f;
                if (dist < p.ext)
                    for (int jj = 0; jj < p.d_rel; jj++)
                        bias += r[p.r_off + s * p.r_row + h * p.d_rel + jj] * relp[p.relp_off + jj * p.ext + dist];
                sv[u] = tau[p.tau_off + s] * (sa[u] * p.scale + bias);
            }
            kv[pp * 128 + i] = sv[u];
        }
        for (int off = 64; off > 0; off >>= 1) {   // the tile's maximum, mode 1's tree
            RT_BAR;
            for (int u = 0; u < NU; u++) {
                int pp = hp + 2 * u;
                if (pp < P && i < off) kv[pp * 128 + i] = max(kv[pp * 128 + i], kv[pp * 128 + i + off]);
            }
        }
        RT_BAR;
        float mn[NU];
        for (int u = 0; u < NU; u++) {
            int pp = hp + 2 * u;
            mn[u] = pp < P ? max(-3.0e38f, kv[pp * 128]) : 0.0f;
        }
        RT_BAR;
        for (int u = 0; u < NU; u++) {
            int pp = hp + 2 * u;
            if (pp >= P) continue;
            int qpos = qb0 + pp / G;
            float e = 128 * c + i < qpos - rt_t0(p, qpos) + 1 ? exp(sv[u] - mn[u]) : 0.0f;
            sc[pp * 128 + i] = e;
            kv[pp * 128 + i] = e;
        }
        for (int off = 64; off > 0; off >>= 1) {   // its sum, mode 1's tree
            RT_BAR;
            for (int u = 0; u < NU; u++) {
                int pp = hp + 2 * u;
                if (pp < P && i < off) kv[pp * 128 + i] += kv[pp * 128 + i + off];
            }
        }
        RT_BAR;
        if (i == 0)
            for (int u = 0; u < NU; u++) {
                int pp = hp + 2 * u;
                if (pp >= P) continue;
                int b = (((p.s0 + sb + pp / G) * p.H + kvh * G + pp % G) * p.nc + c) * (p.hd + 2);
                o[b] = mn[u];
                o[b + 1] = kv[pp * 128];
            }
        float oacc[NU * ND];
        for (int u = 0; u < NU * ND; u++) oacc[u] = 0.0f;
        int w = p.jc + rb - 1, dg = tid & 127;
        for (int j0 = 0; j0 < 128; j0 += p.jc) {
            RT_BAR;
            for (int idx = tid; idx < w * p.hd; idx += 256) {
                int uu = idx / p.hd, d = idx - uu * p.hd, t = tb + j0 + uu;
                kv[idx] = t < tend ? rt_v<KV16>(vc, kvs, p, t, kvh, d) : 0.0f;
            }
            RT_BAR;
            for (int u = 0; u < NU; u++) {
                int pp = hp + 2 * u;
                if (pp >= P) continue;
                int qpos = qb0 + pp / G, vo = rt_t0(p, qpos) - tb0;
                int cnt = min(128, qpos - rt_t0(p, qpos) + 1 - 128 * c) - j0;
                for (int uu = 0; uu < min(p.jc, cnt); uu++) {
                    float wt = sc[pp * 128 + j0 + uu];
                    for (int e = 0; e < ND; e++) {
                        int d = dg + 128 * e;
                        if (d < p.hd) oacc[u * ND + e] += wt * kv[(vo + uu) * p.hd + d];
                    }
                }
            }
        }
        for (int u = 0; u < NU; u++) {
            int pp = hp + 2 * u;
            if (pp >= P) continue;
            int b = (((p.s0 + sb + pp / G) * p.H + kvh * G + pp % G) * p.nc + c) * (p.hd + 2);
            for (int e = 0; e < ND; e++) {
                int d = dg + 128 * e;
                if (d < p.hd) o[b + 2 + d] = oacc[u * ND + e];
            }
        }
        return;
    }
    int rb = p.rb, sb = int(wg.y) * rb, nrows = min(rb, p.S - sb);
    int qb0 = p.pos_base + p.s0 + sb, qlast = qb0 + nrows - 1;   // the block's first and last rows' positions
    int tb0 = rt_t0(p, qb0);
    int span = 128 + rt_t0(p, qlast) - tb0;
    int KT = (qlast - rt_t0(p, qlast) + 1 + 127) / 128;          // the last row's tiles: the most of the block's
    if (tid < rb * G) {
        int rr = tid / G, h = kvh * G + tid % G;
        bool on = rr < nrows && p.has_sink != 0;
        sm[tid] = on ? tau[p.sink_off + (sb + rr) * p.H + h] : -3.0e38f;
        sl[tid] = on ? 1.0f : 0.0f;
    }
    int rg = tid >> 5, j = tid & 31, ph = tid >> 7, dg = tid & 127;
    float oacc[NB * G * ND];
    for (int i = 0; i < NB * G * ND; i++) oacc[i] = 0.0f;
    for (int k = 0; k < KT; k++) {
        int tb = tb0 + 128 * k, tend = min(tb + span, qlast + 1);   // this step's positions [tb, tend)
        float sa[NA * G * 4];
        for (int i = 0; i < NA * G * 4; i++) sa[i] = 0.0f;
        for (int dc = 0; dc < p.hd; dc += DC) {
            RT_BAR;
            for (int idx = tid; idx < span * DC; idx += 256) {
                int u = idx / DC, dd = idx - u * DC, t = tb + u, d = dc + dd;
                kv[u * (DC + 1) + dd] = t < tend && d < p.hd ? rt_k<KV16>(kc, kvs, p, t, kvh, d) : 0.0f;
            }
            for (int idx = tid; idx < rb * G * DC; idx += 256) {
                int pp = idx / DC, dd = idx - pp * DC, rr = pp / G, d = dc + dd;
                qsh[pp * DC + dd] = rr < nrows && d < p.hd ? q[p.q_off + (sb + rr) * p.q_row + (kvh * G + pp % G) * p.hd + d] : 0.0f;
            }
            RT_BAR;
            int dn = min(DC, p.hd - dc);
            for (int a = 0; a < NA; a++) {
                int rr = rg + 8 * a;
                if (rr >= nrows) continue;
                int ko = (rt_t0(p, qb0 + rr) - tb0 + j) * (DC + 1);
                for (int dd = 0; dd < dn; dd++) {
                    float k0 = kv[ko + dd], k1 = kv[ko + 32 * (DC + 1) + dd];
                    float k2 = kv[ko + 64 * (DC + 1) + dd], k3 = kv[ko + 96 * (DC + 1) + dd];
                    for (int hh = 0; hh < G; hh++) {
                        float qv = qsh[(rr * G + hh) * DC + dd];
                        int b = (a * G + hh) * 4;
                        sa[b] += qv * k0; sa[b + 1] += qv * k1; sa[b + 2] += qv * k2; sa[b + 3] += qv * k3;
                    }
                }
            }
        }
        // the scores, each thread's maximum of its 4 lanes a pair into kv (its K rows read: the barrier first)
        float sv[NA * G * 4];
        RT_BAR;
        for (int a = 0; a < NA; a++) {
            int rr = rg + 8 * a, s = sb + rr, qpos = qb0 + rr;
            int t0 = rt_t0(p, qpos), n = qpos - t0 + 1;
            bool live = rr < nrows && 128 * k < n;
            float ts = live ? tau[p.tau_off + s] : 0.0f;
            for (int hh = 0; hh < G; hh++) {
                int b = (a * G + hh) * 4, h = kvh * G + hh;
                float mx = -3.0e38f;
                for (int li = 0; li < 4; li++) {
                    int i = 128 * k + j + 32 * li;
                    float v = -3.0e38f;
                    if (live && i < n) {
                        int dist = qpos - (t0 + i);
                        float bias = 0.0f;
                        if (dist < p.ext)
                            for (int jj = 0; jj < p.d_rel; jj++)
                                bias += r[p.r_off + s * p.r_row + h * p.d_rel + jj] * relp[p.relp_off + jj * p.ext + dist];
                        v = ts * (sa[b + li] * p.scale + bias);
                    }
                    sv[b + li] = v;
                    mx = max(mx, v);
                }
                if (rr < rb) kv[(rr * G + hh) * 32 + j] = mx;
            }
        }
        RT_BAR;
        if (tid < rb * G) {   // the tile's maximum, the new running max and the correction
            int rr = tid / G, qpos = qb0 + rr;
            if (rr < nrows && 128 * k < qpos - rt_t0(p, qpos) + 1) {
                float mx = -3.0e38f;
                for (int i = 0; i < 32; i++) mx = max(mx, kv[tid * 32 + i]);
                float mn = max(sm[tid], mx);
                sn[tid] = mn;
                scr[tid] = exp(sm[tid] - mn);
            }
        }
        RT_BAR;
        // the exponentials into sc, their sum's first two levels of mode 0's tree in each thread, into kv
        for (int a = 0; a < NA; a++) {
            int rr = rg + 8 * a, qpos = qb0 + rr;
            if (rr >= nrows) continue;
            bool live = 128 * k < qpos - rt_t0(p, qpos) + 1;
            for (int hh = 0; hh < G; hh++) {
                int b = (a * G + hh) * 4, pp = rr * G + hh;
                float mn = live ? sn[pp] : 0.0f, e[4];
                for (int li = 0; li < 4; li++) {
                    int i = 128 * k + j + 32 * li;
                    e[li] = live && i < qpos - rt_t0(p, qpos) + 1 ? exp(sv[b + li] - mn) : 0.0f;
                    sc[pp * 128 + j + 32 * li] = e[li];
                }
                kv[pp * 32 + j] = (e[0] + e[2]) + (e[1] + e[3]);
            }
        }
        RT_BAR;
        if (tid < rb * G) {   // the tree's last five levels: lanes i and i + 16, ..., i and i + 1
            int rr = tid / G, qpos = qb0 + rr;
            if (rr < nrows && 128 * k < qpos - rt_t0(p, qpos) + 1) {
                float v[16];
                for (int i = 0; i < 16; i++) v[i] = kv[tid * 32 + i] + kv[tid * 32 + i + 16];
                for (int i = 0; i < 8; i++) v[i] = v[i] + v[i + 8];
                for (int i = 0; i < 4; i++) v[i] = v[i] + v[i + 4];
                for (int i = 0; i < 2; i++) v[i] = v[i] + v[i + 2];
                v[0] = v[0] + v[1];
                sl[tid] = sl[tid] * scr[tid] + v[0];
                sm[tid] = sn[tid];
            }
        }
        RT_BAR;
        // the weighted V: each row's sum rescaled, then its tile's positions in order, jc V rows a pass
        for (int b = 0; b < NB; b++) {
            int rr = ph + 2 * b, qpos = qb0 + rr;
            if (rr >= nrows || 128 * k >= qpos - rt_t0(p, qpos) + 1) continue;
            for (int hh = 0; hh < G; hh++) {
                float c = scr[rr * G + hh];
                for (int e = 0; e < ND; e++) oacc[(b * G + hh) * ND + e] *= c;
            }
        }
        int w = p.jc + rb - 1;
        for (int j0 = 0; j0 < 128; j0 += p.jc) {
            RT_BAR;
            for (int idx = tid; idx < w * p.hd; idx += 256) {
                int u = idx / p.hd, d = idx - u * p.hd, t = tb + j0 + u;
                kv[idx] = t < tend ? rt_v<KV16>(vc, kvs, p, t, kvh, d) : 0.0f;
            }
            RT_BAR;
            for (int b = 0; b < NB; b++) {
                int rr = ph + 2 * b, qpos = qb0 + rr;
                if (rr >= nrows) continue;
                int cnt = min(128, qpos - rt_t0(p, qpos) + 1 - 128 * k) - j0;   // this pass's positions of the row's tile
                int vo = rt_t0(p, qpos) - tb0;
                for (int u = 0; u < min(p.jc, cnt); u++) {
                    for (int e = 0; e < ND; e++) {
                        int d = dg + 128 * e;
                        if (d >= p.hd) continue;
                        float vv = kv[(vo + u) * p.hd + d];
                        for (int hh = 0; hh < G; hh++)
                            oacc[(b * G + hh) * ND + e] += sc[(rr * G + hh) * 128 + j0 + u] * vv;
                    }
                }
            }
        }
    }
    RT_BAR;
    for (int b = 0; b < NB; b++) {
        int rr = ph + 2 * b;
        if (rr >= nrows) continue;
        for (int hh = 0; hh < G; hh++) {
            float l = sl[rr * G + hh], inv = l > 0.0f ? 1.0f / l : 0.0f;
            int ob = p.o_off + (sb + rr) * p.o_row + (kvh * G + hh) * p.hd;
            for (int e = 0; e < ND; e++) {
                int d = dg + 128 * e;
                if (d < p.hd) o[ob + d] = oacc[(b * G + hh) * ND + e] * inv;
            }
        }
    }
}
typedef decltype(vkc_rtile<1, 1, 0, false>) vkc_rtile_t;
#define RT_INST(G, ND, SP, H, HB) template [[host_name("vkc_rtile_" #G "_" #ND "_" #SP "_" #H)]] kernel vkc_rtile_t vkc_rtile<G, ND, SP, HB>;
#define RT_INST_H(G, ND, SP) RT_INST(G, ND, SP, 0, false) RT_INST(G, ND, SP, 1, true)
#define RT_INST_S(G, ND) RT_INST_H(G, ND, 0) RT_INST_H(G, ND, 1)
#define RT_INST_N(G) RT_INST_S(G, 1) RT_INST_S(G, 2)
RT_INST_N(1)
RT_INST_N(2)
RT_INST_N(3)
RT_INST_N(4)

// ---- expert_act.comp: a routed expert's gated activation, element by element, for the tier's expert batch
// (vk_metal_tier.c): hid[i] = act(gate[i], up[i]) for i < n, in place of gate. 0 SwiGLU silu(g) * u (the gate clamped
// from above and up to [-limit, limit] when limit > 0), 1 SiTU-GLU a*tanh(g/a)*sigmoid(g) * b*tanh(u/b), 2 DeepSeek
// V4's: gate and up rounded to bf16, the same clamps, g * sigmoid(g) * u (its rows are then weighed and requantized by
// vkc_xb_v4q before down).
/* The host rows are indexed by rank. The device rows were packed by expert.
 * Use the same order and fused multiply-add as the host's final reduction. */
struct vkc_xb_mix_args { int d, k, row[32]; float w[32]; };
kernel void vkc_xb_mix(device float *out [[buffer(0)]], device const float *gpu [[buffer(1)]],
                       device const float *cpu [[buffer(2)]], constant vkc_xb_mix_args &p [[buffer(15)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= uint(p.d)) return;
    float sum = 0;
    for (int j = 0; j < p.k; j++) {
        int r = p.row[j];
        float y = r < 0 ? cpu[j * p.d + i] : gpu[r * p.d + i];
        sum = fma(p.w[j], y, sum);
    }
    out[i] = sum;
}
struct vkc_xb_act_args { int n, act; float limit, a, b; };
static inline float xb_situ_tanh(float x) { return fabs(x) < 0.000244140625f ? x : tanh(x); }
static inline float xb_bf16r(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
kernel void vkc_xb_act(device float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                       constant vkc_xb_act_args &p [[buffer(15)]], uint gid [[thread_position_in_grid]]) {
    int i = int(gid);
    if (i >= p.n) return;
    float gt = gate[i], ut = up[i], h;
    if (p.act == 1) {
        h = p.a * xb_situ_tanh(gt / p.a) * (1.0f / (1.0f + exp(-gt))) * (p.b * xb_situ_tanh(ut / p.b));
    } else if (p.act == 2) {
        float g = xb_bf16r(gt), u = xb_bf16r(ut);
        if (p.limit > 0.0f) { g = min(g, p.limit); u = max(-p.limit, min(u, p.limit)); }
        float sg = g >= 0.0f ? 1.0f / (1.0f + exp(-g)) : exp(g) / (1.0f + exp(g));
        h = g * sg * u;
    } else {
        if (p.limit > 0.0f) {
            if (gt > p.limit) gt = p.limit;
            if (ut > p.limit) ut = p.limit;
            if (ut < -p.limit) ut = -p.limit;
        }
        h = (gt / (1.0f + exp(-gt))) * ut;
    }
    gate[i] = h;
}

// ---- chain_mla.comp: multi-head latent attention's core over the latent and rope caches (mode 0), RoPE from a host
// table over segments (mode 1), LayerNorm over segments (mode 2); the push constants' 32 words as the shader reads
// them (vk_chain.h's VkcMlaCore and VkcMlaRow). LAT16: both caches float16 (offsets in halves). The same arithmetic in
// the same order: the core's online softmax over tiles of 64 positions, a simdgroup a position, the tree reductions.
struct vkc_mla_args { int v[32]; };
template <bool LAT16>
static inline float vkc_mla_lf(device const float *f, int i) {
    if (LAT16) return float(((device const half *)f)[i]);
    return f[i];
}
template <bool LAT16>
kernel void vkc_mla(device const float *qa [[buffer(0)]], device const float *qrb [[buffer(1)]],
                    device const float *lc [[buffer(2)]], device const float *rc [[buffer(3)]],
                    device const int *sel [[buffer(4)]], device float *ob [[buffer(5)]],
                    constant vkc_mla_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                    uint3 nwg [[threadgroups_per_grid]], uint tidu [[thread_index_in_threadgroup]],
                    uint laneu [[thread_index_in_simdgroup]], uint sgu [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[1024], qrs[128], sc[64], red[256];
    threadgroup int tp[64];
    const int tid = int(tidu), lane = int(laneu), sg = int(sgu), nsg = 8, sgs = 32;
    if (p.v[0] == 0) {
        const int S_ = p.v[1], K_ = p.v[3], R_ = p.v[4], POS_BASE = p.v[5], KV_START = p.v[6];
        const int h = int(wg.x), s = int(wg.y);
        (void)S_;
        int qb = p.v[7] + s * p.v[8] + h * p.v[9], rb = p.v[10] + s * p.v[11] + h * p.v[12];
        const int LAT_OFF = p.v[13], LAT_ROW = p.v[14], ROPE_OFF = p.v[15], ROPE_ROW = p.v[16];
        const int SEL_OFF = p.v[17], SEL_ROW = p.v[18];
        const float SCALE = as_type<float>(p.v[22]);
        for (int i = tid; i < K_; i += 256) qs[i] = qa[qb + i];
        for (int i = tid; i < R_; i += 256) qrs[i] = qrb[rb + i];
        int n = POS_BASE + s + 1 - KV_START;
        bool list = false;
        int lb = 0;
        if (SEL_ROW > 0) {
            lb = SEL_OFF + s * SEL_ROW;
            int c = sel[lb];
            if (c >= 0) { n = c; list = true; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = -3.0e38f, l = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int t0 = 0; t0 < n; t0 += 64) {
            int cnt = min(64, n - t0);
            if (tid < 64) {
                int t = -1;
                if (tid < cnt) t = list ? sel[lb + 1 + t0 + tid] : KV_START + t0 + tid;
                tp[tid] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = sg; j < cnt; j += nsg) {
                int t = tp[j];
                float a = 0.0f;
                if (t >= 0) {
                    int lo = LAT_OFF + t * LAT_ROW, ro = ROPE_OFF + t * ROPE_ROW;
                    for (int i = lane; i < K_; i += sgs) a += qs[i] * vkc_mla_lf<LAT16>(lc, lo + i);
                    for (int i = lane; i < R_; i += sgs) a += qrs[i] * vkc_mla_lf<LAT16>(rc, ro + i);
                }
                float tot = simd_sum(a);
                if (lane == 0) sc[j] = t >= 0 ? tot * SCALE : -3.0e38f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            red[tid] = tid < cnt ? sc[tid] : -3.0e38f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) red[tid] = max(red[tid], red[tid + off]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float mt = red[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mt > -1.0e38f) {
                float mn = max(m, mt);
                float corr = m > -1.0e38f ? exp(m - mn) : 0.0f;
                if (tid < 64) sc[tid] = tid < cnt && tp[tid] >= 0 ? exp(sc[tid] - mn) : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                red[tid] = tid < 64 ? sc[tid] : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int off = 128; off > 0; off >>= 1) {
                    if (tid < off) red[tid] += red[tid + off];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                l = l * corr + red[0];
                for (int k = 0; k < 4; k++) {
                    int i = tid + 256 * k;
                    if (i >= K_) break;
                    float a = acc[k] * corr;
                    for (int j = 0; j < cnt; j++) {
                        int t = tp[j];
                        if (t >= 0) a += sc[j] * vkc_mla_lf<LAT16>(lc, LAT_OFF + t * LAT_ROW + i);
                    }
                    acc[k] = a;
                }
                m = mn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        int ob0 = p.v[19] + s * p.v[20] + h * p.v[21];
        for (int k = 0; k < 4; k++) {
            int i = tid + 256 * k;
            if (i >= K_) break;
            ob[ob0 + i] = acc[k] * inv;
        }
        return;
    }
    const int NSEG = p.v[1], PER_ROW = p.v[2], RD = p.v[3], SEG_LEN = p.v[4], STYLE = p.v[5];
    int g = int(wg.x + wg.y * nwg.x);
    if (g >= NSEG) return;
    int row = g / PER_ROW, j = g - row * PER_ROW;
    int xb = p.v[6] + row * p.v[7] + j * p.v[8], yb = p.v[9] + row * p.v[10] + j * p.v[11];
    if (p.v[0] == 1) {
        int half_ = RD / 2;
        for (int i = tid; i < RD; i += 256) red[i] = qa[xb + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cb = p.v[12] + row * p.v[13];
        for (int i = tid; i < half_; i += 256) {
            float c = qrb[cb + 2 * i], sn = qrb[cb + 2 * i + 1];
            float a = STYLE == 1 ? red[2 * i] : red[i], b = STYLE == 1 ? red[2 * i + 1] : red[i + half_];
            ob[yb + i] = a * c - b * sn;
            ob[yb + i + half_] = b * c + a * sn;
        }
        if (p.v[18] != 0) for (int i = RD + tid; i < SEG_LEN; i += 256) ob[yb + i] = qa[xb + i];
        return;
    }
    const int D = SEG_LEN, W_OFF = p.v[14], B_OFF = p.v[15], HAS_B = p.v[16];
    const float EPS = as_type<float>(p.v[17]);
    float a = 0.0f;
    for (int i = tid; i < D; i += 256) a += qa[xb + i];
    red[tid] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = red[0] / float(D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a = 0.0f;
    for (int i = tid; i < D; i += 256) { float d = qa[xb + i] - mean; a += d * d; }
    red[tid] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rr = 1.0f / sqrt(red[0] / float(D) + EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < D; i += 256) {
        float v = (qa[xb + i] - mean) * rr * qrb[W_OFF + i];
        ob[yb + i] = HAS_B != 0 ? v + qrb[B_OFF + i] : v;
    }
}
typedef decltype(vkc_mla<false>) vkc_mla_t;
template [[host_name("vkc_mla")]] kernel vkc_mla_t vkc_mla<false>;
template [[host_name("vkc_mla_h")]] kernel vkc_mla_t vkc_mla<true>;

// ---- chain_hgemv.comp: per-head block matmuls of a resident tensor (MLA's weight halves). Head h's block is the rows
// h*hstride + hoff + [0, n) of W. mode 0: y[s][h][o] = sum_i W[row][i] x[s][h][i], a simdgroup an output row (with
// has_gate, times sigmoid(g)); mode 1 (transposed): y[s][h][i] = sum_d W[row0 + d][i] x[s][h][d], a threadgroup a
// (h, s), a thread a column, d in order. W in the Metal tensors' row layout (rb bytes a row: vkc_qmv's formats).
struct vkc_hgemv_args { int mode, fmt, I, rb, gs, S, H, n, hstride, hoff, x_off, x_row, x_seg, y_off, y_row, y_seg,
                        g_off, g_row, has_gate; };
static inline float vkc_hgemv_w(device const uchar *w, device const float *sc, constant vkc_hgemv_args &p, int row, int i) {
    device const uchar *r = w + ulong(row) * ulong(p.rb);
    const int f = p.fmt, ng = p.gs > 0 ? (p.I + p.gs - 1) / p.gs : 1;
    if (f == 10) return ((device const float *)r)[i];
    if (f == 11) return as_type<float>(uint(((device const ushort *)r)[i]) << 16);
    if (f == 14) return float(((device const half *)r)[i]);
    if (f == 1) return float(as_type<char>(r[i])) * sc[row];
    if (f == 13) return float(as_type<char>(r[i])) * sc[ulong(row) * ulong(ng) + ulong(i / p.gs)];
    if (f == 12) return vkc_e4m3(r[i]) * sc[ulong(row) * ulong(ng) + ulong(i / p.gs)];
    uchar b = r[i >> 1];
    float v = float(int((i & 1) ? (b >> 4) : (b & 15)) - 8);
    return f == 2 ? v * sc[row] : v * sc[ulong(row) * ulong(ng) + ulong(i / p.gs)];
}
kernel void vkc_hgemv(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const float *sc [[buffer(2)]], device float *y [[buffer(3)]],
                      device const float *g [[buffer(4)]], constant vkc_hgemv_args &p [[buffer(15)]],
                      uint3 wg [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],
                      uint tidu [[thread_index_in_threadgroup]], uint laneu [[thread_index_in_simdgroup]],
                      uint sgu [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[1024];
    const int tid = int(tidu);
    if (p.mode == 0) {
        const int s = int(wg.y), lane = int(laneu), nsg = 8, total = p.H * p.n, stride = int(nwg.x) * nsg;
        for (int og = int(wg.x) * nsg + int(sgu); og < total; og += stride) {
            int h = og / p.n, o = og - h * p.n;
            int row = h * p.hstride + p.hoff + o;
            int xb = p.x_off + s * p.x_row + h * p.x_seg;
            float a = 0.0f;
            for (int i = lane; i < p.I; i += 32) a += vkc_hgemv_w(w, sc, p, row, i) * x[xb + i];
            float tot = simd_sum(a);
            if (lane == 0) {
                if (p.has_gate != 0) tot *= 1.0f / (1.0f + exp(-g[p.g_off + s * p.g_row + h * p.n + o]));
                y[p.y_off + s * p.y_row + h * p.y_seg + o] = tot;
            }
        }
        return;
    }
    const int h = int(wg.x), s = int(wg.y);
    int xb = p.x_off + s * p.x_row + h * p.x_seg;
    for (int d = tid; d < p.n; d += 256) xs[d] = x[xb + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r0 = h * p.hstride + p.hoff, yb = p.y_off + s * p.y_row + h * p.y_seg;
    for (int i = tid; i < p.I; i += 256) {
        float a = 0.0f;
        for (int d = 0; d < p.n; d++) a += xs[d] * vkc_hgemv_w(w, sc, p, r0 + d, i);
        y[yb + i] = a;
    }
}

// ---- chain_dsa.comp: a DSA lightning indexer's top-k selection for the MLA core's lists. mode 0 a row's top-k positions
// (bisection on the scores' order-keeping keys, then the positions above the threshold in order, then those at it),
// 1 the k-pooled keys, 2 the pools' top-k, 3 and 4 modes 0's and 2's scores alone on a grid (the same bits); the 32
// push-constant words as the shader reads them (vk_chain.h's VkcDsa, VkcDsaPool, VkcDsaPick).
struct vkc_dsa_args { int v[32]; };
static inline uint vkc_okey(float f) {
    uint u = as_type<uint>(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
static inline uint vkc_wsum(uint v, int lane, int sg, threadgroup uint *cnt) {
    uint t = simd_sum(v);
    if (lane == 0) cnt[sg] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u;
    for (int g = 0; g < 8; g++) tot += cnt[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}
static inline uint vkc_wscan(uint v, int tid, threadgroup uint *cnt) {
    cnt[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 1; off < 256; off <<= 1) {
        uint a = tid >= off ? cnt[tid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cnt[tid] += a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint incl = cnt[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return incl - v;
}
static inline uint vkc_kth_key(device const float *sc, int sb, int n, int keep, int tid, int lane, int sg, threadgroup uint *cnt) {
    uint K = 0u;
    for (int b = 31; b >= 0; b--) {
        uint cand = K | (1u << uint(b));
        uint c = 0u;
        for (int t = tid; t < n; t += 256) if (vkc_okey(sc[sb + t]) >= cand) c++;
        if (vkc_wsum(c, lane, sg, cnt) >= uint(keep)) K = cand;
    }
    return K;
}
kernel void vkc_dsa(device const float *iq [[buffer(0)]], device const float *hw [[buffer(1)]],
                    device const float *kc [[buffer(2)]], device float *sc [[buffer(3)]], device int *sel [[buffer(4)]],
                    device float *pk [[buffer(5)]], device const float *gt [[buffer(6)]], device const float *prm [[buffer(7)]],
                    constant vkc_dsa_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                    uint tidu [[thread_index_in_threadgroup]], uint laneu [[thread_index_in_simdgroup]],
                    uint sgu [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[4096], ws[64], dh[256];
    threadgroup uint cnt[256], pkey[1024];
    threadgroup int plist[1024];
    const int tid = int(tidu), lane = int(laneu), sg = int(sgu), mode = p.v[0];
    const int S_ = p.v[1], POS_BASE = p.v[2], IH_ = p.v[3], ID_ = p.v[4], TOPK = p.v[5];
    (void)S_;
    if (mode == 1) {   // the pooled keys
        const int POOL1 = p.v[2], P0 = p.v[3], G_OFF = p.v[5], G_ROW = p.v[6], APE_OFF = p.v[7], PK_OFF1 = p.v[8];
        const int K_OFF1 = p.v[9], K_ROW1 = p.v[10];
        int pp = P0 + int(wg.x), start = pp * POOL1;
        for (int d = tid; d < ID_; d += 256) {
            float mxv = -3.402823466e38f;
            for (int j = 0; j < POOL1; j++) {
                float lg = gt[G_OFF + (start + j) * G_ROW + d] + prm[APE_OFF + j * ID_ + d];
                if (lg > mxv) mxv = lg;
            }
            float total = 0.0f;
            for (int j = 0; j < POOL1; j++) total += exp(gt[G_OFF + (start + j) * G_ROW + d] + prm[APE_OFF + j * ID_ + d] - mxv);
            float mixed = 0.0f;
            for (int j = 0; j < POOL1; j++) {
                float wgt = exp(gt[G_OFF + (start + j) * G_ROW + d] + prm[APE_OFF + j * ID_ + d] - mxv) / total;
                mixed += wgt * kc[K_OFF1 + (start + j) * K_ROW1 + d];
            }
            pk[PK_OFF1 + pp * ID_ + d] = mixed;
        }
        return;
    }
    const int Q_OFF = p.v[7], Q_ROW = p.v[8], W_OFF = p.v[9], W_ROW = p.v[10], SC_ROW = p.v[13], SEL_ROW = p.v[14];
    const int SCORED = p.v[17];
    if (mode == 0 || mode == 3) {
        const int FORCE = p.v[6], K_OFF = p.v[11], K_ROW = p.v[12];
        const float QSCALE = as_type<float>(p.v[15]), WSCALE = as_type<float>(p.v[16]);
        if (mode == 3) {   // the scores on a grid
            int s = int(wg.y), P = max(1, 256 / IH_), nk = POS_BASE + s + 1, t0 = int(wg.x) * P;
            if ((nk <= TOPK && FORCE == 0) || t0 >= nk) return;
            int nq = IH_ * ID_, qb = Q_OFF + s * Q_ROW;
            for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
            for (int h = tid; h < IH_; h += 256) ws[h] = hw[W_OFF + s * W_ROW + h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int j = tid / IH_, h = tid - j * IH_, t = t0 + j;
            if (j < P && t < nk) {
                int kb = K_OFF + t * K_ROW;
                float d = 0.0f;
                for (int i = 0; i < ID_; i++) d += qs[h * ID_ + i] * kc[kb + i];
                dh[tid] = d * QSCALE;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < P && t0 + tid < nk) {
                float a = 0.0f;
                for (int g = 0; g < IH_; g++) { float d = dh[tid * IH_ + g]; if (d > 0.0f) a += ws[g] * d; }
                sc[s * SC_ROW + t0 + tid] = a * WSCALE;
            }
            return;
        }
        int s = int(wg.x), nk = POS_BASE + s + 1, lb = s * SEL_ROW;
        if (nk <= TOPK && FORCE == 0) { if (tid == 0) sel[lb] = -1; return; }
        int keep = min(nk, TOPK), sb = s * SC_ROW;
        if (SCORED == 0) {
            int nq = IH_ * ID_, qb = Q_OFF + s * Q_ROW;
            for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
            for (int h = tid; h < IH_; h += 256) ws[h] = hw[W_OFF + s * W_ROW + h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int t = tid; t < nk; t += 256) {
                int kb = K_OFF + t * K_ROW;
                float a = 0.0f;
                for (int h = 0; h < IH_; h++) {
                    float d = 0.0f;
                    for (int i = 0; i < ID_; i++) d += qs[h * ID_ + i] * kc[kb + i];
                    d *= QSCALE;
                    if (d > 0.0f) a += ws[h] * d;
                }
                sc[sb + t] = a * WSCALE;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        uint K = vkc_kth_key(sc, sb, nk, keep, tid, lane, sg, cnt);
        int chunk = (nk + 255) / 256, c0 = tid * chunk, c1 = min(nk, c0 + chunk);
        uint above = 0u, at = 0u;
        for (int t = c0; t < c1; t++) { uint k = vkc_okey(sc[sb + t]); above += k > K ? 1u : 0u; at += k == K ? 1u : 0u; }
        uint n1 = vkc_wsum(above, lane, sg, cnt);
        uint o = vkc_wscan(above, tid, cnt);
        for (int t = c0; t < c1; t++) if (vkc_okey(sc[sb + t]) > K) sel[lb + 1 + int(o++)] = t;
        o = n1 + vkc_wscan(at, tid, cnt);
        for (int t = c0; t < c1 && o < uint(keep); t++) if (vkc_okey(sc[sb + t]) == K) sel[lb + 1 + int(o++)] = t;
        if (tid == 0) sel[lb] = keep;
        return;
    }
    // modes 2 and 4: the pools
    const int POOL2 = p.v[6], PK_OFF2 = p.v[11], TAIL = p.v[12];
    const float WDIV = as_type<float>(p.v[15]), PSCALE = as_type<float>(p.v[16]);
    if (mode == 4) {
        int s = int(wg.y), P = max(1, 256 / IH_), nvis = (POS_BASE + s + 1) / POOL2, p0 = int(wg.x) * P;
        if (p0 >= nvis) return;
        int nq = IH_ * ID_, qb = Q_OFF + s * Q_ROW;
        for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
        for (int h = tid; h < IH_; h += 256) ws[h] = hw[W_OFF + s * W_ROW + h] / WDIV;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int j = tid / IH_, h = tid - j * IH_, pp = p0 + j;
        if (j < P && pp < nvis) {
            float dot = 0.0f;
            for (int d = 0; d < ID_; d++) dot += qs[h * ID_ + d] * pk[PK_OFF2 + pp * ID_ + d];
            dh[tid] = dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < P && p0 + tid < nvis) {
            float score = 0.0f;
            for (int g = 0; g < IH_; g++) { float dot = dh[tid * IH_ + g]; if (dot > 0.0f) score += ws[g] * dot * PSCALE; }
            sc[s * SC_ROW + p0 + tid] = score;
        }
        return;
    }
    int s = int(wg.x), q = POS_BASE + s, pool = POOL2;
    int nvis = (q + 1) / pool, wanted = TOPK / pool, keep = min(wanted, nvis);
    int width = TAIL != 0 ? TOPK + pool - 1 : TOPK, lb = s * SEL_ROW, sb = s * SC_ROW;
    for (int i = tid; i < width; i += 256) sel[lb + 1 + i] = -1;
    if (SCORED == 0) {
        int nq = IH_ * ID_, qb = Q_OFF + s * Q_ROW;
        for (int i = tid; i < nq; i += 256) qs[i] = iq[qb + i];
        for (int h = tid; h < IH_; h += 256) ws[h] = hw[W_OFF + s * W_ROW + h] / WDIV;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pp = tid; pp < nvis; pp += 256) {
            float score = 0.0f;
            for (int h = 0; h < IH_; h++) {
                float dot = 0.0f;
                for (int d = 0; d < ID_; d++) dot += qs[h * ID_ + d] * pk[PK_OFF2 + pp * ID_ + d];
                if (dot > 0.0f) score += ws[h] * dot * PSCALE;
            }
            sc[sb + pp] = score;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (keep > 0) {
        uint K = vkc_kth_key(sc, sb, nvis, keep, tid, lane, sg, cnt);
        int chunk = (nvis + 255) / 256, c0 = tid * chunk, c1 = min(nvis, c0 + chunk);
        uint above = 0u, at = 0u;
        for (int t = c0; t < c1; t++) { uint k = vkc_okey(sc[sb + t]); above += k > K ? 1u : 0u; at += k == K ? 1u : 0u; }
        uint n1 = vkc_wsum(above, lane, sg, cnt);
        uint o = vkc_wscan(above, tid, cnt);
        for (int t = c0; t < c1; t++) { uint k = vkc_okey(sc[sb + t]); if (k > K) { plist[o] = t; pkey[o] = k; o++; } }
        o = n1 + vkc_wscan(at, tid, cnt);
        for (int t = c0; t < c1 && o < uint(keep); t++) { uint k = vkc_okey(sc[sb + t]); if (k == K) { plist[o] = t; pkey[o] = k; o++; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < keep; i += 256) {
            uint ki = pkey[i]; int pi = plist[i], r = 0;
            for (int j = 0; j < keep; j++) { uint kj = pkey[j]; if (kj > ki || (kj == ki && plist[j] < pi)) r++; }
            for (int j = 0; j < pool; j++) sel[lb + 1 + r * pool + j] = pi * pool + j;
        }
    }
    if (TAIL != 0 && tid == 0) {
        int visible = q + 1, tail = visible % pool, ts = visible - tail;
        for (int j = 0; j < tail && j < pool - 1; j++) sel[lb + 1 + TOPK + j] = ts + j;
    }
    if (tid == 0) sel[lb] = width;
}

// ---- chain_kda.comp: Kimi Delta Attention (GLM-5.3's and Kimi K3's linear layers). mode 0 the short convolution, a
// thread a channel, the rows in order; mode 1 the recurrence and the output norm, a threadgroup of 128 a head, thread v
// the state's column v in registers (KD an instance each: vkc_kda_16 .. vkc_kda_256), the CPU's products and sums in
// its order, no multiply fused into an add (GLSL's precise). Words as vk_chain.h's VkcKdaConv / VkcKdaRec lay them.
struct vkc_kda_args { int v[32]; };
static inline float vkc_kda_sig(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    float e = exp(x);
    return e / (1.0f + e);
}
template <int KD>
kernel void vkc_kda(device const float *xin [[buffer(0)]], device const float *w [[buffer(1)]], device float *st [[buffer(2)]],
                    device float *o [[buffer(3)]], device const float *fr [[buffer(4)]], device const float *br [[buffer(5)]],
                    device const float *gr [[buffer(6)]], constant vkc_kda_args &p [[buffer(15)]],
                    uint3 wg [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],
                    uint tidu [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float sq[KD], sk[KD], al[KD], ov[128], scal[2];
    if (p.v[0] == 0) {
        const int S_ = p.v[1], C_ = p.v[2], KW = p.v[3], PW = p.v[4];
        int c = int(wg.x * 128u + tidu + wg.y * nwg.x * 128u);
        if (c >= C_) return;
        int part = c / PW, j = c - part * PW;
        float hist[8];
        int wb = p.v[11] + c * KW, tb = p.v[10] + c * KW;
        for (int k = 0; k < 8; k++) hist[k] = k < KW ? st[wb + k] : 0.0f;
        for (int s = 0; s < S_; s++) {
            for (int k = 0; k < 7; k++) if (k + 1 < KW) hist[k] = hist[k + 1];
            float cur = xin[p.v[5] + part * p.v[7] + s * p.v[6] + j];
            for (int k = 0; k < 8; k++) if (k == KW - 1) hist[k] = cur;
            float sum = 0.0f;
            for (int k = 0; k < 8; k++) if (k < KW) sum += w[tb + k] * hist[k];
            o[p.v[8] + s * p.v[9] + c] = sum / (1.0f + exp(-sum));
        }
        for (int k = 0; k < 8; k++) if (k < KW) st[wb + k] = hist[k];
        return;
    }
    const int S_ = p.v[1], H_ = p.v[2], VD = p.v[3], Pw = p.v[4], M_OFF = p.v[5], M_ROW = p.v[6], F_OFF = p.v[7], F_ROW = p.v[8];
    const int B_OFF = p.v[9], B_ROW = p.v[10], G_OFF = p.v[11], G_ROW = p.v[12], Y_OFF = p.v[13], Y_ROW = p.v[14];
    const int ST_OFF = p.v[15], PRM_OFF = p.v[16], FLAGS = p.v[20];
    const float LB = as_type<float>(p.v[17]), NEPS = as_type<float>(p.v[18]), EPS = as_type<float>(p.v[19]);
    int h = int(wg.x), v = int(tidu);
    bool own = v < VD;
    float col[KD];
    int sb = ST_OFF + h * KD * VD;
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * VD + v] : 0.0f;
    float ea = (FLAGS & 1) != 0 ? w[PRM_OFF + h] : exp(w[PRM_OFF + h]);
    float nw = own ? w[PRM_OFF + H_ + Pw + v] : 0.0f;
    for (int s = 0; s < S_; s++) {
        int mb = M_OFF + s * M_ROW;
        for (int k = v; k < KD; k += 128) {
            sq[k] = xin[mb + h * KD + k];
            sk[k] = xin[mb + Pw + h * KD + k];
            float f = fr[F_OFF + s * F_ROW + h * KD + k] + w[PRM_OFF + H_ + h * KD + k];
            al[k] = exp(LB * vkc_kda_sig(ea * f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v == 0) {
            if ((FLAGS & 2) != 0) {
                float qs = 0.0f, ks = 0.0f;
                for (int k = 0; k < KD; k++) { qs += sq[k] * sq[k]; ks += sk[k] * sk[k]; }
                scal[0] = 1.0f / sqrt(qs + NEPS);
                scal[1] = 1.0f / sqrt(ks + NEPS);
            } else {
                float qs = NEPS, ks = NEPS;
                for (int k = 0; k < KD; k++) { qs += sq[k] * sq[k]; ks += sk[k] * sk[k]; }
                scal[0] = (1.0f / sqrt(float(KD))) / sqrt(qs);
                scal[1] = 1.0f / sqrt(ks);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float qn = scal[0], kn = scal[1];
        float beta = vkc_kda_sig(br[B_OFF + s * B_ROW + h]);
        float val = own ? xin[mb + 2 * Pw + h * VD + v] : 0.0f;
        float mem = 0.0f, res = 0.0f;
        if ((FLAGS & 2) != 0) {
            for (int k = v; k < KD; k += 128) { float qv = (sq[k] * qn) * (1.0f / sqrt(float(KD))); sq[k] = qv; sk[k] = sk[k] * kn; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0; k < KD; k++) { col[k] *= al[k]; mem += sk[k] * col[k]; }
            float vt = (val - mem) * beta;
            for (int k = 0; k < KD; k++) { col[k] += sk[k] * vt; res += sq[k] * col[k]; }
        } else {
            for (int k = 0; k < KD; k++) { col[k] *= al[k]; mem += (sk[k] * kn) * col[k]; }
            for (int k = 0; k < KD; k++) { col[k] += (sk[k] * kn) * (val - mem) * beta; res += (sq[k] * qn) * col[k]; }
        }
        ov[v] = own ? res : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v == 0) {
            float sum = 0.0f;
            for (int d = 0; d < VD; d++) sum += ov[d] * ov[d];
            scal[0] = 1.0f / sqrt(sum / float(VD) + EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (own) { float yv = res * scal[0] * nw * vkc_kda_sig(gr[G_OFF + s * G_ROW + h * VD + v]); o[Y_OFF + s * Y_ROW + h * VD + v] = yv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (own) for (int k = 0; k < KD; k++) st[sb + k * VD + v] = col[k];
}
typedef decltype(vkc_kda<16>) vkc_kda_t;
template [[host_name("vkc_kda_16")]] kernel vkc_kda_t vkc_kda<16>;
template [[host_name("vkc_kda_32")]] kernel vkc_kda_t vkc_kda<32>;
template [[host_name("vkc_kda_64")]] kernel vkc_kda_t vkc_kda<64>;
template [[host_name("vkc_kda_128")]] kernel vkc_kda_t vkc_kda<128>;
template [[host_name("vkc_kda_256")]] kernel vkc_kda_t vkc_kda<256>;

// ---- chain_mhc.comp: manifold-constrained hyper-connections (GLM-5.3, DeepSeek V4): mode 0 a row's split (its norm,
// pre, post and the Sinkhorn-balanced comb, one thread in the CPU's order), 1 the pre mix, 2 the post/comb write, 3 the
// streams' mean, 4 the clamped SwiGLU. Words as vk_chain.h's VkcMhc (mode first).
struct vkc_mhc_args { int mode, S, H, D, iters, x_off, x_row, m_off, m_row, hp_off, hp_row, y_off, y_row, prm_off, n;
                      float eps, hc_eps, lim; };
kernel void vkc_mhc(device const float *x [[buffer(0)]], device const float *mx [[buffer(1)]], device float *hp [[buffer(2)]],
                    device const float *prm [[buffer(3)]], device float *y [[buffer(4)]], constant vkc_mhc_args &p [[buffer(15)]],
                    uint3 wg [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],
                    uint tidu [[thread_index_in_threadgroup]]) {
    threadgroup float red[256], ms[96];
    const int tid = int(tidu);
    if (p.mode == 0) {
        int s = int(wg.x), H = p.H, HD = H * p.D, nm = (2 + H) * H;
        int xb = p.x_off + s * p.x_row;
        float a = 0.0f;
        for (int i = tid; i < HD; i += 256) { float v = x[xb + i]; a += v * v; }
        red[tid] = a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = 1.0f / sqrt(red[0] / float(HD) + p.eps);
        for (int i = tid; i < nm; i += 256) ms[i] = mx[p.m_off + s * p.m_row + i] * r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid != 0) return;
        int hb = p.hp_off + s * p.hp_row, pb = p.prm_off;
        for (int i = 0; i < H; i++) {
            hp[hb + i] = vkc_kda_sig(ms[i] * prm[pb] + prm[pb + 3 + i]) + p.hc_eps;
            hp[hb + H + i] = 2.0f * vkc_kda_sig(ms[H + i] * prm[pb + 1] + prm[pb + 3 + H + i]);
        }
        int cb = hb + 2 * H, mo = 2 * H;
        for (int row = 0; row < H; row++) {
            float mxv = -3.0e38f;
            for (int c = 0; c < H; c++) {
                float v = ms[mo + row * H + c] * prm[pb + 2] + prm[pb + 3 + mo + row * H + c];
                hp[cb + row * H + c] = v;
                if (v > mxv) mxv = v;
            }
            float sum = 0.0f;
            for (int c = 0; c < H; c++) { float v = exp(hp[cb + row * H + c] - mxv); hp[cb + row * H + c] = v; sum += v; }
            for (int c = 0; c < H; c++) hp[cb + row * H + c] = hp[cb + row * H + c] / sum + p.hc_eps;
        }
        float sums[8];
        for (int c = 0; c < H; c++) { float sm = 0.0f; for (int row = 0; row < H; row++) sm += hp[cb + row * H + c]; sums[c] = sm; }
        for (int row = 0; row < H; row++) for (int c = 0; c < H; c++) hp[cb + row * H + c] /= sums[c] + p.hc_eps;
        for (int it = 1; it < p.iters; it++) {
            for (int row = 0; row < H; row++) { float sm = 0.0f; for (int c = 0; c < H; c++) sm += hp[cb + row * H + c]; sums[row] = sm; }
            for (int row = 0; row < H; row++) for (int c = 0; c < H; c++) hp[cb + row * H + c] /= sums[row] + p.hc_eps;
            for (int c = 0; c < H; c++) { float sm = 0.0f; for (int row = 0; row < H; row++) sm += hp[cb + row * H + c]; sums[c] = sm; }
            for (int row = 0; row < H; row++) for (int c = 0; c < H; c++) hp[cb + row * H + c] /= sums[c] + p.hc_eps;
        }
        return;
    }
    int i = int(wg.x * 256u + tidu + wg.y * nwg.x * 256u);
    if (p.mode == 4) {
        if (i >= p.n) return;
        float g = x[p.x_off + i], u = mx[p.m_off + i];
        g = g > p.lim ? p.lim : g;
        u = u < -p.lim ? -p.lim : (u > p.lim ? p.lim : u);
        y[p.y_off + i] = (g / (1.0f + exp(-g))) * u;
        return;
    }
    int H = p.H, D = p.D;
    if (p.mode == 2) {
        if (i >= p.S * H * D) return;
        int s = i / (H * D), r = i - s * H * D, j = r / D, d = r - j * D;
        int xb = p.x_off + s * p.x_row, hb = p.hp_off + s * p.hp_row;
        float v = 0.0f;
        for (int k = 0; k < H; k++) v += hp[hb + 2 * H + k * H + j] * x[xb + k * D + d];
        v += hp[hb + H + j] * mx[p.m_off + s * p.m_row + d];
        y[p.y_off + s * p.y_row + j * D + d] = v;
        return;
    }
    if (i >= p.S * D) return;
    int s = i / D, d = i - s * D;
    int xb = p.x_off + s * p.x_row, hb = p.hp_off + s * p.hp_row;
    float v = 0.0f;
    if (p.mode == 1) { for (int k = 0; k < H; k++) v += hp[hb + k] * x[xb + k * D + d]; }
    else { for (int k = 0; k < H; k++) v += x[xb + k * D + d]; v = v / float(H); }
    y[p.y_off + s * p.y_row + d] = v;
}

// ---- chain_ares.comp: Kimi K3's AttnRes mix (mode 0: a row's softmax over its block snapshots and the prefix, scored
// by the rms-normalized dot with the weight, the CPU's order) and SiTU (mode 1). Words as VkcAres / VkcSitu lay them.
struct vkc_ares_args { int v[32]; };
static inline float vkc_situ_tanh(float x) { return abs(x) < 0.000244140625f ? x : tanh(x); }
kernel void vkc_ares(device const float *xv [[buffer(0)]], device const float *bv [[buffer(1)]],
                     device const float *wv [[buffer(2)]], device float *yv [[buffer(3)]],
                     constant vkc_ares_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                     uint3 nwg [[threadgroups_per_grid]], uint tidu [[thread_index_in_threadgroup]]) {
    threadgroup float rms[256], rdt[256], sc[16];
    const int tid = int(tidu);
    if (p.v[0] != 0) {
        int i = int(wg.x * 256u + tidu + wg.y * nwg.x * 256u);
        if (i >= p.v[1]) return;
        const float B1 = as_type<float>(p.v[11]), B2 = as_type<float>(p.v[12]);
        float g = xv[p.v[4] + i], u = bv[p.v[6] + i];
        float sg = 1.0f / (1.0f + exp(-g));
        yv[p.v[9] + i] = B1 * vkc_situ_tanh(g / B1) * sg * B2 * vkc_situ_tanh(u / B2);
        return;
    }
    const int S_ = p.v[1], D_ = p.v[2], NB = p.v[3], X_OFF = p.v[4], X_ROW = p.v[5], B_OFF = p.v[6], B_ROW = p.v[7];
    const int W_OFF = p.v[8], Y_OFF = p.v[9], Y_ROW = p.v[10];
    const float EPS = as_type<float>(p.v[11]);
    int s = int(wg.x + wg.y * nwg.x);
    if (s >= S_) return;
    for (int e = 0; e <= NB; e++) {
        bool blk = e < NB;
        int base = blk ? B_OFF + s * B_ROW + e * D_ : X_OFF + s * X_ROW;
        float ms = 0.0f, dt = 0.0f;
        for (int d = tid; d < D_; d += 256) {
            float x = blk ? bv[base + d] : xv[base + d];
            ms += x * x;
            dt += x * wv[W_OFF + d];
        }
        rms[tid] = ms; rdt[tid] = dt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) { rms[tid] += rms[tid + off]; rdt[tid] += rdt[tid + off]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) sc[e] = rdt[0] / sqrt(rms[0] / float(D_) + EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float m = sc[0];
        for (int e = 1; e <= NB; e++) if (sc[e] > m) m = sc[e];
        float sum = 0.0f;
        for (int e = 0; e <= NB; e++) { sc[e] = exp(sc[e] - m); sum += sc[e]; }
        for (int e = 0; e <= NB; e++) sc[e] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int xb = X_OFF + s * X_ROW, bb = B_OFF + s * B_ROW, yb = Y_OFF + s * Y_ROW;
    for (int d = tid; d < D_; d += 256) {
        float a = 0.0f;
        for (int e = 0; e < NB; e++) a += sc[e] * bv[bb + e * D_ + d];
        a += sc[NB] * xv[xb + d];
        yv[yb + d] = a;
    }
}

// ---- chain_dsv4.comp: DeepSeek V4.1 Flash's (and V4's) attention ops, modes 0-10 as the shader numbers them: 0 the
// sparse attention with a sink over the window ring and the compressed rows, 1 interleaved RoPE, 2 the compressor's
// rolling group, 3 / 9 / 10 the indexer's scores (staged queries, queries from memory, on a grid), 4 the candidate
// blocks, 5 the top-k, 6 the engram gate, 7 V4's roundings (bf16, E4M3 and E2M1 per block, the Hadamard transform),
// 8 V4's SwiGLU. The 32 words: the mode, then the op's struct (vk_chain.h's VkcDs*). Buffers 0-7 as the shader binds.
struct vkc_dsv4_args { int v[32]; };
static inline float vkc_bf16r(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
static inline float vkc_pow2(int k) { return as_type<float>(uint(k + 127) << 23); }
static inline float vkc_e4m3r(float x) {
    float a = abs(x), r;
    if (a == 0.0f) return x;
    if (a >= 448.0f) r = 448.0f;
    else if (a < 0.015625f) {
        float s = a * 512.0f, f = floor(s), fr = s - f;
        if (fr > 0.5f || (fr == 0.5f && (int(f) & 1) == 1)) f += 1.0f;
        r = f * 0.001953125f;
    } else {
        uint b = as_type<uint>(a);
        int E = int((b >> 23) & 0xffu) - 127;
        uint sg = 0x800000u | (b & 0x7fffffu), q = sg >> 20, rem = sg & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) == 1u)) q++;
        r = float(q) * vkc_pow2(E - 3);
    }
    return x < 0.0f ? -r : r;
}
static inline float vkc_e2m1r(float x) {
    float a = abs(x), r;
    if (a <= 0.25f) return 0.0f;
    if (a <= 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a <= 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a <= 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return x < 0.0f ? -r : r;
}
// ---- expert_act_v4.comp: DeepSeek V4's routed expert between its activation (vkc_xb_act's act 2) and down, in place
// over the batch's hidden rows: hid[r][i] = e4m3(bf16(hid[r][i] * w[r])), w[r] the row's route weight, e4m3 the
// quantize-dequantize the CPU applies to down's input in blocks of 128 (a power-of-two scale 2^e, the smallest e with
// max(amax, 1e-4) <= 448 * 2^e). One threadgroup of 128 a (block, row).
struct vkc_xb_v4q_args { int rows, n; };
kernel void vkc_xb_v4q(device float *hid [[buffer(0)]], device const float *rw [[buffer(1)]],
                       constant vkc_xb_v4q_args &p [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint2 tl [[thread_position_in_threadgroup]]) {
    threadgroup float amax[128];
    uint t = tl.x;
    int r = int(tg.y), i = int(tg.x) * 128 + int(t);
    bool live = r < p.rows && i < p.n;
    ulong at = ulong(r) * ulong(p.n) + ulong(max(i, 0));
    float v = live ? vkc_bf16r(hid[at] * rw[r]) : 0.0f;
    amax[t] = abs(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (t < s) amax[t] = max(amax[t], amax[t + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = max(amax[0], 1e-4f);
    uint mb = as_type<uint>(m);
    int E = int((mb >> 23) & 0xffu) - 127;
    int e = clamp((mb & 0x7fffffu) <= 0x600000u ? E - 8 : E - 7, -126, 126);
    float x = clamp(v * vkc_pow2(-e), -448.0f, 448.0f);
    if (live) hid[at] = vkc_e4m3r(x) * vkc_pow2(e);
}

static inline uint vkc_tsum(uint v, int tid, threadgroup uint *cnt) {   // chain_dsv4.comp's tree over 256 counts
    cnt[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) cnt[tid] += cnt[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint t = cnt[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
kernel void vkc_dsv4(device const float *b0 [[buffer(0)]], device const float *b1 [[buffer(1)]],
                     device const float *b2 [[buffer(2)]], device const int *l3 [[buffer(3)]],
                     device const float *b4 [[buffer(4)]], device float *y5 [[buffer(5)]], device int *i6 [[buffer(6)]],
                     device float *r7 [[buffer(7)]], constant vkc_dsv4_args &p [[buffer(15)]],
                     uint3 wg [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],
                     uint tidu [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float sm[4160], red[256];
    threadgroup uint cnt[256];
    const float NEG_INF = as_type<float>(0xff800000u), POS_INF = as_type<float>(0x7f800000u);
    const int tid = int(tidu), m = p.v[0];
    const int gidx = int(wg.x * 256u + tidu + wg.y * nwg.x * 256u), gwg = int(wg.x + wg.y * nwg.x);
    if (m == 0) {   // the sparse attention with a sink
        int h = int(wg.x), s = int(wg.y);
        int S = p.v[1], H = p.v[2], hd = p.v[3], n = p.v[4];
        if (s >= S || h >= H) return;
        int lb = p.v[5] + s * p.v[6], nwin = p.v[7], woff = p.v[8], coff = p.v[9];
        int qb = p.v[10] + s * p.v[11] + h * hd, ob = p.v[12] + s * p.v[13] + h * hd;
        float sink = b4[p.v[14] + h];
        int flags = p.v[15];
        float scale = as_type<float>(p.v[16]);
        for (int i = tid; i < hd; i += 256) sm[i] = b0[qb + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = -1.0e30f;
        for (int j = tid; j < n; j += 256) {
            int e = l3[lb + j];
            float sc = NEG_INF;
            if (e >= 0) {
                float d = 0.0f;
                if (e < nwin) { int kb = woff + e * hd; for (int i = 0; i < hd; i++) d += sm[i] * b1[kb + i]; }
                else { int kb = coff + (e - nwin) * hd; for (int i = 0; i < hd; i++) d += sm[i] * b2[kb + i]; }
                sc = d * scale;
                if (sc > best) best = sc;
            }
            sm[1024 + j] = sc;
        }
        red[tid] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && red[tid + off] > red[tid]) red[tid] = red[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        best = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tid; j < n; j += 256) { float sc = sm[1024 + j]; sm[1024 + j] = sc > NEG_INF ? exp(sc - best) : 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float den = exp(sink - best);
            for (int j = 0; j < n; j++) if (l3[lb + j] >= 0) den += sm[1024 + j];
            red[0] = den;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float den = red[0];
        for (int i = tid; i < hd; i += 256) {
            float acc = 0.0f;
            for (int j = 0; j < n; j++) {
                int e = l3[lb + j];
                if (e < 0) continue;
                float w = sm[1024 + j];
                if ((flags & 1) != 0) w = vkc_bf16r(w);
                float k = e < nwin ? b1[woff + e * hd + i] : b2[coff + (e - nwin) * hd + i];
                acc += w * k;
            }
            float o = acc / den;
            y5[ob + i] = (flags & 1) != 0 ? vkc_bf16r(o) : o;
        }
        return;
    }
    if (m == 1) {   // RoPE on interleaved pairs
        int nseg = p.v[1], per_row = p.v[2], half_ = p.v[3] / 2, t = gidx;
        if (t >= nseg * half_) return;
        int g = t / half_, i = t - g * half_, row = g / per_row, j = g - row * per_row;
        int xb = p.v[4] + row * p.v[5] + j * p.v[6] + 2 * i, cb = p.v[7] + row * p.v[8] + 2 * i;
        float c = b4[cb], sn = b4[cb + 1];
        if (p.v[9] != 0) sn = -sn;
        float a = y5[xb], b = y5[xb + 1];
        float x0 = a * c - b * sn, x1 = a * sn + b * c;
        if ((p.v[10] & 1) != 0) { x0 = vkc_bf16r(x0); x1 = vkc_bf16r(x1); }
        y5[xb] = x0; y5[xb + 1] = x1;
        return;
    }
    if (m == 2) {   // the compressor's rolling group
        int S = p.v[1], pb = p.v[2], R = p.v[3], P = p.v[4], D = p.v[5], ov = p.v[6];
        int kvo = p.v[7], kvr = p.v[8], sco = p.v[9], scr = p.v[10], ape = p.v[11], oo = p.v[12], orow = p.v[13], ro = p.v[14];
        int rows = ov != 0 ? 2 * R : R, so = ro + rows * P;
        for (int s = 0; s < S; s++) {
            int pos = pb + s, slot = pos % R, srow = ov != 0 ? R + slot : slot;
            for (int c = tid; c < P; c += 256) {
                r7[ro + srow * P + c] = b0[kvo + s * kvr + c];
                float v = b1[sco + s * scr + c];
                if (ape >= 0) v = v + b4[ape + slot * P + c];
                r7[so + srow * P + c] = v;
            }
            if ((pos + 1) % R != 0) continue;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            int g = pos / R;
            for (int d = tid; d < D; d += 256) {
                float best = NEG_INF;
                for (int k = 0; k < rows; k++) { int col = (ov != 0 && k >= R) ? D + d : d; float v = r7[so + k * P + col]; if (v > best) best = v; }
                float tot = 0.0f, mix = 0.0f;
                for (int k = 0; k < rows; k++) {
                    int col = (ov != 0 && k >= R) ? D + d : d;
                    float w = exp(r7[so + k * P + col] - best);
                    tot += w;
                    mix += w * r7[ro + k * P + col];
                }
                y5[oo + g * orow + d] = mix / tot;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (ov != 0) {
                for (int c = tid; c < R * P; c += 256) { r7[ro + c] = r7[ro + R * P + c]; r7[so + c] = r7[so + R * P + c]; }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        return;
    }
    if (m == 3 || m == 9 || m == 10) {   // the indexer's scores
        int s = m == 10 ? int(wg.y) : int(wg.x);
        int pos = p.v[2] + s, lens = (pos + 1) / p.v[3];
        int IH = p.v[4], ID = p.v[5], width = p.v[6];
        int qb = p.v[7] + s * p.v[8], wb = p.v[9] + s * p.v[10];
        int ko = p.v[11], kr = p.v[12], mr = p.v[13], sb = p.v[16] + s * p.v[14], mb = p.v[17] + s * mr;
        float wscale = as_type<float>(p.v[15]);
        if (m == 10) {
            int P = max(1, 256 / IH), j0 = int(wg.x) * P;
            if (j0 >= width) return;
            bool sh = IH <= 64 && IH * ID <= 4096;
            int wo = sh ? 4096 : 0;
            if (sh) for (int i = tid; i < IH * ID; i += 256) sm[i] = b0[qb + i];
            for (int h = tid; h < IH; h += 256) sm[wo + h] = b1[wb + h] * wscale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int jj = tid / IH, h = tid - jj * IH, j = j0 + jj;
            if (jj < P && j < width && j < lens && (mr <= 0 || l3[mb + j] != 0)) {
                int kb = ko + j * kr;
                float d = 0.0f;
                if (sh) for (int i = 0; i < ID; i++) d = fma(sm[h * ID + i], b2[kb + i], d);
                else for (int i = 0; i < ID; i++) d = fma(b0[qb + h * ID + i], b2[kb + i], d);
                red[tid] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int jt = j0 + tid;
            if (tid < P && jt < width) {
                float v = NEG_INF;
                if (jt < lens && (mr <= 0 || l3[mb + jt] != 0)) {
                    float tot = 0.0f;
                    for (int g = 0; g < IH; g++) { float d = red[tid * IH + g]; if (d > 0.0f) tot = fma(d, sm[wo + g], tot); }
                    v = tot;
                }
                y5[sb + jt] = v;
            }
            return;
        }
        if (m == 3) for (int i = tid; i < IH * ID; i += 256) sm[i] = b0[qb + i];
        int wo = m == 3 ? 4096 : 0;
        for (int h = tid; h < IH; h += 256) sm[wo + h] = b1[wb + h] * wscale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tid; j < width; j += 256) {
            float v = NEG_INF;
            if (j < lens && (mr <= 0 || l3[mb + j] != 0)) {
                int kb = ko + j * kr;
                float tot = 0.0f;
                for (int h = 0; h < IH; h++) {   // fused as mode 10 writes them, so a decode row (mode 3) gets a prompt row's bits
                    float d = 0.0f;
                    if (m == 3) for (int i = 0; i < ID; i++) d = fma(sm[h * ID + i], b2[kb + i], d);
                    else for (int i = 0; i < ID; i++) d = fma(b0[qb + h * ID + i], b2[kb + i], d);
                    if (d > 0.0f) tot = fma(d, sm[wo + h], tot);
                }
                v = tot;
            }
            y5[sb + j] = v;
        }
        return;
    }
    if (m == 4) {   // the candidate blocks
        int s = int(wg.x), pos = p.v[2] + s, lens = (pos + 1) / p.v[3];
        int width = p.v[4], blk = p.v[5], topb = p.v[6], sb = s * p.v[7], mb = s * p.v[8];
        int blocks = (width + blk - 1) / blk;
        for (int b = tid; b < blocks; b += 256) {
            float top = NEG_INF;
            for (int i = b * blk; i < (b + 1) * blk && i < width; i++) { float v = b0[sb + i]; if (v > top) top = v; }
            sm[b] = top;
        }
        for (int i = tid; i < width; i += 256) i6[mb + i] = 0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        int last = lens >= 1 ? (lens - 1) / blk : (blk == 1 ? -1 : 0);
        if (tid == 0 && last >= 0 && last < blocks) sm[last] = POS_INF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int wanted = min(topb, blocks);
        for (int pick = 0; pick < wanted; pick++) {
            float bv = NEG_INF; int bi = -1;
            for (int b = tid; b < blocks; b += 256) { float v = sm[b]; if (v > NEG_INF && (bi < 0 || v > bv)) { bv = v; bi = b; } }
            red[tid] = bv; cnt[tid] = uint(bi < 0 ? 0x7fffffff : bi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) {
                    float ov = red[tid + off]; uint oi = cnt[tid + off];
                    if (oi != 0x7fffffffu && (cnt[tid] == 0x7fffffffu || ov > red[tid] || (ov == red[tid] && oi < cnt[tid]))) {
                        red[tid] = ov; cnt[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint chosen = cnt[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (chosen == 0x7fffffffu) break;
            int cb = int(chosen);
            for (int i = cb * blk + tid; i < (cb + 1) * blk && i < width; i += 256) i6[mb + i] = 1;
            if (tid == 0) sm[cb] = NEG_INF;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    if (m == 5) {   // the top-k
        int s = int(wg.x);
        int width = p.v[2], topk_ = p.v[3], sb = s * p.v[4], lb = p.v[5] + s * p.v[6], base = p.v[7], order = p.v[8];
        uint nv = 0u;
        for (int j = tid; j < width; j += 256) if (b0[sb + j] > NEG_INF) nv++;
        int valid = int(vkc_tsum(nv, tid, cnt));
        int keep = min(topk_, valid);
        for (int k = keep + tid; k < topk_; k += 256) i6[lb + k] = -1;
        if (keep == 0) return;
        uint K = 0u;
        for (int bit = 31; bit >= 0; bit--) {
            uint cand = K | (1u << uint(bit));
            uint c = 0u;
            for (int j = tid; j < width; j += 256) { float v = b0[sb + j]; if (v > NEG_INF && vkc_okey(v) >= cand) c++; }
            if (vkc_tsum(c, tid, cnt) >= uint(keep)) K = cand;
        }
        uint ab = 0u;
        for (int j = tid; j < width; j += 256) { float v = b0[sb + j]; if (v > NEG_INF && vkc_okey(v) > K) ab++; }
        int above = int(vkc_tsum(ab, tid, cnt)), need = keep - above;
        uint seen_eq = 0u, placed = 0u;
        for (int j0 = 0; j0 < width; j0 += 256) {
            int j = j0 + tid;
            float v = j < width ? b0[sb + j] : NEG_INF;
            bool ok = v > NEG_INF;
            uint key = ok ? vkc_okey(v) : 0u;
            uint eq = ok && key == K ? 1u : 0u;
            uint eq_before = vkc_wscan(eq, tid, cnt) + seen_eq;
            bool sel = ok && (key > K || (eq == 1u && eq_before < uint(need)));
            uint sv = sel ? 1u : 0u;
            uint at = vkc_wscan(sv, tid, cnt) + placed;
            if (sel) {
                if (order == 0) i6[lb + int(at)] = base + j;
                else sm[int(at)] = float(j);
            }
            seen_eq += vkc_tsum(eq, tid, cnt);
            placed += vkc_tsum(sv, tid, cnt);
        }
        if (order == 0) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int a = tid; a < keep; a += 256) {
            int ja = int(sm[a]); float va = b0[sb + ja];
            int r = 0;
            for (int b = 0; b < keep; b++) { int jb = int(sm[b]); float vb = b0[sb + jb]; if (vb > va || (vb == va && jb < ja)) r++; }
            i6[lb + r] = base + ja;
        }
        return;
    }
    if (m == 6) {   // the engram gate
        int c = int(wg.x), s = int(wg.y), S = p.v[1], H = p.v[2], D = p.v[3];
        if (s >= S || c >= H) return;
        int kb = p.v[4] + s * p.v[5], xb = p.v[6] + s * p.v[7] + c * D, qw = p.v[8] + c * D, kw = p.v[9] + c * D;
        float eps = as_type<float>(p.v[10]);
        float xs = 0.0f, ks = 0.0f, dt = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float xv = y5[xb + i], kv = b0[kb + c * D + i];
            xs += xv * xv; ks += kv * kv; dt += xv * b1[qw + i] * b1[kw + i] * kv;
        }
        sm[tid] = xs; sm[256 + tid] = ks; sm[512 + tid] = dt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) { sm[tid] += sm[tid + off]; sm[256 + tid] += sm[256 + tid + off]; sm[512 + tid] += sm[512 + tid + off]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = (1.0f / sqrt(sm[0] / float(D) + eps)) * (1.0f / sqrt(sm[256] / float(D) + eps));
        float t = sm[512] * r / sqrt(float(D));
        float mag = abs(t);
        if (mag < 1.0e-6f) mag = 1.0e-6f;
        float sr = sqrt(mag);
        if (t < 0.0f) sr = -sr;
        float g = vkc_kda_sig(sr);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int vb = kb + H * D;
        for (int i = tid; i < D; i += 256) y5[xb + i] = y5[xb + i] + g * b0[vb + i];
        return;
    }
    if (m == 8) {   // V4's SwiGLU
        int t = gidx;
        if (t >= p.v[1]) return;
        float g = vkc_bf16r(b0[p.v[2] + t]), u = vkc_bf16r(b1[p.v[3] + t]), lim = as_type<float>(p.v[5]);
        if (lim > 0.0f) { g = min(g, lim); u = max(-lim, min(u, lim)); }
        y5[p.v[4] + t] = vkc_bf16r(g * vkc_kda_sig(g) * u);
        return;
    }
    // mode 7: V4's roundings
    const bool inplace = p.v[13] != 0;
    int g = gwg, kind = p.v[1], nseg = p.v[2], per_row = p.v[3], len = p.v[4], blk = p.v[5], flags = p.v[6];
    if (kind == 0) {
        int t = g * 256 + tid;
        if (t >= nseg * len) return;
        int sg = t / len, i = t - sg * len, row = sg / per_row, j = sg - row * per_row;
        int xa = p.v[7] + row * p.v[8] + j * p.v[9] + i;
        float v = inplace ? y5[xa] : b0[xa];
        y5[p.v[10] + row * p.v[11] + j * p.v[12] + i] = vkc_bf16r(v);
        return;
    }
    if (kind == 3) {
        if (g >= nseg) return;
        int row = g / per_row, j = g - row * per_row;
        int xb = p.v[7] + row * p.v[8] + j * p.v[9], yb = p.v[10] + row * p.v[11] + j * p.v[12];
        for (int i = tid; i < len; i += 256) sm[i] = inplace ? y5[xb + i] : b0[xb + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int w = 1; w < len; w *= 2) {
            for (int k = tid; k < len / 2; k += 256) {
                int bs = (k / w) * 2 * w, i = k - (k / w) * w;
                float l = sm[bs + i], rr = sm[bs + w + i];
                sm[bs + i] = l + rr;
                sm[bs + w + i] = l - rr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float hs = as_type<float>(p.v[14]);
        for (int i = tid; i < len; i += 256) y5[yb + i] = vkc_bf16r(sm[i] * hs);
        return;
    }
    int nblk = (len + blk - 1) / blk, sg = g / nblk, bk = g - sg * nblk;
    if (sg >= nseg) return;
    int row = sg / per_row, j = sg - row * per_row, i = bk * blk + tid;
    bool live = tid < blk && i < len;
    int xa = p.v[7] + row * p.v[8] + j * p.v[9] + i, ya = p.v[10] + row * p.v[11] + j * p.v[12] + i;
    float v = live ? (inplace ? y5[xa] : b0[xa]) : 0.0f;
    red[tid] = abs(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = max(red[tid], red[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = kind == 1 ? max(red[0], 1.0e-4f) : max(red[0], 6.0f * vkc_pow2(-126));
    uint mbits = as_type<uint>(mx), man = mbits & 0x7fffffu;
    int E = int((mbits >> 23) & 0xffu) - 127;
    int e = kind == 1 ? (man <= 0x600000u ? E - 8 : E - 7) : (man <= 0x400000u ? E - 2 : E - 1);
    e = clamp(e, -126, 126);
    float r = kind == 1 ? vkc_e4m3r(clamp(v * vkc_pow2(-e), -448.0f, 448.0f)) * vkc_pow2(e)
                        : vkc_e2m1r(clamp(v * vkc_pow2(-e), -6.0f, 6.0f)) * vkc_pow2(e);
    if ((flags & 1) != 0) r = vkc_bf16r(r);
    if (live) y5[ya] = r;
}

// ---- chain_attn_full.comp: full (non-causal) attention for Qwen-Image's blocks: a threadgroup of 256 a block of 64
// query rows of a head, the keys in tiles of 64, Q^T and K^T chunks of 16 dims staged (the shader's 32 and its V chunks
// of 32 keys take 39 KB, past Metal's 32 KB: 16 each, the same sums in the same order), the softmax online in float
// (HD 32, 64, 128 an instance each: vkc_attn_full_32 ..). Words as VkcAttnFull.
struct vkc_attn_full_args { int S, T, H, hd, q_off, q_row, k_off, v_off, kv_row, o_off, o_row; float scale; };
template <int HD>
kernel void vkc_attn_full(device const float *x [[buffer(0)]], device float *o [[buffer(1)]],
                          constant vkc_attn_full_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                          uint tidu [[thread_index_in_threadgroup]]) {
    constexpr int BR = 64, BC = 64, DC = 16, VC = 16, LD = 68, NG = HD >= 64 ? HD / 64 : 1;   // Metal: 32 KB of threadgroup memory
    threadgroup float4 sb4[2 * DC * LD / 4];
    threadgroup float4 pt4[BC * LD / 4];
    threadgroup float red[BR * 16];
    threadgroup float *sbf = (threadgroup float *)sb4;
    const int t = int(tidu), ty = t / 16, tx = t % 16;
    const int h = int(wg.y), r0 = int(wg.x) * BR, hb = h * HD;
    float4 acc[4][2];
    float2 acc2[4];
    float m[4], l[4];
    for (int i = 0; i < 4; i++) { m[i] = -1e30f; l[i] = 0.0f; acc[i][0] = float4(0.0f); acc[i][1] = float4(0.0f); acc2[i] = float2(0.0f); }
    for (int kb = 0; kb < p.T; kb += BC) {
        float4 s[4];
        for (int i = 0; i < 4; i++) s[i] = float4(0.0f);
        for (int dc = 0; dc < HD; dc += DC) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = t; e < BR * DC; e += 256) {
                int r = e / DC, c = e - r * DC, row = r0 + r, key = kb + r;
                int qi = c * LD + r, ki = DC * LD + c * LD + r;
                sbf[qi] = row < p.S ? x[p.q_off + row * p.q_row + hb + dc + c] : 0.0f;
                sbf[ki] = key < p.T ? x[p.k_off + key * p.kv_row + hb + dc + c] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int c = 0; c < DC; c++) {
                float4 a = sb4[(c * LD + 4 * ty) >> 2], b = sb4[(DC * LD + c * LD + 4 * tx) >> 2];
                s[0] += a.x * b; s[1] += a.y * b; s[2] += a.z * b; s[3] += a.w * b;
            }
        }
        float mn[4];
        for (int i = 0; i < 4; i++) {
            float mt = -1e30f;
            for (int j = 0; j < 4; j++) { s[i][j] = kb + 4 * tx + j < p.T ? s[i][j] * p.scale : -1e30f; mt = max(mt, s[i][j]); }
            red[(4 * ty + i) * 16 + tx] = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; i++) {
            float mx = m[i];
            for (int k = 0; k < 16; k++) mx = max(mx, red[(4 * ty + i) * 16 + k]);
            mn[i] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 e4[4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) e4[i][j] = kb + 4 * tx + j < p.T ? exp(s[i][j] - mn[i]) : 0.0f;
            red[(4 * ty + i) * 16 + tx] = e4[i].x + e4[i].y + e4[i].z + e4[i].w;
        }
        for (int j = 0; j < 4; j++) pt4[((4 * tx + j) * LD + 4 * ty) >> 2] = float4(e4[0][j], e4[1][j], e4[2][j], e4[3][j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; i++) {
            float sum = 0.0f;
            for (int k = 0; k < 16; k++) sum += red[(4 * ty + i) * 16 + k];
            float al = exp(m[i] - mn[i]);
            l[i] = l[i] * al + sum; m[i] = mn[i];
            acc[i][0] *= al; acc[i][1] *= al; acc2[i] *= al;
        }
        for (int kc = 0; kc < BC; kc += VC) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = t; e < VC * HD / 4; e += 256) {
                int kk = (4 * e) / HD, d = 4 * e - kk * HD, key = kb + kc + kk;
                int base = p.v_off + key * p.kv_row + hb + d;
                sb4[e] = key < p.T ? float4(x[base], x[base + 1], x[base + 2], x[base + 3]) : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < VC; kk++) {
                float4 pv = pt4[((kc + kk) * LD + 4 * ty) >> 2];
                if (HD >= 64) {
                    for (int g = 0; g < NG; g++) {
                        float4 vv = sb4[(kk * HD + 64 * g + 4 * tx) >> 2];
                        acc[0][g] += pv.x * vv; acc[1][g] += pv.y * vv; acc[2][g] += pv.z * vv; acc[3][g] += pv.w * vv;
                    }
                } else {
                    float2 vv = float2(sbf[kk * HD + 2 * tx], sbf[kk * HD + 2 * tx + 1]);
                    acc2[0] += pv.x * vv; acc2[1] += pv.y * vv; acc2[2] += pv.z * vv; acc2[3] += pv.w * vv;
                }
            }
        }
    }
    for (int i = 0; i < 4; i++) {
        int row = r0 + 4 * ty + i;
        if (row >= p.S) continue;
        float inv = 1.0f / l[i];
        int ob = p.o_off + row * p.o_row + hb;
        if (HD >= 64) { for (int g = 0; g < NG; g++) for (int k = 0; k < 4; k++) o[ob + 64 * g + 4 * tx + k] = acc[i][g][k] * inv; }
        else { o[ob + 2 * tx] = acc2[i].x * inv; o[ob + 2 * tx + 1] = acc2[i].y * inv; }
    }
}
typedef decltype(vkc_attn_full<32>) vkc_attn_full_t;
template [[host_name("vkc_attn_full_32")]] kernel vkc_attn_full_t vkc_attn_full<32>;
template [[host_name("vkc_attn_full_64")]] kernel vkc_attn_full_t vkc_attn_full<64>;
template [[host_name("vkc_attn_full_128")]] kernel vkc_attn_full_t vkc_attn_full<128>;

// ---- chain_hy4.comp: Hy4-Flash's layer ops (modes 0-15 as the shader numbers them: the iHC mix and its slices, the
// Engram gate, RoPE, the latent KV rows, rows into slots, the indexer's pooled keys, scores and choice, the absorbed MLA
// with sinks in five steps). Buffers 0-7 as the shader binds them; the step buffer s3's rows of 4 ints from word 8.
struct vkc_hy4_args { int v[32]; };
static inline float vkc_hy4_sig(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float vkc_fsum(float v, int tid, threadgroup float *red) {
    red[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float t = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
static inline float2 vkc_hy4_turn(device const float *f1, float a, float b, int t, int h, int w, int f_off, int i, int sec1, int sec2) {
    int pos = (i % 3 == 1 && i < 3 * sec1) ? h : (i % 3 == 2 && i < 3 * sec2) ? w : t;
    float ang = float(pos) * f1[f_off + i];
    float c = cos(ang), sn = sin(ang);
    return float2(a * c - b * sn, a * sn + b * c);
}
kernel void vkc_hy4(device const float *f0 [[buffer(0)]], device const float *f1 [[buffer(1)]],
                    device const float *f2 [[buffer(2)]], device const int *s3 [[buffer(3)]], device const int *i4 [[buffer(4)]],
                    device float *y5 [[buffer(5)]], device uint *u6 [[buffer(6)]], device float *y7 [[buffer(7)]],
                    constant vkc_hy4_args &p [[buffer(15)]], uint3 wg [[threadgroup_position_in_grid]],
                    uint3 nwg [[threadgroups_per_grid]], uint tidu [[thread_index_in_threadgroup]]) {
    threadgroup float sm[4608], red[256];
    threadgroup uint cnt[256];
    const int tid = int(tidu), mode = p.v[0], ST_ROW = 8, TILE = 8, PART = 256, HC_SLICE = 1536;
    if (mode == 15) {   // the iHC mix's slices
        int s = int(wg.x), b = int(wg.y), nb = int(nwg.y);
        int H = p.v[2], D = p.v[3], md = p.v[4], x_off = p.v[5], x_row = p.v[6], fn_off = p.v[7];
        if (s >= p.v[1]) return;
        int HD = H * D, xb = x_off + s * x_row, nm = md != 0 ? H : 2 * H;
        int i0 = b * HC_SLICE, i1 = i0 + HC_SLICE < HD ? i0 + HC_SLICE : HD;
        float a = 0.0f, t[32];
        for (int r = 0; r < 32; r++) t[r] = 0.0f;
        for (int i = i0 + tid; i < i1; i += 256) {
            float x = f0[xb + i];
            a += x * x;
            for (int r = 0; r < 32; r++) if (r < nm) t[r] += x * f1[fn_off + r * HD + i];
        }
        int ob = (s * nb + b) * (nm + 1);
        for (int r = 0; r < nm; r++) { float v = vkc_fsum(t[r], tid, red); if (tid == 0) y5[ob + r] = v; }
        float v = vkc_fsum(a, tid, red);
        if (tid == 0) y5[ob + nm] = v;
        return;
    }
    if (mode == 0) {   // the iHC mix
        int s = int(wg.x);
        int H = p.v[2], D = p.v[3], md = p.v[4], x_off = p.v[5], x_row = p.v[6], sc_off = p.v[8], b_off = p.v[9];
        int y_off = p.v[10], y_row = p.v[11], w_off = p.v[12], nw_off = p.v[13];
        float eps = as_type<float>(p.v[14]), hc_eps = as_type<float>(p.v[15]), mag = as_type<float>(p.v[16]), neps = as_type<float>(p.v[17]);
        if (s >= p.v[1]) return;
        int HD = H * D, xb = x_off + s * x_row, nm = md != 0 ? H : 2 * H, nb = (HD + HC_SLICE - 1) / HC_SLICE, pb = s * nb * (nm + 1);
        if (tid <= nm) { float v = 0.0f; for (int b = 0; b < nb; b++) v += f2[pb + b * (nm + 1) + tid]; sm[tid] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = 1.0f / sqrt(sm[nm] / float(HD) + eps);
        if (tid < H) {
            sm[64 + tid] = vkc_hy4_sig(sm[tid] * inv * f1[sc_off] + f1[b_off + tid]) + hc_eps;
            if (md == 0) y7[w_off + s * H + tid] = vkc_hy4_sig(sm[H + tid] * inv * f1[sc_off + 1] + f1[b_off + H + tid]) * mag + hc_eps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int yb = y_off + s * y_row;
        float b2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float acc = 0.0f;
            for (int h = 0; h < H; h++) acc += f0[xb + h * D + d] * sm[64 + h];
            y5[yb + d] = acc;
            b2 += acc * acc;
        }
        if (nw_off < 0) return;
        float iv = 1.0f / sqrt(vkc_fsum(b2, tid, red) / float(D) + neps);
        for (int d = tid; d < D; d += 256) y5[yb + d] = y5[yb + d] * iv * f1[nw_off + d];
        return;
    }
    if (mode == 1) {   // the Engram's gate
        int s = int(wg.x);
        int H = p.v[2], D = p.v[3], rb = p.v[4], kv_off = p.v[5], kv_row = p.v[6], x_off = p.v[7], x_row = p.v[8];
        int b_off = p.v[9], g_off = p.v[10], hs_off = p.v[11], pg_off = p.v[12];
        float eps = as_type<float>(p.v[13]);
        if (s >= p.v[1] || s3[ST_ROW + 4 * (rb + s) + 3] != 0) return;
        int kb = kv_off + s * kv_row;
        float a = 0.0f;
        for (int d = tid; d < D; d += 256) { float v = f0[kb + H * D + d] + f1[b_off + H * D + d]; sm[d] = v; a += v * v; }
        float inv = 1.0f / sqrt(vkc_fsum(a, tid, red) / float(D) + eps);
        for (int d = tid; d < D; d += 256) sm[d] = sm[d] * inv * f1[pg_off + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float isd = 1.0f / sqrt(float(D));
        for (int h = 0; h < H; h++) {
            int xb = x_off + s * x_row + h * D, hb = kb + h * D, bb = b_off + h * D;
            float sx = 0.0f, sk = 0.0f;
            for (int d = tid; d < D; d += 256) { float xv = y5[xb + d], kf = f0[hb + d] + f1[bb + d]; sx += xv * xv; sk += kf * kf; }
            float ix = 1.0f / sqrt(vkc_fsum(sx, tid, red) / float(D) + eps);
            float ik = 1.0f / sqrt(vkc_fsum(sk, tid, red) / float(D) + eps);
            float dt = 0.0f;
            for (int d = tid; d < D; d += 256) dt += (y5[xb + d] * ix) * ((f0[hb + d] + f1[bb + d]) * ik) * f1[g_off + h * D + d];
            float fd = vkc_fsum(dt, tid, red) * isd;
            float mg = sqrt(abs(fd) > 1e-6f ? abs(fd) : 1e-6f);
            float gate = vkc_hy4_sig(fd < 0.0f ? -mg : mg);
            for (int d = tid; d < D; d += 256) y5[xb + d] += sm[d] * (gate + f1[hs_off + h * D + d]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    if (mode == 2) {   // RoPE
        int j = int(wg.x), s = int(wg.y);
        int rb = p.v[3], x_off = p.v[4], x_row = p.v[5], x_seg = p.v[6], r_off = p.v[7], R = p.v[8], f_off = p.v[9];
        int sec1 = p.v[10], sec2 = p.v[11];
        if (s >= p.v[1] || j >= p.v[2]) return;
        int ps = ST_ROW + 4 * (rb + s), vb = x_off + s * x_row + j * x_seg + r_off;
        for (int i = tid; i < R / 2; i += 256) {
            float2 r = vkc_hy4_turn(f1, y5[vb + 2 * i], y5[vb + 2 * i + 1], s3[ps], s3[ps + 1], s3[ps + 2], f_off, i, sec1, sec2);
            y5[vb + 2 * i] = r.x; y5[vb + 2 * i + 1] = r.y;
        }
        return;
    }
    if (mode == 3) {   // a latent KV row
        int s = int(wg.x);
        int K = p.v[2], R = p.v[3], rb = p.v[4], x_off = p.v[5], x_row = p.v[6], nw_off = p.v[7], f_off = p.v[8];
        int sec1 = p.v[9], sec2 = p.v[10], cap = p.v[11], d_off = p.v[12], d_row = p.v[13];
        float eps = as_type<float>(p.v[14]);
        if (s >= p.v[1]) return;
        int KR = K + R, xb = x_off + s * x_row, pos = s3[0] + rb + s, slot = cap > 0 ? pos % cap : pos, db = slot * KR;
        float a = 0.0f;
        for (int k = tid; k < K; k += 256) { float x = f0[xb + k]; a += x * x; }
        float inv = 1.0f / sqrt(vkc_fsum(a, tid, red) / float(K) + eps);
        for (int k = tid; k < K; k += 256) {
            float v = f0[xb + k] * inv * f1[nw_off + k];
            y5[db + k] = v;
            if (d_row > 0) y7[d_off + s * d_row + k] = v;
        }
        int ps = ST_ROW + 4 * (rb + s);
        for (int i = tid; i < R / 2; i += 256) {
            float2 r = vkc_hy4_turn(f1, f0[xb + K + 2 * i], f0[xb + K + 2 * i + 1], s3[ps], s3[ps + 1], s3[ps + 2], f_off, i, sec1, sec2);
            y5[db + K + 2 * i] = r.x; y5[db + K + 2 * i + 1] = r.y;
            if (d_row > 0) { y7[d_off + s * d_row + K + 2 * i] = r.x; y7[d_off + s * d_row + K + 2 * i + 1] = r.y; }
        }
        return;
    }
    if (mode == 4 || mode == 5) {   // rows into their slots
        int s = int(wg.x);
        int W = p.v[2], rb = p.v[3], x_off = p.v[4], x_row = p.v[5], y_off = p.v[6], y_row = p.v[7], cap = p.v[8];
        if (s >= p.v[1]) return;
        int pos = s3[0] + rb + s, slot = cap > 0 ? pos % cap : pos;
        for (int i = tid; i < W; i += 256) {
            if (mode == 5) u6[y_off + slot * y_row + i] = uint(s3[x_off + s * x_row + i]);
            else y5[y_off + slot * y_row + i] = f0[x_off + s * x_row + i];
        }
        return;
    }
    if (mode == 6) {   // the indexer's pooled keys
        int id = int(wg.x);
        int ID = p.v[2], kp = p.v[3], R = p.v[4], vg_row = p.v[5], ape_off = p.v[6], nw_off = p.v[7], f_off = p.v[8];
        int sec1 = p.v[9], sec2 = p.v[10];
        float eps = as_type<float>(p.v[11]);
        if (id >= s3[3]) return;
        int g = s3[2] + id;
        float a = 0.0f;
        for (int d = tid; d < ID; d += 256) {
            float lg[16], lmax = -1e30f;
            for (int k = 0; k < kp; k++) { lg[k] = f0[(g * kp + k) * vg_row + ID + d] + f1[ape_off + k * ID + d]; if (lg[k] > lmax) lmax = lg[k]; }
            float den = 0.0f;
            for (int k = 0; k < kp; k++) { lg[k] = exp(lg[k] - lmax); den += lg[k]; }
            float acc = 0.0f;
            for (int k = 0; k < kp; k++) acc += (lg[k] / den) * f0[(g * kp + k) * vg_row + d];
            sm[d] = acc;
            a += acc * acc;
        }
        float inv = 1.0f / sqrt(vkc_fsum(a, tid, red) / float(ID) + eps);
        for (int d = tid; d < ID; d += 256) sm[d] = sm[d] * inv * f1[nw_off + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int ob = g * ID, ps = 4 * g * kp;
        for (int d = tid; d < ID - R; d += 256) y5[ob + d] = sm[d];
        for (int i = tid; i < R / 2; i += 256) {
            float2 r = vkc_hy4_turn(f1, sm[ID - R + 2 * i], sm[ID - R + 2 * i + 1], i4[ps], i4[ps + 1], i4[ps + 2], f_off, i, sec1, sec2);
            y5[ob + ID - R + 2 * i] = r.x; y5[ob + ID - R + 2 * i + 1] = r.y;
        }
        return;
    }
    if (mode == 7) {   // the indexer's scores
        int s = int(wg.y);
        int IH = p.v[2], ID = p.v[3], kp = p.v[4], keep = p.v[5], rb = p.v[7], q_off = p.v[8], q_row = p.v[9];
        int w_off = p.v[10], w_row = p.v[11], sc_row = p.v[13];
        float ws = as_type<float>(p.v[15]);
        int pos = s3[0] + rb + s, nh = pos / kp, g0 = int(wg.x) * 64;
        if (s >= p.v[1] || nh <= keep || g0 >= nh) return;
        for (int i = tid; i < IH * ID; i += 256) sm[i] = f0[q_off + s * q_row + i];
        for (int h = tid; h < IH; h += 256) sm[IH * ID + h] = f1[w_off + s * w_row + h] * ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int g1 = g0 + 64 < nh ? g0 + 64 : nh;
        for (int g = g0 + tid; g < g1; g += 256) {
            float tot = 0.0f;
            for (int h = 0; h < IH; h++) {
                float dt = 0.0f;
                for (int d = 0; d < ID; d++) dt += sm[h * ID + d] * f2[g * ID + d];
                if (dt > 0.0f) tot += dt * sm[IH * ID + h];
            }
            y7[s * sc_row + g] = tot;
        }
        return;
    }
    if (mode == 8) {   // the choice
        int s = int(wg.x);
        int kp = p.v[4], keep = p.v[5], tail = p.v[6], rb = p.v[7], sc_row = p.v[13], l_row = p.v[14];
        if (s >= p.v[1]) return;
        int pos = s3[0] + rb + s, cg = pos / kp, nh = cg, lb = (rb + s) * l_row;
        if (nh <= keep) {
            for (int t = tid; t <= pos; t += 256) u6[lb + 1 + t] = uint(t);
            if (tid == 0) u6[lb] = uint(pos + 1);
            return;
        }
        int vb = s * sc_row;
        uint K = 0u;
        for (int bit = 31; bit >= 0; bit--) {
            uint cand = K | (1u << uint(bit));
            uint cn = 0u;
            for (int j = tid; j < nh; j += 256) if (vkc_okey(y7[vb + j]) >= cand) cn++;
            if (vkc_tsum(cn, tid, cnt) >= uint(keep)) K = cand;
        }
        uint ab = 0u;
        for (int j = tid; j < nh; j += 256) if (vkc_okey(y7[vb + j]) > K) ab++;
        int need = keep - int(vkc_tsum(ab, tid, cnt));
        uint seen_eq = 0u, placed = 0u;
        for (int j0 = 0; j0 < nh; j0 += 256) {
            int j = j0 + tid;
            bool ok = j < nh;
            uint key = ok ? vkc_okey(y7[vb + j]) : 0u, eq = ok && key == K ? 1u : 0u;
            uint eq_before = vkc_wscan(eq, tid, cnt) + seen_eq;
            uint sel = ok && (key > K || (eq != 0u && eq_before < uint(need))) ? 1u : 0u;
            uint at = vkc_wscan(sel, tid, cnt) + placed;
            if (sel != 0u) for (int k = 0; k < kp; k++) u6[lb + 1 + int(at) * kp + k] = uint(j * kp + k);
            seen_eq += vkc_tsum(eq, tid, cnt);
            placed += vkc_tsum(sel, tid, cnt);
        }
        int base = keep * kp, tn = tail != 0 ? pos - cg * kp + 1 : 0;
        for (int t = tid; t < tn; t += 256) u6[lb + 1 + base + t] = uint(cg * kp + t);
        if (tid == 0) u6[lb] = uint(base + tn);
        return;
    }
    // modes 9-14: the absorbed MLA with the sinks
    const int A_S = p.v[1], A_H = p.v[3], A_Q = p.v[4], A_R = p.v[5], A_V = p.v[6], A_K = p.v[7], A_WIN = p.v[8];
    const int A_CAP = p.v[9], A_LCAP = p.v[10], A_LROW = p.v[11], A_QOFF = p.v[12], A_QROW = p.v[13], A_OOFF = p.v[14];
    const int A_OROW = p.v[15], A_SINK = p.v[17], A_R0 = p.v[18], A_GN = p.v[19];
    const float A_SCALE = as_type<float>(p.v[16]);
    (void)A_S;
    const int scb = A_GN * A_H * (A_K + A_R), clb = scb + A_GN * A_H * A_LCAP, ptb = clb + A_GN * A_H * A_K;
    #define VKC_HY4_N(r, t0, base) ({ int pos_ = s3[0] + (r); int n_; t0 = 0; base = -1; \
        if (A_WIN > 0) { int a_ = pos_ - A_WIN + 1 > 0 ? pos_ - A_WIN + 1 : 0; t0 = a_; n_ = pos_ - a_ + 1; } \
        else if (A_WIN < 0) n_ = pos_ + 1; else { base = (r) * A_LROW + 1; n_ = i4[(r) * A_LROW]; } n_; })
    #define VKC_HY4_T(t0, base, i) ((base) >= 0 ? i4[(base) + (i)] : (t0) + (i))
    #define VKC_HY4_SLOT(t) (A_CAP > 0 ? (t) % A_CAP : (t))
    #define VKC_HY4_BF(at) as_type<float>(((((at) & 1) != 0 ? (u6[(at) >> 1] >> 16) : (u6[(at) >> 1] & 0xffffu))) << 16)
    if (mode == 9) {   // the absorbed query
        int h = int(wg.x), s = int(wg.y), K = A_K, Q = A_Q, R = A_R, V = A_V, KR = K + R;
        if (s >= A_GN || h >= A_H) return;
        int qb = A_QOFF + (A_R0 + s) * A_QROW + h * (Q + R), wk = h * (Q + V) * K, ob = (s * A_H + h) * KR;
        int k = int(wg.z) * 256 + tid;
        if (k < K) {
            float a = 0.0f;
            for (int d = 0; d < Q; d++) a += f0[qb + d] * VKC_HY4_BF(wk + d * K + k);
            y7[ob + k] = a;
        }
        if (wg.z == 0u) for (int d = tid; d < R; d += 256) y7[ob + K + d] = f0[qb + Q + d];
        return;
    }
    if (mode == 10) {   // the scores of 8 KV rows a threadgroup
        int s = int(wg.y), i0 = int(wg.x) * TILE, KR = A_K + A_R, H = A_H;
        if (s >= A_GN) return;
        int t0, base;
        int n = VKC_HY4_N(A_R0 + s, t0, base), nt = n - i0 < TILE ? n - i0 : TILE;
        if (nt <= 0) return;
        for (int i = tid; i < nt * KR; i += 256) { int j = i / KR; sm[i] = f2[VKC_HY4_SLOT(VKC_HY4_T(t0, base, i0 + j)) * KR + i % KR]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int h0 = int(wg.z) * 8, hn = H - h0 < 8 ? H - h0 : 8;
        for (int q = tid; q < hn * nt; q += 256) {
            int h = h0 + q / nt, t = q % nt, ab = (s * H + h) * KR, rbb = t * KR;
            float v = 0.0f;
            for (int k = 0; k < KR; k++) v += y7[ab + k] * sm[rbb + k];
            y7[scb + (s * H + h) * A_LCAP + i0 + t] = v * A_SCALE;
        }
        return;
    }
    if (mode == 11) {   // the softmax with the sink
        int h = int(wg.x), s = int(wg.y);
        if (s >= A_GN || h >= A_H) return;
        int t0, base;
        int n = VKC_HY4_N(A_R0 + s, t0, base), pb = scb + (s * A_H + h) * A_LCAP;
        float m = -3.402823466e+38f;
        for (int t = tid; t < n; t += 256) m = max(m, y7[pb + t]);
        red[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[tid] = max(red[tid], red[tid + off]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sink = f1[A_SINK + h];
        m = max(red[0], sink);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float z = 0.0f;
        for (int t = tid; t < n; t += 256) { float e = exp(y7[pb + t] - m); y7[pb + t] = e; z += e; }
        z = vkc_fsum(z, tid, red) + exp(sink - m);
        float inv = 1.0f / z;
        for (int t = tid; t < n; t += 256) y7[pb + t] *= inv;
        return;
    }
    if (mode == 12) {   // the latent in parts
        int s = int(wg.y), z = int(wg.z);
        int k = int(wg.x) * 64 + (tid & 63), hg = tid >> 6, KR = A_K + A_R, H = A_H, K = A_K;
        if (s >= A_GN) return;
        int t0, base;
        int n = VKC_HY4_N(A_R0 + s, t0, base), a = z * PART, b = n < a + PART ? n : a + PART;
        if (a >= n || k >= K) return;
        int ob = ptb + z * A_GN * H * K;
        for (int h0 = hg * 16; h0 < H; h0 += 64) {
            int nh = H - h0 < 16 ? H - h0 : 16;
            float acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0.0f;
            for (int i = a; i < b; i++) {
                float v = f2[VKC_HY4_SLOT(VKC_HY4_T(t0, base, i)) * KR + k];
                int pr = scb + (s * H + h0) * A_LCAP + i;
                for (int j = 0; j < nh; j++) acc[j] += y7[pr + j * A_LCAP] * v;
            }
            for (int j = 0; j < nh; j++) y7[ob + (s * H + h0 + j) * K + k] = acc[j];
        }
        return;
    }
    if (mode == 13) {   // the parts added in order
        int s = int(wg.y), i = int(wg.x) * 256 + tid, H = A_H, K = A_K;
        if (s >= A_GN || i >= H * K) return;
        int t0, base;
        int n = VKC_HY4_N(A_R0 + s, t0, base), nz = (n + PART - 1) / PART;
        int at = s * H * K + i;
        float a = nz > 0 ? y7[ptb + at] : 0.0f;
        for (int z = 1; z < nz; z++) a += y7[ptb + z * A_GN * H * K + at];
        y7[clb + at] = a;
        return;
    }
    {   // mode 14: the output through each head's V rows
        int h = int(wg.x), s = int(wg.y), K = A_K, V = A_V;
        if (s >= A_GN || h >= A_H) return;
        int wv = h * (A_Q + V) * K + A_Q * K, cb = clb + (s * A_H + h) * K;
        for (int k = tid; k < K; k += 256) sm[k] = y7[cb + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int v = int(wg.z) * 256 + tid;
        if (v < V) {
            float a = 0.0f;
            for (int k = 0; k < K; k++) a += sm[k] * VKC_HY4_BF(wv + v * K + k);
            y5[A_OOFF + (A_R0 + s) * A_OROW + h * V + v] = a;
        }
    }
    #undef VKC_HY4_N
    #undef VKC_HY4_T
    #undef VKC_HY4_SLOT
    #undef VKC_HY4_BF
}

// ---- chain_route.comp: the router's pick (every MoE engine's kind: softmax, sigmoid, sqrt(softplus); a bias that
// picks or one in the logits; group-limited top-k; the K best in rank order, the lower expert on a tie; the weights
// normalized or not, times scale), the shader's threadgroup path (its one-simdgroup path gives the same bits).
struct vkc_route_args { int S, E, K, kind, l_off, l_row, b_off, has_bias, i_off, i_row, w_off, w_row, n_group, topk_group, norm;
                        float temp, scale, norm_eps; int wg; };
kernel void vkc_route(device const float *l [[buffer(0)]], device const float *bias [[buffer(1)]], device int *ids [[buffer(2)]],
                      device float *w [[buffer(3)]], constant vkc_route_args &p [[buffer(15)]],
                      uint3 wgi [[threadgroup_position_in_grid]], uint3 nwg [[threadgroups_per_grid]],
                      uint tidu [[thread_index_in_threadgroup]], uint sgu [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float sc[1024], pk[1024], rv[256], gv[64], wv[32];
    threadgroup int keepg[64], chosen[32], keepi[256];
    const float NEG = -3.402823466e38f;
    int s = int(wgi.x + wgi.y * nwg.x);
    if (s >= p.S) return;
    const int tid = int(tidu), sg = int(sgu), nsg = 8, lb = p.l_off + s * p.l_row;
    #define VKC_RT_A(i) min(i, 1023)
    #define VKC_RT_LOGIT(e) ((l[lb + (e)] + (p.has_bias == 2 ? bias[p.b_off + (e)] : 0.0f)) / p.temp)
    if (p.kind == 0) {
        float m = NEG;
        for (int e = tid; e < p.E; e += 256) m = max(m, VKC_RT_LOGIT(e));
        rv[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) { if (tid < off) rv[tid] = max(rv[tid], rv[tid + off]); threadgroup_barrier(mem_flags::mem_threadgroup); }
        float mx = rv[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        for (int e = tid; e < p.E; e += 256) { float d = VKC_RT_LOGIT(e) - mx; float v = exp(d); sc[e] = v; acc += v; }
        rv[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int off = 128; off > 0; off >>= 1) { if (tid < off) rv[tid] += rv[tid + off]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float sum = rv[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < p.E; e += 256) sc[e] = sc[VKC_RT_A(e)] / sum;
    } else {
        for (int e = tid; e < p.E; e += 256) {
            float v = VKC_RT_LOGIT(e);
            sc[e] = p.kind == 1 ? 1.0f / (1.0f + exp(-v)) : sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < p.E; e += 256) {
        float v = sc[VKC_RT_A(e)];
        if (p.has_bias == 1) v += bias[p.b_off + e];
        pk[e] = isnan(v) ? NEG : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.n_group > 1) {
        int per = p.E / p.n_group;
        if (tid < p.n_group) {
            float b1 = NEG, b2 = NEG;
            for (int e = tid * per; e < tid * per + per; e++) { float v = pk[VKC_RT_A(e)]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
            gv[tid] = b1 + b2; keepg[tid] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0)
            for (int k = 0; k < p.topk_group; k++) {
                int bg = -1; float bv = NEG;
                for (int g = 0; g < p.n_group; g++) if (keepg[g] == 0 && gv[g] > bv) { bv = gv[g]; bg = g; }
                if (bg < 0) break;
                keepg[bg] = 1;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < p.E; e += 256) if (keepg[clamp(e / per, 0, p.n_group - 1)] == 0) pk[e] = NEG;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mine[4];
    for (int j = 0; j < 4; j++) { int e = tid + 256 * j; mine[j] = e < p.E ? pk[VKC_RT_A(e)] : NEG; }
    for (int k = 0; k < p.K; k++) {
        float bv = NEG; int be = 0x7fffffff;
        for (int j = 0; j < 4; j++) { int e = tid + 256 * j; if (mine[j] > bv || (mine[j] == bv && mine[j] > NEG && e < be)) { bv = mine[j]; be = e; } }
        float m = simd_max(bv);
        int me = simd_min(bv == m && m > NEG ? be : 0x7fffffff);
        int h = (k & 1) * 128;
        if (simd_is_first()) { rv[h + min(sg, 127)] = m; keepi[h + min(sg, 127)] = me; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float b = NEG; int c = -1;
        for (int g = 0; g < nsg; g++) {
            float u = rv[h + g]; int ie = keepi[h + g];
            if (u > NEG && ie != 0x7fffffff && (u > b || (u == b && ie < c))) { b = u; c = ie; }
        }
        if (tid == 0) chosen[k] = c;
        for (int j = 0; j < 4; j++) if (c == tid + 256 * j) mine[j] = NEG;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int b = chosen[min(tid, 31)];
    float v = sc[clamp(b, 0, 1023)];
    if (tid < 32) wv[tid] = b >= 0 ? v : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (int k = 0; k < p.K; k++) sum += wv[k];
    float div = sum + p.norm_eps;
    bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.0f;
    if (tid < p.K) {
        float x = wv[tid];
        if (norm) x = x / div;
        ids[p.i_off + s * p.i_row + tid] = b;
        w[p.w_off + s * p.w_row + tid] = x * p.scale;
    }
    #undef VKC_RT_A
    #undef VKC_RT_LOGIT
}
