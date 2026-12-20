// NemoChonk's decode on an Apple GPU (nemochonk_metal.m): a token at a time, the formulas of nemochonk.c's CPU
// engine. Activations and state f32; the weights as the snapshot keeps them (int4g64, int8 rows, f32, MXFP4 experts).
#include <metal_stdlib>
using namespace metal;

static float nc_relu2c(float x, float c) { const float t = c * tanh(x / c); return t > 0.f ? t * t : 0.f; }
static float nc_silu(float x) { return x / (1.f + exp(-x)); }

// a row of W . x: kind 4 int4 (low nibble the even column, value - 8) with an f32 scale per 64 columns, 8 int8 with
// one scale a row, 32 f32; a simdgroup's sum
static float nc_mv_row(device const uchar *w, device const float *s, device const float *x, uint o, uint I, uint kind,
                       uint lane) {
  float acc = 0.f;
  if (kind == 4) {
    device const uchar *wr = w + (ulong)o * (I / 2);
    device const float *sc = s + (ulong)o * (I / 64);
    for (uint i = lane * 8; i < I; i += 256) {
      const packed_uchar4 b = *(device const packed_uchar4 *)(wr + i / 2);
      const float4 x0 = *(device const float4 *)(x + i), x1 = *(device const float4 *)(x + i + 4);
      const float4 w0 = float4(float(b[0] & 15), float(b[0] >> 4), float(b[1] & 15), float(b[1] >> 4)) - 8.f;
      const float4 w1 = float4(float(b[2] & 15), float(b[2] >> 4), float(b[3] & 15), float(b[3] >> 4)) - 8.f;
      acc += (dot(w0, x0) + dot(w1, x1)) * sc[i / 64];
    }
    return simd_sum(acc);
  }
  if (kind == 8) {
    device const char *wr = (device const char *)w + (ulong)o * I;
    for (uint i = lane * 8; i < I; i += 256) {
      const packed_char4 b0 = *(device const packed_char4 *)(wr + i), b1 = *(device const packed_char4 *)(wr + i + 4);
      acc += dot(float4(b0[0], b0[1], b0[2], b0[3]), *(device const float4 *)(x + i)) +
             dot(float4(b1[0], b1[1], b1[2], b1[3]), *(device const float4 *)(x + i + 4));
    }
    return simd_sum(acc) * s[o];
  }
  device const float *wr = (device const float *)w + (ulong)o * I;
  for (uint i = lane * 8; i < I; i += 256)
    acc += dot(*(device const float4 *)(wr + i), *(device const float4 *)(x + i)) +
           dot(*(device const float4 *)(wr + i + 4), *(device const float4 *)(x + i + 4));
  return simd_sum(acc);
}

// y = W . x, one simdgroup a row, 8 rows a threadgroup; add 1 adds to y, act 1 relu2c on the result
struct NcMv { uint I, O, kind, add, act; float clamp; };
kernel void nc_mv(device const uchar *w [[buffer(0)]], device const float *s [[buffer(1)]],
                  device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                  constant NcMv &a [[buffer(4)]],
                  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint o = tg * 8 + sg;
  if (o >= a.O) return;
  float acc = nc_mv_row(w, s, x, o, a.I, a.kind, lane);
  if (a.act) acc = nc_relu2c(acc, a.clamp);
  if (lane == 0) y[o] = a.add ? y[o] + acc : acc;
}

// up to six products in one dispatch (each its matrix, input and output): segment g owns the threadgroups from
// tg0[g], 8 rows each, as nc_mv
struct NcMvm { uint n; uint tg0[7]; uint I[6], O[6], kind[6], act[6]; float clamp; };
#define NC_SEL6(g, p0, p1, p2, p3, p4, p5) ((g) == 0 ? (p0) : (g) == 1 ? (p1) : (g) == 2 ? (p2) : (g) == 3 ? (p3) : (g) == 4 ? (p4) : (p5))
kernel void nc_mvm(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]], device const uchar *w2 [[buffer(2)]],
                   device const uchar *w3 [[buffer(3)]], device const uchar *w4 [[buffer(4)]], device const uchar *w5 [[buffer(5)]],
                   device const float *s0 [[buffer(6)]], device const float *s1 [[buffer(7)]], device const float *s2 [[buffer(8)]],
                   device const float *s3 [[buffer(9)]], device const float *s4 [[buffer(10)]], device const float *s5 [[buffer(11)]],
                   device float *y0 [[buffer(12)]], device float *y1 [[buffer(13)]], device float *y2 [[buffer(14)]],
                   device float *y3 [[buffer(15)]], device float *y4 [[buffer(16)]], device float *y5 [[buffer(17)]],
                   device const float *x0 [[buffer(18)]], device const float *x1 [[buffer(19)]], device const float *x2 [[buffer(20)]],
                   device const float *x3 [[buffer(21)]], device const float *x4 [[buffer(22)]], device const float *x5 [[buffer(23)]],
                   constant NcMvm &a [[buffer(24)]],
                   uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
  uint g = 0;
  while (g + 1 < a.n && tg >= a.tg0[g + 1]) g++;
  const uint o = (tg - a.tg0[g]) * 8 + sg;
  if (o >= a.O[g]) return;
  float v = nc_mv_row(NC_SEL6(g, w0, w1, w2, w3, w4, w5), NC_SEL6(g, s0, s1, s2, s3, s4, s5),
                      NC_SEL6(g, x0, x1, x2, x3, x4, x5), o, a.I[g], a.kind[g], lane);
  if (a.act[g]) v = nc_relu2c(v, a.clamp);
  if (lane == 0) NC_SEL6(g, y0, y1, y2, y3, y4, y5)[o] = v;
}

// nc_mv for widths that are multiples of 512 (int8) or 1024 (int4): a lane reads 16 bytes of each of a simdgroup's
// R rows a step, the x it multiplies loaded once for the R; 4 simdgroups a threadgroup (4 R rows)
#define NC_R 4
kernel void nc_mv_wide(device const uchar *w [[buffer(0)]], device const float *s [[buffer(1)]],
                       device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                       constant NcMv &a [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint o0 = (tg * 4 + sg) * NC_R;
  if (o0 >= a.O) return;
  const uint I = a.I;
  float acc[NC_R] = {0.f};
  if (a.kind == 4) {
    const uint rb = I / 2, ng = I / 64;
    for (uint i = lane * 32; i < I; i += 1024) {
      float4 xv[8];
      for (uint j = 0; j < 8; j++) xv[j] = *(device const float4 *)(x + i + 4 * j);
      for (uint r = 0; r < NC_R; r++) {
        const uint o = o0 + r;
        if (o >= a.O) break;
        device const packed_uchar4 *b = (device const packed_uchar4 *)(w + (ulong)o * rb + i / 2);
        float t = 0.f;
        for (uint j = 0; j < 4; j++) {
          const packed_uchar4 q = b[j];
          t += dot(float4(float(q[0] & 15), float(q[0] >> 4), float(q[1] & 15), float(q[1] >> 4)) - 8.f, xv[2 * j]) +
               dot(float4(float(q[2] & 15), float(q[2] >> 4), float(q[3] & 15), float(q[3] >> 4)) - 8.f, xv[2 * j + 1]);
        }
        acc[r] += t * s[(ulong)o * ng + i / 64];
      }
    }
  } else {
    for (uint i = lane * 16; i < I; i += 512) {
      float4 xv[4];
      for (uint j = 0; j < 4; j++) xv[j] = *(device const float4 *)(x + i + 4 * j);
      for (uint r = 0; r < NC_R; r++) {
        const uint o = o0 + r;
        if (o >= a.O) break;
        device const packed_char4 *b = (device const packed_char4 *)(w + (ulong)o * I + i);
        float t = 0.f;
        for (uint j = 0; j < 4; j++) { const packed_char4 q = b[j]; t += dot(float4(q[0], q[1], q[2], q[3]), xv[j]); }
        acc[r] += t;
      }
    }
  }
  for (uint r = 0; r < NC_R; r++) {
    const uint o = o0 + r;
    if (o >= a.O) break;
    float v = simd_sum(acc[r]);
    if (a.kind == 8) v *= s[o];
    if (a.act) v = nc_relu2c(v, a.clamp);
    if (lane == 0) y[o] = a.add ? y[o] + v : v;
  }
}

// a threadgroup's sum (every thread gets it)
static float nc_tg_sum(float v, threadgroup float *part, uint t, uint n, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float u = lane < (n + 31) / 32 ? part[lane] : 0.f;
    u = simd_sum(u);
    if (lane == 0) part[32] = u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// the wide residual read (out = sum_s f[s] S[s]), then RMSNorm with w; one threadgroup
struct NcRd { uint D; float eps, f0, f1, f2; };
kernel void nc_rdrms(device const float *S [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *out [[buffer(2)]], constant NcRd &a [[buffer(3)]],
                     uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  float ss = 0.f;
  for (uint d = t; d < a.D; d += n) {
    const float v = ((0.f + a.f0 * S[d]) + a.f1 * S[a.D + d]) + a.f2 * S[2 * a.D + d];
    out[d] = v; ss += v * v;
  }
  ss = nc_tg_sum(ss, part, t, n, lane, sg);
  const float r = 1.f / sqrt(ss / a.D + a.eps);
  for (uint d = t; d < a.D; d += n) out[d] = out[d] * r * w[d];
}

// RMSNorm in place (w, or none); one threadgroup
struct NcRms { uint n; float eps; uint hasw; };
kernel void nc_rms(device float *x [[buffer(0)]], device const float *w [[buffer(1)]], constant NcRms &a [[buffer(2)]],
                   uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  float ss = 0.f;
  for (uint d = t; d < a.n; d += n) ss += x[d] * x[d];
  ss = nc_tg_sum(ss, part, t, n, lane, sg);
  const float r = 1.f / sqrt(ss / a.n + a.eps);
  for (uint d = t; d < a.n; d += n) x[d] = x[d] * r * (a.hasw ? w[d] : 1.f);
}

// the GDP mixer's argument: v's width, the Householder-like updates a head, the RMSNorm's eps
struct NcGdp { uint dv, nh; float eps; };

// the GDP mixer's recurrence, a head a threadgroup of 128 (dk 128: four columns a lane): its three convolutions first
// (their histories shifted once, by the threadgroup) into threadgroup memory, from the products' raw q, k, v; the
// state decays, nh Householder-like rank-one updates with the normalized keys, then read by the normalized query,
// gated, RMSNorm
static float nc_conv1(device const float *x, device float *h, device const float *w, uint c) {
  device const float *wc = w + (ulong)c * 4;
  device float *hc = h + (ulong)c * 3;
  const float xc = x[c];
  const float y = wc[0] * hc[0] + wc[1] * hc[1] + wc[2] * hc[2] + wc[3] * xc;
  hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = xc;
  return nc_silu(y);
}
kernel void nc_gdpc(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                    device const float *v [[buffer(2)]], device const float *gt [[buffer(3)]],
                    device const float *dec [[buffer(4)]], device const float *beta [[buffer(5)]],
                    device const float *A [[buffer(6)]], device const float *dtb [[buffer(7)]],
                    device const float *onorm [[buffer(8)]], device float *st [[buffer(9)]],
                    device float *y [[buffer(10)]], constant NcGdp &a [[buffer(11)]],
                    device float *hq [[buffer(12)]], device float *hk [[buffer(13)]], device float *hv [[buffer(14)]],
                    device const float *cq [[buffer(15)]], device const float *ck [[buffer(16)]], device const float *cv [[buffer(17)]],
                    uint h [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint dk = 128, dv = a.dv, nh = a.nh;
  threadgroup float ys[256], qs[128], ks[512], vs[1024];
  for (uint c = t; c < dk; c += 128) qs[c] = nc_conv1(q, hq, cq, h * dk + c);
  for (uint c = t; c < nh * dk; c += 128) ks[c] = nc_conv1(k, hk, ck, h * nh * dk + c);
  for (uint c = t; c < nh * dv; c += 128) vs[c] = nc_conv1(v, hv, cv, h * nh * dv + c);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 qv = *(threadgroup const float4 *)(qs + lane * 4);
  qv *= (1.f / sqrt((float)dk)) / sqrt(simd_sum(dot(qv, qv)) + 1e-6f);
  float4 kv[4]; float bt[4], vv[4];
  for (uint j = 0; j < nh; j++) {
    float4 kk = *(threadgroup const float4 *)(ks + j * dk + lane * 4);
    kv[j] = kk * (1.f / sqrt(simd_sum(dot(kk, kk)) + 1e-6f));
    bt[j] = 1.f / (1.f + exp(-beta[h * nh + j]));
  }
  const float dx = dec[h] + dtb[h];
  const float sp = dx > 20.f ? dx : log(1.f + exp(dx));
  const float al = exp(-exp(A[h]) * sp);
  for (uint r = sg; r < dv; r += 4) {
    device float4 *row = (device float4 *)(st + ((ulong)h * dv + r) * dk) + lane;
    float4 s = *row * al;
    for (uint j = 0; j < nh; j++) vv[j] = vs[j * dv + r];
    for (uint j = 0; j < nh; j++) {
      const float u = simd_sum(dot(s, kv[j]));
      s += (bt[j] * (vv[j] - u)) * kv[j];
    }
    *row = s;
    const float yy = simd_sum(dot(s, qv));
    if (lane == 0) ys[r] = yy * nc_silu(gt[h * dv + r]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float ss = 0.f;
    for (uint r = lane; r < dv; r += 32) ss += ys[r] * ys[r];
    ss = simd_sum(ss);
    const float rr = 1.f / sqrt(ss / dv + a.eps);
    for (uint r = lane; r < dv; r += 32) y[h * dv + r] = ys[r] * rr * onorm[h * dv + r];
  }
}

// the wide residual's write (S = S r + U w), then up to two of the next reads, each RMS-normed by its weights; one
// threadgroup (a thread writes and reads the same columns)
struct NcWrrd { uint D, nread; float eps, w0, w1, w2, r0, r1, r2, f0, f1, f2, g0, g1, g2; };
kernel void nc_wrrd(device float *S [[buffer(0)]], device const float *U [[buffer(1)]],
                    device float *o1 [[buffer(2)]], device const float *n1 [[buffer(3)]],
                    device float *o2 [[buffer(4)]], device const float *n2 [[buffer(5)]], constant NcWrrd &a [[buffer(6)]],
                    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  const uint D = a.D;
  float ss1 = 0.f, ss2 = 0.f;
  for (uint d = t; d < D; d += n) {
    const float u = U[d];
    const float s0 = S[d] * a.r0 + u * a.w0, s1 = S[D + d] * a.r1 + u * a.w1, s2 = S[2 * D + d] * a.r2 + u * a.w2;
    S[d] = s0; S[D + d] = s1; S[2 * D + d] = s2;
    if (a.nread > 0) { const float v = ((0.f + a.f0 * s0) + a.f1 * s1) + a.f2 * s2; o1[d] = v; ss1 += v * v; }
    if (a.nread > 1) { const float v = ((0.f + a.g0 * s0) + a.g1 * s1) + a.g2 * s2; o2[d] = v; ss2 += v * v; }
  }
  if (a.nread == 0) return;
  ss1 = nc_tg_sum(ss1, part, t, n, lane, sg);
  const float r1 = 1.f / sqrt(ss1 / D + a.eps);
  for (uint d = t; d < D; d += n) o1[d] = o1[d] * r1 * n1[d];
  if (a.nread < 2) return;
  ss2 = nc_tg_sum(ss2, part, t, n, lane, sg);
  const float r2 = 1.f / sqrt(ss2 / D + a.eps);
  for (uint d = t; d < D; d += n) o2[d] = o2[d] * r2 * n2[d];
}

// attention, one K/V head for H query heads of hd 256: the scores of key i (the sel's, or i itself) for every head,
// a simdgroup a key
struct NcAtt { uint T, H, hd, kd, sel; float sc; };
kernel void nc_att_score(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                         device const int *sel [[buffer(2)]], device float *p [[buffer(3)]],
                         constant NcAtt &a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint i = tg * 8 + sg;
  if (i >= a.T) return;
  const uint t = a.sel ? (uint)sel[i] : i;
  device const float *kt = kc + (ulong)t * a.kd;
  const float4 k0 = *(device const float4 *)(kt + lane * 8), k1 = *(device const float4 *)(kt + lane * 8 + 4);
  for (uint h = 0; h < a.H; h++) {
    device const float *qh = q + h * a.hd + lane * 8;
    const float d = simd_sum(dot(k0, *(device const float4 *)qh) + dot(k1, *(device const float4 *)(qh + 4)));
    if (lane == 0) p[h * a.T + i] = d * a.sc;
  }
}
// a head's softmax, a threadgroup a head
kernel void nc_att_soft(device float *p [[buffer(0)]], constant NcAtt &a [[buffer(1)]],
                        uint h [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                        uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  device float *ph = p + (ulong)h * a.T;
  float mx = -INFINITY;
  for (uint i = t; i < a.T; i += n) mx = max(mx, ph[i]);
  mx = simd_max(mx);
  if (lane == 0) part[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) { float u = lane < (n + 31) / 32 ? part[lane] : -INFINITY; u = simd_max(u); if (lane == 0) part[32] = u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.f;
  for (uint i = t; i < a.T; i += n) { const float e = exp(ph[i] - mx); ph[i] = e; s += e; }
  s = nc_tg_sum(s, part, t, n, lane, sg);
  for (uint i = t; i < a.T; i += n) ph[i] = ph[i] / s;
}
// o[h][c] = sum_i p[h][i] v[t_i][c], a thread an output
kernel void nc_att_out(device const float *p [[buffer(0)]], device const float *vc [[buffer(1)]],
                       device const int *sel [[buffer(2)]], device float *o [[buffer(3)]],
                       constant NcAtt &a [[buffer(4)]], uint g [[thread_position_in_grid]]) {
  if (g >= a.H * a.hd) return;
  const uint h = g / a.hd, c = g % a.hd;
  device const float *ph = p + (ulong)h * a.T;
  float acc = 0.f;
  for (uint i = 0; i < a.T; i++) { const uint t = a.sel ? (uint)sel[i] : i; acc += ph[i] * vc[(ulong)t * a.kd + c]; }
  o[g] = acc;
}

// ---- the sparse attention's indexer (nemochonk.c dsa_select) ----
static float nc_e4m3(float v) {
  if (isnan(v)) return v;
  const float a = min(fabs(v), 448.f);
  if (a == 0.f) return 0.f;
  int e; frexp(a, e); e -= 1;
  const float step = e < -6 ? ldexp(1.f, -9) : ldexp(1.f, e - 3);
  const float r = min(rint(a / step) * step, 448.f);
  return v < 0.f ? -r : r;
}
static float nc_ue8m0(float amax) { uint u = as_type<uint>(amax / 448.f); u = (u + 0x007FFFFFu) & 0x7F800000u; return as_type<float>(u); }
static float nc_bf16r(float v) { uint u = as_type<uint>(v); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; return as_type<float>(u); }

// LayerNorm with a bias, eps 1e-6; one threadgroup
kernel void nc_ln(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                  device const float *b [[buffer(2)]], device float *y [[buffer(3)]], constant uint &N [[buffer(4)]],
                  uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  float m = 0.f;
  for (uint i = t; i < N; i += n) m += x[i];
  m = nc_tg_sum(m, part, t, n, lane, sg) / N;
  float v = 0.f;
  for (uint i = t; i < N; i += n) { const float d = x[i] - m; v += d * d; }
  v = nc_tg_sum(v, part, t, n, lane, sg) / N;
  const float r = 1.f / sqrt(v + 1e-6f);
  for (uint i = t; i < N; i += n) y[i] = (x[i] - m) * r * w[i] + b[i];
}
// the key at pos: LayerNorm, bf16, e4m3 under its power-of-two scale, to the cache; one threadgroup of IHD (128)
kernel void nc_dsa_key(device const float *k [[buffer(0)]], device const float *w [[buffer(1)]],
                       device const float *b [[buffer(2)]], device float *k8 [[buffer(3)]],
                       device float *ks [[buffer(4)]], constant uint &pos [[buffer(5)]],
                       uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  const float x = k[t];
  const float m = nc_tg_sum(x, part, t, n, lane, sg) / n;
  const float d = x - m;
  const float v = nc_tg_sum(d * d, part, t, n, lane, sg) / n;
  const float y = nc_bf16r(d * (1.f / sqrt(v + 1e-6f)) * w[t] + b[t]);
  float am = simd_max(fabs(y));
  if (lane == 0) part[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) { float u = lane < (n + 31) / 32 ? part[lane] : 0.f; u = simd_max(u); if (lane == 0) part[32] = u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float s = nc_ue8m0(part[32]);
  k8[(ulong)pos * n + t] = s > 0.f ? nc_e4m3(y / s) : 0.f;
  if (t == 0) ks[pos] = s;
}
// the query's heads to e4m3 under their scales and the heads' weights: a simdgroup a head (IHD 128)
struct NcDsa { uint T, IH, IHD; };
kernel void nc_dsa_q(device float *q [[buffer(0)]], device const float *w [[buffer(1)]], device float *wq [[buffer(2)]],
                     constant NcDsa &a [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  if (sg >= a.IH) return;
  device float *qh = q + sg * a.IHD;
  float am = 0.f;
  for (uint c = lane; c < a.IHD; c += 32) am = max(am, fabs(qh[c]));
  am = simd_max(am);
  const float qs = nc_ue8m0(am);
  for (uint c = lane; c < a.IHD; c += 32) qh[c] = qs > 0.f ? nc_e4m3(qh[c] / qs) : 0.f;
  if (lane == 0) wq[sg] = w[sg] * qs / sqrt((float)a.IHD) / sqrt((float)a.IH);
}
// the logits of the keys: sum_h wq[h] relu(q_h . k8_t), times the key's scale; a simdgroup a key
kernel void nc_dsa_logit(device const float *q [[buffer(0)]], device const float *wq [[buffer(1)]],
                         device const float *k8 [[buffer(2)]], device const float *ks [[buffer(3)]],
                         device float *lg [[buffer(4)]], constant NcDsa &a [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg * 8 + sg;
  if (t >= a.T) return;
  device const float *kt = k8 + (ulong)t * a.IHD;
  float s = 0.f;
  for (uint h = 0; h < a.IH; h++) {
    float d = 0.f;
    for (uint c = lane; c < a.IHD; c += 32) d += q[h * a.IHD + c] * kt[c];
    d = simd_sum(d);
    s += wq[h] * max(d, 0.f);
  }
  if (lane == 0) lg[t] = s * ks[t];
}

// ---- the routed experts, MXFP4 (low nibble the even column; e2m1; a ue8m0 exponent per 32 columns), from the slots:
// a slot [w1 I x L/2][s1 I x L/32][w2 L x I/2][s2 L x I/32] ----
constant float NC_MX4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
static float nc_mx_row(device const uchar *w, device const uchar *e8, device const float *x, uint I, uint lane) {
  float acc = 0.f;
  for (uint i = lane * 8; i < I; i += 256) {
    const packed_uchar4 b = *(device const packed_uchar4 *)(w + i / 2);
    const float4 x0 = *(device const float4 *)(x + i), x1 = *(device const float4 *)(x + i + 4);
    const float4 w0 = float4(NC_MX4[b[0] & 15], NC_MX4[b[0] >> 4], NC_MX4[b[1] & 15], NC_MX4[b[1] >> 4]);
    const float4 w1 = float4(NC_MX4[b[2] & 15], NC_MX4[b[2] >> 4], NC_MX4[b[3] & 15], NC_MX4[b[3] >> 4]);
    acc += (dot(w0, x0) + dot(w1, x1)) * as_type<float>(uint(e8[i / 32]) << 23);
  }
  return simd_sum(acc);
}
struct NcEx { uint L, I, K; float clamp; ulong stride; uint slot[16]; float wt[16]; };
// h[k][r] = relu2c(w1_k[r] . lat): a simdgroup a row, the grid (I / 8, K)
kernel void nc_ex1(device const uchar *slots [[buffer(0)]], device const float *lat [[buffer(1)]],
                   device float *h [[buffer(2)]], constant NcEx &a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg.x * 8 + sg, k = tg.y;
  if (r >= a.I) return;
  device const uchar *base = slots + (ulong)a.slot[k] * a.stride;
  const ulong w1b = (ulong)a.I * (a.L / 2);
  const float v = nc_mx_row(base + (ulong)r * (a.L / 2), base + w1b + (ulong)r * (a.L / 32), lat, a.L, lane);
  if (lane == 0) h[k * a.I + r] = nc_relu2c(v, a.clamp);
}
// acc[o] = sum_k wt[k] (w2_k[o] . h[k]): a simdgroup a row
kernel void nc_ex2(device const uchar *slots [[buffer(0)]], device const float *h [[buffer(1)]],
                   device float *acc [[buffer(2)]], constant NcEx &a [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint o = tg * 8 + sg;
  if (o >= a.L) return;
  const ulong w1b = (ulong)a.I * (a.L / 2), s1b = (ulong)a.I * (a.L / 32), w2b = (ulong)a.L * (a.I / 2);
  float s = 0.f;
  for (uint k = 0; k < a.K; k++) {
    device const uchar *base = slots + (ulong)a.slot[k] * a.stride + w1b + s1b;
    const float v = nc_mx_row(base + (ulong)o * (a.I / 2), base + w2b + (ulong)o * (a.I / 32), h + k * a.I, a.I, lane);
    s += a.wt[k] * v;
  }
  if (lane == 0) acc[o] = s;
}

// the same two products with the experts read where the file's mapping holds them (a view an expert, the
// layout of a slot): the K experts' buffers bound at 4.., the offset of each expert's w1 in its own
struct NcExV { uint L, I, K; float clamp; ulong off[16]; float wt[16]; };
#define NC_EXB device const uchar *b0 [[buffer(4)]], device const uchar *b1 [[buffer(5)]], device const uchar *b2 [[buffer(6)]], \
  device const uchar *b3 [[buffer(7)]], device const uchar *b4 [[buffer(8)]], device const uchar *b5 [[buffer(9)]], \
  device const uchar *b6 [[buffer(10)]], device const uchar *b7 [[buffer(11)]], device const uchar *b8 [[buffer(12)]], \
  device const uchar *b9 [[buffer(13)]], device const uchar *b10 [[buffer(14)]], device const uchar *b11 [[buffer(15)]]
static device const uchar *nc_pick(uint k, device const uchar *b0, device const uchar *b1, device const uchar *b2,
                                   device const uchar *b3, device const uchar *b4, device const uchar *b5,
                                   device const uchar *b6, device const uchar *b7, device const uchar *b8,
                                   device const uchar *b9, device const uchar *b10, device const uchar *b11) {
  switch (k) { case 0: return b0; case 1: return b1; case 2: return b2; case 3: return b3; case 4: return b4;
    case 5: return b5; case 6: return b6; case 7: return b7; case 8: return b8; case 9: return b9; case 10: return b10; default: return b11; }
}
kernel void nc_ex1v(device const float *lat [[buffer(1)]], device float *h [[buffer(2)]], constant NcExV &a [[buffer(3)]],
                    NC_EXB, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg.x * 8 + sg, k = tg.y;
  if (r >= a.I) return;
  device const uchar *base = nc_pick(k, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11) + a.off[k];
  const ulong w1b = (ulong)a.I * (a.L / 2);
  const float v = nc_mx_row(base + (ulong)r * (a.L / 2), base + w1b + (ulong)r * (a.L / 32), lat, a.L, lane);
  if (lane == 0) h[k * a.I + r] = nc_relu2c(v, a.clamp);
}
kernel void nc_ex2v(device const float *h [[buffer(1)]], device float *acc [[buffer(2)]], constant NcExV &a [[buffer(3)]],
                    NC_EXB, uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint o = tg * 8 + sg;
  if (o >= a.L) return;
  const ulong w1b = (ulong)a.I * (a.L / 2), s1b = (ulong)a.I * (a.L / 32), w2b = (ulong)a.L * (a.I / 2);
  float s = 0.f;
  for (uint k = 0; k < a.K; k++) {
    device const uchar *base = nc_pick(k, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11) + a.off[k] + w1b + s1b;
    const float v = nc_mx_row(base + (ulong)o * (a.I / 2), base + w2b + (ulong)o * (a.I / 32), h + k * a.I, a.I, lane);
    s += a.wt[k] * v;
  }
  if (lane == 0) acc[o] = s;
}
