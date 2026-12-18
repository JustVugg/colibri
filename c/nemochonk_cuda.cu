/* nemochonk_cuda.cu: NemoChonk's token on a CUDA device: the weights on the card
 * once, every phase between two products fused, the experts a layer in two launches.
 *
 *   - a GDP layer: q k v and the output gate one int4g64 product (the rows concatenated), the decay and beta gates one
 *     f32 product, then one kernel a head: the causal convolution and SiLU, the L2 norms, the decay, the three
 *     Householder steps on the state (on the card from token to token), the read, the gate and the grouped RMSNorm;
 *     then the output product;
 *   - the residual's write and the next read with its RMSNorm (two reads where a MoE block wants the shortcut) one
 *     kernel;
 *   - a MoE block: the shared expert, the router (sigmoid, bias, top k, normalized weights) whose picks the host reads,
 *     the latent down product, the experts' w1 for every pick in one launch, their w2 in another, the weighted sum and
 *     the latent norm in one block, the up product added onto the shared expert's;
 *   - the experts held in a cache of slots on the card, least recently used out; a missing one copied from the host's
 *     mapping through a pinned staging buffer.
 * Sums in f32 as the CPU path; the bits differ by summation order. */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <time.h>
#include "nemochonk.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "nemochonk cuda: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define KMAX 16

struct DMat { int kind, O, I; const uint8_t *q; const float *s; const float *f; };
struct DBlock {
    DMat qkvg, gates, wo, qkv, w1, w2, gate, down, up, sw1, sw2;
    float *att_norm, *ffn_norm, *sc_norm, *qconv, *kconv, *vconv, *A, *dtb, *onorm, *bias, *renorm;
    float *hq, *hk, *hv, *st, *kc, *vc;
    int *slot_of;          /* host: expert -> slot, -1 none */
};
static struct {
    DBlock *b;
    DMat out;
    float *norm;
    float *S, *x, *sc, *U, *P, *G, *Y, *lat, *lat2, *H, *O, *logits, *tv; int *ti;
    float *route;          /* mapped: ids (as int) then weights */
    uint8_t *slots; size_t slot_bytes; int nslots, clock;
    int *slot_layer, *slot_exp, *slot_used, *slot_claim, next_free, hand;
    uint8_t *stage; float *h_emb, *h_lat, *h_O, *d_emb, *d_lat, *h_tv, *d_tv; int *h_ti, *d_ti; double gpu_share; long long cpu_n; int q8; uint32_t *use; int8_t *xq, *hq; float *xqs, *hqs; int *xqsum, *hqsum;
    cudaStream_t st;
    long long hits, misses;
} D;

static void *dmalloc(size_t n) { void *p; CK(cudaMalloc(&p, n ? n : 4)); return p; }
/* host to device through a pinned buffer: the file's mapping is not a source the driver takes */
#define h2d(d, s, n) h2d_((d), (s), (n), __LINE__)
static void h2d_(void *dst, const void *src, size_t n, int line) {
    static uint8_t *bounce; const size_t B = 64u << 20;
    if (!src || !dst) { fprintf(stderr, "nemochonk cuda: a null copy (%p <- %p, %zu bytes) at line %d\n", dst, src, n, line); exit(1); }
    if (!bounce) CK(cudaHostAlloc((void **)&bounce, B, 0));
    for (size_t o = 0; o < n; o += B) {
        const size_t c = n - o < B ? n - o : B;
        memcpy(bounce, (const uint8_t *)src + o, c);
        CK(cudaMemcpy((uint8_t *)dst + o, bounce, c, cudaMemcpyHostToDevice));
    }
}
static void *dup(const void *h, size_t n) { void *p = dmalloc(n); h2d(p, h, n); return p; }
static float *dupf(const float *h, size_t n) { return (float *)dup(h, n * 4); }
static float *dzero(size_t n) { float *p = (float *)dmalloc(n * 4); CK(cudaMemset(p, 0, n * 4)); return p; }

static size_t mat_qbytes(const Mat *m) { return m->kind == 4 ? (size_t)m->O * m->I / 2 : (size_t)m->O * m->I; }
static size_t mat_sfloats(const Mat *m) { return m->kind == 4 ? (size_t)m->O * (m->I / 64) : (size_t)m->O; }
/* one device matrix from several of the same input width and format, their rows one after another */
static DMat dcat(const Mat *const *ms, int n) {
    DMat d = {}; d.kind = ms[0]->kind; d.I = ms[0]->I;
    size_t qb = 0, sf = 0;
    for (int i = 0; i < n; i++) { d.O += ms[i]->O; if (d.kind != 32) { qb += mat_qbytes(ms[i]); sf += mat_sfloats(ms[i]); } else qb += (size_t)ms[i]->O * ms[i]->I * 4; }
    if (d.kind == 32) {
        float *f = (float *)dmalloc(qb); size_t o = 0;
        for (int i = 0; i < n; i++) { size_t b = (size_t)ms[i]->O * ms[i]->I * 4; h2d((char *)f + o, ms[i]->f, b); o += b; }
        d.f = f; return d;
    }
    uint8_t *q = (uint8_t *)dmalloc(qb); float *s = (float *)dmalloc(sf * 4); size_t oq = 0, os = 0;
    for (int i = 0; i < n; i++) {
        h2d(q + oq, ms[i]->q, mat_qbytes(ms[i])); oq += mat_qbytes(ms[i]);
        h2d(s + os, ms[i]->s, mat_sfloats(ms[i]) * 4); os += mat_sfloats(ms[i]);
    }
    d.q = q; d.s = s; return d;
}
static DMat dmat(const Mat *m) { const Mat *a[1] = {m}; return dcat(a, 1); }

/* ---- kernels ---- */
struct ExP { const uint8_t *w1[KMAX], *s1[KMAX], *w2[KMAX], *s2[KMAX]; int k[KMAX]; };   /* blockIdx.y -> the pick */

__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float relu2c(float x, float c) { float t = c * tanhf(x / c); return t > 0.f ? t * t : 0.f; }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* y[O] (=, relu2c, +=) W x: a warp a row, 8 rows a block, x in shared memory */
enum { EP_STORE = 0, EP_RELU2C = 1, EP_ADD = 2 };
__device__ __forceinline__ void ep_store(float *y, int r, float v, int ep, float c) {
    if (ep == EP_RELU2C) v = relu2c(v, c);
    if (ep == EP_ADD) y[r] += v; else y[r] = v;
}
__global__ void k_gemv_i4(float *y, const float *__restrict__ x, const uint8_t *__restrict__ q, const float *__restrict__ s, int O, int I, int ep, float c) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const int nu = I / 32;   /* 16 bytes, 32 weights a load; a group of 64 two loads */
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * (I / 2));
    const float *sr = s + (size_t)r * (I / 64);
    float acc = 0.f;
    for (int u = lane; u < nu; u += 32) {
        const uint4 v = __ldg(w + u); const float *xv = xs + u * 32; float a = 0.f;
        const unsigned ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const unsigned by = (ww[k] >> (8 * b)) & 255u;
                a += xv[k * 8 + b * 2] * (float)((int)(by & 15u) - 8) + xv[k * 8 + b * 2 + 1] * (float)((int)(by >> 4) - 8);
            }
        }
        acc += a * __ldg(sr + (u >> 1));
    }
    acc = wsum(acc);
    if (!lane) ep_store(y, r, acc, ep, c);
}
/* ---- the 4-bit products: the input as int8 a block of 32 (one scale, amax / 127) in
 * shared memory, the weights' nibbles to int8 and dp4a; the scales once a block ---- */
__device__ __forceinline__ void quant_x(const float *x, int I, int8_t *xq, float *xs, int *xsum) {
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int b = threadIdx.x >> 5; b < I / 32; b += nw) {
        const float v = x[b * 32 + lane];
        const float am = wmax(fabsf(v)), sc = am / 127.f;
        const int q = sc > 0.f ? __float2int_rn(v / sc) : 0;
        xq[b * 32 + lane] = (int8_t)q;
        const float sq = wsum((float)q);
        if (!lane) { xs[b] = sc; xsum[b] = (int)sq; }
    }
}
/* 8 nibbles (a word) -> their int8 values from the 16-byte table t, the even columns' (low nibbles) and the odd ones' */
__device__ __forceinline__ int lut4(uint32_t i, const uint32_t t[4]) {   /* i: four indices, one a byte */
    const uint32_t sel = (i & 0xFu) | ((i >> 4) & 0xF0u) | ((i >> 8) & 0xF00u) | ((i >> 12) & 0xF000u);
    const uint32_t a = __byte_perm(t[0], t[1], sel & 0x7777u), b = __byte_perm(t[2], t[3], sel & 0x7777u);
    const uint32_t m = ((i >> 3) & 0x01010101u) * 0xFFu;
    return (int)((a & ~m) | (b & m));
}
/* the dot of a 32-weight block (uint4, low nibble the even column) with xq's block: raw nibbles (int4g64: 0..15) */
__device__ __forceinline__ int dot32_u4(uint4 w, const int8_t *xb) {
    const int4 x0 = *reinterpret_cast<const int4 *>(xb), x1 = *reinterpret_cast<const int4 *>(xb + 16);
    const int xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w}; int d = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int xe = __byte_perm(xa[2 * k], xa[2 * k + 1], 0x6420), xo = __byte_perm(xa[2 * k], xa[2 * k + 1], 0x7531);
        d = __dp4a((int)(ww[k] & 0x0F0F0F0Fu), xe, d);
        d = __dp4a((int)((ww[k] >> 4) & 0x0F0F0F0Fu), xo, d);
    }
    return d;
}
__device__ __forceinline__ int dot32_mx(uint4 w, const int8_t *xb, const uint32_t t[4]) {   /* E2M1 x 2 as int8 */
    const int4 x0 = *reinterpret_cast<const int4 *>(xb), x1 = *reinterpret_cast<const int4 *>(xb + 16);
    const int xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w}; int d = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int xe = __byte_perm(xa[2 * k], xa[2 * k + 1], 0x6420), xo = __byte_perm(xa[2 * k], xa[2 * k + 1], 0x7531);
        d = __dp4a(lut4(ww[k] & 0x0F0F0F0Fu, t), xe, d);
        d = __dp4a(lut4((ww[k] >> 4) & 0x0F0F0F0Fu, t), xo, d);
    }
    return d;
}
#define MX_T0 0x03020100u   /* E2M1 x 2: 0 1 2 3 | 4 6 8 12 | 0 -1 -2 -3 | -4 -6 -8 -12 */
#define MX_T1 0x0C080604u
#define MX_T2 0xFDFEFF00u
#define MX_T3 0xF4F8FAFCu
__global__ void k_gemv_q4(float *y, const float *__restrict__ x, const uint8_t *__restrict__ q, const float *__restrict__ s, int O, int I, int ep, float c) {
    extern __shared__ __align__(16) uint8_t smq[];
    int8_t *xq = (int8_t *)smq; float *xs = (float *)(smq + I); int *xsum = (int *)(xs + I / 32);
    quant_x(x, I, xq, xs, xsum);
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * (I / 2));
    const float *sr = s + (size_t)r * (I / 64);
    float acc = 0.f;
    for (int u = lane; u < I / 32; u += 32) {
        const int d = dot32_u4(__ldg(w + u), xq + u * 32) - 8 * xsum[u];
        acc += (float)d * xs[u] * __ldg(sr + (u >> 1));
    }
    acc = wsum(acc);
    if (!lane) ep_store(y, r, acc, ep, c);
}
/* the input as int8 once a product (its blocks of 32: values, scale, sum) */
__global__ void k_q8(const float *x, int I, int8_t *xq, float *xs, int *xsum) {
    const int lane = threadIdx.x & 31, b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= I / 32) return;
    const float v = x[b * 32 + lane];
    const float am = wmax(fabsf(v)), sc = am / 127.f;
    const int q = sc > 0.f ? __float2int_rn(v / sc) : 0;
    xq[b * 32 + lane] = (int8_t)q;
    const float sq = wsum((float)q);
    if (!lane) { xs[b] = sc; xsum[b] = (int)sq; }
}
__global__ void k_gemv_q4p(float *y, const int8_t *__restrict__ xq, const float *__restrict__ xs, const int *__restrict__ xsum,
                           const uint8_t *__restrict__ q, const float *__restrict__ s, int O, int I, int ep, float c, float *y2) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * (I / 2));
    const float *sr = s + (size_t)r * (I / 64);
    float acc = 0.f;
    for (int u = lane; u < I / 32; u += 32) {
        const int d = dot32_u4(__ldg(w + u), xq + u * 32) - 8 * __ldg(xsum + u);
        acc += (float)d * __ldg(xs + u) * __ldg(sr + (u >> 1));
    }
    acc = wsum(acc);
    if (!lane) { ep_store(y, r, acc, ep, c); if (y2) y2[r] = acc; }   /* y2: the host's mapped copy (the CPU's experts) */
}
/* the token's row into the three streams, from the host's mapped buffer */
__global__ void k_embed(float *S, const float *e, int D) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) { const float v = e[d]; S[d] = v; S[D + d] = v; S[2 * D + d] = v; }
}
/* bf16 weights as the file has them, the sums in f32 (the router: its logits the f32 ones) */
__global__ void k_gemv_bf16(float *y, const float *__restrict__ x, const uint16_t *__restrict__ W, int O, int I) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(W + (size_t)r * I);
    float acc = 0.f;
    for (int u = lane; u < I / 8; u += 32) {
        const uint4 v = __ldg(w + u); const unsigned ww[4] = {v.x, v.y, v.z, v.w}; const float *xv = xs + u * 8;
#pragma unroll
        for (int k = 0; k < 4; k++) acc += __uint_as_float(ww[k] << 16) * xv[2 * k] + __uint_as_float(ww[k] & 0xFFFF0000u) * xv[2 * k + 1];
    }
    acc = wsum(acc);
    if (!lane) y[r] = acc;
}

__global__ void k_ex1q(const float *lat, float *H, ExP p, int L, int I, float c) {
    extern __shared__ __align__(16) uint8_t smq[];
    int8_t *xq = (int8_t *)smq; float *xs = (float *)(smq + L); int *xsum = (int *)(xs + L / 32);
    quant_x(lat, L, xq, xs, xsum);
    __syncthreads();
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int e = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= I) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w1[e] + (size_t)r * (L / 2)); const uint8_t *sc = p.s1[e] + (size_t)r * (L / 32);
    float acc = 0.f;
    for (int u = lane; u < L / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * xs[u] * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) H[(size_t)p.k[e] * I + r] = relu2c(acc, c);
}
__global__ void k_ex2q(const float *H, float *O, ExP p, int L, int I) {
    extern __shared__ __align__(16) uint8_t smq[];
    int8_t *xq = (int8_t *)smq; float *xs = (float *)(smq + I); int *xsum = (int *)(xs + I / 32);
    const int e = blockIdx.y;
    quant_x(H + (size_t)p.k[e] * I, I, xq, xs, xsum);
    __syncthreads();
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= L) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w2[e] + (size_t)r * (I / 2)); const uint8_t *sc = p.s2[e] + (size_t)r * (I / 32);
    float acc = 0.f;
    for (int u = lane; u < I / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * xs[u] * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) O[(size_t)p.k[e] * L + r] = acc;
}

__global__ void k_gemv_i8(float *y, const float *__restrict__ x, const int8_t *__restrict__ q, const float *__restrict__ s, int O, int I) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * I);
    float acc = 0.f;
    for (int u = lane; u < I / 16; u += 32) {
        const uint4 v = __ldg(w + u); const float *xv = xs + u * 16;
        const unsigned ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int b = 0; b < 4; b++) acc += xv[k * 4 + b] * (float)(signed char)((ww[k] >> (8 * b)) & 255u);
    }
    acc = wsum(acc);
    if (!lane) y[r] = acc * s[r];
}
__global__ void k_gemv_f32(float *y, const float *__restrict__ x, const float *__restrict__ W, int O, int I) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const float4 *w = reinterpret_cast<const float4 *>(W + (size_t)r * I);
    float acc = 0.f;
    for (int u = lane; u < I / 4; u += 32) { const float4 v = __ldg(w + u); acc += v.x * xs[4 * u] + v.y * xs[4 * u + 1] + v.z * xs[4 * u + 2] + v.w * xs[4 * u + 3]; }
    acc = wsum(acc);
    if (!lane) y[r] = acc;
}

/* the residual: S = S * rt + U * wr (when U), then up to two reads with their RMSNorm; one block */
struct ResP { float wr[NS], rt[NS], f1[NS], f2[NS]; const float *n1, *n2; float *o1, *o2; int write, two; float eps; };
__global__ void k_res(float *S, const float *U, ResP p, int D) {
    __shared__ float red[2][32];
    float ss1 = 0.f, ss2 = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s0 = S[d], s1 = S[D + d], s2 = S[2 * D + d];
        if (p.write) { const float u = U[d]; s0 = s0 * p.rt[0] + u * p.wr[0]; s1 = s1 * p.rt[1] + u * p.wr[1]; s2 = s2 * p.rt[2] + u * p.wr[2]; S[d] = s0; S[D + d] = s1; S[2 * D + d] = s2; }
        const float a = p.f1[0] * s0 + p.f1[1] * s1 + p.f1[2] * s2; p.o1[d] = a; ss1 += a * a;
        if (p.two) { const float b = p.f2[0] * s0 + p.f2[1] * s1 + p.f2[2] * s2; p.o2[d] = b; ss2 += b * b; }
    }
    ss1 = wsum(ss1); ss2 = wsum(ss2);
    if (!(threadIdx.x & 31)) { red[0][threadIdx.x >> 5] = ss1; red[1][threadIdx.x >> 5] = ss2; }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = blockDim.x >> 5;
        float a = threadIdx.x < nw ? red[0][threadIdx.x] : 0.f, b = threadIdx.x < nw ? red[1][threadIdx.x] : 0.f;
        a = wsum(a); b = wsum(b);
        if (!threadIdx.x) { red[0][0] = rsqrtf(a / D + p.eps); red[1][0] = rsqrtf(b / D + p.eps); }
    }
    __syncthreads();
    const float r1 = red[0][0], r2 = red[1][0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        p.o1[d] = p.o1[d] * r1 * p.n1[d];
        if (p.two) p.o2[d] = p.o2[d] * r2 * p.n2[d];
    }
}

/* a GDP head: conv + SiLU, L2 norms, decay, the Householder steps, the read, the gate and the grouped RMSNorm */
struct GdpP { const float *qc, *kc, *vc, *A, *dtb, *on; float *hq, *hk, *hv, *st; int H, dk, dv, nh, Cq, Ck, Cv; float eps; };
__global__ void __launch_bounds__(256) k_gdp(const float *P, const float *G, float *Y, GdpP p) {
    const int h = blockIdx.x, tid = threadIdx.x, dk = 128, dv = 64, nh = 3;
    __shared__ float qs[128], ks[3][128], vs[3][64], ys[64], red[8];
    const float *q = P, *k = P + p.Cq, *v = P + p.Cq + p.Ck, *g = P + p.Cq + p.Ck + p.Cv;   /* q, k, v, then the output gate */
    for (int i = tid; i < dk + nh * dk + nh * dv; i += 256) {
        int c; const float *src, *w; float *hist; float *dst;
        if (i < dk) { c = h * dk + i; src = q; w = p.qc; hist = p.hq; dst = &qs[i]; }
        else if (i < dk + nh * dk) { const int j = i - dk; c = h * nh * dk + j; src = k; w = p.kc; hist = p.hk; dst = &ks[j / dk][j % dk]; }
        else { const int j = i - dk - nh * dk; c = h * nh * dv + j; src = v; w = p.vc; hist = p.hv; dst = &vs[j / dv][j % dv]; }
        const float x = src[c], *wc = w + (size_t)c * 4; float *hc = hist + (size_t)c * 3;
        const float y = wc[0] * hc[0] + wc[1] * hc[1] + wc[2] * hc[2] + wc[3] * x;
        hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = x;
        *dst = siluf(y);
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < 4) {   /* warp 0 q, warps 1..3 the k's */
        float *vec = warp ? ks[warp - 1] : qs; float ss = 0.f;
        for (int i = lane; i < dk; i += 32) ss += vec[i] * vec[i];
        ss = wsum(ss);
        const float r = (warp ? 1.f : rsqrtf((float)dk)) / sqrtf(ss + 1e-6f);
        for (int i = lane; i < dk; i += 32) vec[i] *= r;
    }
    __syncthreads();
    const float dec = G[h], sp = dec + p.dtb[h] > 20.f ? dec + p.dtb[h] : log1pf(expf(dec + p.dtb[h]));
    const float al = expf(-expf(p.A[h]) * sp);
    const int a = tid >> 2, part = tid & 3;   /* row a of the state, columns part*32 .. +32 */
    float *Sr = p.st + ((size_t)h * dv + a) * dk + part * 32;
    float st[32];
#pragma unroll
    for (int c = 0; c < 32; c++) st[c] = Sr[c] * al;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const float *kj = ks[j] + part * 32; float u = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c++) u += st[c] * kj[c];
        u += __shfl_xor_sync(0xffffffffu, u, 1); u += __shfl_xor_sync(0xffffffffu, u, 2);
        const float d = sigm(G[p.H + h * nh + j]) * (vs[j][a] - u);
#pragma unroll
        for (int c = 0; c < 32; c++) st[c] += d * kj[c];
    }
    float o = 0.f; const float *qp = qs + part * 32;
#pragma unroll
    for (int c = 0; c < 32; c++) { Sr[c] = st[c]; o += st[c] * qp[c]; }
    o += __shfl_xor_sync(0xffffffffu, o, 1); o += __shfl_xor_sync(0xffffffffu, o, 2);
    const float y = o * siluf(g[h * dv + a]);
    float sq = part == 0 ? y * y : 0.f;
    sq = wsum(sq);
    if (!lane) red[warp] = sq;
    if (!part) ys[a] = y;
    __syncthreads();
    if (tid < 64) {
        float t = 0.f; for (int w = 0; w < 8; w++) t += red[w];
        Y[h * dv + tid] = ys[tid] * rsqrtf(t / dv + p.eps) * p.on[h * dv + tid];
    }
}

/* MQA over the cache: a block a head, one K/V head */
__global__ void k_attn(const float *q, float *kc, float *vc, float *o, int T, int hd, float sc, const float *kn, const float *vn) {
    extern __shared__ float sm[];
    float *qs = sm, *ps = sm + hd; __shared__ float red[32], bc[2];
    const int h = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < hd; i += blockDim.x) qs[i] = q[h * hd + i];
    __syncthreads();
    float mx = -INFINITY;
    for (int t = tid; t < T; t += blockDim.x) {
        const float4 *kr = reinterpret_cast<const float4 *>(t == T - 1 ? kn : kc + (size_t)t * hd); float s = 0.f;
        for (int i = 0; i < hd / 4; i++) { const float4 k4 = kr[i]; s += k4.x * qs[4 * i] + k4.y * qs[4 * i + 1] + k4.z * qs[4 * i + 2] + k4.w * qs[4 * i + 3]; }
        ps[t] = s * sc; mx = fmaxf(mx, ps[t]);
    }
    mx = wmax(mx); if (!(tid & 31)) red[tid >> 5] = mx; __syncthreads();
    if (tid < 32) { float m = tid < (int)(blockDim.x >> 5) ? red[tid] : -INFINITY; m = wmax(m); if (!tid) bc[0] = m; }
    __syncthreads(); mx = bc[0];
    float sum = 0.f;
    for (int t = tid; t < T; t += blockDim.x) { ps[t] = expf(ps[t] - mx); sum += ps[t]; }
    sum = wsum(sum); __syncthreads(); if (!(tid & 31)) red[tid >> 5] = sum; __syncthreads();
    if (tid < 32) { float m = tid < (int)(blockDim.x >> 5) ? red[tid] : 0.f; m = wsum(m); if (!tid) bc[1] = m; }
    __syncthreads();
    const float inv = 1.f / bc[1];
    for (int c = tid; c < hd; c += blockDim.x) {
        float a = 0.f; for (int t = 0; t < T - 1; t++) a += ps[t] * vc[(size_t)t * hd + c];
        a += ps[T - 1] * vn[c];
        o[h * hd + c] = a * inv;
        if (!h) { kc[(size_t)(T - 1) * hd + c] = kn[c]; vc[(size_t)(T - 1) * hd + c] = vn[c]; }   /* this token's row, read by the next ones */
    }
}

/* the router: sigmoid, the bias for the choice, top k by the biased keys, weights the unbiased scores normalized */
__global__ void k_route(const float *lg, const float *bias, float *out, int E, int K, float scale) {
    __shared__ float key[1024], sco[1024], bv[32]; __shared__ int bi[32], pick[KMAX];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) { sco[e] = sigm(lg[e]); key[e] = sco[e] + bias[e]; }
    __syncthreads();
    for (int k = 0; k < K; k++) {
        float v = -INFINITY; int ix = -1;
        for (int e = tid; e < E; e += blockDim.x) if (key[e] > v || (key[e] == v && e < ix)) { v = key[e]; ix = e; }
        for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o); if (ov > v || (ov == v && oi < ix && oi >= 0)) { v = ov; ix = oi; } }
        if (!(tid & 31)) { bv[tid >> 5] = v; bi[tid >> 5] = ix; }
        __syncthreads();
        if (!tid) { int b = 0; for (int w = 1; w < (int)(blockDim.x >> 5); w++) if (bv[w] > bv[b] || (bv[w] == bv[b] && bi[w] < bi[b])) b = w; pick[k] = bi[b]; key[bi[b]] = -INFINITY; }
        __syncthreads();
    }
    if (!tid) {
        float s = 0.f; for (int k = 0; k < K; k++) s += sco[pick[k]];
        for (int k = 0; k < K; k++) { ((int *)out)[k] = pick[k]; out[KMAX + k] = sco[pick[k]] / s * scale; }
    }
}

/* the experts, every pick in one launch: w1 (MXFP4, I = the latent) with relu2c, then w2 */
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__device__ __forceinline__ float mx_dot16(uint4 v, const float *xv) {   /* 32 E2M1 values, low nibble first, against xv[0..32) */
    const unsigned ww[4] = {v.x, v.y, v.z, v.w}; float a = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int b = 0; b < 4; b++) { const unsigned by = (ww[k] >> (8 * b)) & 255u; a += xv[k * 8 + b * 2] * c_e2m1[by & 15u] + xv[k * 8 + b * 2 + 1] * c_e2m1[by >> 4]; }
    return a;
}
__global__ void k_ex1(const float *lat, float *H, ExP p, int L, int I, float c) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < L; i += blockDim.x) xs[i] = lat[i];
    __syncthreads();
    const int e = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= I) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w1[e] + (size_t)r * (L / 2)); const uint8_t *s = p.s1[e] + (size_t)r * (L / 32);
    float acc = 0.f;
    for (int u = lane; u < L / 32; u += 32) acc += mx_dot16(__ldg(w + u), xs + u * 32) * __uint_as_float((unsigned)s[u] << 23);
    acc = wsum(acc);
    if (!lane) H[(size_t)p.k[e] * I + r] = relu2c(acc, c);
}
__global__ void k_ex2(const float *H, float *O, ExP p, int L, int I) {
    extern __shared__ float xs[];
    const int e = blockIdx.y;
    for (int i = threadIdx.x; i < I; i += blockDim.x) xs[i] = H[(size_t)p.k[e] * I + i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= L) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w2[e] + (size_t)r * (I / 2)); const uint8_t *s = p.s2[e] + (size_t)r * (I / 32);
    float acc = 0.f;
    for (int u = lane; u < I / 32; u += 32) acc += mx_dot16(__ldg(w + u), xs + u * 32) * __uint_as_float((unsigned)s[u] << 23);
    acc = wsum(acc);
    if (!lane) O[(size_t)p.k[e] * L + r] = acc;
}
/* w2 over the picks' hidden rows quantized once (k_q8 over all of them) */
__global__ void k_ex2p(const int8_t *__restrict__ hq, const float *__restrict__ hs, const int *__restrict__ hsum, float *O, ExP p, int L, int I) {
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int e = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= L) return;
    const int8_t *xq = hq + (size_t)p.k[e] * I; const float *xs = hs + (size_t)p.k[e] * (I / 32);
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w2[e] + (size_t)r * (I / 2)); const uint8_t *sc = p.s2[e] + (size_t)r * (I / 32);
    float acc = 0.f;
    for (int u = lane; u < I / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * __ldg(xs + u) * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) O[(size_t)p.k[e] * L + r] = acc;
    (void)hsum;
}
/* the picks' weighted sum and the latent RMSNorm, one block */
struct TailW { float w[KMAX]; };
__global__ void k_ex_tail(const float *O, TailW tw, const float *nw, float *lat2, int L, int K, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int d = threadIdx.x; d < L; d += blockDim.x) { float a = 0.f; for (int k = 0; k < K; k++) a += tw.w[k] * O[(size_t)k * L + d]; lat2[d] = a; ss += a * a; }
    ss = wsum(ss); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = ss; __syncthreads();
    if (threadIdx.x < 32) { float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f; t = wsum(t); if (!threadIdx.x) red[0] = rsqrtf(t / L + eps); }
    __syncthreads();
    for (int d = threadIdx.x; d < L; d += blockDim.x) lat2[d] *= red[0] * nw[d];
}

/* top k of the logits, one block */
__global__ void k_topk(const float *lg, int n, int K, int *ids, float *vals) {
    __shared__ float bv[32]; __shared__ int bi[32]; __shared__ int prev[KMAX];
    const int tid = threadIdx.x;
    for (int k = 0; k < K; k++) {
        float v = -INFINITY; int ix = 0x7fffffff;
        for (int i = tid; i < n; i += blockDim.x) {
            bool seen = false; for (int j = 0; j < k; j++) seen |= prev[j] == i;
            if (!seen && (lg[i] > v || (lg[i] == v && i < ix))) { v = lg[i]; ix = i; }
        }
        for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o); if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; } }
        if (!(tid & 31)) { bv[tid >> 5] = v; bi[tid >> 5] = ix; }
        __syncthreads();
        if (!tid) { int b = 0; for (int w = 1; w < (int)(blockDim.x >> 5); w++) if (bv[w] > bv[b] || (bv[w] == bv[b] && bi[w] < bi[b])) b = w; prev[k] = bi[b]; ids[k] = bi[b]; vals[k] = bv[b]; }
        __syncthreads();
    }
}

static NcModel *g_m;
static void gemv(float *y, const float *x, const DMat &m, int ep = EP_STORE, float *y2 = nullptr) {
    const int blocks = (m.O + 7) / 8; const size_t sm = (size_t)m.I * 4;
    if (m.kind == 4 && D.q8 == 2) {
        k_q8<<<(m.I / 32 + 7) / 8, 256, 0, D.st>>>(x, m.I, D.xq, D.xqs, D.xqsum);
        k_gemv_q4p<<<blocks, 256, 0, D.st>>>(y, D.xq, D.xqs, D.xqsum, m.q, m.s, m.O, m.I, ep, g_m->clamp, y2);
    } else if (m.kind == 4 && D.q8) k_gemv_q4<<<blocks, 256, (size_t)m.I + (size_t)m.I / 32 * 8, D.st>>>(y, x, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (m.kind == 16) k_gemv_bf16<<<blocks, 256, sm, D.st>>>(y, x, (const uint16_t *)m.q, m.O, m.I);
    else if (m.kind == 4) k_gemv_i4<<<blocks, 256, sm, D.st>>>(y, x, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (m.kind == 8) k_gemv_i8<<<blocks, 256, sm, D.st>>>(y, x, (const int8_t *)m.q, m.s, m.O, m.I);
    else k_gemv_f32<<<blocks, 256, sm, D.st>>>(y, x, m.f, m.O, m.I);
}

extern "C" int nc_cuda_init(NcModel *m, double cache_gb) {
    g_m = m;
    CK(cudaStreamCreateWithFlags(&D.st, cudaStreamNonBlocking));
    for (auto f : {(const void *)k_gemv_i4, (const void *)k_gemv_i8, (const void *)k_gemv_f32, (const void *)k_ex2, (const void *)k_gemv_bf16})
        CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    CK(cudaFuncSetAttribute((const void *)k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    D.b = (DBlock *)calloc(m->nb, sizeof(DBlock));
    size_t dense0 = 0; { size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot)); dense0 = fr; }
    for (int i = 0; i < m->nb; i++) {
        Block *B = &m->b[i]; DBlock *d = &D.b[i];
        d->att_norm = dupf(B->att_norm, m->dim);
        if (B->mixer == 'M') {
            const Mat *a[4] = {&B->wq, &B->wk, &B->wv, &B->wog}; d->qkvg = dcat(a, 4);
            const Mat *g[2] = {&B->wdec, &B->wbeta}; d->gates = dcat(g, 2);
            d->wo = dmat(&B->wo);
            d->qconv = dupf(B->qconv, (size_t)B->wq.O * 4); d->kconv = dupf(B->kconv, (size_t)B->wk.O * 4); d->vconv = dupf(B->vconv, (size_t)B->wv.O * 4);
            d->A = dupf(B->A, m->gH); d->dtb = dupf(B->dtb, m->gH); d->onorm = dupf(B->onorm, (size_t)m->gH * m->gdv);
            d->hq = dzero((size_t)B->wq.O * 3); d->hk = dzero((size_t)B->wk.O * 3); d->hv = dzero((size_t)B->wv.O * 3);
            d->st = dzero((size_t)m->gH * m->gdv * m->gdk);
        } else {
            const Mat *a[3] = {&B->wq, &B->wk, &B->wv}; d->qkv = dcat(a, 3); d->wo = dmat(&B->wo);
            d->kc = dzero((size_t)NC_MAXCTX * B->wk.O); d->vc = dzero((size_t)NC_MAXCTX * B->wv.O);
        }
        if (!B->ffn) continue;
        d->ffn_norm = dupf(B->ffn_norm, m->dim);
        if (B->ffn == '-') { d->w1 = dmat(&B->w1); d->w2 = dmat(&B->w2); continue; }
        d->sc_norm = dupf(B->sc_norm, m->dim);
        if (B->gate.bf && !getenv("NC_ROUTER_F32")) { d->gate.kind = 16; d->gate.O = B->gate.O; d->gate.I = B->gate.I; d->gate.q = (const uint8_t *)dup(B->gate.bf, (size_t)B->gate.O * B->gate.I * 2); }
        else d->gate = dmat(&B->gate);
        d->bias = dupf(B->bias, m->nexp);
        d->down = dmat(&B->down); d->up = dmat(&B->up); d->renorm = dupf(B->renorm, m->lat);
        d->sw1 = dmat(&B->sw1); d->sw2 = dmat(&B->sw2);
        d->slot_of = (int *)malloc(sizeof(int) * m->nexp); for (int e = 0; e < m->nexp; e++) d->slot_of[e] = -1;
    }
    D.out = dmat(&m->out); D.norm = dupf(m->norm, m->dim);
    int maxo = 0; for (int i = 0; i < m->nb; i++) { DBlock *d = &D.b[i]; maxo = std::max(maxo, std::max(d->qkvg.O, std::max(d->qkv.O, std::max(d->w1.O, d->sw1.O)))); }
    D.S = dzero((size_t)NS * m->dim); D.x = dzero(m->dim); D.sc = dzero(m->dim); D.U = dzero(m->dim);
    D.P = dzero(maxo); D.G = dzero(1024);   /* the router's logits (512) or a GDP layer's gates (96) */ D.Y = dzero((size_t)m->nh * m->hd > 4096 ? (size_t)m->nh * m->hd : 4096);
    D.lat = dzero(m->lat); D.lat2 = dzero(m->lat); D.H = dzero((size_t)KMAX * m->einter); D.O = dzero((size_t)KMAX * m->lat);
    D.logits = dzero(m->out.O); D.tv = dzero(KMAX); D.ti = (int *)dmalloc(KMAX * 4);
    CK(cudaHostAlloc((void **)&D.route, 2 * KMAX * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void **)&D.h_emb, (size_t)m->dim * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_emb, D.h_emb, 0));
    CK(cudaHostAlloc((void **)&D.h_lat, (size_t)m->lat * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_lat, D.h_lat, 0));
    CK(cudaHostAlloc((void **)&D.h_ti, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_ti, D.h_ti, 0));
    CK(cudaHostAlloc((void **)&D.h_tv, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_tv, D.h_tv, 0)); CK(cudaHostAlloc((void **)&D.h_O, (size_t)KMAX * m->lat * 4, 0));
    { const char *e = getenv("NC_GPU_SHARE"); D.gpu_share = e ? atof(e) : 0.55; }   /* the cold start */
    { const char *e = getenv("NC_Q8"); D.q8 = e ? atoi(e) : 2; }   /* 2 the input quantized once a product, 1 in every block, 0 the 4-bit products in float */
    D.xq = (int8_t *)dmalloc(16384); D.xqs = dzero(512); D.xqsum = (int *)dmalloc(512 * 4);
    D.hq = (int8_t *)dmalloc((size_t)KMAX * m->einter); D.hqs = dzero((size_t)KMAX * m->einter / 32); D.hqsum = (int *)dmalloc((size_t)KMAX * m->einter / 32 * 4);
    /* the expert slots: what the card has left, less a margin, or cache_gb */
    D.slot_bytes = (size_t)m->einter * (m->lat / 2) + (size_t)m->einter * (m->lat / 32) + (size_t)m->lat * (m->einter / 2) + (size_t)m->lat * (m->einter / 32);
    D.slot_bytes = (D.slot_bytes + 255) & ~(size_t)255;
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    size_t want = cache_gb > 0 ? (size_t)(cache_gb * (1ull << 30)) : (fr > (1ull << 30) ? fr - (1ull << 30) : 0);
    if (want > fr) want = fr;
    int nmoe = 0; for (int i = 0; i < m->nb; i++) nmoe += m->b[i].ffn == 'E';
    D.nslots = (int)(want / D.slot_bytes);
    if (D.nslots > nmoe * m->nexp) D.nslots = nmoe * m->nexp;
    if (D.nslots < m->topk) { fprintf(stderr, "nemochonk cuda: room for %d expert slots, %d needed\n", D.nslots, m->topk); return -1; }
    D.slots = (uint8_t *)dmalloc((size_t)D.nslots * D.slot_bytes);
    D.slot_layer = (int *)malloc(sizeof(int) * D.nslots); D.slot_exp = (int *)malloc(sizeof(int) * D.nslots); D.slot_used = (int *)calloc(D.nslots, sizeof(int)); D.slot_claim = (int *)calloc(D.nslots, sizeof(int));
    for (int s = 0; s < D.nslots; s++) D.slot_layer[s] = -1;
    CK(cudaHostAlloc((void **)&D.stage, (size_t)KMAX * D.slot_bytes, 0));
    D.use = (uint32_t *)calloc((size_t)m->nb * m->nexp, 4);
    fprintf(stderr, "nemochonk cuda: dense %.2f GB on the card, %d expert slots (%.1f GB, %.0f%% of %d)\n",
            (dense0 - fr) / 1e9, D.nslots, D.nslots * (double)D.slot_bytes / 1e9, 100.0 * D.nslots / (nmoe * m->nexp), nmoe * m->nexp);
    return 0;
}

/* the picks' slots: a hit stays; of the misses the card's share (NC_GPU_SHARE, 0.55 to start)
 * take a slot by CLOCK and are copied from the host's mapping, the rest (the lowest ranked) the CPU computes without a
 * slot. Returns the picks the card runs in p (p.k their ranks), on_cpu the CPU's */
static int experts_in(NcModel *m, int bi, const int *ids, ExP &p, int *on_cpu, int *ncpu) {
    DBlock *d = &D.b[bi]; Block *B = &m->b[bi];
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    int miss[KMAX], nm = 0, slot[KMAX];
    D.clock++;
    for (int k = 0; k < m->topk; k++) {
        int s = d->slot_of[ids[k]];
        if (s >= 0) { D.slot_used[s] = 1; D.hits++; }
        else miss[nm++] = k;
        slot[k] = s;
    }
    const int ngpu_miss = nm ? (int)ceil(nm * D.gpu_share - 1e-9) : 0;
    *ncpu = 0;
    for (int i = ngpu_miss; i < nm; i++) on_cpu[(*ncpu)++] = miss[i];
    D.misses += nm - ngpu_miss; D.cpu_n += nm - ngpu_miss;
    nm = ngpu_miss;
    for (int k = 0; k < m->topk; k++) if (slot[k] >= 0) D.slot_claim[slot[k]] = D.clock;
    for (int i = 0; i < nm; i++) {   /* CLOCK: free slots first, then the hand skips
                                       * this step's claims and clears a used bit before it takes a slot */
        int best = -1;
        if (D.next_free < D.nslots) best = D.next_free++;
        else for (int scan = 0; scan < 2 * D.nslots; scan++) {
            const int c = D.hand; D.hand = (D.hand + 1) % D.nslots;
            if (D.slot_claim[c] == D.clock) continue;
            if (D.slot_used[c]) { D.slot_used[c] = 0; continue; }
            best = c; break;
        }
        if (D.slot_layer[best] >= 0) D.b[D.slot_layer[best]].slot_of[D.slot_exp[best]] = -1;
        const int k = miss[i]; D.slot_layer[best] = bi; D.slot_exp[best] = ids[k]; D.slot_used[best] = 1; D.slot_claim[best] = D.clock;
        d->slot_of[ids[k]] = best; slot[k] = best;
    }
    D.misses += nm;
    if (nm) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nm; i++) {
            const Expert *X = &B->ex[ids[miss[i]]]; uint8_t *st = D.stage + (size_t)i * D.slot_bytes;
            memcpy(st, X->w1, s1o); memcpy(st + s1o, X->s1, w2o - s1o); memcpy(st + w2o, X->w2, s2o - w2o); memcpy(st + s2o, X->s2, (size_t)m->lat * (m->einter / 32));
        }
        for (int i = 0; i < nm; i++) CK(cudaMemcpyAsync(D.slots + (size_t)slot[miss[i]] * D.slot_bytes, D.stage + (size_t)i * D.slot_bytes, D.slot_bytes, cudaMemcpyHostToDevice, D.st));
    }
    int ng = 0;
    for (int k = 0; k < m->topk; k++) {
        if (slot[k] < 0) continue;
        const uint8_t *b = D.slots + (size_t)slot[k] * D.slot_bytes;
        p.w1[ng] = b; p.s1[ng] = b + s1o; p.w2[ng] = b + w2o; p.s2[ng] = b + s2o; p.k[ng] = k; ng++;
    }
    return ng;
}

extern "C" void nc_cuda_forward(NcModel *m, int tok, float *logits, int K, int *top_ids, float *top_vals) {
    const int Dm = m->dim;
    for (int d = 0; d < Dm; d++) { union { uint32_t u; float f; } b; b.u = (uint32_t)m->emb[(size_t)tok * Dm + d] << 16; D.h_emb[d] = b.f; }
    k_embed<<<12, 256, 0, D.st>>>(D.S, D.d_emb, Dm);
    float *route = nullptr; CK(cudaHostGetDevicePointer((void **)&route, D.route, 0));
    /* the first block's read */
    auto res = [&](int write, const float *wr, const float *rt, const float *f1, const float *n1, float *o1, const float *f2, const float *n2, float *o2) {
        ResP p = {}; p.eps = m->eps; p.write = write; p.two = f2 != nullptr;
        for (int s = 0; s < NS; s++) { p.wr[s] = write ? wr[s] : 0.f; p.rt[s] = write ? rt[s] : 0.f; p.f1[s] = f1[s]; p.f2[s] = f2 ? f2[s] : 0.f; }
        p.n1 = n1; p.o1 = o1; p.n2 = n2; p.o2 = o2;
        k_res<<<1, 1024, 0, D.st>>>(D.S, D.U, p, Dm);
    };
    for (int bi = 0; bi < m->nb; bi++) {
        Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
        /* the mixer's read (and the shortcut's) after the previous block's write */
        const float *pw = nullptr, *pr = nullptr;
        if (bi) { Block *P = &m->b[bi - 1]; if (P->ffn) { pw = P->wr_ffn; pr = P->rt_ffn; } else { pw = P->wr_att; pr = P->rt_att; } }
        res(bi > 0, pw, pr, B->rd_att, d->att_norm, D.x, B->ffn == 'E' ? B->rd_sc : nullptr, d->sc_norm, D.sc);
        if (B->mixer == 'M') {
            gemv(D.P, D.x, d->qkvg); gemv(D.G, D.x, d->gates);
            GdpP g = {d->qconv, d->kconv, d->vconv, d->A, d->dtb, d->onorm, d->hq, d->hk, d->hv, d->st, m->gH, m->gdk, m->gdv, m->gnh, B->wq.O, B->wk.O, B->wv.O, m->eps};
            k_gdp<<<m->gH, 256, 0, D.st>>>(D.P, D.G, D.Y, g);
            gemv(D.U, D.Y, d->wo);
        } else {
            gemv(D.P, D.x, d->qkv);
            const int qd = B->wq.O, kd = B->wk.O;
            k_attn<<<m->nh, 256, (size_t)(m->hd + m->pos + 1) * 4, D.st>>>(D.P, d->kc, d->vc, D.Y, m->pos + 1, m->hd, 1.f / sqrtf((float)m->hd), D.P + qd, D.P + qd + kd);
            gemv(D.U, D.Y, d->wo);
        }
        if (!B->ffn) continue;
        res(1, B->wr_att, B->rt_att, B->rd_ffn, d->ffn_norm, D.x, nullptr, nullptr, nullptr);
        if (B->ffn == '-') { gemv(D.P, D.x, d->w1, EP_RELU2C); gemv(D.U, D.P, d->w2); continue; }
        gemv(D.G, D.sc, d->gate);
        k_route<<<1, 512, 0, D.st>>>(D.G, d->bias, route, m->nexp, m->topk, m->rscale);
        gemv(D.P, D.x, d->sw1, EP_RELU2C); gemv(D.U, D.P, d->sw2);   /* the shared expert while the host waits for the picks */
        gemv(D.lat, D.sc, d->down, EP_STORE, D.q8 == 2 ? D.d_lat : nullptr);
        if (D.q8 != 2) CK(cudaMemcpyAsync(D.h_lat, D.lat, (size_t)m->lat * 4, cudaMemcpyDeviceToHost, D.st));
        CK(cudaStreamSynchronize(D.st));
        int ids[KMAX]; TailW tw; for (int k = 0; k < m->topk; k++) { ids[k] = ((volatile int *)D.route)[k]; tw.w[k] = ((volatile float *)D.route)[KMAX + k]; }
        ExP p; int on_cpu[KMAX], ncpu = 0;
        for (int k = 0; k < m->topk; k++) D.use[(size_t)bi * m->nexp + ids[k]]++;
        const int ng = experts_in(m, bi, ids, p, on_cpu, &ncpu);
        if (ng) {
            if (D.q8) {
                k_ex1q<<<dim3((m->einter + 7) / 8, ng), 256, (size_t)m->lat + (size_t)m->lat / 32 * 8, D.st>>>(D.lat, D.H, p, m->lat, m->einter, m->clamp);
                if (D.q8 == 2) {
                    k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(D.H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
                    k_ex2p<<<dim3((m->lat + 7) / 8, ng), 256, 0, D.st>>>(D.hq, D.hqs, D.hqsum, D.O, p, m->lat, m->einter);
                } else k_ex2q<<<dim3((m->lat + 7) / 8, ng), 256, (size_t)m->einter + (size_t)m->einter / 32 * 8, D.st>>>(D.H, D.O, p, m->lat, m->einter);
            } else {
                k_ex1<<<dim3((m->einter + 7) / 8, ng), 256, (size_t)m->lat * 4, D.st>>>(D.lat, D.H, p, m->lat, m->einter, m->clamp);
                k_ex2<<<dim3((m->lat + 7) / 8, ng), 256, (size_t)m->einter * 4, D.st>>>(D.H, D.O, p, m->lat, m->einter);
            }
        }
        if (ncpu) {   /* while the card runs its picks and copies */
            for (int i = 0; i < ncpu; i++) nc_cpu_expert(m, &B->ex[ids[on_cpu[i]]], D.h_lat, D.h_O + (size_t)i * m->lat);
            for (int i = 0; i < ncpu; i++) CK(cudaMemcpyAsync(D.O + (size_t)on_cpu[i] * m->lat, D.h_O + (size_t)i * m->lat, (size_t)m->lat * 4, cudaMemcpyHostToDevice, D.st));
        }
        k_ex_tail<<<1, 768, 0, D.st>>>(D.O, tw, d->renorm, D.lat2, m->lat, m->topk, m->eps);
        gemv(D.U, D.lat2, d->up, EP_ADD);
    }
    Block *L = &m->b[m->nb - 1];
    res(1, L->ffn ? L->wr_ffn : L->wr_att, L->ffn ? L->rt_ffn : L->rt_att, m->rd_out, D.norm, D.x, nullptr, nullptr, nullptr);
    gemv(D.logits, D.x, D.out);
    k_topk<<<1, 1024, 0, D.st>>>(D.logits, D.out.O, K, D.d_ti, D.d_tv);
    if (logits) CK(cudaMemcpyAsync(logits, D.logits, (size_t)D.out.O * 4, cudaMemcpyDeviceToHost, D.st));
    CK(cudaStreamSynchronize(D.st));
    for (int k = 0; k < K; k++) { top_ids[k] = ((volatile int *)D.h_ti)[k]; top_vals[k] = ((volatile float *)D.h_tv)[k]; }
    m->pos++;
}

/* the routing history (as .coli_usage): a count a block and expert,
 * summed over runs. The warm start fills the slots with the most chosen experts, the most chosen first */
extern "C" void nc_cuda_warm(NcModel *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    const size_t n = (size_t)m->nb * m->nexp;
    if (fread(D.use, 4, n, f) != n) { memset(D.use, 0, n * 4); fclose(f); return; }
    fclose(f);
    std::vector<std::pair<uint32_t, int>> all;
    for (size_t i = 0; i < n; i++) if (D.use[i] && m->b[i / m->nexp].ffn == 'E') all.push_back({D.use[i], (int)i});
    std::sort(all.begin(), all.end(), [](const std::pair<uint32_t, int> &a, const std::pair<uint32_t, int> &b) { return a.first > b.first; });
    if ((int)all.size() > D.nslots) all.resize(D.nslots);
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t b0 = 0; b0 < all.size(); b0 += KMAX) {
        const int nb = (int)std::min((size_t)KMAX, all.size() - b0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nb; i++) {
            const int bi = all[b0 + i].second / m->nexp, e = all[b0 + i].second % m->nexp;
            const Expert *X = &m->b[bi].ex[e]; uint8_t *st = D.stage + (size_t)i * D.slot_bytes;
            memcpy(st, X->w1, s1o); memcpy(st + s1o, X->s1, w2o - s1o); memcpy(st + w2o, X->w2, s2o - w2o); memcpy(st + s2o, X->s2, (size_t)m->lat * (m->einter / 32));
        }
        for (int i = 0; i < nb; i++) {
            const int bi = all[b0 + i].second / m->nexp, e = all[b0 + i].second % m->nexp, sl = D.next_free++;
            CK(cudaMemcpyAsync(D.slots + (size_t)sl * D.slot_bytes, D.stage + (size_t)i * D.slot_bytes, D.slot_bytes, cudaMemcpyHostToDevice, D.st));
            D.slot_layer[sl] = bi; D.slot_exp[sl] = e; D.b[bi].slot_of[e] = sl;
        }
        CK(cudaStreamSynchronize(D.st));
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "nemochonk cuda: warm start, %zu experts from the history in %.1f s\n", all.size(), (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9);
}
extern "C" void nc_cuda_save_usage(NcModel *m, const char *path) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    const size_t n = (size_t)m->nb * m->nexp;
    const int ok = fwrite(D.use, 4, n, f) == n;
    if (fclose(f) == 0 && ok) rename(tmp, path); else remove(tmp);
}

extern "C" void nc_cuda_stats(char *out, int n) {
    snprintf(out, n, "experts: %lld hits, %lld misses (%.1f%% hit), %lld of them on the CPU", D.hits, D.misses, D.hits + D.misses ? 100.0 * D.hits / (D.hits + D.misses) : 0.0, D.cpu_n);
}
