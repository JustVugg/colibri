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
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
/* AMD (HIP): the CUDA runtime's names through backend_gpu_compat.h, ours below; the tensor-core instructions by
 * shuffles (nemochonk_mma.cuh). No WMMA: the products are ours. Needs ROCm 6.3 (OCP e4m3 in <hip/hip_fp8.h>). */
#ifndef COLI_HIP_NO_WMMA
#define COLI_HIP_NO_WMMA 1
#endif
#include "backend_gpu_compat.h"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
typedef __hip_fp8_e4m3 __nv_fp8_e4m3;
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define __float2bfloat16_rn __float2bfloat16   /* HIP's rounds to nearest even, as CUDA's _rn */
/* CUDA's __dp4a and __byte_perm as the AMD instructions: the int8 dot of RDNA2 (sdot4) and of RDNA3/4 (sudot4,
 * both signed), and v_perm, whose selector takes a byte where CUDA's takes a nibble ({y:x} byte i: x's bytes 0-3,
 * y's 4-7, the same in both) */
__device__ __forceinline__ int nc_dp4a(int a, int b, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) || \
      defined(__gfx1036__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    for (int i = 0; i < 32; i += 8) c += (int)(int8_t)(a >> i) * (int)(int8_t)(b >> i);
    return c;
#endif
}
__device__ __forceinline__ unsigned nc_byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned sel = (s & 7) | ((s >> 4) & 7) << 8 | ((s >> 8) & 7) << 16 | ((s >> 12) & 7) << 24;
    return __builtin_amdgcn_perm(y, x, sel);
}
#define __dp4a(a, b, c) nc_dp4a((int)(a), (int)(b), (int)(c))
#define __byte_perm(x, y, s) nc_byte_perm((unsigned)(x), (unsigned)(y), (unsigned)(s))
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <time.h>
#include <chrono>
#include "nemochonk.h"
#include "nemochonk_mma.cuh"
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
#include "backend_gpu_compat.h"
#endif
#include "cuda_bd.cuh"   /* a GGUF's block decoders (bdf_decode): its IQ and K-quant experts as MXFP4 on the card */
/* a ggml row's bytes for I weights (the decoders' table: blocks of BD_BLK weights, BD_BYTES bytes each) */
static size_t gq_row_bytes_t(int t, int I) { return (size_t)I / BD_BLK[t] * BD_BYTES[t]; }
/* NC_PF_RAW (on with a GGUF's experts, CUDA): a prompt's experts through the ring stay as the file has them in their
 * slots and the products read them there (k_tgemm_gg), not made MXFP4 first; the resident ones keep their MXFP4 */
static int g_pf_raw = -1, g_pf_raw_bad;
#define NC_GGH 256   /* a staged gg expert's header (k_gg2mx, nc_stage_one): its types, its rows' words, w2's offset, its length */
static size_t nc_gg_len(const NcModel *m, const Expert *X);
static void nc_stage_one(const NcModel *m, const Expert *X, uint8_t *st);
#ifdef NC_GPU_LIB   /* built as the library the engine loads (nemochonk.h's NcGpu): the CPU experts are the host's */
static NcHost g_host;
#define nc_cpu_expert(...) g_host.expert(__VA_ARGS__)
#define nc_cpu_expert_rows(...) g_host.expert_rows(__VA_ARGS__)
#define nc_cpu_expert_mx(...) g_host.expert_mx(__VA_ARGS__)
#define nc_cpu_experts(...) g_host.experts(__VA_ARGS__)
#endif

/* a kernel's dynamic shared memory past the default 48 KB (CUDA's opt-in). HIP has no such opt-in: the dynamic share is
 * allowed up to the card's 64 KB a block already, and asking for 64 KB besides a kernel's static share is refused */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define NC_SMEM_ATTR(f, n) ((void)(f), (void)(n))
#else
#define NC_SMEM_ATTR(f, n) CK(cudaFuncSetAttribute((f), cudaFuncAttributeMaxDynamicSharedMemorySize, (n)))
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "nemochonk cuda: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define KMAX 16
#define DSA_QB 128   /* the prompt's DSA rows a group */

/* kind NC_GGML + t: a GGUF's rows as the file has them (q), each padded to rw words; np > 0: parts of other kinds
 * (pt, the rows one part after another) */
struct DMat { int kind, O, I; const uint8_t *q; const float *s; const float *f; int rw, np; struct DMat *pt; };
struct DBlock {
    DMat qkvg, gates, wo, qkv, w1, w2, gate, down, up, sw1, sw2;
    uint16_t *gbf;         /* the router's rows in BF16 for the decode's k_route_down (NC_ROUTE_FUSED), null: none */
    float *att_norm, *ffn_norm, *sc_norm, *qconv, *kconv, *vconv, *A, *dtb, *onorm, *bias, *renorm;
    float *hq, *hk, *hv, *st, *kc, *vc;
    DMat iq, ik, iw; float *iqn_w, *iqn_b, *ikn_w, *ikn_b, *iks; uint8_t *ik8;   /* the DSA indexer (ik8 null: none) */
    int *slot_of;          /* host: expert -> slot, -1 none */
    int *ehit, pr_slot, pr_e, pr_on; cudaEvent_t pr_ev;   /* promotion: the CPU's runs an expert, the copy in flight */
};
static struct {
    DBlock *b;
    DMat out;
    float *norm;
    float *S, *x, *sc, *U, *P, *G, *Y, *lat, *lat2, *H, *O, *logits, *tv; int *ti;
    float *route;          /* mapped: ids (as int) then weights */
    uint8_t *slots; size_t slot_bytes; int nslots, nact, clock;
    int *slot_layer, *slot_exp, *slot_used, *slot_claim, next_free, hand;
    uint8_t *stage; float *h_emb, *h_lat, *h_O, *d_emb, *d_lat, *h_tv, *d_tv; int *h_ti, *d_ti; double gpu_share; long long cpu_n; int q8; uint32_t *use; int split_attn, max_split, attn_tc, gemm_tc, sgemm, gdp2, pf_ahead, stage_pipe, hit_first, free_all, tail_skip, mtm, gemm_db, kv16, ks4, attn_rows, dmma, dmma_dense, dsa_k, dsa_nh; float *ixn, *iqv, *ikv, *iwv, *ilg, *dpart, *dpmd, *iwq; int *isel, *insel; uint8_t *iq8; long long skipped; cudaStream_t cp; cudaEvent_t cp_ev; float *apart, *apmd; int8_t *xq, *hq; float *xqs, *hqs; int *xqsum, *hqsum; int early, scr_on, scr_check, maxo, ysz, same_step, mtp, pair, res, res_want, graph, nmoe_n; int *stab; float *rdev; int8_t *hq2; float *hqs2; int *hqsum2; DMat mlin; float *mne, *mnh, *mn; DMat scr; float *slog, *ccv; int *cci; long long scr_n, scr_bad; cudaEvent_t rt_ev, moe_ev;
    cudaStream_t st;
    /* (NC_MOE_OV, default on with graw) the routed branch of a step's MoE block (router, down, experts, their sum) on st2
     * beside the mixer (a GDP block's; an attention block's from its post, the attention outside the graphs), wo and the
     * shared expert on st: it reads only the shortcut, from the block's first norm; G2 its logits, on2 while it is being
     * launched (the int4 products' x buffers its own: xq_2 ...), ov_f / ov_j its fork and its join (before up adds it in) */
    cudaStream_t stp; cudaEvent_t pf_e, pf_j; unsigned *pf_sink; int pf, pf_b, pf_pend;   /* NC_L2PF */
    cudaStream_t st2; float *G2; cudaEvent_t ov_f, ov_j; int ov, on2, xqn; int8_t *xq_2; float *xqs_2; int *xqsum_2;
    long long hits, misses;
    /* a GGUF's experts of another ggml type (gg): their rows as the file has them, each padded to rw1 / rw2 words (16-byte
     * steps), staged and uploaded so, then made MXFP4 in their slot on the card (k_gg2mx); tab the decoders' table.
     * up_bytes: an expert's staged form, up_bytes apart on the host and over the link - a gg expert's raw rows (an IQ2's
     * about half its MXFP4 slot), else the slot's bytes */
    int gg, rw1, rw2; size_t gw2o, up_bytes; bd_u32 *gtab;   /* (an expert's two types in its staged form's last 8 bytes) */
    /* graw (NC_GG_RAW, k_exg): gg experts kept in their slots in the staged form, slot_bytes = up_bytes; lgq / hgq the
     * step's latent and hidden rows quantized for them (bdx_quant's form) */
    int graw; uint4 *lgq, *hgq;
    /* packed (graw, where every expert fits at its own size): slot s holds expert s (the MoE blocks' in order) at soff[s]
     * (dsoff on the card), for good; the prompt's workspace its own (pws, pws_bytes), no slot borrowed */
    int packed; size_t *soff, *dsoff; uint8_t *pws; size_t pws_bytes;
    /* fit (NC_SLOT_FIT, graw where not every expert fits): the slots at the experts' own lengths, a class a length (a
     * block's experts share one), the shorter first; each class the same share of its experts, its own free mark and
     * CLOCK hand; soff / dsoff as packed's. A miss takes its class's slot, a longer class's if its own is all lent */
    int fit, ncls, *blk_cls; int fc_lo[16], fc_hi[16], fc_nf[16], fc_hand[16]; size_t fc_len[16], fit_bytes;
    /* promotion (NC_PROMOTE=n, 8 by default: on an RTX PRO 4000, 3 promoted so often its host copies cost a 4k prompt's decode 6 %, 16 too rarely for a short one): the misses on the CPU, and an expert the CPU ran n times goes to a slot
     * on the copy stream behind the step, one a layer at a time, into a slot no step used for 40 clocks; its slot is
     * the expert's once the copy is done (nc_promo_commit) */
    int promote; uint8_t *pring; cudaEvent_t pring_ev[4], pr_after; int pring_cur; long long promos;
    /* NC_PIN (on where the RAM has room, gg only): every expert's staged form in pinned host memory once, at load, so a
     * prompt's misses go over the link straight from it - no staging, and the host never waits for a staging buffer */
    uint8_t *pin; size_t *pin_off;   /* pin_off[block * nexp + e] */
} D;
/* NC_STEP_PROF=1 (a measure, not for use: the steps without graphs): each stretch of a step's card time to its kind,
 * the means a step at exit */
static int g_prof = -1, g_pn; static cudaEvent_t g_pe[8192]; static int g_pc[8192]; static double g_pt[20]; static long g_ps;
static const char *g_pnm[20] = {"start", "norms", "route", "mixer", "attn", "wo", "shared", "dense", "xq", "w1", "hq", "w2", "tail+up", "head", "m:proj", "r:gate", "m:qkvg", "m:gates"};
static void prof_dump() {
    double t = 0; for (int i = 1; i < 18; i++) t += g_pt[i];
    if (!g_ps) return;
    fprintf(stderr, "nemochonk cuda: a step's card time %.3f ms:", t / g_ps);
    for (int i = 1; i < 18; i++) fprintf(stderr, " %s %.3f", g_pnm[i], g_pt[i] / g_ps);
    fprintf(stderr, "\n");
}
static inline void pmark(int c);
static inline uint8_t *slot_ptr(int s) { return D.soff ? D.slots + D.soff[s] : D.slots + (size_t)s * D.slot_bytes; }
static inline void pmark(int c) {
    if (g_prof <= 0 || g_pn >= 8192) return;
    if (!g_pe[g_pn]) CK(cudaEventCreate(&g_pe[g_pn]));
    CK(cudaEventRecord(g_pe[g_pn], D.st)); g_pc[g_pn++] = c;
}
/* NC_PF_PROF=1 (a measure): a prompt's card time by kind, printed after it */
static double g_emb_sync, g_emb_fill; static int g_qprof = -1, g_qn; static cudaEvent_t g_qe[65536]; static int g_qc[65536];
static const char *g_qnm[16] = {"start", "embed", "norms", "mixer", "attn", "shared", "route", "plan", "w1", "hq", "w2", "tail+up", "m:gates", "m:qkvg", "m:conv", "m:scan"};
static inline void qmark(int c) {
    if (g_qprof <= 0 || g_qn >= 65536) return;
    if (!g_qe[g_qn]) CK(cudaEventCreate(&g_qe[g_qn]));
    CK(cudaEventRecord(g_qe[g_qn], D.st)); g_qc[g_qn++] = c;
}
static void res_on(NcModel *m);
static const float *g_hrow[4];   /* the last step's tokens' final states (the MTP head's input) */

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
static bd_u32 *g_gtab;   /* the decoders' tables (bd_cu_tab_fill), for the gg matrices and experts */
static int g_gg_maxo;    /* the gg matrices' widest output */
static DMat dcat(const Mat *const *ms, int n);
static DMat dcat_gg(const Mat *const *ms, int n) {
    bool same = true; for (int i = 1; i < n; i++) same = same && ms[i]->kind == ms[0]->kind && ms[i]->I == ms[0]->I;
    DMat d = {}; d.I = ms[0]->I;
    if (!same) {
        d.kind = -1; d.np = n; d.pt = (DMat *)calloc(n, sizeof(DMat));
        for (int i = 0; i < n; i++) { d.pt[i] = dcat(&ms[i], 1); d.O += ms[i]->O; }
        return d;
    }
    const int t = ms[0]->kind - NC_GGML; const size_t rb = gq_row_bytes_t(t, d.I);
    d.kind = ms[0]->kind; d.rw = (int)((rb + 3) / 4);
    for (int i = 0; i < n; i++) d.O += ms[i]->O;
    uint8_t *q = (uint8_t *)dmalloc((size_t)d.O * d.rw * 4); size_t o = 0;
    for (int i = 0; i < n; i++) {
        if (rb % 4 == 0) { h2d(q + o, ms[i]->q, (size_t)ms[i]->O * rb); o += (size_t)ms[i]->O * rb; continue; }
        std::vector<uint8_t> h((size_t)ms[i]->O * d.rw * 4, 0);
        for (int r = 0; r < ms[i]->O; r++) memcpy(h.data() + (size_t)r * d.rw * 4, ms[i]->q + (size_t)r * rb, rb);
        h2d(q + o, h.data(), h.size()); o += h.size();
    }
    d.q = q;
    if (!g_gtab) { std::vector<uint32_t> tb(BDT_CU_WORDS); bd_cu_tab_fill(tb.data()); g_gtab = (bd_u32 *)dup(tb.data(), (size_t)BDT_CU_WORDS * 4); }
    g_gg_maxo = std::max(g_gg_maxo, d.O);
    return d;
}
static DMat dcat(const Mat *const *ms, int n) {
    for (int i = 0; i < n; i++) if (ms[i]->kind >= NC_GGML) return dcat_gg(ms, n);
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
    if (I <= 32 * 32 * 4) {   /* (a row of 4096 or fewer) the lane's words and scales loaded first, then the same sums */
        uint4 wv[4]; float sv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { const int u = lane + 32 * j; if (u < I / 32) { wv[j] = __ldg(w + u); sv[j] = __ldg(sr + (u >> 1)); } }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int u = lane + 32 * j;
            if (u < I / 32) { const int d = dot32_u4(wv[j], xq + u * 32) - 8 * __ldg(xsum + u); acc += (float)d * __ldg(xs + u) * sv[j]; }
        }
    } else
    for (int u = lane; u < I / 32; u += 32) {
        const int d = dot32_u4(__ldg(w + u), xq + u * 32) - 8 * __ldg(xsum + u);
        acc += (float)d * __ldg(xs + u) * __ldg(sr + (u >> 1));
    }
    acc = wsum(acc);
    if (!lane) { ep_store(y, r, acc, ep, c); if (y2) y2[r] = acc; }   /* y2: the host's mapped copy (the CPU's experts) */
}
/* k_gemv_q4p for NT tokens: a row read once, every token's sum in k_gemv_q4p's order (the same bits) */
struct GvT { float *y[6]; float *y2[6]; };
template <int NT>
__global__ void k_gemv_q4pT(GvT g, const int8_t *__restrict__ xq, const float *__restrict__ xs, const int *__restrict__ xsum,
                            const uint8_t *__restrict__ q, const float *__restrict__ s, int O, int I, int ep, float c) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * (I / 2));
    const float *sr = s + (size_t)r * (I / 64);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int u = lane; u < I / 32; u += 32) {
        const uint4 wv = __ldg(w + u); const float sv = __ldg(sr + (u >> 1));
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const int d = dot32_u4(wv, xq + (size_t)t * I + u * 32) - 8 * __ldg(xsum + t * (I / 32) + u);
            acc[t] += (float)d * __ldg(xs + t * (I / 32) + u) * sv;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        const float a = wsum(acc[t]);
        if (!lane) { ep_store(g.y[t], r, a, ep, c); if (g.y2[t]) g.y2[t][r] = a; }
    }
}
/* the token's row into the three streams, from the host's mapped buffer */
__global__ void k_embed(float *S, const float *e, int D) {
    COLI_PDL_WAIT();
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) { const float v = e[d]; S[d] = v; S[D + d] = v; S[2 * D + d] = v; }
}
/* bf16 weights as the file has them, the sums in f32 (the router: its logits the f32 ones) */
__global__ void k_gemv_bf16(float *y, const float *__restrict__ x, const uint16_t *__restrict__ W, int O, int I) {
    extern __shared__ float xs[];
    x += (size_t)blockIdx.y * I; y += (size_t)blockIdx.y * O;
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
    x += (size_t)blockIdx.y * I; y += (size_t)blockIdx.y * O;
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

/* (NC_F32_ROW, default on) k_gemv_f32 for few rows (O <= 1024: a GDP block's decay and beta, the router): a block a
 * row, every thread's float4s of it loaded first, the sum over the block (another order than k_gemv_f32's) */
__global__ void __launch_bounds__(256) k_gemv_f32r(float *y, const float *__restrict__ x, const float *__restrict__ W, int O, int I) {
    COLI_PDL_WAIT();
    __shared__ float red[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float4 *w = reinterpret_cast<const float4 *>(W + (size_t)r * I), *x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.f;
    if (I <= 256 * 4 * 4) {
        float4 wv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { const int u = tid + 256 * j; if (u < I / 4) wv[j] = __ldg(w + u); }
#pragma unroll
        for (int j = 0; j < 4; j++) { const int u = tid + 256 * j; if (u < I / 4) { const float4 xv = x4[u]; acc += wv[j].x * xv.x + wv[j].y * xv.y + wv[j].z * xv.z + wv[j].w * xv.w; } }
    } else for (int u = tid; u < I / 4; u += 256) { const float4 v = __ldg(w + u), xv = x4[u]; acc += v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w; }
    acc = wsum(acc);
    if (!(tid & 31)) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) { float v = tid < 8 ? red[tid] : 0.f; v = wsum(v); if (!tid) y[r] = v; }
}
/* (NC_ROUTE_FUSED) a decode step's router (its rows in BF16, a copy of the float matrix) and down (int4) in one launch:
 * both read the shortcut; a warp a row, its row's weights requested before the kernel waits for the one before it */
template <int GU, int DU>   /* 16-byte loads a lane: the router's row (I / 256), the down's (I / 1024) */
__global__ void __launch_bounds__(256) k_route_down(const float *__restrict__ x, const uint16_t *__restrict__ Wg, int NG,
                                                     const uint8_t *__restrict__ Wd, const float *__restrict__ sd, int ND,
                                                     float *yg, float *yd, int I) {
    extern __shared__ float xs[];
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const bool g = r < NG, valid = r < NG + ND;
    uint4 wv[GU > DU ? GU : DU];
    if (valid) {
        if (g) { const uint4 *w = reinterpret_cast<const uint4 *>(Wg + (size_t)r * I);
#pragma unroll
            for (int j = 0; j < GU; j++) wv[j] = __ldg(w + lane + 32 * j); }
        else { const uint4 *w = reinterpret_cast<const uint4 *>(Wd + (size_t)(r - NG) * (I / 2));
#pragma unroll
            for (int j = 0; j < DU; j++) wv[j] = __ldg(w + lane + 32 * j); }
    }
    COLI_PDL_WAIT();
    for (int i = threadIdx.x; i < I / 4; i += 256) reinterpret_cast<float4 *>(xs)[i] = reinterpret_cast<const float4 *>(x)[i];
    __syncthreads();
    if (!valid) return;
    float acc = 0.f;
    if (g) {
#pragma unroll
        for (int j = 0; j < GU; j++) {
            const unsigned ww[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w}; const float *xv = xs + (lane + 32 * j) * 8;
#pragma unroll
            for (int k = 0; k < 4; k++) acc += __uint_as_float(ww[k] << 16) * xv[2 * k] + __uint_as_float(ww[k] & 0xFFFF0000u) * xv[2 * k + 1];
        }
    } else {
        const float *sr = sd + (size_t)(r - NG) * (I / 64);
#pragma unroll
        for (int j = 0; j < DU; j++) {
            const int u = lane + 32 * j; const unsigned ww[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w}; const float *xv = xs + u * 32; float a = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++)
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const unsigned by = (ww[k] >> (8 * b)) & 255u;
                    a += xv[k * 8 + b * 2] * (float)((int)(by & 15u) - 8) + xv[k * 8 + b * 2 + 1] * (float)((int)(by >> 4) - 8);
                }
            acc += a * __ldg(sr + (u >> 1));
        }
    }
    acc = wsum(acc);
    if (!lane) { if (g) yg[r] = acc; else yd[r - NG] = acc; }
}
__global__ void k_f2bf(const float *__restrict__ f, uint16_t *b, size_t n) {   /* (round to nearest even) */
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const unsigned u = __float_as_uint(f[i]); b[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}
/* the residual: S = S * rt + U * wr (when U), then up to two reads with their RMSNorm; one block */
struct ResP { float wr[NS], rt[NS], f1[NS], f2[NS]; const float *n1, *n2; float *o1, *o2; int write, two; float eps; };
__global__ void k_res(float *S, const float *U, ResP p, int D) {
    COLI_PDL_WAIT();   /* a block a token (the prompt's rows) */
    __shared__ float red[2][32];
    S += (size_t)blockIdx.x * NS * D; U += (size_t)blockIdx.x * D; p.o1 += (size_t)blockIdx.x * D; if (p.two) p.o2 += (size_t)blockIdx.x * D;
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
struct GdpP { const float *qc, *kc, *vc, *A, *dtb, *on; float *hq, *hk, *hv, *st; int H, dk, dv, nh, Cq, Ck, Cv; float eps, gmin; };
__global__ void __launch_bounds__(256) k_gdp(const float *P, const float *G, float *Y, GdpP p) {
    COLI_PDL_WAIT();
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
    const float al = expf(fmaxf(-expf(p.A[h]) * sp, p.gmin));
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

/* (NC_GDP4, default on) k_gdp with the state a warp 8 of a head's 64 rows, a lane 4 of a row's 128 columns (a float4:
 * the warp's loads and stores one stretch of 512 bytes), the rows' sums over the warp interleaved (gdp_red8); the state
 * (written only by this kernel, the step before) and the conv weights read before COLI_PDL_WAIT, while the kernel before
 * ends. The same steps as k_gdp, the sums in another order */
__device__ __forceinline__ void gdp_red8(float (&v)[8]) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xffffffffu, v[r], off);
}
__global__ void __launch_bounds__(256) k_gdp4(const float *P, const float *G, float *Y, GdpP p) {
    const int h = blockIdx.x, tid = threadIdx.x, dk = 128, dv = 64, nh = 3, warp = tid >> 5, lane = tid & 31, r0 = warp * 8;
    __shared__ __align__(16) float qs[128], ks[3][128], vs[3][64];
    __shared__ float ys[64], red[2];
    float4 *S4 = reinterpret_cast<float4 *>(p.st + (size_t)h * dv * dk);
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; r++) s[r] = S4[(r0 + r) * 32 + lane];
    float cw[3][4];
#pragma unroll
    for (int i3 = 0; i3 < 3; i3++) {
        const int i = tid + 256 * i3; const float *w = nullptr;
        if (i < dk) w = p.qc + (size_t)(h * dk + i) * 4;
        else if (i < dk + nh * dk) w = p.kc + (size_t)(h * nh * dk + i - dk) * 4;
        else if (i < dk + nh * dk + nh * dv) w = p.vc + (size_t)(h * nh * dv + i - dk - nh * dk) * 4;
        cw[i3][0] = w ? w[0] : 0.f; cw[i3][1] = w ? w[1] : 0.f; cw[i3][2] = w ? w[2] : 0.f; cw[i3][3] = w ? w[3] : 0.f;
    }
    const float Ah = p.A[h], bh = p.dtb[h], onw = tid < dv ? p.on[h * dv + tid] : 0.f;
    COLI_PDL_WAIT();
    const float *q = P, *k = P + p.Cq, *v = P + p.Cq + p.Ck, *g = P + p.Cq + p.Ck + p.Cv;
#pragma unroll
    for (int i3 = 0; i3 < 3; i3++) {
        const int i = tid + 256 * i3;
        if (i >= dk + nh * dk + nh * dv) break;
        int c; const float *src; float *hist; float *dst;
        if (i < dk) { c = h * dk + i; src = q; hist = p.hq; dst = &qs[i]; }
        else if (i < dk + nh * dk) { const int j = i - dk; c = h * nh * dk + j; src = k; hist = p.hk; dst = &ks[j / dk][j % dk]; }
        else { const int j = i - dk - nh * dk; c = h * nh * dv + j; src = v; hist = p.hv; dst = &vs[j / dv][j % dv]; }
        const float x = src[c]; float *hc = hist + (size_t)c * 3;
        const float y = cw[i3][0] * hc[0] + cw[i3][1] * hc[1] + cw[i3][2] * hc[2] + cw[i3][3] * x;
        hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = x;
        *dst = siluf(y);
    }
    __syncthreads();
    const float dec = G[h], sp = dec + bh > 20.f ? dec + bh : log1pf(expf(dec + bh));
    const float al = expf(fmaxf(-expf(Ah) * sp, p.gmin));
#pragma unroll
    for (int r = 0; r < 8; r++) { s[r].x *= al; s[r].y *= al; s[r].z *= al; s[r].w *= al; }
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const float4 kr = reinterpret_cast<const float4 *>(ks[j])[lane];
        const float kinv = 1.f / sqrtf(wsum(kr.x * kr.x + kr.y * kr.y + kr.z * kr.z + kr.w * kr.w) + 1e-6f);
        const float kx = kr.x * kinv, ky = kr.y * kinv, kz = kr.z * kinv, kw = kr.w * kinv;
        float u[8];
#pragma unroll
        for (int r = 0; r < 8; r++) u[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
        gdp_red8(u);
        const float be = sigm(G[p.H + h * nh + j]);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const float d = be * (vs[j][r0 + r] - u[r]);
            s[r].x += d * kx; s[r].y += d * ky; s[r].z += d * kz; s[r].w += d * kw;
        }
    }
    const float4 qr = reinterpret_cast<const float4 *>(qs)[lane];
    const float qinv = rsqrtf((float)dk) / sqrtf(wsum(qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w) + 1e-6f);
    const float qx = qr.x * qinv, qy = qr.y * qinv, qz = qr.z * qinv, qw = qr.w * qinv;
    float o[8];
#pragma unroll
    for (int r = 0; r < 8; r++) { S4[(r0 + r) * 32 + lane] = s[r]; o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw; }
    gdp_red8(o);
    if (lane < 8) {
        float ov = o[0];
#pragma unroll
        for (int r = 1; r < 8; r++) if (lane == r) ov = o[r];
        ys[r0 + lane] = ov * siluf(g[h * dv + r0 + lane]);
    }
    __syncthreads();
    float yv = 0.f;
    if (tid < dv) { yv = ys[tid]; const float sq = wsum(yv * yv); if (!lane) red[warp] = sq; }
    __syncthreads();
    if (tid < dv) Y[h * dv + tid] = yv * rsqrtf((red[0] + red[1]) / dv + p.eps) * onw;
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

/* MQA decode split: the live K/V range cut in slices, a block a slice with every head
 * (one K/V head: a key row read once for all 16), the scores a tile at a time with an online softmax, the slice's
 * unnormalized sum and its (max, den) to a partial the merge folds. hd == blockDim == 256, H <= 16. */
#define AT_TILE 64
#define AT_H 16
/* the K/V cache's rows f32 or f16 (NC_KV16, f16: the prompt's tensor-core attention
 * rounded them to f16 already) */
__device__ __forceinline__ float kvld(const float *p) { return __ldg(p); }
__device__ __forceinline__ float kvld(const __half *p) { return __half2float(__ldg(p)); }
__device__ __forceinline__ void kvst(float *p, float v) { *p = v; }
__device__ __forceinline__ void kvst(__half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ float4 kvld4(const float *p) { return __ldg(reinterpret_cast<const float4 *>(p)); }
__device__ __forceinline__ float4 kvld4(const __half *p) {
    const uint2 u = __ldg(reinterpret_cast<const uint2 *>(p));
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <typename KT, bool KS4 = false>
__global__ void __launch_bounds__(256) k_attn_part(const float *__restrict__ q, const KT *__restrict__ kc, const KT *__restrict__ vc,
                                                   int T0, int H, float scl, float *__restrict__ part, float *__restrict__ pmd, int nsplit, int qld) {
    COLI_PDL_WAIT();
    constexpr int HD = 256;
    const int T = T0 + blockIdx.y;   /* query y sees keys [0, T0 + y): the prompt's rows causal */
    q += (size_t)blockIdx.y * qld; part += (size_t)blockIdx.y * nsplit * H * HD; pmd += (size_t)blockIdx.y * nsplit * H * 2;
    __shared__ __align__(16) float qs[AT_H][HD];
    __shared__ float sc[AT_H][AT_TILE], m_run[AT_H], den[AT_H], scale[AT_H];
    const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int per = (T + nsplit - 1) / nsplit, begin = s * per, end = min(T, begin + per);
    for (int i = tid; i < H * HD; i += 256) qs[i / HD][i % HD] = q[i];
    if (tid < AT_H) { m_run[tid] = -INFINITY; den[tid] = 0.f; }
    __syncthreads();
    float o[AT_H];
#pragma unroll
    for (int h = 0; h < AT_H; h++) o[h] = 0.f;
    for (int t0 = begin; t0 < end; t0 += AT_TILE) {
        const int nt = min(AT_TILE, end - t0);
        if (KS4) {   /* four lanes a key, eight keys a warp: a lane's 16 four-wide pieces (interleaved), two shuffles a head */
            const int jj = wp * 8 + (lane >> 2), part = lane & 3;
            if (jj < nt) {
                const KT *kr = kc + (size_t)(t0 + jj) * HD;
                float4 kv[16];
#pragma unroll
                for (int i = 0; i < 16; i++) kv[i] = kvld4(kr + 4 * (part + 4 * i));
#pragma unroll
                for (int h = 0; h < AT_H; h++) {
                    if (h >= H) break;
                    float a = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; i++) { const float4 qv = *reinterpret_cast<const float4 *>(&qs[h][4 * (part + 4 * i)]); a += kv[i].x * qv.x + kv[i].y * qv.y + kv[i].z * qv.z + kv[i].w * qv.w; }
                    a += __shfl_xor_sync(0xffffffffu, a, 1, 4); a += __shfl_xor_sync(0xffffffffu, a, 2, 4);
                    if (!part) sc[h][jj] = a * scl;
                }
            } else {   /* the shuffles' other lanes still in step */
#pragma unroll
                for (int h = 0; h < AT_H; h++) { if (h >= H) break; float a = 0.f; a += __shfl_xor_sync(0xffffffffu, a, 1, 4); a += __shfl_xor_sync(0xffffffffu, a, 2, 4); }
            }
        } else
        for (int jj = wp; jj < nt; jj += 8) {   /* a warp a key: its row once, the 16 dots */
            const KT *kr = kc + (size_t)(t0 + jj) * HD;
            float kv[8];
#pragma unroll
            for (int r = 0; r < 8; r++) kv[r] = kvld(kr + lane + 32 * r);
#pragma unroll
            for (int h = 0; h < AT_H; h++) {
                if (h >= H) break;
                float a = 0.f;
#pragma unroll
                for (int r = 0; r < 8; r++) a += kv[r] * qs[h][lane + 32 * r];
                a = wsum(a);
                if (!lane) sc[h][jj] = a * scl;
            }
        }
        __syncthreads();
        for (int h = wp; h < H; h += 8) {   /* a warp a head: the tile's max, the rescale, the exps */
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[h][j]);
            m = wmax(m);
            const float mn = fmaxf(m_run[h], m), f = m_run[h] == -INFINITY ? 0.f : __expf(m_run[h] - mn);
            float sum = 0.f;
            for (int j = lane; j < nt; j += 32) { const float e = __expf(sc[h][j] - mn); sc[h][j] = e; sum += e; }
            sum = wsum(sum);
            if (!lane) { den[h] = den[h] * f + sum; m_run[h] = mn; scale[h] = f; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < AT_H; h++) if (h < H) o[h] *= scale[h];
        if (KS4) {   /* a thread a column, 16 value rows' loads in flight before their sums */
            for (int j0 = 0; j0 < nt; j0 += 16) {
                float v[16];
#pragma unroll
                for (int u = 0; u < 16; u++) v[u] = j0 + u < nt ? kvld(vc + (size_t)(t0 + j0 + u) * HD + tid) : 0.f;
#pragma unroll
                for (int u = 0; u < 16; u++) {
                    if (j0 + u >= nt) break;
#pragma unroll
                    for (int h = 0; h < AT_H; h++) if (h < H) o[h] += sc[h][j0 + u] * v[u];
                }
            }
        } else
        for (int jj = 0; jj < nt; jj++) {   /* a thread a column: a value row once for every head */
            const float v = kvld(vc + (size_t)(t0 + jj) * HD + tid);
#pragma unroll
            for (int h = 0; h < AT_H; h++) if (h < H) o[h] += sc[h][jj] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < AT_H; h++) if (h < H) part[((size_t)s * H + h) * HD + tid] = o[h];
    if (tid < H) { pmd[(s * H + tid) * 2] = begin < end ? m_run[tid] : -INFINITY; pmd[(s * H + tid) * 2 + 1] = den[tid]; }
}
/* the merge with the slices' weights once a head (in shared memory) and 8 slices' loads in flight a thread: a block a
 * head and 64 columns */
__global__ void __launch_bounds__(64) k_attn_merge2(const float *__restrict__ part, const float *__restrict__ pmd, float *o, int H, int nsplit, int ldo = 0) {
    COLI_PDL_WAIT();
    __shared__ float fs[1024], red[2];
    const int h = blockIdx.x, t = threadIdx.x, c = blockIdx.y * 64 + t;
    part += (size_t)blockIdx.z * nsplit * H * 256; pmd += (size_t)blockIdx.z * nsplit * H * 2; o += (size_t)blockIdx.z * ldo;
    float M = -INFINITY;
    for (int s = t; s < nsplit; s += 64) M = fmaxf(M, pmd[(s * H + h) * 2]);
    M = wmax(M); if ((t & 31) == 0) fs[1000 + (t >> 5)] = M;
    __syncthreads(); M = fmaxf(fs[1000], fs[1001]); __syncthreads();
    float dn = 0.f;
    for (int s = t; s < nsplit; s += 64) { const float m = pmd[(s * H + h) * 2], f = m == -INFINITY ? 0.f : __expf(m - M); fs[s] = f; dn += f * pmd[(s * H + h) * 2 + 1]; }
    dn = wsum(dn); if ((t & 31) == 0) red[t >> 5] = dn;
    __syncthreads(); dn = red[0] + red[1];
    float a = 0.f; int s = 0;
    for (; s + 8 <= nsplit; s += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = __ldg(part + ((size_t)(s + u) * H + h) * 256 + c);
#pragma unroll
        for (int u = 0; u < 8; u++) a += v[u] * fs[s + u];
    }
    for (; s < nsplit; s++) a += __ldg(part + ((size_t)s * H + h) * 256 + c) * fs[s];
    o[h * 256 + c] = a / dn;
}
__global__ void k_attn_merge(const float *part, const float *pmd, float *o, int H, int nsplit) {
    COLI_PDL_WAIT();
    const int h = blockIdx.x, c = threadIdx.x;
    part += (size_t)blockIdx.y * nsplit * H * 256; pmd += (size_t)blockIdx.y * nsplit * H * 2; o += (size_t)blockIdx.y * H * 256;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, pmd[(s * H + h) * 2]);
    float a = 0.f, dn = 0.f;
    for (int s = 0; s < nsplit; s++) {
        const float m = pmd[(s * H + h) * 2];
        if (m == -INFINITY) continue;
        const float f = __expf(m - M);
        a += part[((size_t)s * H + h) * 256 + c] * f; dn += pmd[(s * H + h) * 2 + 1] * f;
    }
    o[h * 256 + c] = a / dn;
}
/* the prompt's MQA on tensor cores (mma.sync m16n8k16, f16 operands, f32 sums; one fp16
 * plane): a block 4 query tokens x 16 heads = 64 rows, key tiles of 64 read once for the four;
 * Q's fragments and O in registers, the scores and P through shared memory, an online softmax a row */
#define AQ_T 4
#define AK 64
#define AKS (256 + 8)   /* a key row in halves, padded */
#define AVS (AK + 8)    /* a transposed value row (a dim's 64 keys), padded */
#define ASS (AK + 4)
__device__ __forceinline__ uint32_t h2u(float x, float y) { __half2 h = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t *>(&h); }
template <typename KT>
__global__ void __launch_bounds__(256) k_attn_tc(const float *__restrict__ q, int qld, const KT *__restrict__ kc, const KT *__restrict__ vc,
                                                 int Tbase, int nt, float scl, float *__restrict__ Y, int ldy) {   /* 16 heads of a row of ldy */
    extern __shared__ __align__(16) unsigned char atc_sm[];
    __half *KV = reinterpret_cast<__half *>(atc_sm);                          /* K [64][AKS] or V^T [256][AVS] */
    float *Sm = reinterpret_cast<float *>(atc_sm + 256 * AVS * 2);            /* [64 rows][ASS] */
    __half *Pm = reinterpret_cast<__half *>(Sm + 64 * ASS);               /* [64 rows][AVS] */
    float *mrow = reinterpret_cast<float *>(Pm + 64 * AVS), *lrow = mrow + 64, *crow = lrow + 64;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int qt0 = blockIdx.x * AQ_T, rb = w & 3, half_ = w >> 2;        /* rb: the warp's token (16 rows = its heads) */
    const int Tmax = Tbase + min(qt0 + AQ_T, nt) - 1;                     /* the last token's visible keys */
    /* Q's fragments, rows rb*16 + g (+8) = heads g, g+8 of token qt0 + rb */
    uint32_t qa[16][4];
    {
        const int tok = min(qt0 + rb, nt - 1);
        const float *q0 = q + (size_t)tok * qld + g * 256, *q1 = q0 + 8 * 256;
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            const int k = ks * 16 + 2 * t4;
            qa[ks][0] = h2u(q0[k], q0[k + 1]); qa[ks][1] = h2u(q1[k], q1[k + 1]);
            qa[ks][2] = h2u(q0[k + 8], q0[k + 9]); qa[ks][3] = h2u(q1[k + 8], q1[k + 9]);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    if (tid < 64) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    for (int j0 = 0; j0 < Tmax; j0 += AK) {
        __syncthreads();
        for (int i = tid; i < AK * 64; i += 256) {   /* K tile: 64 keys x 64 float4 */
            const int key = i >> 6, c4 = i & 63, j = j0 + key;
            float4 v = j < Tmax ? kvld4(kc + (size_t)j * 256 + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
            uint2 u; u.x = h2u(v.x, v.y); u.y = h2u(v.z, v.w);
            *reinterpret_cast<uint2 *>(KV + key * AKS + c4 * 4) = u;
        }
        __syncthreads();
        {   /* S = Q K^T: the warp's 16 rows x its 32 keys */
            float s[4][4];
#pragma unroll
            for (int n = 0; n < 4; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 16; ks++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const __half *kr = KV + (half_ * 32 + n * 8 + g) * AKS + ks * 16 + 2 * t4;
                    mma16816(s[n], qa[ks], *reinterpret_cast<const uint32_t *>(kr), *reinterpret_cast<const uint32_t *>(kr + 8));
                }
#pragma unroll
            for (int n = 0; n < 4; n++) {
                float *r0 = Sm + (rb * 16 + g) * ASS + half_ * 32 + n * 8 + 2 * t4, *r1 = r0 + 8 * ASS;
                r0[0] = s[n][0]; r0[1] = s[n][1]; r1[0] = s[n][2]; r1[1] = s[n][3];
            }
        }
        __syncthreads();
        for (int i = tid; i < AK * 64; i += 256) {   /* V tile transposed: V^T[dim][key] */
            const int key = i >> 6, c4 = i & 63, j = j0 + key;
            float4 v = j < Tmax ? kvld4(vc + (size_t)j * 256 + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
            KV[(c4 * 4 + 0) * AVS + key] = __float2half_rn(v.x); KV[(c4 * 4 + 1) * AVS + key] = __float2half_rn(v.y);
            KV[(c4 * 4 + 2) * AVS + key] = __float2half_rn(v.z); KV[(c4 * 4 + 3) * AVS + key] = __float2half_rn(v.w);
        }
        {   /* the softmax: 4 threads a row, 16 keys each */
            const int r = tid >> 2, part = tid & 3, Tv = Tbase + qt0 + (r >> 4);
            float sv[16], mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 16; c++) { const int key = part * 16 + c; sv[c] = j0 + key < Tv ? Sm[r * ASS + key] * scl : -INFINITY; mx = fmaxf(mx, sv[c]); }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mo = mrow[r], mn = fmaxf(mo, mx);
            float sum = 0.f;
#pragma unroll
            for (int c = 0; c < 16; c++) { const float p = mn == -INFINITY ? 0.f : __expf(sv[c] - mn); sum += p; Pm[r * AVS + part * 16 + c] = __float2half_rn(p); }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            __syncwarp();
            if (!part) { const float cf = mo == -INFINITY ? 0.f : __expf(mo - mn); crow[r] = cf; lrow[r] = lrow[r] * cf + sum; mrow[r] = mn; }
        }
        __syncthreads();
        {   /* O = O * corr + P V: the warp's 16 rows x its 128 dims */
            const float c0 = crow[rb * 16 + g], c1 = crow[rb * 16 + g + 8];
#pragma unroll
            for (int n = 0; n < 16; n++) { o[n][0] *= c0; o[n][1] *= c0; o[n][2] *= c1; o[n][3] *= c1; }
#pragma unroll
            for (int ks = 0; ks < AK / 16; ks++) {
                uint32_t pa[4];
                const __half *p0 = Pm + (rb * 16 + g) * AVS + ks * 16 + 2 * t4, *p1 = p0 + 8 * AVS;
                pa[0] = *reinterpret_cast<const uint32_t *>(p0); pa[1] = *reinterpret_cast<const uint32_t *>(p1);
                pa[2] = *reinterpret_cast<const uint32_t *>(p0 + 8); pa[3] = *reinterpret_cast<const uint32_t *>(p1 + 8);
#pragma unroll
                for (int n = 0; n < 16; n++) {
                    const __half *vr = KV + (half_ * 128 + n * 8 + g) * AVS + ks * 16 + 2 * t4;
                    mma16816(o[n], pa, *reinterpret_cast<const uint32_t *>(vr), *reinterpret_cast<const uint32_t *>(vr + 8));
                }
            }
        }
    }
    __syncthreads();
    const int tok = qt0 + rb;
    if (tok >= nt) return;
    const float i0 = 1.f / lrow[rb * 16 + g], i1 = 1.f / lrow[rb * 16 + g + 8];
    float *y0 = Y + (size_t)tok * ldy + g * 256 + half_ * 128, *y1 = y0 + 8 * 256;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        *reinterpret_cast<float2 *>(y0 + n * 8 + 2 * t4) = make_float2(o[n][0] * i0, o[n][1] * i0);
        *reinterpret_cast<float2 *>(y1 + n * 8 + 2 * t4) = make_float2(o[n][2] * i1, o[n][3] * i1);
    }
}
#define ATC_SMEM ((size_t)256 * AVS * 2 + (size_t)64 * ASS * 4 + (size_t)64 * AVS * 2 + 3 * 64 * 4)

/* this token's K/V row into the caches */
/* MQA decode on tensor cores over the f16 cache (flash-decoding): the 16 heads one m16 tile, a warp pair a slice of
 * the keys 16 at a time (S = Q K^T from the cache's rows straight into the fragments, the online softmax in registers,
 * O += P V with V through ldmatrix.trans), each warp of the pair 128 of the 256 dims; a slice's unnormalized sum and
 * (max, den) to the partials k_attn_merge2 folds. No block barrier */
/* ---- the sparse attention's lightning indexer (DSA): the reference's numbers (LayerNorm with a bias, the key rounded
 * to bf16, e4m3 under a power-of-two scale rounded up from amax / 448), a query's logits over the causal keys
 * ks[t] * sum_h w'_h relu(q8_h . k8[t]), its topk keys by a radix selection, ties in order ---- */
__device__ __forceinline__ float ue8m0f(float amax) { uint32_t u = __float_as_uint(amax / 448.f); u = (u + 0x007FFFFFu) & 0x7F800000u; return __uint_as_float(u); }
__device__ __forceinline__ float e4m3f(float v) { __nv_fp8_e4m3 q(v); return float(q); }   /* round to nearest even, saturating */
__device__ __forceinline__ float bsum(float v, float *red) {   /* a block's sum (blockDim a multiple of 32, <= 1024) */
    v = wsum(v); const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads(); if (!l) red[w] = v; __syncthreads();
    float t = l < nw ? red[l] : 0.f; return wsum(t);
}
__device__ __forceinline__ float bmax(float v, float *red) {
    v = wmax(v); const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads(); if (!l) red[w] = v; __syncthreads();
    float t = l < nw ? red[l] : 0.f; return wmax(t);
}
__global__ void k_lnorm(float *y, const float *x, const float *w, const float *b, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.x * n; y += (size_t)blockIdx.x * n;
    float s = 0.f; for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    const float mean = bsum(s, red) / n;
    float v = 0.f; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = x[i] - mean; v += d * d; }
    const float r = rsqrtf(bsum(v, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (x[i] - mean) * r * w[i] + b[i];
}
/* a token's indexer projections in one launch: the input LayerNorm'd (with a bias) for wq_b's rows, as it is for wk's
 * and weights_proj's; f32 activations against the int4g64 rows (a lane 8 weights a step), a warp a row */
__device__ __forceinline__ float i4row(const float *xs, const uint8_t *q, const float *sc, int I) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(q); const float4 *x4 = reinterpret_cast<const float4 *>(xs);
    const int lane = threadIdx.x & 31; float acc = 0.f;
    for (int j = lane; j < I / 8; j += 32) {
        const uint32_t v = __ldg(w + j); const float4 a = x4[2 * j], b = x4[2 * j + 1];
        const float p = a.x * (float)((int)(v & 15u) - 8) + a.y * (float)((int)((v >> 4) & 15u) - 8) + a.z * (float)((int)((v >> 8) & 15u) - 8) + a.w * (float)((int)((v >> 12) & 15u) - 8)
                      + b.x * (float)((int)((v >> 16) & 15u) - 8) + b.y * (float)((int)((v >> 20) & 15u) - 8) + b.z * (float)((int)((v >> 24) & 15u) - 8) + b.w * (float)((int)(v >> 28) - 8);
        acc += p * __ldg(sc + (j >> 3));
    }
    return wsum(acc);
}
__global__ void __launch_bounds__(256) k_dsa_proj(float *qo, float *ko, float *wo, const float *__restrict__ x, const float *lnw, const float *lnb,
                                                  const uint8_t *qq, const float *qs, int Oq, const uint8_t *kq, const float *ks, int Ok,
                                                  const float *__restrict__ W, int IH, int I) {
    COLI_PDL_WAIT();
    extern __shared__ __align__(16) float dsm[];
    __shared__ float red[32];
    float *xs = dsm, *xn = dsm + I;
    float s = 0.f; for (int i = threadIdx.x; i < I; i += blockDim.x) { const float v = x[i]; xs[i] = v; s += v; }
    const float mean = bsum(s, red) / I;
    float v2 = 0.f; for (int i = threadIdx.x; i < I; i += blockDim.x) { const float d = xs[i] - mean; v2 += d * d; }
    const float rs = rsqrtf(bsum(v2, red) / I + 1e-6f);
    for (int i = threadIdx.x; i < I; i += blockDim.x) xn[i] = (xs[i] - mean) * rs * lnw[i] + lnb[i];
    __syncthreads();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r < Oq) { const float a = i4row(xn, qq + (size_t)r * (I / 2), qs + (size_t)r * (I / 64), I); if (!lane) qo[r] = a; }
    else if (r < Oq + Ok) { const int k = r - Oq; const float a = i4row(xs, kq + (size_t)k * (I / 2), ks + (size_t)k * (I / 64), I); if (!lane) ko[k] = a; }
    else if (r < Oq + Ok + IH) {
        const int h = r - Oq - Ok; const float4 *x4 = reinterpret_cast<const float4 *>(xs), *w4 = reinterpret_cast<const float4 *>(W + (size_t)h * I);
        float a = 0.f; for (int i = lane; i < I / 4; i += 32) { const float4 u = x4[i], v = __ldg(w4 + i); a += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w; }
        a = wsum(a); if (!lane) wo[h] = a;
    }
}
/* the indexer's head weights of the rows (weights_proj, a few rows of f32): a warp a head */
__global__ void k_dsa_w(float *w, const float *x, const float *W, int I, int IH) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    if (h >= IH) return;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)r * I), *wr = reinterpret_cast<const float4 *>(W + (size_t)h * I);
    float a = 0.f;
    for (int i = lane; i < I / 4; i += 32) { const float4 u = __ldg(xr + i), v = __ldg(wr + i); a += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w; }
    a = wsum(a);
    if (!lane) w[(size_t)r * IH + h] = a;
}
/* the rows' index keys into the fp8 cache at pos0 + row: blockDim == hd (128) */
__global__ void k_dsa_kput(uint8_t *k8, float *ks, const float *k, int ldk, const float *w, const float *b, int pos0) {
    COLI_PDL_WAIT();
    __shared__ float red[32];
    const int r = blockIdx.x, c = threadIdx.x, hd = blockDim.x;
    const float x = k[(size_t)r * ldk + c];
    const float mean = bsum(x, red) / hd, d = x - mean, var = bsum(d * d, red) / hd;
    const float nv = __bfloat162float(__float2bfloat16_rn(d * rsqrtf(var + 1e-6f) * w[c] + b[c]));
    const float s = ue8m0f(bmax(fabsf(nv), red));
    __nv_fp8_e4m3 q(s > 0.f ? nv / s : 0.f);
    k8[(size_t)(pos0 + r) * hd + c] = q.__x;
    if (!c) ks[pos0 + r] = s;
}
/* a row's logits over its causal keys [0, T0 + row): its 4 heads' 128-wide queries quantized here (warp h head h) */
/* a prompt's indexer queries as the fp8 products take them: a head's e4m3 bytes under its power-of-two scale, the
 * head's weight with that scale folded in (as the logits kernel's) */
__global__ void k_dsa_qprep(uint8_t *q8, float *wq, const float *q, int ldq, const float *wv, int ldw, int IH) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    if (h >= IH) return;
    q += (size_t)r * ldq; float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = q[h * 128 + lane + 32 * i]; a = fmaxf(a, fabsf(v[i])); }
    a = wmax(a); const float sc = ue8m0f(a);
#pragma unroll
    for (int i = 0; i < 4; i++) { __nv_fp8_e4m3 e(sc > 0.f ? v[i] / sc : 0.f); q8[(size_t)r * IH * 128 + h * 128 + lane + 32 * i] = e.__x; }
    if (!lane) wq[r * IH + h] = wv[(size_t)r * ldw + h] * sc * rsqrtf(128.f) * rsqrtf((float)IH);
}
/* a prompt's logits on the fp8 tensor cores (4 heads): a block 32 queries x 128 keys, a warp an m16 tile of 4 queries'
 * 4 heads over the 128 keys (k32 steps of e4m3, f32 sums), the heads' relu'd products weighted and summed by shuffles */
#define DQ_S 144
__global__ void __launch_bounds__(256) k_dsa_logits_mma(float *lg, int ldlg, const uint8_t *__restrict__ q8, const float *__restrict__ wq,
                                                        const uint8_t *__restrict__ k8, const float *__restrict__ ks, int T0, int nr) {
    __shared__ __align__(16) uint8_t As[128 * DQ_S], Ks[128 * DQ_S];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int q0 = blockIdx.y * 32, k0 = blockIdx.x * 128, nq = min(32, nr - q0);
    if (k0 >= T0 + q0 + nq - 1) return;   /* past every query's keys */
    for (int i = tid; i < 128 * 8; i += 256) {
        const int r = i >> 3, c = i & 7;
        const uint4 z = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(As + r * DQ_S + c * 16) = r < nq * 4 ? __ldg(reinterpret_cast<const uint4 *>(q8 + (size_t)(q0 * 4 + r) * 128) + c) : z;
        *reinterpret_cast<uint4 *>(Ks + r * DQ_S + c * 16) = k0 + r < T0 + nr ? __ldg(reinterpret_cast<const uint4 *>(k8 + (size_t)(k0 + r) * 128) + c) : z;
    }
    __syncthreads();
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    const uint8_t *ar = As + (w * 16 + g) * DQ_S + t4 * 4;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t *>(ar + kk * 32); a[1] = *reinterpret_cast<const uint32_t *>(ar + 8 * DQ_S + kk * 32);
        a[2] = *reinterpret_cast<const uint32_t *>(ar + kk * 32 + 16); a[3] = *reinterpret_cast<const uint32_t *>(ar + 8 * DQ_S + kk * 32 + 16);
#pragma unroll
        for (int n = 0; n < 16; n++) {
            const uint8_t *br = Ks + (n * 8 + g) * DQ_S + kk * 32 + t4 * 4;
            mma_e4m3(acc[n], a, *reinterpret_cast<const uint32_t *>(br), *reinterpret_cast<const uint32_t *>(br + 16));
        }
    }
    /* rows g, g + 8: query w * 4 + (g >> 2) (+ 2), head g & 3 */
    const int qa = q0 + w * 4 + (g >> 2), qb = qa + 2, h = g & 3;
    const float wa = qa < nr ? wq[qa * 4 + h] : 0.f, wb = qb < nr ? wq[qb * 4 + h] : 0.f;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        float v0 = wa * fmaxf(acc[n][0], 0.f), v1 = wa * fmaxf(acc[n][1], 0.f), v2 = wb * fmaxf(acc[n][2], 0.f), v3 = wb * fmaxf(acc[n][3], 0.f);
#pragma unroll
        for (int o = 4; o <= 8; o <<= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, o); v1 += __shfl_xor_sync(0xffffffffu, v1, o);
            v2 += __shfl_xor_sync(0xffffffffu, v2, o); v3 += __shfl_xor_sync(0xffffffffu, v3, o);
        }
        if (h == 0) {
            const int t = k0 + n * 8 + t4 * 2;
            if (qa < nr) { float *o = lg + (size_t)qa * ldlg; const int T = T0 + qa; if (t < T) o[t] = v0 * __ldg(ks + t); if (t + 1 < T) o[t + 1] = v1 * __ldg(ks + t + 1); }
            if (qb < nr) { float *o = lg + (size_t)qb * ldlg; const int T = T0 + qb; if (t < T) o[t] = v2 * __ldg(ks + t); if (t + 1 < T) o[t + 1] = v3 * __ldg(ks + t + 1); }
        }
    }
}
__global__ void __launch_bounds__(256) k_dsa_logits(float *lg, int ldlg, const float *q, int ldq, const float *wv, int ldw,
                                                    const uint8_t *__restrict__ k8, const float *__restrict__ ks, int T0, int IH,
                                                    const float *kraw = nullptr, const float *knw = nullptr, const float *knb = nullptr, uint8_t *k8w = nullptr, float *ksw = nullptr) {
    COLI_PDL_WAIT();
    __shared__ __align__(16) float qs8[8][128]; __shared__ float wq[8], kcur[128], kcs, red[32];
    const int r = blockIdx.y, T = T0 + r, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    q += (size_t)r * ldq; wv += (size_t)r * ldw; lg += (size_t)r * ldlg;
    if (kraw) {   /* a token's decode: its own key (position T - 1) normed and quantized here, block 0 caches it */
        const float x = tid < 128 ? kraw[tid] : 0.f;
        const float mean = bsum(x, red) / 128.f, d = tid < 128 ? x - mean : 0.f, var = bsum(d * d, red) / 128.f;
        const float nv = tid < 128 ? __bfloat162float(__float2bfloat16_rn(d * rsqrtf(var + 1e-6f) * knw[tid] + knb[tid])) : 0.f;
        const float sc = ue8m0f(bmax(fabsf(nv), red));
        if (tid < 128) {
            __nv_fp8_e4m3 e(sc > 0.f ? nv / sc : 0.f); kcur[tid] = float(e);
            if (blockIdx.x == 0) k8w[(size_t)(T - 1) * 128 + tid] = e.__x;
        }
        if (!tid) { kcs = sc; if (blockIdx.x == 0) ksw[T - 1] = sc; }
    }
    if (w < IH) {
        float v[4], a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { v[i] = q[w * 128 + lane + 32 * i]; a = fmaxf(a, fabsf(v[i])); }
        a = wmax(a); const float s = ue8m0f(a);
#pragma unroll
        for (int i = 0; i < 4; i++) qs8[w][lane + 32 * i] = s > 0.f ? e4m3f(v[i] / s) : 0.f;
        if (!lane) wq[w] = wv[w] * s * rsqrtf(128.f) * rsqrtf((float)IH);
    }
    __syncthreads();
    const int t = blockIdx.x * 256 + tid;
    if (t >= T) { if (t < ldlg) lg[t] = -INFINITY; return; }
    if (kraw && t == T - 1) {
        float s = 0.f;
        for (int h = 0; h < IH; h++) { float d = 0.f; for (int c = 0; c < 128; c++) d += qs8[h][c] * kcur[c]; s += wq[h] * fmaxf(d, 0.f); }
        lg[t] = s * kcs; return;
    }
    const uint4 *kr = reinterpret_cast<const uint4 *>(k8 + (size_t)t * 128);
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const uint4 v = __ldg(kr + u); const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                __nv_fp8_e4m3 e; e.__x = (uint8_t)(ww[j] >> (8 * bb)); const float kf = float(e); const int c = u * 16 + j * 4 + bb;
#pragma unroll
                for (int h = 0; h < 8; h++) if (h < IH) d[h] += qs8[h][c] * kf;
            }
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 8; h++) if (h < IH) s += wq[h] * fmaxf(d[h], 0.f);
    lg[t] = s * ks[t];
}
/* a row's topk keys (ascending order of position among those above the kth value, then its ties in order); a row
 * with at most topk keys keeps them all. blockDim 1024 */
__device__ __forceinline__ uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__global__ void __launch_bounds__(1024) k_dsa_select(const float *lg, int ldlg, int T0, int K, int *sel, int ldsel, int *nsel) {
    COLI_PDL_WAIT();
    __shared__ int hist[256]; __shared__ uint32_t s_pre, s_rem; __shared__ int wg[32], we[32];
    const int r = blockIdx.x, T = T0 + r, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    lg += (size_t)r * ldlg; sel += (size_t)r * ldsel;
    if (T <= K) { for (int t = tid; t < T; t += 1024) sel[t] = t; if (!tid) nsel[r] = T; return; }
    uint32_t pre = 0, msk = 0, rem = K;
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int t = tid; t < T; t += 1024) { const uint32_t k = fkey(lg[t]); if ((k & msk) == pre) atomicAdd(&hist[(k >> sh) & 255], 1); }
        __syncthreads();
        if (w == 0) {   /* the bins from the top, 8 a lane: where the count from above reaches rem */
            int c[8], tot = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) { c[i] = hist[255 - lane * 8 - i]; tot += c[i]; }
            int ex = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, ex, o); if (lane >= o) ex += v; }
            ex -= tot;   /* the count above this lane's bins */
            int a = ex;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (a < (int)rem && a + c[i] >= (int)rem) { s_rem = rem - a; s_pre = pre | ((uint32_t)(255 - lane * 8 - i) << sh); }
                a += c[i];
            }
        }
        __syncthreads();
        pre = s_pre; rem = s_rem; msk |= 255u << sh;
    }
    /* compaction in order: a thread a run of keys, one prefix sum of (above, tie) counts */
    const int seg = (T + 1023) / 1024, b0 = min(T, tid * seg), b1 = min(T, b0 + seg);
    int ng = 0, ne = 0;
    for (int t = b0; t < b1; t++) { const uint32_t k = fkey(lg[t]); ng += k > pre; ne += k == pre; }
    int pg = ng, pe = ne;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffffu, pg, o), b = __shfl_up_sync(0xffffffffu, pe, o); if (lane >= o) { pg += a; pe += b; } }
    if (lane == 31) { wg[w] = pg; we[w] = pe; }
    __syncthreads();
    if (w == 0) {
        int a = wg[lane], b = we[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, a, o), y = __shfl_up_sync(0xffffffffu, b, o); if (lane >= o) { a += x; b += y; } }
        wg[lane] = a - wg[lane]; we[lane] = b - we[lane];
    }
    __syncthreads();
    int og = wg[w] + pg - ng, oe = (K - (int)rem) + we[w] + pe - ne;
    for (int t = b0; t < b1; t++) {
        const uint32_t k = fkey(lg[t]);
        if (k > pre) sel[og++] = t;
        else if (k == pre && oe < K) sel[oe++] = t;
    }
    if (!tid) nsel[r] = K;
}
#define DM_VS 136
__global__ void __launch_bounds__(256) k_attn_dmma(const float *__restrict__ q, int qld, const __half *__restrict__ kc, const __half *__restrict__ vc,
                                                   int T, int per, float scl, float *__restrict__ part, float *__restrict__ pmd,
                                                   const int *__restrict__ sel, int ldsel, const int *__restrict__ nk) {
    COLI_PDL_WAIT();
    __shared__ __align__(16) __half Vs[8][16 * DM_VS];
    /* blockIdx.y a query (its row of q, its partials); sel: its keys' rows (the DSA's), nk their count */
    const int y = blockIdx.y, ns = gridDim.x * 4;
    q += (size_t)y * qld; part += (size_t)y * ns * 16 * 256; pmd += (size_t)y * ns * 16 * 2;
    if (sel) sel += (size_t)y * ldsel;
    if (nk) T = nk[y];
    if (per <= 0) per = ((T + ns - 1) / ns + 15) / 16 * 16;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3, dh = w & 1;
    const int sp = blockIdx.x * 4 + (w >> 1), begin = sp * per, end = min(T, begin + per);
    __half *vs = Vs[w];
    uint32_t qa[16][4];
    {
        const float *q0 = q + g * 256, *q1 = q0 + 8 * 256;
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            const int k = ks * 16 + 2 * t4;
            qa[ks][0] = h2u(q0[k] * scl, q0[k + 1] * scl); qa[ks][1] = h2u(q1[k] * scl, q1[k + 1] * scl);
            qa[ks][2] = h2u(q0[k + 8] * scl, q0[k + 9] * scl); qa[ks][3] = h2u(q1[k + 8] * scl, q1[k + 9] * scl);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int j0 = begin; j0 < end; j0 += 16) {
        /* this warp's half of the 16 value rows into its stage */
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int idx = lane + 32 * i, r = idx >> 4, c16 = idx & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j0 + r < end) v = __ldg(reinterpret_cast<const uint4 *>(vc + (size_t)(sel ? sel[j0 + r] : j0 + r) * 256 + dh * 128 + c16 * 8));
            *reinterpret_cast<uint4 *>(vs + r * DM_VS + c16 * 8) = v;
        }
        float s[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const int key = j0 + nt * 8 + g;
            const int kj = min(key, T - 1);
            const uint32_t *kr = reinterpret_cast<const uint32_t *>(kc + (size_t)(sel ? sel[kj] : kj) * 256);
            uint32_t kb[16][2];
#pragma unroll
            for (int ks = 0; ks < 16; ks++) { kb[ks][0] = __ldg(kr + ks * 8 + t4); kb[ks][1] = __ldg(kr + ks * 8 + 4 + t4); }
#pragma unroll
            for (int ks = 0; ks < 16; ks++) mma16816(s[nt], qa[ks], kb[ks][0], kb[ks][1]);
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int key = j0 + nt * 8 + 2 * t4 + c;
                if (key >= end) { s[nt][c] = -INFINITY; s[nt][2 + c] = -INFINITY; }
                mx0 = fmaxf(mx0, s[nt][c]); mx1 = fmaxf(mx1, s[nt][2 + c]);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float f0 = m0 == -INFINITY ? 0.f : __expf(m0 - n0), f1 = m1 == -INFINITY ? 0.f : __expf(m1 - n1);
        float p[2][4], s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                p[nt][c] = s[nt][c] == -INFINITY ? 0.f : __expf(s[nt][c] - n0); s0 += p[nt][c];
                p[nt][2 + c] = s[nt][2 + c] == -INFINITY ? 0.f : __expf(s[nt][2 + c] - n1); s1 += p[nt][2 + c];
            }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        l0 = l0 * f0 + s0; l1 = l1 * f1 + s1; m0 = n0; m1 = n1;
#pragma unroll
        for (int i = 0; i < 16; i++) { o[i][0] *= f0; o[i][1] *= f0; o[i][2] *= f1; o[i][3] *= f1; }
        uint32_t pa[4] = {h2u(p[0][0], p[0][1]), h2u(p[0][2], p[0][3]), h2u(p[1][0], p[1][1]), h2u(p[1][2], p[1][3])};
        __syncwarp();
        const int kr = (lane & 7) + ((lane >> 3) & 1) * 8, nc = (lane >> 4) * 8;
#pragma unroll
        for (int np = 0; np < 8; np++) {
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, vs + kr * DM_VS + np * 16 + nc);
            mma16816(o[2 * np], pa, b0, b1); mma16816(o[2 * np + 1], pa, b2, b3);
        }
        __syncwarp();
    }
    float *pr0 = part + ((size_t)sp * 16 + g) * 256 + dh * 128, *pr1 = pr0 + 8 * 256;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        *reinterpret_cast<float2 *>(pr0 + i * 8 + 2 * t4) = make_float2(o[i][0], o[i][1]);
        *reinterpret_cast<float2 *>(pr1 + i * 8 + 2 * t4) = make_float2(o[i][2], o[i][3]);
    }
    if (!dh && !t4) {
        pmd[(sp * 16 + g) * 2] = begin < end ? m0 : -INFINITY; pmd[(sp * 16 + g) * 2 + 1] = l0;
        pmd[(sp * 16 + g + 8) * 2] = begin < end ? m1 : -INFINITY; pmd[(sp * 16 + g + 8) * 2 + 1] = l1;
    }
}
template <typename KT>
__global__ void k_kvput(KT *kc, KT *vc, const float *kn, const float *vn, int pos, int kd) {
    COLI_PDL_WAIT();
    for (int c = threadIdx.x; c < kd; c += blockDim.x) { kvst(kc + (size_t)pos * kd + c, kn[c]); kvst(vc + (size_t)pos * kd + c, vn[c]); }
}

/* the router: sigmoid, the bias for the choice (on the scores, or on the logits), top k by the biased keys, weights the unbiased scores normalized */
__global__ void k_route(const float *lg, const float *bias, float *out, int E, int K, float scale, int logit) {
    COLI_PDL_WAIT();
    __shared__ float key[1024], sco[1024], bv[32]; __shared__ int bi[32], pick[KMAX];
    const int tid = threadIdx.x;
    lg += (size_t)blockIdx.x * E; out += (size_t)blockIdx.x * 2 * KMAX;
    for (int e = tid; e < E; e += blockDim.x) { sco[e] = sigm(lg[e]); key[e] = (logit ? lg[e] : sco[e]) + bias[e]; }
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
/* a verify step's expert both its tokens picked: the weights read once, each token's product as k_ex1q/k_ex2p make it
 * (k2[e]: the second token's pick, -1 only the first's) */
struct ExK2 { int k[KMAX]; };
__global__ void k_ex1q_pair(const float *lat, const float *lat_b, float *H, float *H_b, ExP p, ExK2 k2, int L, int I, float c) {
    extern __shared__ __align__(16) uint8_t smq[];
    const size_t one = (size_t)L + (size_t)L / 32 * 8;
    int8_t *xq = (int8_t *)smq; float *xs = (float *)(smq + L); int *xsum = (int *)(xs + L / 32);
    int8_t *xqb = (int8_t *)(smq + one); float *xsb = (float *)(smq + one + L); int *xsumb = (int *)(xsb + L / 32);
    const int e = blockIdx.y, kb = k2.k[e];
    quant_x(lat, L, xq, xs, xsum);
    if (kb >= 0) quant_x(lat_b, L, xqb, xsb, xsumb);
    __syncthreads();
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= I) return;
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w1[e] + (size_t)r * (L / 2)); const uint8_t *sc = p.s1[e] + (size_t)r * (L / 32);
    float acc = 0.f, accb = 0.f;
    if (kb >= 0) for (int u = lane; u < L / 32; u += 32) {
        const uint4 wv = __ldg(w + u); const float sf = 0.5f * __uint_as_float((unsigned)sc[u] << 23);
        acc += (float)dot32_mx(wv, xq + u * 32, t) * xs[u] * sf;
        accb += (float)dot32_mx(wv, xqb + u * 32, t) * xsb[u] * sf;
    }
    else for (int u = lane; u < L / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * xs[u] * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) H[(size_t)p.k[e] * I + r] = relu2c(acc, c);
    if (kb >= 0) { accb = wsum(accb); if (!lane) H_b[(size_t)kb * I + r] = relu2c(accb, c); }
}
__global__ void k_ex2p_pair(const int8_t *__restrict__ hq, const float *__restrict__ hs, const int8_t *__restrict__ hqb, const float *__restrict__ hsb, float *O, float *O_b, ExP p, ExK2 k2, int L, int I) {
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int e = blockIdx.y, kb = k2.k[e], lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= L) return;
    const int8_t *xq = hq + (size_t)p.k[e] * I; const float *xs = hs + (size_t)p.k[e] * (I / 32);
    const uint4 *w = reinterpret_cast<const uint4 *>(p.w2[e] + (size_t)r * (I / 2)); const uint8_t *sc = p.s2[e] + (size_t)r * (I / 32);
    float acc = 0.f, accb = 0.f;
    if (kb >= 0) {
        const int8_t *xqb = hqb + (size_t)kb * I; const float *xsb = hsb + (size_t)kb * (I / 32);
        for (int u = lane; u < I / 32; u += 32) {
            const uint4 wv = __ldg(w + u); const float sf = 0.5f * __uint_as_float((unsigned)sc[u] << 23);
            acc += (float)dot32_mx(wv, xq + u * 32, t) * __ldg(xs + u) * sf;
            accb += (float)dot32_mx(wv, xqb + u * 32, t) * __ldg(xsb + u) * sf;
        }
    } else for (int u = lane; u < I / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * __ldg(xs + u) * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) O[(size_t)p.k[e] * L + r] = acc;
    if (kb >= 0) { accb = wsum(accb); if (!lane) O_b[(size_t)kb * L + r] = accb; }
}
/* the picks' weighted sum and the latent RMSNorm, one block */
struct TailW { float w[KMAX]; };
__global__ void k_ex_tail(const float *O, TailW tw, const float *nw, float *lat2, int L, int K, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int d = threadIdx.x; d < L; d += blockDim.x) { float a = 0.f; for (int k = 0; k < K; k++) if (tw.w[k] != 0.f) a += tw.w[k] * O[(size_t)k * L + d]; lat2[d] = a; ss += a * a; }
    ss = wsum(ss); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = ss; __syncthreads();
    if (threadIdx.x < 32) { float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f; t = wsum(t); if (!threadIdx.x) red[0] = rsqrtf(t / L + eps); }
    __syncthreads();
    for (int d = threadIdx.x; d < L; d += blockDim.x) lat2[d] *= red[0] * nw[d];
}
/* every expert resident (no SSD, no CPU experts): the picks read on the card, the slot from the
 * table tab (expert -> slot), so the step runs with no host wait. The same products as k_ex1q/k_ex2p/k_ex_tail */
struct ResX { const int *tab; const uint8_t *slots; size_t sb, s1o, w2o, s2o; };
/* b: a second token's picks (route_b, its latent lat_b, its H_b): an expert both picked read once, the second's
 * product as well. skip: picks another token already has (its run made them) left out */
__device__ __forceinline__ int pick_in(const float *route, int e, int K) { for (int j = 0; j < K; j++) if (((const int *)route)[j] == e) return j; return -1; }
__global__ void k_ex1q_r(const float *lat, float *H, const float *route, ResX x, int L, int I, float c,
                         const float *lat_b = nullptr, float *H_b = nullptr, const float *route_b = nullptr, const float *skip = nullptr, int K = 0) {
    extern __shared__ __align__(16) uint8_t smq[];
    const int k = blockIdx.y, e = ((const int *)route)[k];
    if (skip && pick_in(skip, e, K) >= 0) return;
    const int kb = route_b ? pick_in(route_b, e, K) : -1;
    const size_t one = (size_t)L + (size_t)L / 32 * 8;
    int8_t *xq = (int8_t *)smq; float *xs = (float *)(smq + L); int *xsum = (int *)(xs + L / 32);
    int8_t *xqb = (int8_t *)(smq + one); float *xsb = (float *)(smq + one + L); int *xsumb = (int *)(xsb + L / 32);
    quant_x(lat, L, xq, xs, xsum);
    if (kb >= 0) quant_x(lat_b, L, xqb, xsb, xsumb);
    __syncthreads();
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= I) return;
    const uint8_t *b = x.slots + (size_t)x.tab[e] * x.sb;
    const uint4 *w = reinterpret_cast<const uint4 *>(b + (size_t)r * (L / 2)); const uint8_t *sc = b + x.s1o + (size_t)r * (L / 32);
    float acc = 0.f, accb = 0.f;
    if (kb >= 0) for (int u = lane; u < L / 32; u += 32) {
        const uint4 wv = __ldg(w + u); const float sf = 0.5f * __uint_as_float((unsigned)sc[u] << 23);
        acc += (float)dot32_mx(wv, xq + u * 32, t) * xs[u] * sf;
        accb += (float)dot32_mx(wv, xqb + u * 32, t) * xsb[u] * sf;
    }
    else for (int u = lane; u < L / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * xs[u] * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) H[(size_t)k * I + r] = relu2c(acc, c);
    if (kb >= 0) { accb = wsum(accb); if (!lane) H_b[(size_t)kb * I + r] = relu2c(accb, c); }
}
__global__ void k_ex2p_r(const int8_t *__restrict__ hq, const float *__restrict__ hs, float *O, const float *route, ResX x, int L, int I,
                         const int8_t *__restrict__ hqb = nullptr, const float *__restrict__ hsb = nullptr, float *O_b = nullptr, const float *route_b = nullptr, const float *skip = nullptr, int K = 0) {
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int k = blockIdx.y, e = ((const int *)route)[k], lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (skip && pick_in(skip, e, K) >= 0) return;
    if (r >= L) return;
    const int kb = route_b ? pick_in(route_b, e, K) : -1;
    const int8_t *xq = hq + (size_t)k * I; const float *xs = hs + (size_t)k * (I / 32);
    const uint8_t *b = x.slots + (size_t)x.tab[e] * x.sb;
    const uint4 *w = reinterpret_cast<const uint4 *>(b + x.w2o + (size_t)r * (I / 2)); const uint8_t *sc = b + x.s2o + (size_t)r * (I / 32);
    float acc = 0.f, accb = 0.f;
    if (kb >= 0) {
        const int8_t *xqb = hqb + (size_t)kb * I; const float *xsb = hsb + (size_t)kb * (I / 32);
        for (int u = lane; u < I / 32; u += 32) {
            const uint4 wv = __ldg(w + u); const float sf = 0.5f * __uint_as_float((unsigned)sc[u] << 23);
            acc += (float)dot32_mx(wv, xq + u * 32, t) * __ldg(xs + u) * sf;
            accb += (float)dot32_mx(wv, xqb + u * 32, t) * __ldg(xsb + u) * sf;
        }
    } else for (int u = lane; u < I / 32; u += 32) acc += (float)dot32_mx(__ldg(w + u), xq + u * 32, t) * __ldg(xs + u) * (0.5f * __uint_as_float((unsigned)sc[u] << 23));
    acc = wsum(acc);
    if (!lane) O[(size_t)k * L + r] = acc;
    if (kb >= 0) { accb = wsum(accb); if (!lane) O_b[(size_t)kb * L + r] = accb; }
}
/* NC_GG_RAW: a GGUF's experts kept in their slots as the file has them (nc_stage_one's form: the header, w1's rows, w2's
 * at its offset), about half an MXFP4 slot for an IQ2 file, so the card holds twice as many; a step's products read them
 * as they are. Each pick a block row (blockIdx.y): its slot from the table on the card (route: the picks there) or from
 * the host (b[], k[]); the products bd_gemv_i8_bk's (bdi_step's integer steps over gq, x quantized once), w1's through
 * relu2c into H's row, w2's into O's. w2 skips a step whose 32 inputs are all zero (relu2c's zeros; the sum the same) */
struct GgSel { const int *tab; const uint8_t *slots; const size_t *off; size_t sb; const float *route; const uint8_t *b[KMAX]; int k[KMAX]; };
template <int T, bool W2>
__global__ void __launch_bounds__(256) k_exg(GgSel g, const bd_u32 *__restrict__ tab, float *__restrict__ y, int I, int O, int lpr,
                                             const uint4 *__restrict__ gq, int Stot, float c, const float *__restrict__ x1, uint4 *__restrict__ hq, int hS) {
    COLI_PDL_WAIT();
    extern __shared__ uint4 bd_sm4[];
    BdTabs tb = bd_tables_fill<T>(reinterpret_cast<bd_u32 *>(bd_sm4), tab);
    const int tw4 = (bd_tab_words(T) + 3) / 4;   /* (w1: x1 quantized here, after the tables) */
    const int z = (int)blockIdx.y;
    const uint8_t *base; int ok;
    if (g.route) { const int sl = g.tab[((const int *)g.route)[z]]; base = g.slots + (g.off ? g.off[sl] : (size_t)sl * g.sb); ok = z; }
    else { base = g.b[z]; ok = g.k[z]; }
    const int32_t *hd = (const int32_t *)base;
    const int rowWords = W2 ? hd[3] : hd[2];
    const bd_u32 *__restrict__ W = (const bd_u32 *)(base + (W2 ? (size_t)hd[4] : (size_t)NC_GGH));
    const int s0 = W2 ? ok : 0, nb = I / 32, qr = bd_xq_row(I);
    BdX X;
    if (W2) {
        const float *gdx = reinterpret_cast<const float *>(gq + (size_t)Stot * qr);
        const int *gxs = reinterpret_cast<const int *>(gdx + (size_t)Stot * nb);
        X = {gq + (size_t)s0 * qr, gdx + (size_t)s0 * nb, gxs + (size_t)s0 * 2 * nb, qr, nb};
    } else {
        uint4 *sq = bd_sm4 + tw4; float *sdx = reinterpret_cast<float *>(sq + qr); int *sxs = reinterpret_cast<int *>(sdx + nb);
        for (int b = threadIdx.x; b < nb; b += blockDim.x) bdx_quant_block(x1, I, 0, b, sq, sdx, sxs);
        X = {sq, sdx, sxs, qr, nb};
    }
    __syncthreads();   /* the tables (and x1's form) */
    constexpr bool SKIP = W2 && T != 10 && T != 11 && T != 12 && T != 13 && T != 14;   /* step q: inputs 32q .. 32q + 31 */
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rps = 32 / lpr, sub = lane / lpr, ln = lane % lpr;
    const int stride = (int)gridDim.x * 8 * rps, steps = I / 32;
    for (int o0 = ((int)blockIdx.x * 8 + warp) * rps; o0 < O; o0 += stride) {
        const int o = o0 + sub;
        const bool live = o < O;
        const size_t ro = (size_t)(live ? o : O - 1) * rowWords;
        float acc[1] = {0.f};
        for (int q = live ? ln : steps; q < steps; q += lpr) {
            if (SKIP && X.dx[q] == 0.f) continue;
            bdi_step<T, 1>(W + ro, (bd_u32)q, X, 1, tb, acc);
        }
        float v = acc[0];
        for (int off = lpr / 2; off > 0; off >>= 1) v += bd_shfl_xor(v, off);
        if (ln == 0 && live) {
            const float r = W2 ? v : relu2c(v, c);
            y[(size_t)ok * O + o] = r;
            if (!W2 && hq) reinterpret_cast<float *>(bd_sm4 + tw4 + bd_x_bytes(I, 1) / 16)[o - (int)blockIdx.x * 8 * rps] = r;
        }
    }
    if (!W2 && hq) {   /* the block's rows (one stretch of rows_b, a multiple of 32) quantized as w2 reads them: H's row ok */
        __syncthreads();
        const int rb = 8 * rps, r0 = (int)blockIdx.x * rb, ng = rb / 32, hnb = O / 32, hqr = bd_xq_row(O);
        float *hdx = reinterpret_cast<float *>(hq + (size_t)hS * hqr); int *hxs = reinterpret_cast<int *>(hdx + (size_t)hS * hnb);
        const float *sh = reinterpret_cast<const float *>(bd_sm4 + tw4 + bd_x_bytes(I, 1) / 16);   /* (the rows from shared memory) */
        if ((int)threadIdx.x < ng && r0 + 32 * (int)threadIdx.x < O)
            bdx_quant_block_at(sh + 32 * threadIdx.x, O, ok, r0 / 32 + (int)threadIdx.x, hq, hdx, hxs);
    }
}
template <int T, bool W2>
static void nc_exg_t(const GgSel &g, const bd_u32 *tab, float *y, int I, int O, const uint4 *gq, int Stot, float c, int n, cudaStream_t s,
                     const float *x1, uint4 *hq, int hS) {
    const int lpr = bd_lpr(I), rows_b = 256 / lpr;
    const size_t sm = (size_t)(bd_tab_words(T) + 3) / 4 * 16 + (W2 ? 0 : bd_x_bytes(I, 1) + (size_t)rows_b * 4);
    coli_launch(k_exg<T, W2>, dim3((unsigned)((O + rows_b - 1) / rows_b), (unsigned)n), 256, sm, s, g, tab, y, I, O, lpr, gq, Stot, c, x1, hq, hS);
}
/* type t's (ggml) launch; 0: no integer form for it (nc_gg_raw_ok refuses such a file) */
template <bool W2>
static int nc_exg(int t, const GgSel &g, const bd_u32 *tab, float *y, int I, int O, const uint4 *gq, int Stot, float c, int n, cudaStream_t s,
                  const float *x1 = nullptr, uint4 *hq = nullptr, int hS = 0) {
    switch (t) {
#define NC_EXG_CASE(tt) case tt: nc_exg_t<tt, W2>(g, tab, y, I, O, gq, Stot, c, n, s, x1, hq, hS); return 1;
        NC_EXG_CASE(6) NC_EXG_CASE(7) NC_EXG_CASE(8) NC_EXG_CASE(10) NC_EXG_CASE(11) NC_EXG_CASE(12) NC_EXG_CASE(13) NC_EXG_CASE(14) NC_EXG_CASE(16)
        NC_EXG_CASE(17) NC_EXG_CASE(18) NC_EXG_CASE(19) NC_EXG_CASE(20) NC_EXG_CASE(21) NC_EXG_CASE(22) NC_EXG_CASE(23) NC_EXG_CASE(29)
#undef NC_EXG_CASE
        default: return 0;
    }
}
static inline int nc_gg_raw_type(int t) {
    return t == 6 || t == 7 || t == 8 || (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29;
}
/* (D.graw) n picks of block bi on their slots (g): lat quantized once, w1 through relu2c into H's rows, H's topk rows
 * quantized once, w2 into O's rows; the rows the picks' own (g.route: 0 .. n - 1, else g.k[]) */
static void ex_raw(const NcModel *m, int bi, const GgSel &g, const float *lat, float *H, float *O, int n) {
    if (n <= 0) return;
    const Expert *X = &m->b[bi].ex[0];
    /* w1 quantizes lat itself and leaves H's rows quantized (its blocks a stretch of rows a multiple of 32) */
    const int rows_b = 256 / bd_lpr(m->lat), fuse = rows_b % 32 == 0 && m->einter % rows_b == 0;
    nc_exg<false>(X->t1, g, D.gtab, H, m->lat, m->einter, nullptr, 1, m->clamp, n, D.st, lat, fuse ? D.hgq : nullptr, m->topk); pmark(9);
    if (!fuse) bdx_quant_launch(H, m->topk, m->einter, m->einter, D.hgq, D.st);
    pmark(10);
    nc_exg<true>(X->t2, g, D.gtab, O, m->einter, m->lat, D.hgq, m->topk, 0.f, n, D.st); pmark(11);
}
static GgSel gg_res(const NcModel *m, int bi, const float *route) {
    GgSel g = {}; g.tab = D.stab + (size_t)bi * m->nexp; g.slots = D.slots; g.off = D.dsoff; g.sb = D.slot_bytes; g.route = route; return g;
}
static GgSel gg_ptr(const ExP &q, int n) {
    GgSel g = {}; for (int i = 0; i < n; i++) { g.b[i] = q.w1[i]; g.k[i] = q.k[i]; } return g;
}
__global__ void k_ex_tail_r(const float *O, const float *route, const float *nw, float *lat2, int L, int K, float eps) {
    COLI_PDL_WAIT();
    __shared__ float red[32], tw[KMAX];
    if (threadIdx.x < K) tw[threadIdx.x] = route[KMAX + threadIdx.x];
    __syncthreads();
    float ss = 0.f;
    for (int d = threadIdx.x; d < L; d += blockDim.x) { float a = 0.f; for (int k = 0; k < K; k++) if (tw[k] != 0.f) a += tw[k] * O[(size_t)k * L + d]; lat2[d] = a; ss += a * a; }
    ss = wsum(ss); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = ss; __syncthreads();
    if (threadIdx.x < 32) { float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f; t = wsum(t); if (!threadIdx.x) red[0] = rsqrtf(t / L + eps); }
    __syncthreads();
    for (int d = threadIdx.x; d < L; d += blockDim.x) lat2[d] *= red[0] * nw[d];
}
/* (NC_TAIL_UP) the experts' sum, its RMSNorm (as k_ex_tail_r) and the up product (int4, added to y) in one launch: each
 * block makes the L-wide sum in shared memory, a warp a row of up, its weights requested before the kernel waits */
__global__ void __launch_bounds__(256) k_tail_up(const float *__restrict__ O, const float *__restrict__ route, const float *__restrict__ nw,
                                                  const uint8_t *__restrict__ q, const float *__restrict__ s, float *y, int NO, int L, int K, float eps) {
    extern __shared__ float xs[];   /* L */
    __shared__ float red[8], tw[KMAX];
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), nu = L / 32;
    uint4 wv = make_uint4(0, 0, 0, 0);
    if (r < NO && lane < nu) wv = __ldg(reinterpret_cast<const uint4 *>(q + (size_t)r * (L / 2)) + lane);
    COLI_PDL_WAIT();
    if (threadIdx.x < K) tw[threadIdx.x] = route[KMAX + threadIdx.x];
    __syncthreads();
    float ss = 0.f;
    for (int d = threadIdx.x; d < L; d += blockDim.x) { float a = 0.f; for (int k = 0; k < K; k++) if (tw[k] != 0.f) a += tw[k] * O[(size_t)k * L + d]; xs[d] = a; ss += a * a; }
    ss = wsum(ss); if (!lane) red[threadIdx.x >> 5] = ss; __syncthreads();
    if (threadIdx.x < 32) { float t = threadIdx.x < 8 ? red[threadIdx.x] : 0.f; t = wsum(t); if (!threadIdx.x) red[0] = rsqrtf(t / L + eps); }
    __syncthreads();
    const float inv = red[0];
    for (int d = threadIdx.x; d < L; d += blockDim.x) xs[d] *= inv * nw[d];
    __syncthreads();
    if (r >= NO) return;
    float acc = 0.f;
    if (lane < nu) {
        const unsigned ww[4] = {wv.x, wv.y, wv.z, wv.w}; const float *xv = xs + lane * 32; float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const unsigned by = (ww[k] >> (8 * b)) & 255u;
                a += xv[k * 8 + b * 2] * (float)((int)(by & 15u) - 8) + xv[k * 8 + b * 2 + 1] * (float)((int)(by >> 4) - 8);
            }
        acc = a * __ldg(s + (size_t)r * (L / 64) + (lane >> 1));
    }
    acc = wsum(acc);
    if (!lane) y[r] += acc;
}

/* top k of the logits, one block */
__global__ void k_topk(const float *lg, int n, int K, int *ids, float *vals) {
    COLI_PDL_WAIT();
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

/* ---- the vocabulary's screen: a 4-bit copy of the int8 head, read whole
 * (450 MB against 805), names a slice's best T; those rows again from the int8 head in k_gemv_i8's order (the same
 * bits), their top K the token's ---- */
/* int8 rows (a scale a row) to int4g64 (nibble+8, a byte two neighbours, a scale a 64) */
__global__ void k_build_scr(const int8_t *q8, const float *s8, uint8_t *q4, float *s4, int O, int I) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= O) return;
    for (int g = lane; g < I / 64; g += 32) {
        const int8_t *src = q8 + (size_t)r * I + g * 64; int am = 0;
        for (int i = 0; i < 64; i++) am = max(am, abs((int)src[i]));
        const float sc = am ? am / 7.f : 1.f;
        uint8_t *dst = q4 + (size_t)r * (I / 2) + g * 32;
        for (int j = 0; j < 32; j++) {
            const int lo = max(-8, min(7, __float2int_rn(src[2 * j] / sc))) + 8, hi = max(-8, min(7, __float2int_rn(src[2 * j + 1] / sc))) + 8;
            dst[j] = (uint8_t)(lo | (hi << 4));
        }
        s4[(size_t)r * (I / 64) + g] = s8[r] * sc;
    }
}
/* a slice of per rows: its best T (the value, then the lower id) */
__global__ void __launch_bounds__(256) k_topk_part(const float *lg, int n, int K, int per, float *cv, int *ci) {
    COLI_PDL_WAIT();
    __shared__ float bv[8]; __shared__ int bi[8]; __shared__ int prev[KMAX];
    const int tid = threadIdx.x, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    for (int k = 0; k < K; k++) {
        float v = -INFINITY; int ix = 0x7fffffff;
        for (int i = i0 + tid; i < i1; i += 256) {
            bool seen = false; for (int j = 0; j < k; j++) seen |= prev[j] == i;
            if (!seen && (lg[i] > v || (lg[i] == v && i < ix))) { v = lg[i]; ix = i; }
        }
        for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o); if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; } }
        if (!(tid & 31)) { bv[tid >> 5] = v; bi[tid >> 5] = ix; }
        __syncthreads();
        if (!tid) { int b = 0; for (int w = 1; w < 8; w++) if (bv[w] > bv[b] || (bv[w] == bv[b] && bi[w] < bi[b])) b = w; prev[k] = bi[b]; ci[blockIdx.x * K + k] = bi[b] < n ? bi[b] : -1; }
        __syncthreads();
    }
}
/* the candidates' rows from the int8 head: k_gemv_i8's sums, x from global memory */
__global__ void k_rescore_i8(const float *__restrict__ x, const int8_t *__restrict__ q, const float *__restrict__ s, int I, const int *ci, float *cv, int m) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, c = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (c >= m) return;
    const int r = ci[c];
    if (r < 0) { if (!lane) cv[c] = -INFINITY; return; }
    const uint4 *w = reinterpret_cast<const uint4 *>(q + (size_t)r * I);
    float acc = 0.f;
    for (int u = lane; u < I / 16; u += 32) {
        const uint4 v = __ldg(w + u); const float *xv = x + u * 16;
        const unsigned ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int b = 0; b < 4; b++) acc += xv[k * 4 + b] * (float)(signed char)((ww[k] >> (8 * b)) & 255u);
    }
    acc = wsum(acc);
    if (!lane) cv[c] = acc * s[r];
}
__global__ void __launch_bounds__(1024) k_topk_join(const float *cv, const int *ci, int m, int K, int *ids, float *vals) {
    COLI_PDL_WAIT();
    __shared__ float bv[32]; __shared__ int bi[32], bp[32]; __shared__ int prev[KMAX];
    const int tid = threadIdx.x;
    for (int k = 0; k < K; k++) {
        float v = -INFINITY; int ix = 0x7fffffff, px = -1;
        for (int p = tid; p < m; p += 1024) {
            if (ci[p] < 0) continue;
            bool seen = false; for (int j = 0; j < k; j++) seen |= prev[j] == p;
            if (!seen && (cv[p] > v || (cv[p] == v && ci[p] < ix))) { v = cv[p]; ix = ci[p]; px = p; }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o), op = __shfl_xor_sync(0xffffffffu, px, o);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; px = op; }
        }
        if (!(tid & 31)) { bv[tid >> 5] = v; bi[tid >> 5] = ix; bp[tid >> 5] = px; }
        __syncthreads();
        if (!tid) { int b = 0; for (int w = 1; w < 32; w++) if (bv[w] > bv[b] || (bv[w] == bv[b] && bi[w] < bi[b])) b = w; prev[k] = bp[b]; ids[k] = bi[b]; vals[k] = bv[b]; }
        __syncthreads();
    }
}

static NcModel *g_m;
/* a gg product's epilogue: relu2c in place, or t added in */
__global__ void k_ep(float *y, const float *t, int n, int ep, float c) {
    COLI_PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (ep == EP_RELU2C) y[i] = relu2c(y[i], c); else y[i] += t[i];
}
static float *g_ept;   /* (EP_ADD's product, g_gg_maxo wide) */
static size_t g_smem_max;
static void gemv(float *y, const float *x, const DMat &m, int ep, float *y2);
static void gemv_gg(float *y, const float *x, const DMat &m, int ep, float *y2) {
    if (!g_smem_max) { int dv = 0, v = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dv); g_smem_max = (size_t)v; }
    float *dst = ep == EP_ADD ? g_ept : y;
    if (!bd_gemv_launch(dst, x, (const bd_u32 *)m.q, g_gtab, 100 + m.kind - NC_GGML, m.I, m.O, m.rw, 1, g_smem_max, 0, D.st)) {
        fprintf(stderr, "nemochonk cuda: no product for ggml type %d of %d inputs\n", m.kind - NC_GGML, m.I); exit(1);
    }
    if (ep != EP_STORE) coli_launch(k_ep, (m.O + 255) / 256, 256, 0, D.st, y, (const float *)g_ept, m.O, ep, g_m->clamp);
    if (y2) CK(cudaMemcpyAsync(y2, y, (size_t)m.O * 4, cudaMemcpyDeviceToDevice, D.st));
}
static int f32_row_on() { static int v = -1; if (v < 0) { const char *e = getenv("NC_F32_ROW"); v = !(e && *e == '0'); } return v; }
static void gemv(float *y, const float *x, const DMat &m, int ep = EP_STORE, float *y2 = nullptr) {
    if (m.np) {
        for (int i = 0, o = 0; i < m.np; o += m.pt[i].O, i++) gemv(y + o, x, m.pt[i], ep, y2 ? y2 + o : nullptr);
        return;
    }
    if (m.kind >= NC_GGML) { gemv_gg(y, x, m, ep, y2); return; }
    const int blocks = (m.O + 7) / 8; const size_t sm = (size_t)m.I * 4;
    if (m.kind == 4 && D.q8 == 2) {
        /* (the routed branch on st2, NC_MOE_OV: its own x buffers, the main stream's products using the others meanwhile) */
        int8_t *xq = D.on2 ? D.xq_2 : D.xq; float *xqs = D.on2 ? D.xqs_2 : D.xqs; int *xqsum = D.on2 ? D.xqsum_2 : D.xqsum;
        k_q8<<<(m.I / 32 + 7) / 8, 256, 0, D.st>>>(x, m.I, xq, xqs, xqsum);
        k_gemv_q4p<<<blocks, 256, 0, D.st>>>(y, xq, xqs, xqsum, m.q, m.s, m.O, m.I, ep, g_m->clamp, y2);
    } else if (m.kind == 4 && (D.q8 || sm > 64 * 1024)) k_gemv_q4<<<blocks, 256, (size_t)m.I + (size_t)m.I / 32 * 8, D.st>>>(y, x, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (m.kind == 16) k_gemv_bf16<<<blocks, 256, sm, D.st>>>(y, x, (const uint16_t *)m.q, m.O, m.I);
    else if (m.kind == 4) k_gemv_i4<<<blocks, 256, sm, D.st>>>(y, x, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (m.kind == 8) k_gemv_i8<<<blocks, 256, sm, D.st>>>(y, x, (const int8_t *)m.q, m.s, m.O, m.I);
    else {
        if (f32_row_on() && m.O <= 1024 && m.I % 4 == 0)
            coli_launch(k_gemv_f32r, m.O, 256, 0, D.st, y, x, (const float *)m.f, m.O, m.I);
        else k_gemv_f32<<<blocks, 256, sm, D.st>>>(y, x, m.f, m.O, m.I);
    }
}

extern "C" int nc_cuda_init(NcModel *m, double cache_gb) {
    g_m = m;
    {   /* no card (or no driver): an error back, not an exit, so that the gateway's engine serves on the CPU */
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { (void)cudaGetLastError(); return 1; }
    }
    CK(cudaStreamCreateWithFlags(&D.st, cudaStreamNonBlocking));
    {   /* the embedding's rows copied out of the file into the process's memory: the experts' upload reads the file
         * past the page cache, the file's rows then read back from the disk a prompt row at a time (a 512-token prompt
         * 100-160 ms on a cloud disk); NC_EMB_RAM=0 reads them from the file */
        const char *e = getenv("NC_EMB_RAM");
        if (m->emb_mapped && !(e && !atoi(e))) {
            const size_t n = (size_t)m->vocab * m->dim;
            uint16_t *c = (uint16_t *)malloc(n * 2);
            if (c) {
                const int nt = 16; const size_t per = (n + nt - 1) / nt;
                #pragma omp parallel for num_threads(nt)
                for (int i = 0; i < nt; i++) { const size_t a = (size_t)i * per, b = std::min(n, a + per); if (a < b) memcpy(c + a, m->emb + a, (b - a) * 2); }
                m->emb = c; m->emb_mapped = 0;
            }
        }
    }
    for (auto f : {(const void *)k_gemv_i4, (const void *)k_gemv_i8, (const void *)k_gemv_f32, (const void *)k_ex2, (const void *)k_gemv_bf16})
        NC_SMEM_ATTR(f, 64 * 1024);
    NC_SMEM_ATTR((const void *)k_attn, 64 * 1024);
    { const char *e = getenv("NC_KV16"), *sa = getenv("NC_SPLIT_ATTN"), *at = getenv("NC_ATTN_TC");   /* the f16 K/V cache: the split decode and the tensor-core prompt read it */
      D.kv16 = (!e || atoi(e)) && (!sa || atoi(sa)) && (!at || atoi(at)) && m->hd == 256 && m->nh % 16 == 0; }
    D.b = (DBlock *)calloc(m->nb + 1, sizeof(DBlock));   /* (+1: the MTP head's block, m->b[nb]) */
    size_t dense0 = 0; { size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot)); dense0 = fr; }
    for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) {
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
            d->kc = dzero((size_t)m->ctx * B->wk.O / (D.kv16 ? 2 : 1)); d->vc = dzero((size_t)m->ctx * B->wv.O / (D.kv16 ? 2 : 1));
            if (B->ik8) {   /* the DSA indexer: its weights, the fp8 key cache, the shared scratch once */
                d->iq = dmat(&B->iq); d->ik = dmat(&B->ik); d->iw = dmat(&B->iw);
                d->iqn_w = dupf(B->iqn_w, m->dim); d->iqn_b = dupf(B->iqn_b, m->dim); d->ikn_w = dupf(B->ikn_w, 128); d->ikn_b = dupf(B->ikn_b, 128);
                d->ik8 = (uint8_t *)dmalloc((size_t)m->ctx * 128); CK(cudaMemset(d->ik8, 0, (size_t)m->ctx * 128)); d->iks = dzero(m->ctx);
                if (!D.ixn) {
                    D.dsa_k = m->dsa_topk; D.dsa_nh = m->dsa_nh;
                    D.ixn = dzero((size_t)DSA_QB * m->dim); D.iqv = dzero((size_t)DSA_QB * B->iq.O); D.ikv = dzero((size_t)DSA_QB * 128); D.iwv = dzero((size_t)DSA_QB * m->dsa_nh);
                    D.ilg = dzero((size_t)DSA_QB * m->ctx); D.isel = (int *)dzero((size_t)DSA_QB * m->dsa_topk); D.insel = (int *)dzero(DSA_QB);
                    D.iq8 = (uint8_t *)dmalloc((size_t)DSA_QB * m->dsa_nh * 128); D.iwq = dzero((size_t)DSA_QB * m->dsa_nh);
                    D.dpart = dzero((size_t)DSA_QB * 16 * 16 * 256); D.dpmd = dzero((size_t)DSA_QB * 16 * 16 * 2);
                }
            }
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
    if (m->mtp) { D.mtp = 1; D.mlin = dmat(&m->mtp_lin); D.mne = dupf(m->mtp_ne, m->dim); D.mnh = dupf(m->mtp_nh, m->dim); D.mn = dupf(m->mtp_n, m->dim); }
    { const char *e = getenv("NC_SCREEN"), *c = getenv("NC_SCREEN_CHECK"); D.scr_on = (!e || atoi(e)) && D.out.kind == 8 && D.out.O >= 65536 && D.out.I % 64 == 0; D.scr_check = c && atoi(c); }
    if (D.scr_on) {   /* the screen's copy, before the expert slots take what is left */
        D.scr = D.out; D.scr.kind = 4;
        uint8_t *q4 = (uint8_t *)dmalloc((size_t)D.out.O * D.out.I / 2); float *s4 = (float *)dmalloc((size_t)D.out.O * (D.out.I / 64) * 4);
        k_build_scr<<<(D.out.O + 7) / 8, 256>>>((const int8_t *)D.out.q, D.out.s, q4, s4, D.out.O, D.out.I);
        CK(cudaDeviceSynchronize());
        D.scr.q = q4; D.scr.s = s4; D.slog = dzero(D.out.O);
        const int nblk = (D.out.O + 1023) / 1024;
        D.ccv = dzero((size_t)nblk * KMAX); D.cci = (int *)dmalloc((size_t)nblk * KMAX * 4);
    }
    int maxo = 0; for (int i = 0; i < m->nb; i++) { DBlock *d = &D.b[i]; maxo = std::max(maxo, std::max(d->qkvg.O, std::max(d->qkv.O, std::max(d->w1.O, d->sw1.O)))); }
    D.maxo = maxo; D.ysz = (size_t)m->nh * m->hd > 4096 ? m->nh * m->hd : 4096;
    D.S = dzero((size_t)NS * m->dim); D.x = dzero(m->dim); D.sc = dzero(m->dim); D.U = dzero(m->dim);
    D.P = dzero(maxo); D.G = dzero(1024);   /* the router's logits (512) or a GDP layer's gates (96) */ D.Y = dzero((size_t)m->nh * m->hd > 4096 ? (size_t)m->nh * m->hd : 4096);
    D.lat = dzero(m->lat); D.lat2 = dzero(m->lat); D.H = dzero((size_t)KMAX * m->einter); D.O = dzero((size_t)KMAX * m->lat);
    D.logits = dzero(m->out.O); D.tv = dzero(KMAX); D.ti = (int *)dmalloc(KMAX * 4);
    if (g_gg_maxo) {   /* the gg matrices once each, off any capture: their launches' attributes and scratch set before a graph takes them */
        g_ept = dzero(g_gg_maxo);
        int mi = m->dim; for (int i = 0; i < m->nb; i++) for (const DMat *x : {&D.b[i].qkvg, &D.b[i].wo, &D.b[i].qkv, &D.b[i].w1, &D.b[i].w2, &D.b[i].down, &D.b[i].up, &D.b[i].sw1, &D.b[i].sw2}) mi = std::max(mi, x->I);
        float *zx = dzero(mi), *zy = dzero(g_gg_maxo);
        auto touch = [&](const DMat &x) { if (x.O && (x.np || x.kind >= NC_GGML)) gemv(zy, zx, x); };
        for (int i = 0; i < m->nb; i++) { DBlock *d = &D.b[i]; for (const DMat *x : {&d->qkvg, &d->wo, &d->qkv, &d->w1, &d->w2, &d->down, &d->up, &d->sw1, &d->sw2}) touch(*x); }
        touch(D.out);
        CK(cudaStreamSynchronize(D.st)); CK(cudaFree(zx)); CK(cudaFree(zy));
        size_t gb = 0; auto sz = [&](const DMat &x, auto &&self) -> void { if (x.np) { for (int k = 0; k < x.np; k++) self(x.pt[k], self); } else if (x.kind >= NC_GGML) gb += (size_t)x.O * x.rw * 4; };
        for (int i = 0; i < m->nb; i++) { DBlock *d = &D.b[i]; for (const DMat *x : {&d->qkvg, &d->wo, &d->qkv, &d->w1, &d->w2, &d->down, &d->up, &d->sw1, &d->sw2}) sz(*x, sz); }
        sz(D.out, sz);
        fprintf(stderr, "nemochonk cuda: the dense matrices as the file has them, %.2f GB, read so at each step (NC_GG_DENSE=0: int4)\n", gb / 1e9);
    }
    CK(cudaHostAlloc((void **)&D.route, 2 * KMAX * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void **)&D.h_emb, (size_t)m->dim * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_emb, D.h_emb, 0));
    CK(cudaHostAlloc((void **)&D.h_lat, (size_t)m->lat * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_lat, D.h_lat, 0));
    CK(cudaHostAlloc((void **)&D.h_ti, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_ti, D.h_ti, 0));
    CK(cudaHostAlloc((void **)&D.h_tv, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&D.d_tv, D.h_tv, 0)); CK(cudaHostAlloc((void **)&D.h_O, (size_t)KMAX * m->lat * 4, 0));
    { const char *e = getenv("NC_SPLIT_ATTN"); D.split_attn = !e || atoi(e); }
    { const char *e = getenv("NC_ATTN_TC"); D.attn_tc = !e || atoi(e); }
    { const char *e = getenv("NC_GEMM_TC"); D.gemm_tc = !e || atoi(e); }
    { const char *e = getenv("NC_SGEMM"); D.sgemm = !e || atoi(e); }
    { const char *e = getenv("NC_GDP_ROWS"); D.gdp2 = e ? atoi(e) : 16; }
    { const char *e = getenv("NC_STAGE_PIPE"); D.stage_pipe = !e || atoi(e); }
    { const char *e = getenv("NC_HIT_FIRST"); D.hit_first = !e || atoi(e); }
    { const char *e = getenv("NC_EARLY"); D.early = !e || atoi(e); }   /* the picks before the mixer: see the decode's MoE */
    CK(cudaEventCreateWithFlags(&D.rt_ev, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&D.moe_ev, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&D.cp, cudaStreamNonBlocking)); CK(cudaEventCreateWithFlags(&D.cp_ev, cudaEventDisableTiming));
    { const char *e = getenv("NC_PF_AHEAD"); D.pf_ahead = e ? atoi(e) : 4; }   /* staged ahead from a layer's picks of 4 an expert; 0 off */
    NC_SMEM_ATTR((const void *)k_attn_tc<float>, (int)ATC_SMEM);
    NC_SMEM_ATTR((const void *)k_attn_tc<__half>, (int)ATC_SMEM);
    { int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); D.max_split = sms > 0 ? 2 * sms : 96;
      const char *e = getenv("NC_ATTN_SPLITS"); D.max_split = (e && atoi(e) > 0 ? atoi(e) : 8) * std::max(sms, 1); if (D.max_split > 1000) D.max_split = 1000;
      e = getenv("NC_ATTN_ROWS"); D.attn_rows = e && atoi(e) >= 16 ? atoi(e) : 64; }
    if (m->hd != 256) D.split_attn = 0;
    D.apart = dzero((size_t)D.max_split * m->nh * 256); D.apmd = dzero((size_t)D.max_split * m->nh * 2);
    /* the card's share of a step's misses: 0.55 measured on x16 links (~26-28 GB/s), in proportion below 20 GB/s:
     * the link timed as four 256 MiB bursts from pinned memory, the fastest kept (a
     * disturbance only slows a copy). While the pool has free slots every miss goes to the card: one fills a slot
     * and puts nothing out (the slots a long prompt borrowed come back empty) */
    { const char *e = getenv("NC_GPU_SHARE");
      if (e) D.gpu_share = atof(e);
      else {
          double bw = -1.0; void *h = nullptr, *dv = nullptr; const size_t nb = (size_t)256 << 20;
          if (cudaMallocHost(&h, nb) == cudaSuccess && cudaMalloc(&dv, nb) == cudaSuccess) {
              memset(h, 0, nb);
              cudaMemcpyAsync(dv, h, nb, cudaMemcpyHostToDevice, D.st);
              cudaEvent_t ev[5]; int ne = 0; while (ne < 5 && cudaEventCreate(&ev[ne]) == cudaSuccess) ne++;
              if (ne == 5) {
                  cudaEventRecord(ev[0], D.st);
                  for (int b2 = 0; b2 < 4; b2++) { cudaMemcpyAsync(dv, h, nb, cudaMemcpyHostToDevice, D.st); cudaEventRecord(ev[b2 + 1], D.st); }
                  /* the four copies' whole time: one event pair's alone can be off (HIP on Windows: 1233 GB/s) */
                  float ms = 0.f;
                  if (cudaEventSynchronize(ev[4]) == cudaSuccess && cudaEventElapsedTime(&ms, ev[0], ev[4]) == cudaSuccess && ms > 0.04f)
                      bw = 4.0 * nb / (ms * 1e-3) / 1e9;
              }
              for (int i = 0; i < ne; i++) cudaEventDestroy(ev[i]);
          }
          if (dv) cudaFree(dv);
          if (h) cudaFreeHost(h);
          cudaGetLastError();
          D.gpu_share = bw > 0 ? 0.55 * std::min(1.0, bw / 20.0) : 0.55;
          fprintf(stderr, "nemochonk cuda: link %.1f GB/s, the card's share of the misses %.2f, all of them while a slot is free (NC_GPU_SHARE sets it)\n", bw, D.gpu_share);
      } }
    /* NC_TAIL_SKIP=R (off by default): a missed expert routed at rank R
     * or lower (the top 10's smallest weights) is neither copied nor computed, its share zero without renormalizing */
    { const char *e = getenv("NC_TAIL_SKIP"); D.tail_skip = e ? atoi(e) : 0; if (D.tail_skip < 0 || D.tail_skip >= KMAX) D.tail_skip = 0; }
    /* an expert's rows 64 an item where a layer's picks come to 64 an expert on average, else 32 (NC_MX_TM=32 always) */
    { const char *e = getenv("NC_GEMM_DB"); D.gemm_db = !e || atoi(e); }
    { const char *e = getenv("NC_ATTN_KS4"); D.ks4 = !e || atoi(e); }
    { const char *e = getenv("NC_ATTN_DMMA"); D.dmma = (!e || atoi(e)) && D.kv16 && D.max_split >= 4; }
    /* a decode step with every key (up to the DSA's topk, nothing gathered) on dmma's kernel too, or on the plain split one.
     * On compute 7.0 the plain one: there dmma's f16 products are emulated with shuffles. The DSA's gathered keys and the
     * prompt stay on dmma's kernels wherever it is on, so the keys a query attends to are the same either way */
    { const char *e = getenv("NC_ATTN_DMMA_DENSE"); int ma = 0, mi = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
      cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, 0); cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, 0);
#endif
      D.dmma_dense = e ? atoi(e) != 0 : !(ma == 7 && mi == 0); }
    { const char *e = getenv("NC_MX_TM"); D.mtm = (!e || atoi(e) == 64) && D.gemm_tc ? 64 : 32; }
    { const char *e = getenv("NC_FREE_ALL"); D.free_all = !e || atoi(e); }
    { const char *e = getenv("NC_Q8"); D.q8 = e ? atoi(e) : 2; }   /* 2 the input quantized once a product, 1 in every block, 0 the 4-bit products in float */
    D.xqn = 16384;   /* the quantized input, as wide as the widest dense product's (Flash's w2: 22528) */
    for (int i = 0; i < m->nb; i++) { const DBlock *d = &D.b[i]; for (const DMat *x : {&d->qkvg, &d->wo, &d->qkv, &d->w1, &d->w2, &d->sw1, &d->sw2, &d->down, &d->up}) D.xqn = std::max(D.xqn, x->I); }
    D.xq = (int8_t *)dmalloc(D.xqn); D.xqs = dzero(D.xqn / 32); D.xqsum = (int *)dmalloc((size_t)D.xqn / 32 * 4);
    D.hq = (int8_t *)dmalloc((size_t)KMAX * m->einter); D.hqs = dzero((size_t)KMAX * m->einter / 32); D.hqsum = (int *)dmalloc((size_t)KMAX * m->einter / 32 * 4);
    D.hq2 = (int8_t *)dmalloc((size_t)KMAX * m->einter); D.hqs2 = dzero((size_t)KMAX * m->einter / 32); D.hqsum2 = (int *)dmalloc((size_t)KMAX * m->einter / 32 * 4);
    { const char *e = getenv("NC_PAIR"); D.pair = !e || atoi(e); }
    /* the expert slots: what the card has left, less a margin, or cache_gb */
    D.slot_bytes = (size_t)m->einter * (m->lat / 2) + (size_t)m->einter * (m->lat / 32) + (size_t)m->lat * (m->einter / 2) + (size_t)m->lat * (m->einter / 32);
    for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) {   /* a GGUF's experts of other ggml types: raw rows, MXFP4 on the card */
        const Block *B = &m->b[i];
        static const int host_mx = getenv("NC_GG_HOSTMX") && atoi(getenv("NC_GG_HOSTMX"));   /* MXFP4's reorder on the host */
        if (B->ffn != 'E' || !B->ex || B->ex[0].s1 || (host_mx && B->ex[0].t1 == 39 && B->ex[0].t2 == 39)) continue;
        for (int e = 0; e < m->nexp; e++) {
            const Expert *X = &B->ex[e];
            if (!bd_fmt_ok(100 + X->t1) || !bd_fmt_ok(100 + X->t2) || m->lat % BD_BLK[X->t1] || m->einter % BD_BLK[X->t2]) {
                fprintf(stderr, "nemochonk cuda: expert ggml types %d/%d have no decoder on the card\n", X->t1, X->t2); return 1;
            }
            D.gg = 1;
            if (X->t1 == 10 || X->t2 == 10) g_pf_raw_bad = 1;   /* Q2_K: a min a 16 weights, the raw products' one a 32 */
            D.rw1 = std::max(D.rw1, (int)((gq_row_bytes_t(X->t1, m->lat) + 15) / 16 * 4));
            D.rw2 = std::max(D.rw2, (int)((gq_row_bytes_t(X->t2, m->einter) + 15) / 16 * 4));
        }
    }
    if (D.gg) {
        D.gw2o = (size_t)m->einter * D.rw1 * 4;
        D.slot_bytes = std::max(D.slot_bytes, D.gw2o + (size_t)m->lat * D.rw2 * 4 + 8);
        if (!g_gtab) { std::vector<uint32_t> t(BDT_CU_WORDS); bd_cu_tab_fill(t.data()); g_gtab = (bd_u32 *)dup(t.data(), (size_t)BDT_CU_WORDS * 4); }
        D.gtab = g_gtab;
        size_t eb = 0; int ne = 0;   /* the experts' own staged sizes (nc_stage_one), what goes over the link */
        for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) if (m->b[i].ffn == 'E')
            for (int e = 0; e < m->nexp; e++) { eb += nc_gg_len(m, &m->b[i].ex[e]); ne++; }
        fprintf(stderr, "nemochonk cuda: the GGUF's experts uploaded as the file has them, made MXFP4 on the card (rows of at most %d and %d words; "
                        "%.2f MB an expert over the link, each its own size)\n", D.rw1, D.rw2, ne ? (double)eb / ne / 1e6 : 0.0);
    }
    D.slot_bytes = (D.slot_bytes + 255) & ~(size_t)255;
    D.up_bytes = D.gg ? (NC_GGH + ((D.gw2o + 255) & ~(size_t)255) + (size_t)m->lat * D.rw2 * 4 + 255) & ~(size_t)255 : D.slot_bytes;
    if (D.gg) {   /* NC_GG_RAW (on where the prompt reads its ring as the file has it, NC_PF_RAW): the slots keep the staged form */
        const char *e = getenv("NC_GG_RAW"), *r = getenv("NC_PF_RAW");
        int ok = !(e && !atoi(e)) && !(r && !atoi(r)) && !g_pf_raw_bad && D.gemm_tc;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
        { int mj = 0, dv = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dv); ok = ok && mj >= 8; }
#else
        ok = 0;
#endif
        for (int i = 0; ok && i < m->nb + (m->mtp ? 1 : 0); i++)
            if (m->b[i].ffn == 'E') for (int x = 0; ok && x < m->nexp; x++) ok = nc_gg_raw_type(m->b[i].ex[x].t1) && nc_gg_raw_type(m->b[i].ex[x].t2);
        if (ok) {
            D.graw = 1; D.slot_bytes = D.up_bytes; D.pair = 0;   /* (the pair kernels read MXFP4) */
            D.lgq = (uint4 *)dmalloc(bd_x_bytes(m->lat, 1)); D.hgq = (uint4 *)dmalloc(bd_x_bytes(m->einter, KMAX));
            fprintf(stderr, "nemochonk cuda: the experts kept on the card as the file has them, %.2f MB a slot (NC_GG_RAW=0: made MXFP4)\n",
                    D.slot_bytes / 1e6);
        }
    }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    size_t want = cache_gb > 0 ? (size_t)(cache_gb * (1ull << 30)) : (fr > (1ull << 30) ? fr - (1ull << 30) : 0);
    if (want > fr) want = fr;
    int nmoe = 0; for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) nmoe += m->b[i].ffn == 'E';   /* (the MTP head's block too) */
    D.nslots = (int)(want / D.slot_bytes);
    if (D.nslots > nmoe * m->nexp) D.nslots = nmoe * m->nexp;
    if (D.graw) {   /* every expert at its own size, and 1 GB for a prompt's workspace at least (where slots of one size hold
                     * them all too: the prompt's experts on the card's plan need it; an A100 40 GB's 4k prompt 1.46 s without) */
        const bool all_fit = D.nslots >= nmoe * m->nexp;
        size_t tot = 0; const int nbl = m->nb + (m->mtp ? 1 : 0);
        for (int i = 0; i < nbl; i++) if (m->b[i].ffn == 'E') for (int x = 0; x < m->nexp; x++) tot += (nc_gg_len(m, &m->b[i].ex[x]) + 255) & ~(size_t)255;
        const char *e = getenv("NC_PACK");
        if (tot + (1ull << 30) <= want && !(e && !atoi(e))) {
            D.packed = 1; D.nslots = nmoe * m->nexp;
            D.soff = (size_t *)malloc(sizeof(size_t) * D.nslots);
            size_t o = 0; int s = 0;
            for (int i = 0; i < nbl; i++) if (m->b[i].ffn == 'E') for (int x = 0; x < m->nexp; x++) { D.soff[s++] = o; o += (nc_gg_len(m, &m->b[i].ex[x]) + 255) & ~(size_t)255; }
            D.slots = (uint8_t *)dmalloc(tot);
            D.dsoff = (size_t *)dup(D.soff, sizeof(size_t) * D.nslots);
            D.pws_bytes = want - tot;
            D.pws = (uint8_t *)dmalloc(D.pws_bytes);
            fprintf(stderr, "nemochonk cuda: every expert on the card at its own size, %.2f GB; %.2f GB a prompt's workspace (NC_PACK=0: slots of one size)\n",
                    tot / 1e9, D.pws_bytes / 1e9);
        }
        const char *fe = getenv("NC_SLOT_FIT");
        if (!D.packed && !all_fit && !(fe && !atoi(fe))) {
            size_t len[16]; int cnt[16], nc = 0, ok = 1;
            std::vector<int> bc((size_t)nbl, -1);
            for (int i = 0; i < nbl && ok; i++) {
                if (m->b[i].ffn != 'E') continue;
                size_t L = 0; for (int x = 0; x < m->nexp; x++) L = std::max(L, (nc_gg_len(m, &m->b[i].ex[x]) + 255) & ~(size_t)255);
                int c = 0; while (c < nc && len[c] != L) c++;
                if (c == nc) { if (nc == 16) { ok = 0; break; } len[nc] = L; cnt[nc++] = 0; }
                cnt[c] += m->nexp; bc[(size_t)i] = c;
            }
            int ord[16], rank[16]; for (int c = 0; c < nc; c++) ord[c] = c;
            std::sort(ord, ord + nc, [&](int a, int b) { return len[a] < len[b]; });
            for (int r = 0; r < nc; r++) rank[ord[r]] = r;
            const double frac = std::min(1.0, (double)want / (double)tot);
            int ns = 0; size_t o = 0;
            for (int r = 0; r < nc && ok; r++) {
                const int c = ord[r], n = (int)(cnt[c] * frac);
                ok = n >= 2 * m->topk;
                D.fc_lo[r] = D.fc_nf[r] = D.fc_hand[r] = ns; D.fc_hi[r] = ns + n; D.fc_len[r] = len[c]; ns += n; o += (size_t)n * len[c];
            }
            if (ok && nc) {
                D.fit = 1; D.ncls = nc; D.nslots = ns; D.fit_bytes = o;
                D.blk_cls = (int *)malloc(sizeof(int) * nbl);
                for (int i = 0; i < nbl; i++) D.blk_cls[i] = bc[(size_t)i] < 0 ? -1 : rank[bc[(size_t)i]];
                D.soff = (size_t *)malloc(sizeof(size_t) * ns);
                size_t at = 0;
                for (int r = 0; r < nc; r++) for (int s = D.fc_lo[r]; s < D.fc_hi[r]; s++) { D.soff[s] = at; at += D.fc_len[r]; }
                D.slots = (uint8_t *)dmalloc(o);
                D.dsoff = (size_t *)dup(D.soff, sizeof(size_t) * ns);
                fprintf(stderr, "nemochonk cuda: the expert slots at the experts' own lengths, %d of them in %d classes of %.2f to %.2f MB (NC_SLOT_FIT=0: slots of one size)\n",
                        ns, nc, D.fc_len[0] / 1e6, D.fc_len[nc - 1] / 1e6);
            }
        }
    }
    if (D.nslots < m->topk) { fprintf(stderr, "nemochonk cuda: room for %d expert slots, %d needed\n", D.nslots, m->topk); return -1; }
    if (!D.packed && !D.fit) D.slots = (uint8_t *)dmalloc((size_t)D.nslots * D.slot_bytes);
    D.slot_layer = (int *)malloc(sizeof(int) * D.nslots); D.slot_exp = (int *)malloc(sizeof(int) * D.nslots); D.slot_used = (int *)calloc(D.nslots, sizeof(int)); D.slot_claim = (int *)calloc(D.nslots, sizeof(int));
    for (int s = 0; s < D.nslots; s++) D.slot_layer[s] = -1;
    D.nact = D.nslots;
    CK(cudaHostAlloc((void **)&D.stage, (size_t)KMAX * D.slot_bytes, 0));
    if (D.gg) {   /* NC_PIN: 1 on, 0 off; unset: on where the RAM available holds the copy and a quarter more, 8 GB at least (Linux; the
                 * file's cached pages count as available, the kernel gives them back) */
        const char *e = getenv("NC_PIN");
        size_t tot = 0; const int nbl = m->nb + (m->mtp ? 1 : 0);
        for (int i = 0; i < nbl; i++) if (m->b[i].ffn == 'E') for (int x = 0; x < m->nexp; x++) tot += (nc_gg_len(m, &m->b[i].ex[x]) + 255) & ~(size_t)255;
        bool on = e ? atoi(e) != 0 : false;
#ifdef __linux__
        if (!e) {
            FILE *f = fopen("/proc/meminfo", "r"); char ln[256]; unsigned long long kb = 0;
            while (f && fgets(ln, sizeof ln, f)) if (sscanf(ln, "MemAvailable: %llu kB", &kb) == 1) break;
            if (f) fclose(f);
            on = (double)kb * 1024.0 >= (double)tot + std::max(8.0 * (1ull << 30), 0.25 * (double)tot);
        }
#endif
        if (on && cudaHostAlloc((void **)&D.pin, tot, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); D.pin = nullptr; }
        if (D.pin) {
            const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            D.pin_off = (size_t *)calloc((size_t)nbl * m->nexp, sizeof(size_t));
            size_t o = 0;
            for (int i = 0; i < nbl; i++) if (m->b[i].ffn == 'E') for (int x = 0; x < m->nexp; x++) { D.pin_off[(size_t)i * m->nexp + x] = o; o += (nc_gg_len(m, &m->b[i].ex[x]) + 255) & ~(size_t)255; }
            for (int i = 0; i < nbl; i++) if (m->b[i].ffn == 'E') {
                #pragma omp parallel for schedule(dynamic, 4)
                for (int x = 0; x < m->nexp; x++) nc_stage_one(m, &m->b[i].ex[x], D.pin + D.pin_off[(size_t)i * m->nexp + x]);
            }
            const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            fprintf(stderr, "nemochonk cuda: every expert's upload form in pinned RAM, %.2f GB in %.1f s (a prompt's misses straight over the link; NC_PIN=0 stages them)\n", tot / 1e9, t1 - t0);
        }
    }
    D.use = (uint32_t *)calloc((size_t)(m->nb + 1) * m->nexp, 4);
    { const char *e = getenv("NC_PROMOTE"); D.promote = e ? atoi(e) : 8; }
    if (D.promote > 0) {
        if (!getenv("NC_GPU_SHARE")) D.gpu_share = 0.0;   /* the misses the CPU's, the slots filled behind the steps */
        CK(cudaHostAlloc((void **)&D.pring, (size_t)4 * D.slot_bytes, 0));
        for (int i = 0; i < 4; i++) CK(cudaEventCreateWithFlags(&D.pring_ev[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&D.pr_after, cudaEventDisableTiming));
        for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) {
            DBlock *d = &D.b[i]; if (!d->slot_of) continue;
            d->ehit = (int *)calloc(m->nexp, sizeof(int)); d->pr_slot = -1;
            CK(cudaEventCreateWithFlags(&d->pr_ev, cudaEventDisableTiming));
        }
        fprintf(stderr, "nemochonk cuda: the misses on the CPU, an expert it ran %d times promoted to a slot behind the steps (NC_PROMOTE=0: the card's share above)\n", D.promote);
    }
    fprintf(stderr, "nemochonk cuda: dense %.2f GB on the card, %d expert slots (%.1f GB, %.0f%% of %d)\n",
            (dense0 - fr) / 1e9, D.nslots, D.packed ? (double)(D.soff[D.nslots - 1] + D.slot_bytes) / 1e9 : D.fit ? D.fit_bytes / 1e9 : D.nslots * (double)D.slot_bytes / 1e9, 100.0 * D.nslots / (nmoe * m->nexp), nmoe * m->nexp);
    return 0;
}

/* MXFP4 of 32 floats as nemochonk.c's nc_mx_quant: the shared exponent of the largest magnitude or the one above it,
 * whichever leaves the smaller squared error; e2m1 codes, two a byte (the even one low) */
__device__ __forceinline__ int nc_e2m1_c(float a) {
    return a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
}
__constant__ float NC_E2M1D[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
/* blockIdx.y the expert: its staged form at raw + y * rstride (nc_stage_one's: the header {t1, t2, w1's row words, w2's
 * row words, w2's offset}, w1's einter rows from NC_GGH, w2's at its offset), its slot at dst + y * stride; a thread a unit
 * of 32 weights, w1's units then w2's */
__global__ void k_gg2mx(const uint8_t *__restrict__ raw, uint8_t *__restrict__ dst, size_t stride, size_t rstride, const bd_u32 *__restrict__ tab,
                        int L, int E) {
    const size_t n1 = (size_t)E * (L / 32), n2 = (size_t)L * (E / 32);
    const size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n1 + n2) return;
    const uint8_t *R = raw + (size_t)blockIdx.y * rstride; uint8_t *S = dst + (size_t)blockIdx.y * stride;
    const int32_t *hd = (const int32_t *)R;
    const int f1 = 100 + hd[0], f2 = 100 + hd[1], rw1 = hd[2], rw2 = hd[3]; const size_t w2o = (size_t)hd[4];
    const size_t s1o = (size_t)E * (L / 2), w2d = s1o + (size_t)E * (L / 32), s2o = w2d + (size_t)L * (E / 2);
    int fmt, I, row, unit; const bd_u32 *W; uint8_t *q, *sc;
    if (u < n1) { row = (int)(u / (L / 32)); unit = (int)(u % (L / 32)); fmt = f1; I = L; W = (const bd_u32 *)(R + NC_GGH + (size_t)row * rw1 * 4); q = S + (size_t)row * (L / 2) + unit * 16; sc = S + s1o + (size_t)row * (L / 32) + unit; }
    else { const size_t v = u - n1; row = (int)(v / (E / 32)); unit = (int)(v % (E / 32)); fmt = f2; I = E; W = (const bd_u32 *)(R + w2o + (size_t)row * rw2 * 4); q = S + w2d + (size_t)row * (E / 2) + unit * 16; sc = S + s2o + (size_t)row * (E / 32) + unit; }
    (void)I;
    int wv[32]; float sA, mA, sB, mB;
    bdf_decode(fmt, W, (bd_u32)unit, tab, wv, sA, mA, sB, mB);
    float v[32], am = 0.f;
    #pragma unroll
    for (int i = 0; i < 32; i++) { v[i] = i < 16 ? sA * (float)wv[i] - mA : sB * (float)wv[i] - mB; am = fmaxf(am, fabsf(v[i])); }
    uint8_t out[16]; uint8_t se = 0;
    if (am > 0.f) {
        int ex; frexpf(am, &ex); const int e0 = ex - 1 - 2;   /* floor(log2(am)) - 2 */
        float err[2];
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int e = e0 + k; e = e < -127 ? -127 : e > 127 ? 127 : e;
            const float inv = ldexpf(1.f, -e), s = ldexpf(1.f, e); float er = 0.f;
            for (int i = 0; i < 32; i++) { const int c = nc_e2m1_c(fabsf(v[i]) * inv); const float d = (v[i] < 0.f ? -NC_E2M1D[c] : NC_E2M1D[c]) * s - v[i]; er += d * d; }
            err[k] = er;
        }
        int e = e0 + (err[1] < err[0] ? 1 : 0); e = e < -127 ? -127 : e > 127 ? 127 : e;
        const float inv = ldexpf(1.f, -e);
        for (int j = 0; j < 16; j++) {
            int c0 = nc_e2m1_c(fabsf(v[2 * j]) * inv), c1 = nc_e2m1_c(fabsf(v[2 * j + 1]) * inv);
            c0 |= v[2 * j] < 0.f && c0 ? 8 : 0; c1 |= v[2 * j + 1] < 0.f && c1 ? 8 : 0;
            out[j] = (uint8_t)(c0 | (c1 << 4));
        }
        se = (uint8_t)(e + 127);
    } else for (int j = 0; j < 16; j++) out[j] = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) q[j] = out[j];
    *sc = se;
}
/* a gg expert's staged length (nc_stage_one's form), from its types, or from its header once staged */
static size_t nc_gg_len(const NcModel *m, const Expert *X) {
    const int w1 = (int)((gq_row_bytes_t(X->t1, m->lat) + 15) / 16 * 4), w2 = (int)((gq_row_bytes_t(X->t2, m->einter) + 15) / 16 * 4);
    return NC_GGH + (((size_t)m->einter * w1 * 4 + 255) & ~(size_t)255) + (size_t)m->lat * w2 * 4;
}
static size_t nc_gg_hlen(const uint8_t *st) { return (size_t)((const int32_t *)st)[5]; }
/* n experts' staged forms (src, the host's, up_bytes apart) up to their slots at dst on stream s: copied as they are, or
 * (gg) the raw rows alone over the link to a buffer of the stream's own on the card, then made MXFP4 into dst */
static void nc_up_list(uint8_t *dst, const uint8_t *const *src, int n, cudaStream_t s, bool raw = false);
static void nc_up(uint8_t *dst, const uint8_t *src, int n, cudaStream_t s, bool raw = false) {
    if (n <= 0) return;
    if (!D.gg) { CK(cudaMemcpyAsync(dst, src, (size_t)n * D.slot_bytes, cudaMemcpyHostToDevice, s)); return; }
    std::vector<const uint8_t *> v((size_t)n);
    for (int k = 0; k < n; k++) v[(size_t)k] = src + (size_t)k * D.up_bytes;
    nc_up_list(dst, v.data(), n, s, raw);
}
/* (gg) n experts' staged forms, each at its own source (the staging, or the pinned copy), up to their slots at dst */
static void nc_up_list(uint8_t *dst, const uint8_t *const *src, int n, cudaStream_t s, bool raw) {
    if (n <= 0) return;
    if (raw || D.graw) {   /* (NC_PF_RAW, NC_GG_RAW) each straight into its slot, as the file has it */
        for (int k = 0; k < n; k++) CK(cudaMemcpyAsync(dst + (size_t)k * D.slot_bytes, src[k], nc_gg_hlen(src[k]), cudaMemcpyHostToDevice, s));
        return;
    }
    static struct { cudaStream_t s; uint8_t *p; int cap; } rb[8]; static int nrb;
    int i = 0; while (i < nrb && rb[i].s != s) i++;
    if (i == nrb) { if (nrb == 8) { fprintf(stderr, "nemochonk cuda: too many upload streams\n"); exit(1); } rb[i].s = s; rb[i].p = nullptr; rb[i].cap = 0; nrb++; }
    if (rb[i].cap < n) {
        if (rb[i].p) { CK(cudaStreamSynchronize(s)); CK(cudaFree(rb[i].p)); }
        rb[i].cap = std::max(n, KMAX); CK(cudaMalloc((void **)&rb[i].p, (size_t)rb[i].cap * D.up_bytes));
    }
    /* a copy an expert, of its own length (its header's: its types' rows, not the widest type's; 1.69 MB on average
     * against 2.15 for NemoChonk's IQ2_XXS GGUF) */
    for (int k = 0; k < n; k++) CK(cudaMemcpyAsync(rb[i].p + (size_t)k * D.up_bytes, src[k], nc_gg_hlen(src[k]), cudaMemcpyHostToDevice, s));
    const NcModel *m = g_m; const size_t units = (size_t)m->einter * (m->lat / 32) * 2;
    k_gg2mx<<<dim3((unsigned)((units + 255) / 256), (unsigned)n), 256, 0, s>>>(rb[i].p, dst, D.slot_bytes, D.up_bytes, D.gtab, m->lat, m->einter);
}
/* an expert's slot bytes from the host: the snapshot's MXFP4 (w1, its scales, w2, its scales) copied, or a GGUF's ggml
 * MXFP4 rows (type 39: a block of 32 as its UE8M0 scale, then 16 bytes of codes 0..15 low and 16..31 high) into the
 * same layout: the codes in pairs (even low), the scales apart. The same values: the GGUF's table is the e2m1 one doubled
 * and its scale halved. A GGUF's other expert types (IQ, K-quants) the host requantizes to MXFP4 (nc_cpu_expert_mx) */
static void nc_mx_from_gg(const uint8_t *src, uint8_t *q, uint8_t *sc, int rows, int K) {
    const int nb = K / 32;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = src + ((size_t)r * nb + b) * 17;
            sc[(size_t)r * nb + b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; j++) { nib[j] = blk[1 + j] & 15; nib[j + 16] = blk[1 + j] >> 4; }
            uint8_t *d = q + (size_t)r * (K / 2) + b * 16;
            for (int j = 0; j < 16; j++) d[j] = (uint8_t)(nib[2 * j] | (nib[2 * j + 1] << 4));
        }
}
static void nc_stage_one(const NcModel *m, const Expert *X, uint8_t *st) {
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    if (X->s1) { memcpy(st, X->w1, s1o); memcpy(st + s1o, X->s1, w2o - s1o); memcpy(st + w2o, X->w2, s2o - w2o); memcpy(st + s2o, X->s2, (size_t)m->lat * (m->einter / 32)); return; }
    if (D.gg) {   /* the file's rows, each padded to 16 bytes at its own type's width: the card makes them MXFP4 (nc_up) */
        const size_t r1 = (size_t)gq_row_bytes_t(X->t1, m->lat), r2 = (size_t)gq_row_bytes_t(X->t2, m->einter);
        const int w1 = (int)((r1 + 15) / 16 * 4), w2 = (int)((r2 + 15) / 16 * 4);
        const size_t o2 = NC_GGH + (((size_t)m->einter * w1 * 4 + 255) & ~(size_t)255);
        for (int r = 0; r < m->einter; r++) { uint8_t *d = st + NC_GGH + (size_t)r * w1 * 4; memcpy(d, X->w1 + (size_t)r * r1, r1); memset(d + r1, 0, (size_t)w1 * 4 - r1); }
        for (int r = 0; r < m->lat; r++) { uint8_t *d = st + o2 + (size_t)r * w2 * 4; memcpy(d, X->w2 + (size_t)r * r2, r2); memset(d + r2, 0, (size_t)w2 * 4 - r2); }
        const int32_t hd[6] = {X->t1, X->t2, w1, w2, (int32_t)o2, (int32_t)(o2 + (size_t)m->lat * w2 * 4)};
        memcpy(st, hd, sizeof hd);   /* the types (a layer's own), the rows' words, w2's offset, the length: k_gg2mx's and nc_up's */
        return;
    }
    if (X->t1 != 39 || X->t2 != 39) { nc_cpu_expert_mx(m, X, st); return; }   /* other ggml types: requantized to MXFP4 on the host */
    nc_mx_from_gg(X->w1, st, st + s1o, m->einter, m->lat);
    nc_mx_from_gg(X->w2, st + w2o, st + s2o, m->lat, m->einter);
}
/* a layer's promotion whose copy is done: the slot the expert's (wait: until it is) */
static void nc_promo_commit(int bi, bool wait = false) {
    DBlock *d = &D.b[bi];
    if (!d->pr_on) return;
    if (wait) CK(cudaEventSynchronize(d->pr_ev));
    else if (cudaEventQuery(d->pr_ev) != cudaSuccess) { cudaGetLastError(); return; }
    const int s = d->pr_slot, e = d->pr_e;
    d->pr_on = 0;
    if (d->slot_of[e] >= 0) { D.slot_layer[s] = -1; D.slot_used[s] = 0; return; }   /* the expert took a slot meanwhile */
    D.slot_layer[s] = bi; D.slot_exp[s] = e; D.slot_used[s] = 1; D.slot_claim[s] = D.clock; d->slot_of[e] = s;
}
static void nc_promo_flush(const NcModel *m) {   /* every layer's copy done and taken (before a prompt borrows slots) */
    if (D.promote <= 0) return;
    for (int i = 0; i < m->nb + (m->mtp ? 1 : 0); i++) if (D.b[i].slot_of) nc_promo_commit(i, true);
}
/* after a step's CPU runs: the expert of them the CPU ran most, at least D.promote times, to a slot on the copy stream
 * once the work already on the step's stream is done (the victim slot's last readers); the host's bytes staged over
 * the threads */
static void nc_stage_one(const NcModel *m, const Expert *X, uint8_t *st);
static void nc_promote(NcModel *m, int bi, const int *ids, const int *on_cpu, int ncpu) {
    DBlock *d = &D.b[bi];
    if (D.promote <= 0 || !ncpu || !d->ehit) return;
    int cand = -1;
    for (int i = 0; i < ncpu; i++) {
        const int e = ids[on_cpu[i]];
        if (++d->ehit[e] >= D.promote && d->slot_of[e] < 0 && (cand < 0 || d->ehit[e] > d->ehit[cand])) cand = e;
    }
    if (cand < 0 || d->pr_on) return;
    const int ri = D.pring_cur;
    if (cudaEventQuery(D.pring_ev[ri]) != cudaSuccess) { cudaGetLastError(); return; }
    int victim = -1, lo = 0, hi = D.nact, *nf = &D.next_free;
    if (D.fit) { const int c = D.blk_cls[bi]; lo = D.fc_lo[c]; hi = std::min(D.fc_hi[c], D.nact); nf = &D.fc_nf[c]; }
    if (*nf < hi) victim = (*nf)++;
    else {
        int best = 0;
        for (int sl = lo; sl < hi; sl++)
            if (D.slot_layer[sl] >= 0 && D.slot_claim[sl] <= D.clock - 40 && (victim < 0 || D.slot_claim[sl] < best)) { victim = sl; best = D.slot_claim[sl]; }
    }
    if (victim < 0) return;
    if (D.slot_layer[victim] >= 0) D.b[D.slot_layer[victim]].slot_of[D.slot_exp[victim]] = -1;
    D.slot_layer[victim] = -2; D.slot_used[victim] = 0;
    uint8_t *st = D.pring + (size_t)ri * D.slot_bytes;
    const Expert *X = &m->b[bi].ex[cand];
    nc_stage_one(m, X, st);
    CK(cudaEventRecord(D.pr_after, D.st)); CK(cudaStreamWaitEvent(D.cp, D.pr_after, 0));
    nc_up(slot_ptr(victim), st, 1, D.cp);
    CK(cudaEventRecord(D.pring_ev[ri], D.cp)); CK(cudaEventRecord(d->pr_ev, D.cp));
    D.pring_cur = (ri + 1) % 4;
    d->pr_slot = victim; d->pr_e = cand; d->pr_on = 1; d->ehit[cand] = 0; D.promos++;
}
/* (fit) a miss's slot from class c0 on: a class's free one, else its CLOCK hand's (this step's claims and the copies in
 * flight skipped, a used bit cleared before it takes one); the next, longer class where c0's slots are all lent; -1 none */
static int fit_take(int c0) {
    for (int c = c0; c < D.ncls; c++) {
        const int lo = D.fc_lo[c], hi = std::min(D.fc_hi[c], D.nact);
        if (hi <= lo) continue;
        if (D.fc_nf[c] < hi) return D.fc_nf[c]++;
        int &h = D.fc_hand[c];
        for (int scan = 0; scan < 2 * (hi - lo); scan++) {
            if (h < lo || h >= hi) h = lo;
            const int s = h++;
            if (D.slot_claim[s] == D.clock || D.slot_layer[s] == -2) continue;
            if (D.slot_used[s]) { D.slot_used[s] = 0; continue; }
            return s;
        }
    }
    return -1;
}
/* the picks' slots: a hit stays; of the misses the card's share (NC_GPU_SHARE, 0.55 to start)
 * take a slot by CLOCK and are copied from the host's mapping, the rest (the lowest ranked) the CPU computes without a
 * slot. Returns the picks the card runs in p (p.k their ranks), on_cpu the CPU's */
static void stage_misses(NcModel *m, int bi, const int *ids, const int *miss, const int *slot, int nm, cudaStream_t st);
static int experts_in(NcModel *m, int bi, const int *ids, ExP &p, int *on_cpu, int *ncpu, float *wz, int *nhit = nullptr, int *dmiss = nullptr, int *dslot = nullptr, int *dnm = nullptr) {
    DBlock *d = &D.b[bi];
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    int miss[KMAX], nm = 0, slot[KMAX];
    nc_promo_commit(bi);
    if (!D.same_step) D.clock++;   /* a verify step's tokens one clock: none takes another's slot */
    for (int k = 0; k < m->topk; k++) {
        int s = d->slot_of[ids[k]];
        if (s >= 0) { D.slot_used[s] = 1; D.hits++; }
        else if (D.tail_skip > 0 && k >= D.tail_skip && wz) { wz[k] = 0.f; D.skipped++; }   /* the route tail skip */
        else miss[nm++] = k;
        slot[k] = s;
    }
    if (nm && nc_advise_on(m)) {   /* the card's share and the CPU's */
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nm; i++) nc_advise(m, &m->b[bi].ex[ids[miss[i]]]);
    }
    const bool room = D.fit ? D.fc_nf[D.blk_cls[bi]] < std::min(D.fc_hi[D.blk_cls[bi]], D.nact) : D.next_free < D.nact;
    const double share = D.free_all && room ? 1.0 : D.gpu_share;
    const int ngpu_miss = nm ? (int)ceil(nm * share - 1e-9) : 0;
    *ncpu = 0;
    for (int i = ngpu_miss; i < nm; i++) on_cpu[(*ncpu)++] = miss[i];
    D.misses += nm - ngpu_miss; D.cpu_n += nm - ngpu_miss;
    nm = ngpu_miss;
    for (int k = 0; k < m->topk; k++) if (slot[k] >= 0) D.slot_claim[slot[k]] = D.clock;
    int kept = 0;
    for (int i = 0; i < nm; i++) {   /* CLOCK: free slots first, then the hand skips
                                       * this step's claims and clears a used bit before it takes a slot */
        int best = -1;
        if (D.fit) {
            best = fit_take(D.blk_cls[bi]);
            if (best < 0) { on_cpu[(*ncpu)++] = miss[i]; D.misses++; D.cpu_n++; continue; }   /* (its classes all lent) */
        }
        else if (D.next_free < D.nact) best = D.next_free++;
        else for (int scan = 0; scan < 2 * D.nact; scan++) {
            const int c = D.hand; D.hand = (D.hand + 1) % D.nact;
            if (D.slot_claim[c] == D.clock || D.slot_layer[c] == -2) continue;   /* (-2: a promotion's copy in flight) */
            if (D.slot_used[c]) { D.slot_used[c] = 0; continue; }
            best = c; break;
        }
        if (D.slot_layer[best] >= 0) D.b[D.slot_layer[best]].slot_of[D.slot_exp[best]] = -1;
        const int k = miss[i]; D.slot_layer[best] = bi; D.slot_exp[best] = ids[k]; D.slot_used[best] = 1; D.slot_claim[best] = D.clock;
        d->slot_of[ids[k]] = best; slot[k] = best;
        miss[kept++] = k;
    }
    nm = kept;
    D.misses += nm;
    if (nhit) {   /* the staging the caller's, after it launched the hits: the hits first in p */
        int ng = 0;
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < m->topk; k++) {
                if (slot[k] < 0) continue;
                bool was_miss = false; for (int i = 0; i < nm; i++) was_miss |= miss[i] == k;
                if (was_miss != (pass == 1)) continue;
                const uint8_t *b = slot_ptr(slot[k]);
                p.w1[ng] = b; p.s1[ng] = b + s1o; p.w2[ng] = b + w2o; p.s2[ng] = b + s2o; p.k[ng] = k; ng++;
            }
        *nhit = ng - nm; *dnm = nm;
        for (int i = 0; i < nm; i++) dmiss[i] = miss[i];
        for (int k = 0; k < m->topk; k++) dslot[k] = slot[k];
        return ng;
    }
    stage_misses(m, bi, ids, miss, slot, nm, D.st);
    int ng = 0;
    for (int k = 0; k < m->topk; k++) {
        if (slot[k] < 0) continue;
        const uint8_t *b = slot_ptr(slot[k]);
        p.w1[ng] = b; p.s1[ng] = b + s1o; p.w2[ng] = b + w2o; p.s2[ng] = b + s2o; p.k[ng] = k; ng++;
    }
    return ng;
}
/* a step's misses staged from the host's mapping and uploaded into their slots on st */
static void stage_misses(NcModel *m, int bi, const int *ids, const int *miss, const int *slot, int nm, cudaStream_t cst) {
    Block *B = &m->b[bi];
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    if (nm && D.stage_pipe && B->ex[ids[miss[0]]].s1) {   /* a miss at a time, its pieces over every thread, its upload while the next is staged */
        const size_t CH = (size_t)256 << 10;
        for (int i = 0; i < nm; i++) {
            const Expert *X = &B->ex[ids[miss[i]]]; uint8_t *st = D.stage + (size_t)i * D.up_bytes;
            const uint8_t *src[4] = {X->w1, X->s1, X->w2, X->s2}; const size_t off[5] = {0, s1o, w2o, s2o, s2o + (size_t)m->lat * (m->einter / 32)};
            int nc[4], tot = 0; for (int q = 0; q < 4; q++) { nc[q] = (int)((off[q + 1] - off[q] + CH - 1) / CH); tot += nc[q]; }
            #pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < tot; c++) {
                int q = 0, j = c; while (j >= nc[q]) j -= nc[q++];
                const size_t o = (size_t)j * CH, len = std::min(CH, off[q + 1] - off[q] - o);
                memcpy(st + off[q] + o, src[q] + o, len);
            }
            CK(cudaMemcpyAsync(slot_ptr(slot[miss[i]]), st, D.slot_bytes, cudaMemcpyHostToDevice, cst));
        }
    } else if (nm) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nm; i++) {
            const Expert *X = &B->ex[ids[miss[i]]]; uint8_t *st = D.stage + (size_t)i * D.up_bytes;
            nc_stage_one(m, X, st);
        }
        for (int i = 0; i < nm; i++) nc_up(slot_ptr(slot[miss[i]]), D.stage + (size_t)i * D.up_bytes, 1, cst);
    }
}

/* a token's attention at m->pos: its K/V (and index key) to the caches, its output to Y; P its q, k, v */
static void attn_tok(NcModel *m, Block *B, DBlock *d, const float *x, float *P, float *Y) {
    const int qd = B->wq.O, kd = B->wk.O;
    if (D.split_attn) {
        const int T = m->pos + 1, ns = std::max(1, std::min(D.max_split, (T + D.attn_rows - 1) / D.attn_rows));
        if (D.kv16) {
            coli_launch(k_kvput<__half>, 1, 256, 0, D.st, (__half *)d->kc, (__half *)d->vc, P + qd, P + qd + kd, m->pos, kd);
            const int *dsel = nullptr; int Ts = T;
            if (d->ik8) {   /* the DSA: this token's index key to the cache; past topk keys, the query's topk of them */
                coli_launch(k_dsa_proj, (d->iq.O + 128 + D.dsa_nh + 7) / 8, 256, (size_t)2 * m->dim * 4, D.st, D.iqv, D.ikv, D.iwv, x, d->iqn_w, d->iqn_b,
                    d->iq.q, d->iq.s, d->iq.O, d->ik.q, d->ik.s, 128, d->iw.f, D.dsa_nh, m->dim);
                if (T > D.dsa_k && D.dmma) {   /* the logits write this token's key as well */
                    coli_launch(k_dsa_logits, dim3((T + 255) / 256, 1), 256, 0, D.st, D.ilg, m->ctx, D.iqv, d->iq.O, D.iwv, D.dsa_nh, d->ik8, d->iks, T, D.dsa_nh,
                                                                            D.ikv, d->ikn_w, d->ikn_b, d->ik8, d->iks);
                    coli_launch(k_dsa_select, 1, 1024, 0, D.st, D.ilg, m->ctx, T, D.dsa_k, D.isel, D.dsa_k, D.insel);
                    dsel = D.isel; Ts = D.dsa_k;
                } else coli_launch(k_dsa_kput, 1, 128, 0, D.st, d->ik8, d->iks, D.ikv, 128, d->ikn_w, d->ikn_b, m->pos);
            }
            if (D.dmma && (dsel || D.dmma_dense)) {   /* four slices a block, of whole 16-key steps; 16 heads a launch */
                static const int drows = getenv("NC_DSA_DROWS") ? atoi(getenv("NC_DSA_DROWS")) : 16;   /* the DSA's gathered keys: short slices, many blocks */
                const int ar = dsel ? drows : D.attn_rows;
                const int nb = std::max(1, std::min(D.max_split / 4, (Ts + 4 * ar - 1) / (4 * ar))), per = ((Ts + 4 * nb - 1) / (4 * nb) + 15) / 16 * 16;
                for (int h0 = 0; h0 < m->nh; h0 += 16) {
                    coli_launch(k_attn_dmma, nb, 256, 0, D.st, P + (size_t)h0 * 256, 0, (const __half *)d->kc, (const __half *)d->vc, Ts, per, 1.f / sqrtf((float)m->hd), D.apart, D.apmd, dsel, 0, nullptr);
                    coli_launch(k_attn_merge2, dim3(16, 4), 64, 0, D.st, D.apart, D.apmd, Y + (size_t)h0 * 256, 16, 4 * nb, 0);
                }
                goto attn_done;
            }
        } else coli_launch(k_kvput<float>, 1, 256, 0, D.st, d->kc, d->vc, P + qd, P + qd + kd, m->pos, kd);
        for (int h0 = 0; h0 < m->nh; h0 += AT_H) {   /* AT_H heads a launch at most */
            const int H = std::min(AT_H, m->nh - h0); float *q = P + (size_t)h0 * 256, *y = Y + (size_t)h0 * 256; const float sc = 1.f / sqrtf((float)m->hd);
            if (D.kv16) {
                if (D.ks4) coli_launch(k_attn_part<__half, true>, ns, 256, 0, D.st, q, (const __half *)d->kc, (const __half *)d->vc, T, H, sc, D.apart, D.apmd, ns, 0);
                else coli_launch(k_attn_part<__half, false>, ns, 256, 0, D.st, q, (const __half *)d->kc, (const __half *)d->vc, T, H, sc, D.apart, D.apmd, ns, 0);
            } else {
                if (D.ks4) coli_launch(k_attn_part<float, true>, ns, 256, 0, D.st, q, (const float *)d->kc, (const float *)d->vc, T, H, sc, D.apart, D.apmd, ns, 0);
                else coli_launch(k_attn_part<float, false>, ns, 256, 0, D.st, q, (const float *)d->kc, (const float *)d->vc, T, H, sc, D.apart, D.apmd, ns, 0);
            }
            if (D.ks4 && ns <= 1000) coli_launch(k_attn_merge2, dim3(H, 4), 64, 0, D.st, D.apart, D.apmd, y, H, ns, 0);
            else coli_launch(k_attn_merge, H, 256, 0, D.st, D.apart, D.apmd, y, H, ns);
        }
        attn_done:;
    } else
    k_attn<<<m->nh, 256, (size_t)(m->hd + m->pos + 1) * 4, D.st>>>(P, d->kc, d->vc, Y, m->pos + 1, m->hd, 1.f / sqrtf((float)m->hd), P + qd, P + qd + kd);
}

/* (NC_L2PF) a decode step's weights read into the L2 ahead of their products, on a side stream while the block's
 * chain of small kernels leaves the memory idle: a block's shared expert from its start, the next GDP block's qkvg
 * (a cold read pays the memory's ramp; one from the L2 does not). A thread four 16-byte loads in flight, xored into
 * a word no one reads (written only on an impossible value, so the loads stay) */
__global__ void __launch_bounds__(256) k_l2pf(const uint4 *__restrict__ p, size_t n16, unsigned *__restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { const uint4 a = p[i]; acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
static void l2pf(const void *p, size_t bytes) {
    if (p && bytes >= 16) k_l2pf<<<D.pf_b, 256, 0, D.stp>>>((const uint4 *)p, bytes / 16, D.pf_sink);
}
static void l2pf_mat(const DMat &m, bool sc) {
    if (m.np) { for (int i = 0; i < m.np; i++) l2pf_mat(m.pt[i], sc); return; }
    if (m.kind == 4) { l2pf(m.q, (size_t)m.O * m.I / 2); if (sc) l2pf(m.s, (size_t)m.O * (m.I / 64) * 4); }
    else if (m.kind == 8) { l2pf(m.q, (size_t)m.O * m.I); if (sc) l2pf(m.s, (size_t)m.O * 4); }
    else if (m.kind == 32) l2pf(m.f, (size_t)m.O * m.I * 4);
}

/* (the step's kernels coli_launch's: each a dependent of the one before, COLI_PDL_WAIT its first statement, so a
 * launch is set up while the kernel before it ends; COLI_CUDA_PDL=0: plain launches) */
/* every expert resident: the step as CUDA graphs, one a stretch between two attentions (their
 * launches hang on the position, so they run as they are); captured at the first step, replayed after. NC_GRAPH=0: not */
static void forward_res(NcModel *m, int K) {
    const int Dm = m->dim;
    static std::vector<cudaGraphExec_t> G; static int gK = -1;
    if (gK != K) { for (auto g : G) CK(cudaGraphExecDestroy(g)); G.clear(); gK = K; }
    static int ovi = -1;
    if (ovi < 0) {   /* (NC_MOE_OV: not under NC_STEP_PROF, whose marks are one stream's) */
        const char *e = getenv("NC_MOE_OV"), *pp = getenv("NC_STEP_PROF");
        ovi = D.graw && !(e && *e == '0') && !(pp && atoi(pp));
        if (ovi) {
            CK(cudaStreamCreateWithFlags(&D.st2, cudaStreamNonBlocking)); D.G2 = dzero(1024);
            D.xq_2 = (int8_t *)dmalloc(D.xqn); D.xqs_2 = dzero(D.xqn / 32); D.xqsum_2 = (int *)dmalloc((size_t)D.xqn / 32 * 4);
            CK(cudaEventCreateWithFlags(&D.ov_f, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&D.ov_j, cudaEventDisableTiming));
            const char *rf = getenv("NC_ROUTE_FUSED");
            if (!(rf && *rf == '0'))
                for (int i = 0; i < m->nb; i++) {
                    DBlock *d = &D.b[i];
                    if (m->b[i].ffn != 'E' || d->gate.kind != 32 || d->gate.np || d->down.kind != 4 || d->down.np || d->gate.I != 3072 || d->down.I != 3072) continue;
                    const size_t n = (size_t)d->gate.O * d->gate.I;
                    d->gbf = (uint16_t *)dmalloc(n * 2);
                    k_f2bf<<<1024, 256, 0, D.st>>>(d->gate.f, d->gbf, n);
                }
        }
        D.ov = ovi;
        const char *f = getenv("NC_L2PF");
        D.pf = f && ovi ? atoi(f) : 0;   /* (bits: 1 a block's shared expert, 2 the next GDP's qkvg; on an RTX 5090: 3 -5 %, 1 even) */
        if (D.pf) {
            int nsm = 0, dv = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dv);
            const char *b = getenv("NC_L2PF_BLOCKS");
            D.pf_b = b ? std::max(1, atoi(b)) : std::max(8, nsm * 11 / 50);
            CK(cudaStreamCreateWithFlags(&D.stp, cudaStreamNonBlocking)); D.pf_sink = (unsigned *)dmalloc(64);
            CK(cudaEventCreateWithFlags(&D.pf_e, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&D.pf_j, cudaEventDisableTiming));
        }
    }
    /* block bi's warm-up (NC_L2PF) forked from st at its start, joined at its stretch's end */
    auto warm = [&](int bi) {
        if (!D.pf) return;
        CK(cudaEventRecord(D.pf_e, D.st)); CK(cudaStreamWaitEvent(D.stp, D.pf_e, 0));
        if ((D.pf & 1) && m->b[bi].ffn == 'E') { l2pf_mat(D.b[bi].sw1, false); l2pf_mat(D.b[bi].sw2, false); }
        if ((D.pf & 2) && bi + 1 < m->nb && m->b[bi + 1].mixer == 'M') l2pf_mat(D.b[bi + 1].qkvg, true);
        CK(cudaEventRecord(D.pf_j, D.stp)); D.pf_pend = 1;
    };
    auto res = [&](int write, const float *wr, const float *rt, const float *f1, const float *n1, float *o1, const float *f2, const float *n2, float *o2) {
        ResP p = {}; p.eps = m->eps; p.write = write; p.two = f2 != nullptr;
        for (int s = 0; s < NS; s++) { p.wr[s] = write ? wr[s] : 0.f; p.rt[s] = write ? rt[s] : 0.f; p.f1[s] = f1[s]; p.f2[s] = f2 ? f2[s] : 0.f; }
        p.n1 = n1; p.o1 = o1; p.n2 = n2; p.o2 = o2;
        coli_launch(k_res, 1, 1024, 0, D.st, D.S, D.U, p, Dm);
    };
    static int tu = -1; if (tu < 0) { const char *e = getenv("NC_TAIL_UP"); tu = e && atoi(e); }   /* (off: on an RTX 5090's colibench 2-3 % slower) */
    auto tail_up = [&](DBlock *d) { return tu && D.ov && d->up.kind == 4 && !d->up.np && d->up.I == m->lat && m->lat % 64 == 0 && m->lat <= 1024; };
    /* the routed branch of block bi (NC_MOE_OV) on st2, from the shortcut: forked from st here, joined before its up */
    auto routed = [&](int bi) {
        DBlock *d = &D.b[bi];
        CK(cudaEventRecord(D.ov_f, D.st));
        std::swap(D.st, D.st2); D.on2 = 1;
        CK(cudaStreamWaitEvent(D.st, D.ov_f, 0));
        if (d->gbf) {   /* (NC_ROUTE_FUSED) */
            const int NG = d->gate.O, ND = d->down.O;
            coli_launch(k_route_down<12, 3>, (NG + ND + 7) / 8, 256, (size_t)d->gate.I * 4, D.st, (const float *)D.sc, (const uint16_t *)d->gbf, NG,
                        d->down.q, d->down.s, ND, D.G2, D.lat, d->gate.I);
            coli_launch(k_route, 1, 512, 0, D.st, (const float *)D.G2, (const float *)d->bias, D.rdev, m->nexp, m->topk, m->rscale, m->rb_logit);
        } else {
            gemv(D.G2, D.sc, d->gate);
            coli_launch(k_route, 1, 512, 0, D.st, (const float *)D.G2, (const float *)d->bias, D.rdev, m->nexp, m->topk, m->rscale, m->rb_logit);
            gemv(D.lat, D.sc, d->down);
        }
        ex_raw(m, bi, gg_res(m, bi, D.rdev), D.lat, D.H, D.O, m->topk);
        if (!tail_up(d)) coli_launch(k_ex_tail_r, 1, 768, 0, D.st, (const float *)D.O, (const float *)D.rdev, (const float *)d->renorm, D.lat2, m->lat, m->topk, m->eps);
        CK(cudaEventRecord(D.ov_j, D.st));
        std::swap(D.st, D.st2); D.on2 = 0;
    };
    auto pre = [&](int bi) {   /* the block up to its attention (a GDP block: its mixer whole) */
        Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
        const float *pw = nullptr, *pr = nullptr;
        if (bi) { Block *P = &m->b[bi - 1]; if (P->ffn) { pw = P->wr_ffn; pr = P->rt_ffn; } else { pw = P->wr_att; pr = P->rt_att; } }
        warm(bi);
        res(bi > 0, pw, pr, B->rd_att, d->att_norm, D.x, B->ffn == 'E' ? B->rd_sc : nullptr, d->sc_norm, D.sc); pmark(1);
        if (B->ffn == 'E' && D.ov) { if (B->mixer == 'M') routed(bi); }   /* (an attention block's at its post: its graph) */
        else if (B->ffn == 'E') {
            gemv(D.G, D.sc, d->gate);
            coli_launch(k_route, 1, 512, 0, D.st, D.G, d->bias, D.rdev, m->nexp, m->topk, m->rscale, m->rb_logit); pmark(15);
            gemv(D.lat, D.sc, d->down); pmark(2);
        }
        if (B->mixer == 'M') {
            gemv(D.P, D.x, d->qkvg); pmark(16); gemv(D.G, D.x, d->gates); pmark(17);
            pmark(14);
            GdpP g = {d->qconv, d->kconv, d->vconv, d->A, d->dtb, d->onorm, d->hq, d->hk, d->hv, d->st, m->gH, m->gdk, m->gdv, m->gnh, B->wq.O, B->wk.O, B->wv.O, m->eps, m->gmin};
            static int gdp4 = -1; if (gdp4 < 0) { const char *e = getenv("NC_GDP4"); gdp4 = !(e && *e == '0'); }
            if (gdp4) coli_launch(k_gdp4, m->gH, 256, 0, D.st, (const float *)D.P, (const float *)D.G, D.Y, g);
            else coli_launch(k_gdp, m->gH, 256, 0, D.st, D.P, D.G, D.Y, g);
        } else gemv(D.P, D.x, d->qkv);
        pmark(3);
    };
    auto post = [&](int bi) {   /* the rest of the block */
        Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
        const bool ov = B->ffn == 'E' && D.ov;
        if (ov && B->mixer != 'M') routed(bi);
        gemv(D.U, D.Y, d->wo); pmark(5);
        if (!B->ffn) return;
        res(1, B->wr_att, B->rt_att, B->rd_ffn, d->ffn_norm, D.x, nullptr, nullptr, nullptr); pmark(1);
        if (B->ffn == '-') { gemv(D.P, D.x, d->w1, EP_RELU2C); gemv(D.U, D.P, d->w2); pmark(7); return; }
        gemv(D.P, D.x, d->sw1, EP_RELU2C); gemv(D.U, D.P, d->sw2); pmark(6);
        ResX rx = {D.stab + (size_t)bi * m->nexp, D.slots, D.slot_bytes, (size_t)m->einter * (m->lat / 2), 0, 0};
        rx.w2o = rx.s1o + (size_t)m->einter * (m->lat / 32); rx.s2o = rx.w2o + (size_t)m->lat * (m->einter / 2);
        if (ov) CK(cudaStreamWaitEvent(D.st, D.ov_j, 0));
        else if (D.graw) ex_raw(m, bi, gg_res(m, bi, D.rdev), D.lat, D.H, D.O, m->topk);
        else {
            k_ex1q_r<<<dim3((m->einter + 7) / 8, m->topk), 256, (size_t)m->lat + (size_t)m->lat / 32 * 8, D.st>>>(D.lat, D.H, D.rdev, rx, m->lat, m->einter, m->clamp);
            k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(D.H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
            k_ex2p_r<<<dim3((m->lat + 7) / 8, m->topk), 256, 0, D.st>>>(D.hq, D.hqs, D.O, D.rdev, rx, m->lat, m->einter);
        }
        if (ov && tail_up(d))
            coli_launch(k_tail_up, (d->up.O + 7) / 8, 256, (size_t)m->lat * 4, D.st, (const float *)D.O, (const float *)D.rdev, (const float *)d->renorm,
                        (const uint8_t *)d->up.q, (const float *)d->up.s, D.U, d->up.O, m->lat, m->topk, m->eps);
        else {
            if (!ov) coli_launch(k_ex_tail_r, 1, 768, 0, D.st, D.O, D.rdev, d->renorm, D.lat2, m->lat, m->topk, m->eps);
            gemv(D.U, D.lat2, d->up, EP_ADD);
        }
        pmark(12);
    };
    auto tail = [&]() {
        Block *L = &m->b[m->nb - 1];
        res(1, L->ffn ? L->wr_ffn : L->wr_att, L->ffn ? L->rt_ffn : L->rt_att, m->rd_out, D.norm, D.x, nullptr, nullptr, nullptr);
        if (D.scr_on && K <= KMAX) {
            const int T = std::min(KMAX, K + 7), nblk = (D.out.O + 1023) / 1024;
            gemv(D.slog, D.x, D.scr);
            coli_launch(k_topk_part, nblk, 256, 0, D.st, D.slog, D.out.O, T, 1024, D.ccv, D.cci);
            coli_launch(k_rescore_i8, (nblk * T + 7) / 8, 256, 0, D.st, D.x, (const int8_t *)D.out.q, D.out.s, D.out.I, D.cci, D.ccv, nblk * T);
            coli_launch(k_topk_join, 1, 1024, 0, D.st, D.ccv, D.cci, nblk * T, K, D.d_ti, D.d_tv);
        } else {
            gemv(D.logits, D.x, D.out);
            coli_launch(k_topk, 1, 1024, 0, D.st, D.logits, D.out.O, K, D.d_ti, D.d_tv);
        }
        pmark(13);
    };
    /* the stretches: [embed, blocks to the first attention's pre], [its post, ... the next attention's pre], ..., [the
     * last post ... the head] */
    size_t si = 0;
    auto seg = [&](auto &&body) {
        if (D.graph && si < G.size()) { CK(cudaGraphLaunch(G[si], D.st)); si++; return; }
        auto join = [&] { if (D.pf_pend) { CK(cudaStreamWaitEvent(D.st, D.pf_j, 0)); D.pf_pend = 0; } };
        if (!D.graph) { body(); join(); return; }
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(D.st, cudaStreamCaptureModeThreadLocal));
        body(); join();
        CK(cudaStreamEndCapture(D.st, &g));
        cudaGraphExec_t ge; CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        G.push_back(ge); CK(cudaGraphLaunch(ge, D.st)); si++;
    };
    int bi = 0;
    seg([&] {
        coli_launch(k_embed, 12, 256, 0, D.st, D.S, D.d_emb, Dm);
        for (bi = 0; bi < m->nb; bi++) { pre(bi); if (m->b[bi].mixer == '*') break; post(bi); }
    });
    bi = 0; while (bi < m->nb && m->b[bi].mixer != '*') bi++;   /* the first attention (where a replayed stretch stops) */
    while (bi < m->nb) {   /* bi: an attention block, its pre run */
        attn_tok(m, &m->b[bi], &D.b[bi], D.x, D.P, D.Y); pmark(4);
        const int a = bi;
        int nx = a + 1; while (nx < m->nb && m->b[nx].mixer != '*') nx++;
        seg([&] {
            post(a);
            for (int j = a + 1; j < m->nb; j++) { pre(j); if (m->b[j].mixer == '*') break; post(j); }
            if (nx >= m->nb) tail();
        });
        bi = nx;
    }
}

extern "C" void nc_cuda_forward(NcModel *m, int tok, float *logits, int K, int *top_ids, float *top_vals) {
    const int Dm = m->dim;
    nc_embed_row(m, tok, m->pos, D.h_emb);
    if (D.res && !logits && !D.scr_check && K <= KMAX) {
        if (g_prof < 0) { const char *e = getenv("NC_STEP_PROF"); g_prof = e && atoi(e); if (g_prof) { D.graph = 0; atexit(prof_dump); } }
        g_pn = 0; pmark(0);
        forward_res(m, K);
        CK(cudaStreamSynchronize(D.st));
        if (g_prof > 0 && g_pn > 1) {
            for (int i = 1; i < g_pn; i++) { float ms = 0; CK(cudaEventElapsedTime(&ms, g_pe[i - 1], g_pe[i])); g_pt[g_pc[i]] += ms; }
            g_ps++;
        }
        for (int k = 0; k < K; k++) { top_ids[k] = ((volatile int *)D.h_ti)[k]; top_vals[k] = ((volatile float *)D.h_tv)[k]; }
        m->pos++; g_hrow[0] = D.x; D.hits += (long long)D.nmoe_n * m->topk;
        return;
    }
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
        /* the routed experts read the block's input, before the mixer writes (the shortcut MoE): their picks and their
         * latent first, so the host learns them while the card runs the mixer, and stages and uploads the misses on the
         * copy stream and computes its share meanwhile (not a guess: the
         * picks themselves). NC_EARLY=0: after the mixer, the stream drained before the picks are read */
        const bool early = D.early && B->ffn == 'E' && D.hit_first && D.q8 == 2;
        const bool resd = D.res && B->ffn == 'E';
        if (resd) {
            gemv(D.G, D.sc, d->gate);
            k_route<<<1, 512, 0, D.st>>>(D.G, d->bias, D.rdev, m->nexp, m->topk, m->rscale, m->rb_logit);
            gemv(D.lat, D.sc, d->down);
        } else if (early) {
            gemv(D.G, D.sc, d->gate);
            k_route<<<1, 512, 0, D.st>>>(D.G, d->bias, route, m->nexp, m->topk, m->rscale, m->rb_logit);
            gemv(D.lat, D.sc, d->down, EP_STORE, D.d_lat);
            CK(cudaEventRecord(D.rt_ev, D.st));
        }
        if (B->mixer == 'M') {
            gemv(D.P, D.x, d->qkvg); gemv(D.G, D.x, d->gates);
            GdpP g = {d->qconv, d->kconv, d->vconv, d->A, d->dtb, d->onorm, d->hq, d->hk, d->hv, d->st, m->gH, m->gdk, m->gdv, m->gnh, B->wq.O, B->wk.O, B->wv.O, m->eps, m->gmin};
            k_gdp<<<m->gH, 256, 0, D.st>>>(D.P, D.G, D.Y, g);
            gemv(D.U, D.Y, d->wo);
        } else {
            gemv(D.P, D.x, d->qkv);
            attn_tok(m, B, d, D.x, D.P, D.Y);
            gemv(D.U, D.Y, d->wo);
        }
        if (!B->ffn) continue;
        res(1, B->wr_att, B->rt_att, B->rd_ffn, d->ffn_norm, D.x, nullptr, nullptr, nullptr);
        if (B->ffn == '-') { gemv(D.P, D.x, d->w1, EP_RELU2C); gemv(D.U, D.P, d->w2); continue; }
        if (resd) {
            gemv(D.P, D.x, d->sw1, EP_RELU2C); gemv(D.U, D.P, d->sw2);
            ResX rx = {D.stab + (size_t)bi * m->nexp, D.slots, D.slot_bytes, (size_t)m->einter * (m->lat / 2), 0, 0};
            rx.w2o = rx.s1o + (size_t)m->einter * (m->lat / 32); rx.s2o = rx.w2o + (size_t)m->lat * (m->einter / 2);
            if (D.graw) ex_raw(m, bi, gg_res(m, bi, D.rdev), D.lat, D.H, D.O, m->topk);
            else {
                k_ex1q_r<<<dim3((m->einter + 7) / 8, m->topk), 256, (size_t)m->lat + (size_t)m->lat / 32 * 8, D.st>>>(D.lat, D.H, D.rdev, rx, m->lat, m->einter, m->clamp);
                k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(D.H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
                k_ex2p_r<<<dim3((m->lat + 7) / 8, m->topk), 256, 0, D.st>>>(D.hq, D.hqs, D.O, D.rdev, rx, m->lat, m->einter);
            }
            k_ex_tail_r<<<1, 768, 0, D.st>>>(D.O, D.rdev, d->renorm, D.lat2, m->lat, m->topk, m->eps);
            gemv(D.U, D.lat2, d->up, EP_ADD);
            D.hits += m->topk;
            continue;
        }
        if (!early) {
            gemv(D.G, D.sc, d->gate);
            k_route<<<1, 512, 0, D.st>>>(D.G, d->bias, route, m->nexp, m->topk, m->rscale, m->rb_logit);
        }
        gemv(D.P, D.x, d->sw1, EP_RELU2C); gemv(D.U, D.P, d->sw2);   /* the shared expert while the host waits for the picks */
        if (!early) {
            gemv(D.lat, D.sc, d->down, EP_STORE, D.q8 == 2 ? D.d_lat : nullptr);
            if (D.q8 != 2) CK(cudaMemcpyAsync(D.h_lat, D.lat, (size_t)m->lat * 4, cudaMemcpyDeviceToHost, D.st));
            CK(cudaStreamSynchronize(D.st));
        } else CK(cudaEventSynchronize(D.rt_ev));   /* the picks and the latent; the mixer and the shared expert still run */
        int ids[KMAX]; TailW tw; for (int k = 0; k < m->topk; k++) { ids[k] = ((volatile int *)D.route)[k]; tw.w[k] = ((volatile float *)D.route)[KMAX + k]; }
        ExP p; int on_cpu[KMAX], ncpu = 0;
        for (int k = 0; k < m->topk; k++) D.use[(size_t)bi * m->nexp + ids[k]]++;
        int nhit = 0, dmiss[KMAX], dslot[KMAX], dnm = 0;
        const bool hf = D.hit_first && D.q8 == 2;
        const int ng = hf ? experts_in(m, bi, ids, p, on_cpu, &ncpu, tw.w, &nhit, dmiss, dslot, &dnm) : experts_in(m, bi, ids, p, on_cpu, &ncpu, tw.w);
        if (hf && ng) {   /* the hits run while the misses are staged and uploaded on the copy stream, then the misses */
            auto run = [&](int g0, int g1) {
                if (g1 <= g0) return;
                ExP q = p; for (int g = g0; g < g1; g++) { q.w1[g - g0] = p.w1[g]; q.s1[g - g0] = p.s1[g]; q.w2[g - g0] = p.w2[g]; q.s2[g - g0] = p.s2[g]; q.k[g - g0] = p.k[g]; }
                if (D.graw) { ex_raw(m, bi, gg_ptr(q, g1 - g0), D.lat, D.H, D.O, g1 - g0); return; }
                k_ex1q<<<dim3((m->einter + 7) / 8, g1 - g0), 256, (size_t)m->lat + (size_t)m->lat / 32 * 8, D.st>>>(D.lat, D.H, q, m->lat, m->einter, m->clamp);
                k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(D.H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
                k_ex2p<<<dim3((m->lat + 7) / 8, g1 - g0), 256, 0, D.st>>>(D.hq, D.hqs, D.hqsum, D.O, q, m->lat, m->einter);
            };
            run(0, nhit);
            if (dnm) {
                /* early: the card may still run the previous block's experts, whose slots this step may take */
                if (early) CK(cudaStreamWaitEvent(D.cp, D.moe_ev, 0));
                stage_misses(m, bi, ids, dmiss, dslot, dnm, D.cp);
                CK(cudaEventRecord(D.cp_ev, D.cp)); CK(cudaStreamWaitEvent(D.st, D.cp_ev, 0));
                run(nhit, ng);
            }
        } else if (ng) {
            if (D.graw) ex_raw(m, bi, gg_ptr(p, ng), D.lat, D.H, D.O, ng);
            else if (D.q8) {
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
            const Expert *xs[KMAX]; for (int i = 0; i < ncpu; i++) xs[i] = &B->ex[ids[on_cpu[i]]];
            nc_cpu_experts(m, xs, ncpu, D.h_lat, D.h_O);
            for (int i = 0; i < ncpu; i++) CK(cudaMemcpyAsync(D.O + (size_t)on_cpu[i] * m->lat, D.h_O + (size_t)i * m->lat, (size_t)m->lat * 4, cudaMemcpyHostToDevice, D.st));
        }
        nc_promote(m, bi, ids, on_cpu, ncpu);
        k_ex_tail<<<1, 768, 0, D.st>>>(D.O, tw, d->renorm, D.lat2, m->lat, m->topk, m->eps);
        gemv(D.U, D.lat2, d->up, EP_ADD);
        CK(cudaEventRecord(D.moe_ev, D.st));
    }
    Block *L = &m->b[m->nb - 1];
    res(1, L->ffn ? L->wr_ffn : L->wr_att, L->ffn ? L->rt_ffn : L->rt_att, m->rd_out, D.norm, D.x, nullptr, nullptr, nullptr);
    if (D.scr_on && !logits && K <= KMAX) {
        const int T = std::min(KMAX, K + 7), nblk = (D.out.O + 1023) / 1024;
        gemv(D.slog, D.x, D.scr);
        k_topk_part<<<nblk, 256, 0, D.st>>>(D.slog, D.out.O, T, 1024, D.ccv, D.cci);
        k_rescore_i8<<<(nblk * T + 7) / 8, 256, 0, D.st>>>(D.x, (const int8_t *)D.out.q, D.out.s, D.out.I, D.cci, D.ccv, nblk * T);
        k_topk_join<<<1, 1024, 0, D.st>>>(D.ccv, D.cci, nblk * T, K, D.d_ti, D.d_tv);
        if (D.scr_check) {   /* the whole product as well: the same picks and values? */
            static int *ci2 = nullptr; static float *cv2 = nullptr; if (!ci2) { ci2 = (int *)dmalloc(KMAX * 4); cv2 = dzero(KMAX); }
            gemv(D.logits, D.x, D.out);
            k_topk<<<1, 1024, 0, D.st>>>(D.logits, D.out.O, K, ci2, cv2);
            int a[KMAX], b[KMAX]; float va[KMAX], vb[KMAX];
            CK(cudaMemcpyAsync(b, ci2, K * 4, cudaMemcpyDeviceToHost, D.st)); CK(cudaMemcpyAsync(vb, cv2, K * 4, cudaMemcpyDeviceToHost, D.st));
            CK(cudaStreamSynchronize(D.st));
            for (int k = 0; k < K; k++) { a[k] = ((volatile int *)D.h_ti)[k]; va[k] = ((volatile float *)D.h_tv)[k]; }
            bool same = true; for (int k = 0; k < K; k++) same &= a[k] == b[k] && memcmp(&va[k], &vb[k], 4) == 0;
            D.scr_n++; if (!same) D.scr_bad++;
        }
    } else {
        gemv(D.logits, D.x, D.out);
        k_topk<<<1, 1024, 0, D.st>>>(D.logits, D.out.O, K, D.d_ti, D.d_tv);
    }
    if (logits) CK(cudaMemcpyAsync(logits, D.logits, (size_t)D.out.O * 4, cudaMemcpyDeviceToHost, D.st));
    CK(cudaStreamSynchronize(D.st));
    for (int k = 0; k < K; k++) { top_ids[k] = ((volatile int *)D.h_ti)[k]; top_vals[k] = ((volatile float *)D.h_tv)[k]; }
    m->pos++;
    g_hrow[0] = D.x;
}

/* ---- a verify step: T tokens (up to TMAX) in one pass, each one's top K. The 4-bit products read their rows once for
 * all of them (k_gemv_q4pT); the mixers run token after token (the GDP state and the K/V in order), the experts of
 * a token as the decode's, every token's slots claimed in the step's clock. save: the GDP state after each token
 * but the last kept, so nc_cuda_keep takes the step back to any of them ---- */
#define TMAX 6
struct TokB { float *S, *x, *sc, *U, *P, *G, *Y, *lat, *lat2, *H, *O, *h_lat, *d_lat, *h_O, *h_emb, *d_emb, *route_h, *route_d; int *h_ti, *d_ti; float *h_tv, *d_tv; };
static TokB TB[TMAX];
static int8_t *g_xqT; static float *g_xsT; static int *g_xsumT; static float *g_slogT[TMAX]; static uint8_t *g_stageT;
struct VwB { float *st, *hq, *hk, *hv; };
static VwB *g_vw;   /* [block][token] */
static int g_vw_pos0 = -1, g_vw_n = 0;
static void tb_init(NcModel *m) {
    if (g_xqT) return;
    TB[0] = {D.S, D.x, D.sc, D.U, D.P, D.G, D.Y, D.lat, D.lat2, D.H, D.O, D.h_lat, D.d_lat, D.h_O, D.h_emb, D.d_emb, D.route, nullptr, D.h_ti, D.d_ti, D.h_tv, D.d_tv};
    CK(cudaHostGetDevicePointer((void **)&TB[0].route_d, D.route, 0));
    for (int t = 1; t < TMAX; t++) {
        TokB &b = TB[t];
        b.S = dzero((size_t)NS * m->dim); b.x = dzero(m->dim); b.sc = dzero(m->dim); b.U = dzero(m->dim);
        b.P = dzero(D.maxo); b.G = dzero(1024); b.Y = dzero(D.ysz); b.lat = dzero(m->lat); b.lat2 = dzero(m->lat);
        b.H = dzero((size_t)KMAX * m->einter); b.O = dzero((size_t)KMAX * m->lat);
        CK(cudaHostAlloc((void **)&b.h_lat, (size_t)m->lat * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&b.d_lat, b.h_lat, 0));
        CK(cudaHostAlloc((void **)&b.h_O, (size_t)KMAX * m->lat * 4, 0));
        CK(cudaHostAlloc((void **)&b.h_emb, (size_t)m->dim * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&b.d_emb, b.h_emb, 0));
        CK(cudaHostAlloc((void **)&b.route_h, 2 * KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&b.route_d, b.route_h, 0));
        CK(cudaHostAlloc((void **)&b.h_ti, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&b.d_ti, b.h_ti, 0));
        CK(cudaHostAlloc((void **)&b.h_tv, KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&b.d_tv, b.h_tv, 0));
    }
    CK(cudaHostAlloc((void **)&g_stageT, (size_t)TMAX * KMAX * D.slot_bytes, 0));
    g_slogT[0] = D.slog; for (int t = 1; t < TMAX; t++) g_slogT[t] = D.scr_on ? dzero(D.out.O) : nullptr;
    const size_t mi = 16384;
    g_xqT = (int8_t *)dmalloc(TMAX * mi); g_xsT = dzero(TMAX * mi / 32); g_xsumT = (int *)dmalloc(TMAX * mi / 32 * 4);
    g_vw = (VwB *)calloc((size_t)m->nb * TMAX, sizeof(VwB));
    for (int bi = 0; bi < m->nb; bi++) {
        Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
        if (B->mixer != 'M') continue;
        for (int t = 0; t < TMAX - 1; t++) {
            VwB &v = g_vw[(size_t)bi * TMAX + t];
            v.st = dzero((size_t)m->gH * m->gdv * m->gdk); v.hq = dzero((size_t)B->wq.O * 3); v.hk = dzero((size_t)B->wk.O * 3); v.hv = dzero((size_t)B->wv.O * 3);
        }
        (void)d;
    }
}
/* y[t] (=, relu2c, +=) W x[t] for the T tokens: the 4-bit rows once, the rest a product a token */
static void gemvT(int T, float *const *y, const float *const *x, const DMat &m, int ep = EP_STORE, float *const *y2 = nullptr) {
    if (T == 1 || !(m.kind == 4 && D.q8 == 2) || m.I > 16384) { for (int t = 0; t < T; t++) gemv(y[t], x[t], m, ep, y2 ? y2[t] : nullptr); return; }
    for (int t = 0; t < T; t++) k_q8<<<(m.I / 32 + 7) / 8, 256, 0, D.st>>>(x[t], m.I, g_xqT + (size_t)t * m.I, g_xsT + t * (m.I / 32), g_xsumT + t * (m.I / 32));
    GvT g = {}; for (int t = 0; t < T; t++) { g.y[t] = y[t]; g.y2[t] = y2 ? y2[t] : nullptr; }
    const int blocks = (m.O + 7) / 8;
    if (T == 2) k_gemv_q4pT<2><<<blocks, 256, 0, D.st>>>(g, g_xqT, g_xsT, g_xsumT, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (T == 3) k_gemv_q4pT<3><<<blocks, 256, 0, D.st>>>(g, g_xqT, g_xsT, g_xsumT, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (T == 4) k_gemv_q4pT<4><<<blocks, 256, 0, D.st>>>(g, g_xqT, g_xsT, g_xsumT, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else if (T == 5) k_gemv_q4pT<5><<<blocks, 256, 0, D.st>>>(g, g_xqT, g_xsT, g_xsumT, m.q, m.s, m.O, m.I, ep, g_m->clamp);
    else k_gemv_q4pT<6><<<blocks, 256, 0, D.st>>>(g, g_xqT, g_xsT, g_xsumT, m.q, m.s, m.O, m.I, ep, g_m->clamp);
}
/* the routed experts of block bi for the T tokens of a step (their picks in TB[t].route_h, their latents in TB[t].lat):
 * leaves each token's lat2 */
static void experts_step(NcModel *m, int bi, int T) {
    Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
    if (D.res) {   /* every expert resident: the picks read on the card; the first two tokens' shared ones once */
        ResX rx = {D.stab + (size_t)bi * m->nexp, D.slots, D.slot_bytes, (size_t)m->einter * (m->lat / 2), 0, 0};
        rx.w2o = rx.s1o + (size_t)m->einter * (m->lat / 32); rx.s2o = rx.w2o + (size_t)m->lat * (m->einter / 2);
        const size_t one = (size_t)m->lat + (size_t)m->lat / 32 * 8;
        const dim3 g1((m->einter + 7) / 8, m->topk), g2((m->lat + 7) / 8, m->topk);
        const int nq = (m->topk * m->einter / 32 + 7) / 8;
        int t0 = 0;
        if (T >= 2 && D.pair) {
            k_ex1q_r<<<g1, 256, 2 * one, D.st>>>(TB[0].lat, TB[0].H, TB[0].route_d, rx, m->lat, m->einter, m->clamp, TB[1].lat, TB[1].H, TB[1].route_d, nullptr, m->topk);
            k_ex1q_r<<<g1, 256, 2 * one, D.st>>>(TB[1].lat, TB[1].H, TB[1].route_d, rx, m->lat, m->einter, m->clamp, nullptr, nullptr, nullptr, TB[0].route_d, m->topk);
            k_q8<<<nq, 256, 0, D.st>>>(TB[0].H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
            k_q8<<<nq, 256, 0, D.st>>>(TB[1].H, m->topk * m->einter, D.hq2, D.hqs2, D.hqsum2);
            k_ex2p_r<<<g2, 256, 0, D.st>>>(D.hq, D.hqs, TB[0].O, TB[0].route_d, rx, m->lat, m->einter, D.hq2, D.hqs2, TB[1].O, TB[1].route_d, nullptr, m->topk);
            k_ex2p_r<<<g2, 256, 0, D.st>>>(D.hq2, D.hqs2, TB[1].O, TB[1].route_d, rx, m->lat, m->einter, nullptr, nullptr, nullptr, nullptr, TB[0].route_d, m->topk);
            t0 = 2;
        }
        for (int t = t0; t < T; t++) {
            if (D.graw) { ex_raw(m, bi, gg_res(m, bi, TB[t].route_d), TB[t].lat, TB[t].H, TB[t].O, m->topk); continue; }
            k_ex1q_r<<<g1, 256, 2 * one, D.st>>>(TB[t].lat, TB[t].H, TB[t].route_d, rx, m->lat, m->einter, m->clamp);
            k_q8<<<nq, 256, 0, D.st>>>(TB[t].H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
            k_ex2p_r<<<g2, 256, 0, D.st>>>(D.hq, D.hqs, TB[t].O, TB[t].route_d, rx, m->lat, m->einter);
        }
        for (int t = 0; t < T; t++) k_ex_tail_r<<<1, 768, 0, D.st>>>(TB[t].O, TB[t].route_d, d->renorm, TB[t].lat2, m->lat, m->topk, m->eps);
        D.hits += (long long)T * m->topk;
        return;
    }
    /* the step's experts in phases: every token's slots (one clock), every hit on the card, every miss staged and
     * uploaded at once, the misses run, the CPU's share; a pick another token of the step uploads runs after the
     * uploads */
    struct TokE { int ids[KMAX]; TailW tw; ExP p; int on_cpu[KMAX], ncpu, nhit, dmiss[KMAX], dslot[KMAX], dnm, ng; } E[TMAX];
    std::vector<int> upl;   /* the slots this step uploads */
    for (int t = 0; t < T; t++) {
        TokE &e = E[t]; TokB &tb = TB[t];
        for (int k = 0; k < m->topk; k++) { e.ids[k] = ((volatile int *)tb.route_h)[k]; e.tw.w[k] = ((volatile float *)tb.route_h)[KMAX + k]; }
        for (int k = 0; k < m->topk; k++) D.use[(size_t)bi * m->nexp + e.ids[k]]++;
        e.ncpu = 0; e.nhit = 0; e.dnm = 0;
        D.same_step = t > 0;
        e.ng = experts_in(m, bi, e.ids, e.p, e.on_cpu, &e.ncpu, e.tw.w, &e.nhit, e.dmiss, e.dslot, &e.dnm);
        if (t > 0 && !upl.empty()) {   /* hits on a slot uploaded this step: after the hits that are not */
            ExP q = e.p; int a = 0, nc = 0; int late[KMAX], nl = 0;
            for (int g = 0; g < e.nhit; g++) {
                const int sl = e.dslot[e.p.k[g]];
                if (std::find(upl.begin(), upl.end(), sl) != upl.end()) { late[nl++] = g; continue; }
                q.w1[a] = e.p.w1[g]; q.s1[a] = e.p.s1[g]; q.w2[a] = e.p.w2[g]; q.s2[a] = e.p.s2[g]; q.k[a] = e.p.k[g]; a++;
            }
            nc = a;
            for (int i = 0; i < nl; i++) { const int g = late[i]; q.w1[a] = e.p.w1[g]; q.s1[a] = e.p.s1[g]; q.w2[a] = e.p.w2[g]; q.s2[a] = e.p.s2[g]; q.k[a] = e.p.k[g]; a++; }
            for (int g = e.nhit; g < e.ng; g++) { q.w1[a] = e.p.w1[g]; q.s1[a] = e.p.s1[g]; q.w2[a] = e.p.w2[g]; q.s2[a] = e.p.s2[g]; q.k[a] = e.p.k[g]; a++; }
            e.p = q; e.nhit = nc;
        }
        for (int i = 0; i < e.dnm; i++) upl.push_back(e.dslot[e.dmiss[i]]);
    }
    D.same_step = 0;
    auto run = [&](int t, int g0, int g1) {
        if (g1 <= g0) return;
        TokE &e = E[t]; TokB &tb = TB[t];
        ExP q = e.p; for (int g = g0; g < g1; g++) { q.w1[g - g0] = e.p.w1[g]; q.s1[g - g0] = e.p.s1[g]; q.w2[g - g0] = e.p.w2[g]; q.s2[g - g0] = e.p.s2[g]; q.k[g - g0] = e.p.k[g]; }
        if (D.graw) { ex_raw(m, bi, gg_ptr(q, g1 - g0), tb.lat, tb.H, tb.O, g1 - g0); return; }
        k_ex1q<<<dim3((m->einter + 7) / 8, g1 - g0), 256, (size_t)m->lat + (size_t)m->lat / 32 * 8, D.st>>>(tb.lat, tb.H, q, m->lat, m->einter, m->clamp);
        k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(tb.H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
        k_ex2p<<<dim3((m->lat + 7) / 8, g1 - g0), 256, 0, D.st>>>(D.hq, D.hqs, D.hqsum, tb.O, q, m->lat, m->einter);
    };
    if (T >= 2 && D.pair && E[0].nhit && E[1].nhit) {   /* the hits both first tokens picked: read once (k_ex1q_pair) */
        TokE &a = E[0], &b = E[1];
        ExK2 k2; ExP pb = b.p; int nb2 = 0;
        for (int g = 0; g < a.nhit; g++) k2.k[g] = -1;
        for (int g = 0; g < b.nhit; g++) {
            int at = -1; for (int h = 0; h < a.nhit; h++) if (a.p.w1[h] == b.p.w1[g]) { at = h; break; }
            if (at >= 0) { k2.k[at] = b.p.k[g]; continue; }
            pb.w1[nb2] = b.p.w1[g]; pb.s1[nb2] = b.p.s1[g]; pb.w2[nb2] = b.p.w2[g]; pb.s2[nb2] = b.p.s2[g]; pb.k[nb2] = b.p.k[g]; nb2++;
        }
        const size_t one = (size_t)m->lat + (size_t)m->lat / 32 * 8;
        k_ex1q_pair<<<dim3((m->einter + 7) / 8, a.nhit), 256, 2 * one, D.st>>>(TB[0].lat, TB[1].lat, TB[0].H, TB[1].H, a.p, k2, m->lat, m->einter, m->clamp);
        if (nb2) k_ex1q<<<dim3((m->einter + 7) / 8, nb2), 256, one, D.st>>>(TB[1].lat, TB[1].H, pb, m->lat, m->einter, m->clamp);
        k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(TB[0].H, m->topk * m->einter, D.hq, D.hqs, D.hqsum);
        k_q8<<<(m->topk * m->einter / 32 + 7) / 8, 256, 0, D.st>>>(TB[1].H, m->topk * m->einter, D.hq2, D.hqs2, D.hqsum2);
        k_ex2p_pair<<<dim3((m->lat + 7) / 8, a.nhit), 256, 0, D.st>>>(D.hq, D.hqs, D.hq2, D.hqs2, TB[0].O, TB[1].O, a.p, k2, m->lat, m->einter);
        if (nb2) k_ex2p<<<dim3((m->lat + 7) / 8, nb2), 256, 0, D.st>>>(D.hq2, D.hqs2, D.hqsum2, TB[1].O, pb, m->lat, m->einter);
        for (int t = 2; t < T; t++) run(t, 0, E[t].nhit);
    } else
    for (int t = 0; t < T; t++) run(t, 0, E[t].nhit);
    if (!upl.empty()) {
        CK(cudaStreamWaitEvent(D.cp, D.moe_ev, 0));
        uint8_t *keep_stage = D.stage;
        for (int t = 0; t < T; t++) {
            if (!E[t].dnm) continue;
            D.stage = g_stageT + (size_t)t * KMAX * D.slot_bytes;
            stage_misses(m, bi, E[t].ids, E[t].dmiss, E[t].dslot, E[t].dnm, D.cp);
        }
        D.stage = keep_stage;
        CK(cudaEventRecord(D.cp_ev, D.cp)); CK(cudaStreamWaitEvent(D.st, D.cp_ev, 0));
    }
    for (int t = 0; t < T; t++) run(t, E[t].nhit, E[t].ng);
    for (int t = 0; t < T; t++) {
        TokE &e = E[t]; TokB &tb = TB[t];
        if (e.ncpu) {
            const Expert *xs[KMAX]; for (int i = 0; i < e.ncpu; i++) xs[i] = &B->ex[e.ids[e.on_cpu[i]]];
            nc_cpu_experts(m, xs, e.ncpu, tb.h_lat, tb.h_O);
            for (int i = 0; i < e.ncpu; i++) CK(cudaMemcpyAsync(tb.O + (size_t)e.on_cpu[i] * m->lat, tb.h_O + (size_t)i * m->lat, (size_t)m->lat * 4, cudaMemcpyHostToDevice, D.st));
        }
        k_ex_tail<<<1, 768, 0, D.st>>>(tb.O, e.tw, d->renorm, tb.lat2, m->lat, m->topk, m->eps);
    }
}
extern "C" void nc_cuda_forward_t(NcModel *m, const int *toks, int T, int K, int *top_ids, float *top_vals, int save) {
    if (T < 1) return;
    if (T > TMAX) T = TMAX;
    tb_init(m);
    const int Dm = m->dim, pos0 = m->pos;
    float *xv[TMAX], *scv[TMAX], *Uv[TMAX], *Pv[TMAX], *Gv[TMAX], *Yv[TMAX], *latv[TMAX], *lat2v[TMAX], *dlatv[TMAX];
    for (int t = 0; t < T; t++) { TokB &b = TB[t]; xv[t] = b.x; scv[t] = b.sc; Uv[t] = b.U; Pv[t] = b.P; Gv[t] = b.G; Yv[t] = b.Y; latv[t] = b.lat; lat2v[t] = b.lat2; dlatv[t] = b.d_lat; }
    for (int t = 0; t < T; t++) {
        nc_embed_row(m, toks[t], pos0 + t, TB[t].h_emb);
        k_embed<<<12, 256, 0, D.st>>>(TB[t].S, TB[t].d_emb, Dm);
    }
    auto res = [&](int t, int write, const float *wr, const float *rt, const float *f1, const float *n1, float *o1, const float *f2, const float *n2, float *o2) {
        ResP p = {}; p.eps = m->eps; p.write = write; p.two = f2 != nullptr;
        for (int s = 0; s < NS; s++) { p.wr[s] = write ? wr[s] : 0.f; p.rt[s] = write ? rt[s] : 0.f; p.f1[s] = f1[s]; p.f2[s] = f2 ? f2[s] : 0.f; }
        p.n1 = n1; p.o1 = o1; p.n2 = n2; p.o2 = o2;
        k_res<<<1, 1024, 0, D.st>>>(TB[t].S, TB[t].U, p, Dm);
    };
    D.same_step = 0;
    for (int bi = 0; bi < m->nb; bi++) {
        Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
        const float *pw = nullptr, *pr = nullptr;
        if (bi) { Block *P = &m->b[bi - 1]; if (P->ffn) { pw = P->wr_ffn; pr = P->rt_ffn; } else { pw = P->wr_att; pr = P->rt_att; } }
        for (int t = 0; t < T; t++) res(t, bi > 0, pw, pr, B->rd_att, d->att_norm, TB[t].x, B->ffn == 'E' ? B->rd_sc : nullptr, d->sc_norm, TB[t].sc);
        const bool moe = B->ffn == 'E';
        if (moe) {   /* every token's picks and latent first (the decode's early routing) */
            for (int t = 0; t < T; t++) { gemv(TB[t].G, TB[t].sc, d->gate); k_route<<<1, 512, 0, D.st>>>(TB[t].G, d->bias, TB[t].route_d, m->nexp, m->topk, m->rscale, m->rb_logit); }
            gemvT(T, latv, scv, d->down, EP_STORE, dlatv);
            CK(cudaEventRecord(D.rt_ev, D.st));
        }
        if (B->mixer == 'M') {
            gemvT(T, Pv, xv, d->qkvg);
            for (int t = 0; t < T; t++) gemv(TB[t].G, TB[t].x, d->gates);
            GdpP g = {d->qconv, d->kconv, d->vconv, d->A, d->dtb, d->onorm, d->hq, d->hk, d->hv, d->st, m->gH, m->gdk, m->gdv, m->gnh, B->wq.O, B->wk.O, B->wv.O, m->eps, m->gmin};
            for (int t = 0; t < T; t++) {
                k_gdp<<<m->gH, 256, 0, D.st>>>(TB[t].P, TB[t].G, TB[t].Y, g);
                if (save && t < T - 1) {
                    VwB &v = g_vw[(size_t)bi * TMAX + t];
                    CK(cudaMemcpyAsync(v.st, d->st, (size_t)m->gH * m->gdv * m->gdk * 4, cudaMemcpyDeviceToDevice, D.st));
                    CK(cudaMemcpyAsync(v.hq, d->hq, (size_t)B->wq.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
                    CK(cudaMemcpyAsync(v.hk, d->hk, (size_t)B->wk.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
                    CK(cudaMemcpyAsync(v.hv, d->hv, (size_t)B->wv.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
                }
            }
            gemvT(T, Uv, Yv, d->wo);
        } else {
            gemvT(T, Pv, xv, d->qkv);
            for (int t = 0; t < T; t++) { m->pos = pos0 + t; attn_tok(m, B, d, TB[t].x, TB[t].P, TB[t].Y); }
            m->pos = pos0;
            gemvT(T, Uv, Yv, d->wo);
        }
        if (!B->ffn) continue;
        for (int t = 0; t < T; t++) res(t, 1, B->wr_att, B->rt_att, B->rd_ffn, d->ffn_norm, TB[t].x, nullptr, nullptr, nullptr);
        if (B->ffn == '-') { gemvT(T, Pv, xv, d->w1, EP_RELU2C); gemvT(T, Uv, Pv, d->w2); continue; }
        gemvT(T, Pv, xv, d->sw1, EP_RELU2C); gemvT(T, Uv, Pv, d->sw2);   /* the shared expert while the host waits for the picks */
        if (!D.res) CK(cudaEventSynchronize(D.rt_ev));
        experts_step(m, bi, T);
        gemvT(T, Uv, lat2v, d->up, EP_ADD);
        CK(cudaEventRecord(D.moe_ev, D.st));
    }
    Block *L = &m->b[m->nb - 1];
    for (int t = 0; t < T; t++) res(t, 1, L->ffn ? L->wr_ffn : L->wr_att, L->ffn ? L->rt_ffn : L->rt_att, m->rd_out, D.norm, TB[t].x, nullptr, nullptr, nullptr);
    if (D.scr_on && K <= KMAX) gemvT(T, g_slogT, xv, D.scr);   /* the screen read once for the step's tokens */
    for (int t = 0; t < T; t++) {
        TokB &tb = TB[t];
        if (D.scr_on && K <= KMAX) {
            const int TT = std::min(KMAX, K + 7), nblk = (D.out.O + 1023) / 1024;
            k_topk_part<<<nblk, 256, 0, D.st>>>(g_slogT[t], D.out.O, TT, 1024, D.ccv, D.cci);
            k_rescore_i8<<<(nblk * TT + 7) / 8, 256, 0, D.st>>>(tb.x, (const int8_t *)D.out.q, D.out.s, D.out.I, D.cci, D.ccv, nblk * TT);
            k_topk_join<<<1, 1024, 0, D.st>>>(D.ccv, D.cci, nblk * TT, K, tb.d_ti, tb.d_tv);
        } else {
            gemv(D.logits, tb.x, D.out);
            k_topk<<<1, 1024, 0, D.st>>>(D.logits, D.out.O, K, tb.d_ti, tb.d_tv);
        }
    }
    CK(cudaStreamSynchronize(D.st));
    for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) { top_ids[t * K + k] = ((volatile int *)TB[t].h_ti)[k]; top_vals[t * K + k] = ((volatile float *)TB[t].h_tv)[k]; }
    m->pos = pos0 + T;
    for (int t = 0; t < T; t++) g_hrow[t] = TB[t].x;
    g_vw_pos0 = save ? pos0 : -1; g_vw_n = save ? T : 0;
}
/* the MTP head (vLLM's nemotron_shortcut mtp.py): for T positions pos0.. with the target's final states (g_hrow, the
 * last step's) and the tokens that follow them, x = mtp_linear([norm_e(emb(tok)); norm_h(h)]), one block (attention
 * with its own K/V and indexer, the shortcut MoE: routed on norm(x), shared on the post-attention norm) on a plain
 * residual, mtp_norm, the shared head: the last position's argmax (the next draft). Its K/V written at pos0.. */
struct MtpB { float *e3, *h3, *cat, *y, *x, *sc; };
static MtpB MB[TMAX];
extern "C" int nc_cuda_mtp(NcModel *m, const int *toks, int T, int pos0) {
    if (!D.mtp || T < 1) return -1;
    if (T > TMAX) T = TMAX;
    tb_init(m);
    const int Dm = m->dim, bi = m->nb;
    Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
    if (!MB[0].e3) for (int t = 0; t < TMAX; t++) { MB[t].e3 = dzero((size_t)3 * Dm); MB[t].h3 = dzero((size_t)3 * Dm); MB[t].cat = dzero((size_t)2 * Dm); MB[t].y = dzero((size_t)3 * Dm); MB[t].x = dzero(Dm); MB[t].sc = dzero(Dm); }
    auto nrm = [&](const float *src3, const float *w, float *o, const float *w2 = nullptr, float *o2 = nullptr) {   /* o = norm(src) w (k_res reading stream 0) */
        ResP p = {}; p.eps = m->eps; p.write = 0; p.two = w2 != nullptr; p.f1[0] = 1.f; p.f2[0] = 1.f;
        p.n1 = w; p.o1 = o; p.n2 = w2; p.o2 = o2;
        k_res<<<1, 1024, 0, D.st>>>((float *)src3, nullptr, p, Dm);
    };
    float *catv[TMAX], *yv[TMAX], *xv[TMAX], *scv[TMAX], *Pv[TMAX], *Yv[TMAX], *latv[TMAX], *lat2v[TMAX], *dlatv[TMAX];
    for (int t = 0; t < T; t++) { catv[t] = MB[t].cat; yv[t] = MB[t].y; xv[t] = MB[t].x; scv[t] = MB[t].sc; Pv[t] = TB[t].P; Yv[t] = TB[t].Y; latv[t] = TB[t].lat; lat2v[t] = TB[t].lat2; dlatv[t] = TB[t].d_lat; }
    for (int t = 0; t < T; t++) {
        for (int dd = 0; dd < Dm; dd++) { union { uint32_t u; float f; } bb; bb.u = (uint32_t)m->emb[(size_t)toks[t] * Dm + dd] << 16; TB[t].h_emb[dd] = bb.f; }
        CK(cudaMemcpyAsync(MB[t].e3, TB[t].d_emb, (size_t)Dm * 4, cudaMemcpyDeviceToDevice, D.st));
        CK(cudaMemcpyAsync(MB[t].h3, g_hrow[t], (size_t)Dm * 4, cudaMemcpyDeviceToDevice, D.st));
        nrm(MB[t].e3, D.mne, MB[t].cat); nrm(MB[t].h3, D.mnh, MB[t].cat + Dm);
    }
    gemvT(T, yv, catv, D.mlin);
    for (int t = 0; t < T; t++) nrm(MB[t].y, d->att_norm, MB[t].x, d->sc_norm, MB[t].sc);
    for (int t = 0; t < T; t++) { gemv(TB[t].G, MB[t].sc, d->gate); k_route<<<1, 512, 0, D.st>>>(TB[t].G, d->bias, TB[t].route_d, m->nexp, m->topk, m->rscale, m->rb_logit); }
    gemvT(T, latv, scv, d->down, EP_STORE, dlatv);
    CK(cudaEventRecord(D.rt_ev, D.st));
    gemvT(T, Pv, xv, d->qkv);
    const int keep = m->pos;
    for (int t = 0; t < T; t++) { m->pos = pos0 + t; attn_tok(m, B, d, MB[t].x, TB[t].P, TB[t].Y); }
    m->pos = keep;
    gemvT(T, yv, Yv, d->wo, EP_ADD);
    for (int t = 0; t < T; t++) nrm(MB[t].y, d->ffn_norm, MB[t].x);
    gemvT(T, Pv, xv, d->sw1, EP_RELU2C); gemvT(T, yv, Pv, d->sw2, EP_ADD);
    if (!D.res) CK(cudaEventSynchronize(D.rt_ev));
    experts_step(m, bi, T);
    gemvT(T, yv, lat2v, d->up, EP_ADD);
    CK(cudaEventRecord(D.moe_ev, D.st));
    float *h = MB[T - 1].x;
    nrm(MB[T - 1].y, D.mn, h);
    TokB &tb = TB[0];
    if (D.scr_on) {
        const int TT = 8, nblk = (D.out.O + 1023) / 1024;
        gemv(D.slog, h, D.scr);
        k_topk_part<<<nblk, 256, 0, D.st>>>(D.slog, D.out.O, TT, 1024, D.ccv, D.cci);
        k_rescore_i8<<<(nblk * TT + 7) / 8, 256, 0, D.st>>>(h, (const int8_t *)D.out.q, D.out.s, D.out.I, D.cci, D.ccv, nblk * TT);
        k_topk_join<<<1, 1024, 0, D.st>>>(D.ccv, D.cci, nblk * TT, 1, tb.d_ti, tb.d_tv);
    } else {
        gemv(D.logits, h, D.out);
        k_topk<<<1, 1024, 0, D.st>>>(D.logits, D.out.O, 1, tb.d_ti, tb.d_tv);
    }
    CK(cudaStreamSynchronize(D.st));
    return ((volatile int *)tb.h_ti)[0];
}

/* after a verify step: keep its first n tokens (1..T); the GDP states back to the n-th's, the position after it (the
 * K/V past it are written over by the next tokens) */
/* the recurrent state (the GDP layers' states and conv histories; the K/V caches are by position): op 0 to zero
 * (a new conversation), 1 kept aside (a checkpoint: the server's turn that may be re-sent), 2 back from it */
extern "C" void nc_cuda_state(NcModel *m, int op) {
    static float **keep = nullptr;
    CK(cudaStreamSynchronize(D.st));
    if (op == 1 && !keep) keep = (float **)calloc((size_t)m->nb * 4, sizeof(float *));
    for (int i = 0; i < m->nb; i++) {
        Block *B = &m->b[i]; DBlock *d = &D.b[i];
        if (B->mixer != 'M') continue;
        float *a[4] = {d->st, d->hq, d->hk, d->hv};
        const size_t n[4] = {(size_t)m->gH * m->gdv * m->gdk, (size_t)B->wq.O * 3, (size_t)B->wk.O * 3, (size_t)B->wv.O * 3};
        for (int j = 0; j < 4; j++) {   /* on the engine's stream: the null stream's work is not ordered with a non-blocking stream's */
            if (op == 0) CK(cudaMemsetAsync(a[j], 0, n[j] * 4, D.st));
            else if (op == 1) { float *&k = keep[(size_t)i * 4 + j]; if (!k) k = (float *)dmalloc(n[j] * 4); CK(cudaMemcpyAsync(k, a[j], n[j] * 4, cudaMemcpyDeviceToDevice, D.st)); }
            else if (keep) CK(cudaMemcpyAsync(a[j], keep[(size_t)i * 4 + j], n[j] * 4, cudaMemcpyDeviceToDevice, D.st));
        }
    }
    CK(cudaStreamSynchronize(D.st));
    g_vw_n = 0;
}

extern "C" int nc_cuda_cache(NcModel *m, int bi, NcCache out[4]) {
    const Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
    CK(cudaStreamSynchronize(D.st));
    if (B->mixer == 'M') {
        out[0] = {d->st, (size_t)m->gH * m->gdv * m->gdk * 4}; out[1] = {d->hq, (size_t)B->wq.O * 3 * 4};
        out[2] = {d->hk, (size_t)B->wk.O * 3 * 4}; out[3] = {d->hv, (size_t)B->wv.O * 3 * 4};
        return 4;
    }
    const size_t e = D.kv16 ? 2 : 4;
    out[0] = {d->kc, B->wk.O * e}; out[1] = {d->vc, B->wv.O * e};
    if (!d->ik8) return 2;
    out[2] = {d->ik8, 128}; out[3] = {d->iks, 4};
    return 4;
}
extern "C" void nc_cuda_cache_copy(void *host, void *cache, size_t n, int out) {   /* on the engine's stream, as nc_cuda_state */
    if (out) CK(cudaMemcpyAsync(host, cache, n, cudaMemcpyDeviceToHost, D.st));
    else CK(cudaMemcpyAsync(cache, host, n, cudaMemcpyHostToDevice, D.st));
    CK(cudaStreamSynchronize(D.st));
}

extern "C" void nc_cuda_keep(NcModel *m, int n) {
    if (g_vw_pos0 < 0 || n < 1 || n > g_vw_n) return;
    if (n < g_vw_n)
        for (int bi = 0; bi < m->nb; bi++) {
            Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
            if (B->mixer != 'M') continue;
            VwB &v = g_vw[(size_t)bi * TMAX + n - 1];
            CK(cudaMemcpyAsync(d->st, v.st, (size_t)m->gH * m->gdv * m->gdk * 4, cudaMemcpyDeviceToDevice, D.st));
            CK(cudaMemcpyAsync(d->hq, v.hq, (size_t)B->wq.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
            CK(cudaMemcpyAsync(d->hk, v.hk, (size_t)B->wk.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
            CK(cudaMemcpyAsync(d->hv, v.hv, (size_t)B->wv.O * 3 * 4, cudaMemcpyDeviceToDevice, D.st));
        }
    m->pos = g_vw_pos0 + n;
    g_vw_pos0 = -1; g_vw_n = 0;
}

/* ---- the prompt in chunks of rows: every product a tiled GEMM on int8 rows, the GDP
 * recurrence a kernel a head over the chunk, the experts grouped by expert, the missing ones through a ring of their
 * own that leaves the decode cache as it is, the workspace borrowed from the tail of the slot pool while it runs ---- */

/* rows of x as int8 a block of 32, the even columns then the odd ones (the nibbles' order): the tiles read words */
__global__ void k_q8p(const float *x, int n32, int8_t *xq, float *xs, int *xsum) {
    const int lane = threadIdx.x & 31, b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= n32) return;
    const float v = x[(size_t)b * 32 + lane];
    const float am = wmax(fabsf(v)), sc = am / 127.f;
    const int q = sc > 0.f ? __float2int_rn(v / sc) : 0;
    xq[(size_t)b * 32 + ((lane & 1) ? 16 + (lane >> 1) : (lane >> 1))] = (int8_t)q;
    const float sq = wsum((float)q);
    if (!lane) { xs[b] = sc; xsum[b] = (int)sq; }
}
struct GemmP {
    const int8_t *xq; const float *xs; const int *xsum; const int *xrow;   /* xrow: a row's source row (null: itself) */
    float *y; const int *yrow; int I, O, nrows, ep; float c;             /* yrow: a row's output row (null: itself) */
    int rbase;                                                           /* rows without a map: row - rbase */
    const uint8_t *w; const float *s;                                    /* int4g64 */
    const int4 *items; const uint8_t *const *gw; const uint8_t *const *gs; /* MXFP4 groups: item {group, row0, rows} */
    const int *ib;                                                       /* (k_pf_plan) the batch's items [ib[0], ib[1]) */
    int fast;                                                            /* (NC_GG_FAST) k_tgemm_gg's grid types through bdq_unit */
    int8_t *yq; float *ys; int *ysum;                                    /* (k_tgemm_iq, EP_RELU2C) the output as k_q8 makes it, no y */
};
/* TM rows x 64 outputs a block, 64 inputs a step; a thread TM/16 rows x 4 outputs */
template <int TM, bool MX>
__global__ void __launch_bounds__(256) k_tgemm(GemmP p) {
    __shared__ __align__(16) int xsm[TM][16];
    __shared__ __align__(16) int wsm[64][20];   /* an output's 64 weights as int8: a block's even then odd columns (x's order), padded */
    __shared__ float wsc[64][2], xss[TM][2]; __shared__ int xsu[TM][2];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, o0 = blockIdx.x * 64;
    int r0, nr; const uint8_t *W; const uint8_t *Sb = nullptr; const float *Sf = nullptr;
    if (MX) { const int4 it = p.items[blockIdx.y]; r0 = it.y; nr = it.z; W = p.gw[it.x]; Sb = p.gs[it.x]; }
    else { r0 = blockIdx.y * TM; nr = min(TM, p.nrows - r0); W = p.w; Sf = p.s; }
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    constexpr int RT = TM / 16;
    float acc[RT][4];
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    const int I = p.I;
    for (int kk = 0; kk < I / 64; kk++) {
        if (tid < 128) {   /* the nibbles to int8 once a tile, not once a row */
            const int ol = tid >> 1, h = tid & 1, o = o0 + ol;
            const uint4 v = o < p.O ? __ldg(reinterpret_cast<const uint4 *>(W + (size_t)o * (I / 2) + kk * 32 + h * 16)) : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
            int lo[4], hi[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (MX) { lo[k] = lut4(ww[k] & 0x0F0F0F0Fu, t); hi[k] = lut4((ww[k] >> 4) & 0x0F0F0F0Fu, t); }
                else { lo[k] = (int)(ww[k] & 0x0F0F0F0Fu); hi[k] = (int)((ww[k] >> 4) & 0x0F0F0F0Fu); }
            }
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8]) = make_int4(lo[0], lo[1], lo[2], lo[3]);
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8 + 4]) = make_int4(hi[0], hi[1], hi[2], hi[3]);
        } else {
            const int ol = (tid - 128) >> 1, h = tid & 1, o = o0 + ol;
            float v = 0.f;
            if (o < p.O) v = MX ? 0.5f * __uint_as_float((unsigned)Sb[(size_t)o * (I / 32) + 2 * kk + h] << 23) : __ldg(Sf + (size_t)o * (I / 64) + kk);
            wsc[ol][h] = v;
        }
        for (int i = tid; i < TM * 4; i += 256) {
            const int rr = i >> 2, part = i & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; v = __ldg(reinterpret_cast<const int4 *>(p.xq + (size_t)src * I + kk * 64 + part * 16)); }
            *reinterpret_cast<int4 *>(&xsm[rr][part * 4]) = v;
        }
        for (int i = tid; i < TM * 2; i += 256) {
            const int rr = i >> 1, h = i & 1;
            float sv = 0.f; int su = 0;
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; sv = p.xs[(size_t)src * (I / 32) + 2 * kk + h]; su = p.xsum[(size_t)src * (I / 32) + 2 * kk + h]; }
            xss[rr][h] = sv; xsu[rr][h] = su;
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; b++) {

#pragma unroll
            for (int i = 0; i < RT; i++) {
                const int rr = ty + 16 * i;
                const int4 xe = *reinterpret_cast<const int4 *>(&xsm[rr][b * 8]), xo = *reinterpret_cast<const int4 *>(&xsm[rr][b * 8 + 4]);
                const int xa[4] = {xe.x, xe.y, xe.z, xe.w}, xb[4] = {xo.x, xo.y, xo.z, xo.w};
                const float xsv = xss[rr][b]; const int xsm8 = 8 * xsu[rr][b];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int4 we = *reinterpret_cast<const int4 *>(&wsm[tx + 16 * j][b * 8]), wo = *reinterpret_cast<const int4 *>(&wsm[tx + 16 * j][b * 8 + 4]);
                    int d = __dp4a(we.x, xa[0], 0); d = __dp4a(we.y, xa[1], d); d = __dp4a(we.z, xa[2], d); d = __dp4a(we.w, xa[3], d);
                    d = __dp4a(wo.x, xb[0], d); d = __dp4a(wo.y, xb[1], d); d = __dp4a(wo.z, xb[2], d); d = __dp4a(wo.w, xb[3], d);
                    if (!MX) d -= xsm8;
                    acc[i][j] += (float)d * xsv * wsc[tx + 16 * j][b];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RT; i++) {
        const int rr = ty + 16 * i;
        if (rr >= nr) continue;
        const int orow = p.yrow ? p.yrow[r0 + rr] : r0 + rr - p.rbase;
#pragma unroll
        for (int j = 0; j < 4; j++) { const int o = o0 + tx + 16 * j; if (o < p.O) ep_store(p.y + (size_t)orow * p.O, o, acc[i][j], p.ep, p.c); }
    }
}
/* the 4-bit products on int8 tensor cores (mma.sync m16n8k32 s8): TM rows x 128 outputs a block, 64 inputs a stage,
 * the weights' nibbles decoded once a stage into int8 in shared memory, the input rows int8 in their natural order
 * (k_q8); a 32-block's int32 sums scaled by the row's and the output's scales into f32 (the dp4a path's arithmetic) */
#define TC_RS 20   /* a 64-byte row in ints, padded: the fragments' reads without bank conflicts */
template <int TM, bool MX>
__global__ void __launch_bounds__(256) k_tgemm_tc(GemmP p) {
    constexpr int WR = TM / 32, WC = 8 / WR, NT = 128 / WC / 8;   /* warps over rows and columns; a warp's n-tiles */
    __shared__ __align__(16) int xsm[TM][TC_RS];
    __shared__ __align__(16) int wsm[128][TC_RS];
    __shared__ float wsc[128][2], xss[TM][2]; __shared__ int xsu[TM][2];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3, o0 = blockIdx.x * 128;
    const int wr = w / WC, wc = w % WC;
    int r0, nr; const uint8_t *W; const uint8_t *Sb = nullptr; const float *Sf = nullptr;
    if (MX) { const int4 it = p.items[blockIdx.y]; r0 = it.y; nr = it.z; W = p.gw[it.x]; Sb = p.gs[it.x]; }
    else { r0 = blockIdx.y * TM; nr = min(TM, p.nrows - r0); W = p.w; Sf = p.s; }
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    const int I = p.I;
    for (int kk = 0; kk < I / 64; kk++) {
        {   /* the weights: a thread an output's half stage, 32 nibbles to 32 int8 in column order */
            const int ol = tid >> 1, h = tid & 1, o = o0 + ol;
            const uint4 v = o < p.O ? __ldg(reinterpret_cast<const uint4 *>(W + (size_t)o * (I / 2) + kk * 32 + h * 16)) : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
            int q[8];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int lo, hi;
                if (MX) { lo = lut4(ww[k] & 0x0F0F0F0Fu, t); hi = lut4((ww[k] >> 4) & 0x0F0F0F0Fu, t); }
                else { lo = (int)(ww[k] & 0x0F0F0F0Fu); hi = (int)((ww[k] >> 4) & 0x0F0F0F0Fu); }
                q[2 * k] = (int)__byte_perm(lo, hi, 0x5140); q[2 * k + 1] = (int)__byte_perm(lo, hi, 0x7362);
            }
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8]) = make_int4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8 + 4]) = make_int4(q[4], q[5], q[6], q[7]);
            float sv = 0.f;
            if (o < p.O) sv = MX ? 0.5f * __uint_as_float((unsigned)Sb[(size_t)o * (I / 32) + 2 * kk + h] << 23) : __ldg(Sf + (size_t)o * (I / 64) + kk);
            wsc[ol][h] = sv;
        }
        for (int i = tid; i < TM * 4; i += 256) {
            const int rr = i >> 2, part = i & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; v = __ldg(reinterpret_cast<const int4 *>(p.xq + (size_t)src * I + kk * 64 + part * 16)); }
            *reinterpret_cast<int4 *>(&xsm[rr][part * 4]) = v;
        }
        for (int i = tid; i < TM * 2; i += 256) {
            const int rr = i >> 1, h = i & 1;
            float sv = 0.f; int su = 0;
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; sv = p.xs[(size_t)src * (I / 32) + 2 * kk + h]; su = p.xsum[(size_t)src * (I / 32) + 2 * kk + h]; }
            xss[rr][h] = sv; xsu[rr][h] = MX ? 0 : 8 * su;
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; b++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int r = wr * 32 + mt * 16 + g;
                a[mt][0] = xsm[r][b * 8 + t4]; a[mt][1] = xsm[r + 8][b * 8 + t4];
                a[mt][2] = xsm[r][b * 8 + 4 + t4]; a[mt][3] = xsm[r + 8][b * 8 + 4 + t4];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int n = wc * (NT * 8) + nt * 8 + g;
                const uint32_t b0 = wsm[n][b * 8 + t4], b1 = wsm[n][b * 8 + 4 + t4];
                const int c0 = wc * (NT * 8) + nt * 8 + 2 * t4;
                const float s0 = wsc[c0][b], s1 = wsc[c0 + 1][b];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[mt], b0, b1);
                    const int r = wr * 32 + mt * 16 + g;
                    const float x0 = xss[r][b], x1 = xss[r + 8][b]; const int u0 = xsu[r][b], u1 = xsu[r + 8][b];
                    acc[mt][nt][0] += (float)(c[0] - u0) * x0 * s0; acc[mt][nt][1] += (float)(c[1] - u0) * x0 * s1;
                    acc[mt][nt][2] += (float)(c[2] - u1) * x1 * s0; acc[mt][nt][3] += (float)(c[3] - u1) * x1 * s1;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int rr = wr * 32 + mt * 16 + g + 8 * hh;
            if (rr >= nr) continue;
            const int orow = p.yrow ? p.yrow[r0 + rr] : r0 + rr - p.rbase;
            float *yr = p.y + (size_t)orow * p.O;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int o = o0 + wc * (NT * 8) + nt * 8 + 2 * t4;
                if (o < p.O) ep_store(yr, o, acc[mt][nt][2 * hh], p.ep, p.c);
                if (o + 1 < p.O) ep_store(yr, o + 1, acc[mt][nt][2 * hh + 1], p.ep, p.c);
            }
        }
}

/* k_tgemm_tc with two stages in shared memory: the next stage's weights, rows and scales read into registers while
 * this stage's products run, decoded and stored into the other buffer after them, one barrier a stage */
template <int TM, bool MX>
__global__ void __launch_bounds__(256) k_tgemm_tc2(GemmP p) {
    constexpr int WR = TM / 32, WC = 8 / WR, NT = 128 / WC / 8;
    constexpr int XL = (TM * 4 + 255) / 256, SL = (TM * 2 + 255) / 256;
    __shared__ __align__(16) int xsm[2][TM][TC_RS];
    __shared__ __align__(16) int wsm[2][128][TC_RS];
    __shared__ float wsc[2][128][2], xss[2][TM][2]; __shared__ int xsu[2][TM][2];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3, o0 = blockIdx.x * 128;
    const int wr = w / WC, wc = w % WC;
    int r0, nr; const uint8_t *W; const uint8_t *Sb = nullptr; const float *Sf = nullptr;
    if (MX) { const int4 it = p.items[blockIdx.y]; r0 = it.y; nr = it.z; W = p.gw[it.x]; Sb = p.gs[it.x]; }
    else { r0 = blockIdx.y * TM; nr = min(TM, p.nrows - r0); W = p.w; Sf = p.s; }
    const uint32_t t[4] = {MX_T0, MX_T1, MX_T2, MX_T3};
    const int I = p.I, nk = I / 64;
    const int ol = tid >> 1, hw = tid & 1, ow = o0 + ol;
    /* a thread's share of a stage, in registers */
    uint4 rv; float rsv; int4 rx[XL]; float rxs[SL]; int rxu[SL];
    auto fetch = [&](int kk) {
        rv = ow < p.O ? __ldg(reinterpret_cast<const uint4 *>(W + (size_t)ow * (I / 2) + kk * 32 + hw * 16)) : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        rsv = 0.f;
        if (ow < p.O) rsv = MX ? 0.5f * __uint_as_float((unsigned)Sb[(size_t)ow * (I / 32) + 2 * kk + hw] << 23) : __ldg(Sf + (size_t)ow * (I / 64) + kk);
#pragma unroll
        for (int u = 0; u < XL; u++) {
            const int i = tid + u * 256, rr = i >> 2, part = i & 3;
            rx[u] = make_int4(0, 0, 0, 0);
            if (i < TM * 4 && rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; rx[u] = __ldg(reinterpret_cast<const int4 *>(p.xq + (size_t)src * I + kk * 64 + part * 16)); }
        }
#pragma unroll
        for (int u = 0; u < SL; u++) {
            const int i = tid + u * 256, rr = i >> 1, h = i & 1;
            rxs[u] = 0.f; rxu[u] = 0;
            if (i < TM * 2 && rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; rxs[u] = p.xs[(size_t)src * (I / 32) + 2 * kk + h]; rxu[u] = p.xsum[(size_t)src * (I / 32) + 2 * kk + h]; }
        }
    };
    auto store = [&](int bf) {
        const uint32_t ww[4] = {rv.x, rv.y, rv.z, rv.w};
        int q[8];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int lo, hi;
            if (MX) { lo = lut4(ww[k] & 0x0F0F0F0Fu, t); hi = lut4((ww[k] >> 4) & 0x0F0F0F0Fu, t); }
            else { lo = (int)(ww[k] & 0x0F0F0F0Fu); hi = (int)((ww[k] >> 4) & 0x0F0F0F0Fu); }
            q[2 * k] = (int)__byte_perm(lo, hi, 0x5140); q[2 * k + 1] = (int)__byte_perm(lo, hi, 0x7362);
        }
        *reinterpret_cast<int4 *>(&wsm[bf][ol][hw * 8]) = make_int4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<int4 *>(&wsm[bf][ol][hw * 8 + 4]) = make_int4(q[4], q[5], q[6], q[7]);
        wsc[bf][ol][hw] = rsv;
#pragma unroll
        for (int u = 0; u < XL; u++) { const int i = tid + u * 256; if (i < TM * 4) *reinterpret_cast<int4 *>(&xsm[bf][i >> 2][(i & 3) * 4]) = rx[u]; }
#pragma unroll
        for (int u = 0; u < SL; u++) { const int i = tid + u * 256; if (i < TM * 2) { xss[bf][i >> 1][i & 1] = rxs[u]; xsu[bf][i >> 1][i & 1] = MX ? 0 : 8 * rxu[u]; } }
    };
    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    fetch(0); store(0); __syncthreads();
    for (int kk = 0; kk < nk; kk++) {
        const int cb = kk & 1;
        if (kk + 1 < nk) fetch(kk + 1);
#pragma unroll
        for (int b = 0; b < 2; b++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int r = wr * 32 + mt * 16 + g;
                a[mt][0] = xsm[cb][r][b * 8 + t4]; a[mt][1] = xsm[cb][r + 8][b * 8 + t4];
                a[mt][2] = xsm[cb][r][b * 8 + 4 + t4]; a[mt][3] = xsm[cb][r + 8][b * 8 + 4 + t4];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int n = wc * (NT * 8) + nt * 8 + g;
                const uint32_t b0 = wsm[cb][n][b * 8 + t4], b1 = wsm[cb][n][b * 8 + 4 + t4];
                const int c0 = wc * (NT * 8) + nt * 8 + 2 * t4;
                const float s0 = wsc[cb][c0][b], s1 = wsc[cb][c0 + 1][b];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[mt], b0, b1);
                    const int r = wr * 32 + mt * 16 + g;
                    const float x0 = xss[cb][r][b], x1 = xss[cb][r + 8][b]; const int u0 = xsu[cb][r][b], u1 = xsu[cb][r + 8][b];
                    acc[mt][nt][0] += (float)(c[0] - u0) * x0 * s0; acc[mt][nt][1] += (float)(c[1] - u0) * x0 * s1;
                    acc[mt][nt][2] += (float)(c[2] - u1) * x1 * s0; acc[mt][nt][3] += (float)(c[3] - u1) * x1 * s1;
                }
            }
        }
        if (kk + 1 < nk) store(cb ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int rr = wr * 32 + mt * 16 + g + 8 * hh;
            if (rr >= nr) continue;
            const int orow = p.yrow ? p.yrow[r0 + rr] : r0 + rr - p.rbase;
            float *yr = p.y + (size_t)orow * p.O;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int o = o0 + wc * (NT * 8) + nt * 8 + 2 * t4;
                if (o < p.O) ep_store(yr, o, acc[mt][nt][2 * hh], p.ep, p.c);
                if (o + 1 < p.O) ep_store(yr, o + 1, acc[mt][nt][2 * hh + 1], p.ep, p.c);
            }
        }
}

/* the prompt's f32 products of f32 or bf16 weights (the router's logits, the GDP gates): a tiled GEMM, 64 rows x 64
 * outputs a block, 16 inputs a stage, a thread 4 x 4; the sums in f32 as the decode's gemv */
template <bool BF>
__global__ void __launch_bounds__(256) k_sgemm(float *__restrict__ y, const float *__restrict__ x, const void *__restrict__ Wv, int nrows, int O, int I) {
    __shared__ float xs[16][68], ws[16][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, r0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < I; k0 += 16) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int i = tid + u * 256, rr = i >> 4, kk = i & 15;
            xs[kk][rr] = r0 + rr < nrows ? x[(size_t)(r0 + rr) * I + k0 + kk] : 0.f;
            float wv = 0.f;
            if (o0 + rr < O) {
                if (BF) wv = __uint_as_float((unsigned)((const uint16_t *)Wv)[(size_t)(o0 + rr) * I + k0 + kk] << 16);
                else wv = ((const float *)Wv)[(size_t)(o0 + rr) * I + k0 + kk];
            }
            ws[kk][rr] = wv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = xs[kk][ty + 16 * i]; b[i] = ws[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = r0 + ty + 16 * i;
        if (r >= nrows) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) { const int o = o0 + tx + 16 * j; if (o < O) y[(size_t)r * O + o] = acc[i][j]; }
    }
}

/* the chunk's token rows into the three streams */
__global__ void k_embed_bf(float *S, const uint16_t *e, int D) {   /* (NC_EMB_BF) a bf16 row into the three streams */
    const uint16_t *er = e + (size_t)blockIdx.x * D; float *Sr = S + (size_t)blockIdx.x * NS * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = __uint_as_float((uint32_t)er[d] << 16); Sr[d] = v; Sr[D + d] = v; Sr[2 * D + d] = v; }
}
__global__ void k_embed_b(float *S, const float *e, int D) {
    const float *er = e + (size_t)blockIdx.x * D; float *Sr = S + (size_t)blockIdx.x * NS * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = er[d]; Sr[d] = v; Sr[D + d] = v; Sr[2 * D + d] = v; }
}
/* the GDP convolution over the chunk: a thread a channel (q, k, v contiguous in the projection), its history in
 * registers from row to row, SiLU; the history left for the next token */
__global__ void k_gdp_conv_b(const float *P, int ldp, float *Q, GdpP p, int nt) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, C = p.Cq + p.Ck + p.Cv;
    if (ch >= C) return;
    const float *w; float *h;
    if (ch < p.Cq) { w = p.qc + (size_t)ch * 4; h = p.hq + (size_t)ch * 3; }
    else if (ch < p.Cq + p.Ck) { w = p.kc + (size_t)(ch - p.Cq) * 4; h = p.hk + (size_t)(ch - p.Cq) * 3; }
    else { w = p.vc + (size_t)(ch - p.Cq - p.Ck) * 4; h = p.hv + (size_t)(ch - p.Cq - p.Ck) * 3; }
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int t = 0; t < nt; t++) {
        const float x = P[(size_t)t * ldp + ch];
        Q[(size_t)t * C + ch] = siluf(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}
/* (NC_GDP_CONV_T) k_gdp_conv_b with the rows in tiles of CT, every tile at once: a row's three earlier inputs from the
 * chunk (or the history before its first row), the same sums; then the history from the chunk's last three rows */
constexpr int GDP_CT = 64;
__global__ void k_gdp_conv_t(const float *P, int ldp, float *Q, GdpP p, int nt) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, C = p.Cq + p.Ck + p.Cv, t0 = blockIdx.y * GDP_CT;
    if (ch >= C) return;
    const float *w; const float *h;
    if (ch < p.Cq) { w = p.qc + (size_t)ch * 4; h = p.hq + (size_t)ch * 3; }
    else if (ch < p.Cq + p.Ck) { w = p.kc + (size_t)(ch - p.Cq) * 4; h = p.hk + (size_t)(ch - p.Cq) * 3; }
    else { w = p.vc + (size_t)(ch - p.Cq - p.Ck) * 4; h = p.hv + (size_t)(ch - p.Cq - p.Ck) * 3; }
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    auto in = [&](int t) -> float { return t >= 0 ? P[(size_t)t * ldp + ch] : h[3 + t]; };
    float h0 = in(t0 - 3), h1 = in(t0 - 2), h2 = in(t0 - 1);
    const int te = min(nt, t0 + GDP_CT);
    for (int t = t0; t < te; t++) {
        const float x = P[(size_t)t * ldp + ch];
        Q[(size_t)t * C + ch] = siluf(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
}
__global__ void k_gdp_conv_hist(const float *P, int ldp, GdpP p, int nt) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, C = p.Cq + p.Ck + p.Cv;
    if (ch >= C) return;
    float *h;
    if (ch < p.Cq) h = p.hq + (size_t)ch * 3;
    else if (ch < p.Cq + p.Ck) h = p.hk + (size_t)(ch - p.Cq) * 3;
    else h = p.hv + (size_t)(ch - p.Cq - p.Ck) * 3;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; j++) { const int t = nt - 3 + j; v[j] = t >= 0 ? P[(size_t)t * ldp + ch] : h[3 + t]; }
    h[0] = v[0]; h[1] = v[1]; h[2] = v[2];
}
/* a GDP head over the chunk's rows in order, the state in registers from row to row (k_gdp's steps) */
__global__ void __launch_bounds__(256) k_gdp_seq(const float *Q, const float *P, int ldp, const float *G, int ldg, float *Y, GdpP p, int nt) {
    const int h = blockIdx.x, tid = threadIdx.x, dk = 128, dv = 64, nh = 3, C = p.Cq + p.Ck + p.Cv;
    __shared__ float qs[128], ks[3][128], vs[3][64], ys[64], red[8];
    const int a = tid >> 2, part = tid & 3, warp = tid >> 5, lane = tid & 31;
    float *Sr = p.st + ((size_t)h * dv + a) * dk + part * 32;
    float st[32];
#pragma unroll
    for (int c = 0; c < 32; c++) st[c] = Sr[c];
    const float Ah = expf(p.A[h]), dtb = p.dtb[h];
    for (int t = 0; t < nt; t++) {
        const float *qr = Q + (size_t)t * C;
        for (int i = tid; i < dk + nh * dk + nh * dv; i += 256) {
            if (i < dk) qs[i] = qr[h * dk + i];
            else if (i < dk + nh * dk) { const int j = i - dk; ks[j / dk][j % dk] = qr[p.Cq + h * nh * dk + j]; }
            else { const int j = i - dk - nh * dk; vs[j / dv][j % dv] = qr[p.Cq + p.Ck + h * nh * dv + j]; }
        }
        __syncthreads();
        if (warp < 4) {
            float *vec = warp ? ks[warp - 1] : qs; float ss = 0.f;
            for (int i = lane; i < dk; i += 32) ss += vec[i] * vec[i];
            ss = wsum(ss);
            const float r = (warp ? 1.f : rsqrtf((float)dk)) / sqrtf(ss + 1e-6f);
            for (int i = lane; i < dk; i += 32) vec[i] *= r;
        }
        __syncthreads();
        const float *Gr = G + (size_t)t * ldg;
        const float dec = Gr[h], sp = dec + dtb > 20.f ? dec + dtb : log1pf(expf(dec + dtb));
        const float al = expf(fmaxf(-Ah * sp, p.gmin));
#pragma unroll
        for (int c = 0; c < 32; c++) st[c] *= al;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float *kj = ks[j] + part * 32; float u = 0.f;
#pragma unroll
            for (int c = 0; c < 32; c++) u += st[c] * kj[c];
            u += __shfl_xor_sync(0xffffffffu, u, 1); u += __shfl_xor_sync(0xffffffffu, u, 2);
            const float d = sigm(Gr[p.H + h * nh + j]) * (vs[j][a] - u);
#pragma unroll
            for (int c = 0; c < 32; c++) st[c] += d * kj[c];
        }
        float o = 0.f; const float *qp = qs + part * 32;
#pragma unroll
        for (int c = 0; c < 32; c++) o += st[c] * qp[c];
        o += __shfl_xor_sync(0xffffffffu, o, 1); o += __shfl_xor_sync(0xffffffffu, o, 2);
        const float y = o * siluf(P[(size_t)t * ldp + C + h * dv + a]);
        float sq = part == 0 ? y * y : 0.f;
        sq = wsum(sq);
        if (!lane) red[warp] = sq;
        if (!part) ys[a] = y;
        __syncthreads();
        if (tid < 64) {
            float tt = 0.f; for (int w = 0; w < 8; w++) tt += red[w];
            Y[(size_t)t * p.H * dv + h * dv + tid] = ys[tid] * rsqrtf(tt / dv + p.eps) * p.on[h * dv + tid];
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 32; c++) Sr[c] = st[c];
}
/* the GDP scan's work that needs no order, for every row of the chunk at once: a head's q and k RMS-normalized in
 * place (q with 1/sqrt(dk) more), the decay's factor and the three betas' sigmoids in place in the gates */
__global__ void __launch_bounds__(128) k_gdp_prep(float *Q, float *G, int ldg, GdpP p) {
    const int t = blockIdx.x, h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, dk = 128, nh = 3, C = p.Cq + p.Ck + p.Cv;
    float *v = Q + (size_t)t * C + (w ? p.Cq + ((size_t)h * nh + w - 1) * dk : (size_t)h * dk);
    float x[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { x[i] = v[lane + 32 * i]; ss += x[i] * x[i]; }
    ss = wsum(ss);
    const float r = (w ? 1.f : rsqrtf((float)dk)) / sqrtf(ss + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; i++) v[lane + 32 * i] = x[i] * r;
    float *Gr = G + (size_t)t * ldg;
    if (w == 0 && lane == 0) { const float dec = Gr[h] + p.dtb[h], sp = dec > 20.f ? dec : log1pf(expf(dec)); Gr[h] = expf(fmaxf(-expf(p.A[h]) * sp, p.gmin)); }
    if (w == 0 && lane >= 1 && lane <= 3) Gr[p.H + h * nh + lane - 1] = sigm(Gr[p.H + h * nh + lane - 1]);
}
/* the scan itself: a block a head's GR rows of the state (they are independent of each other), a row's 128 columns
 * over 16 threads; the next row's q, k and v loaded while this one is worked, one barrier a row; y = (S q) silu(z),
 * normalized after (k_gdp_out) */
template <int GR>
__global__ void __launch_bounds__(GR * 16) k_gdp_seq2(const float *Q, const float *P, int ldp, const float *G, int ldg, float *Y, GdpP p, int nt) {
    constexpr int NT = GR * 16, NL = 128 + 3 * 128 + 3 * GR + 4;
    const int h = blockIdx.x, a0 = blockIdx.y * GR, tid = threadIdx.x, a = tid >> 4, part = tid & 15, dk = 128, dv = 64, nh = 3, C = p.Cq + p.Ck + p.Cv;
    __shared__ float buf[2][NL];   /* q, k0..k2, v0..v2 (the block's rows), the decay, the betas */
    float *Sr = p.st + ((size_t)h * dv + a0 + a) * dk + part * 8;
    float st[8];
#pragma unroll
    for (int c = 0; c < 8; c++) st[c] = Sr[c];
    auto src = [&](int t, int i) -> float {
        const float *qr = Q + (size_t)t * C;
        if (i < 128) return qr[h * dk + i];
        if (i < 512) return qr[p.Cq + h * nh * dk + i - 128];
        if (i < 512 + 3 * GR) { const int j = i - 512; return qr[p.Cq + p.Ck + h * nh * dv + (j / GR) * dv + a0 + j % GR]; }
        const int j = i - 512 - 3 * GR; return G[(size_t)t * ldg + (j ? p.H + h * nh + j - 1 : h)];
    };
    constexpr int PER = (NL + NT - 1) / NT;
    float pre[PER];
#pragma unroll
    for (int u = 0; u < PER; u++) { const int i = tid + u * NT; if (i < NL) buf[0][i] = src(0, i); }
    __syncthreads();
    for (int t = 0; t < nt; t++) {
        const float *cb = buf[t & 1];
        if (t + 1 < nt) {
#pragma unroll
            for (int u = 0; u < PER; u++) { const int i = tid + u * NT; if (i < NL) pre[u] = src(t + 1, i); }
        }
        const float z = P[(size_t)t * ldp + C + h * dv + a0 + a];
        const float al = cb[512 + 3 * GR];
#pragma unroll
        for (int c = 0; c < 8; c++) st[c] *= al;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float *kj = cb + 128 + j * 128 + part * 8; float u = 0.f;
#pragma unroll
            for (int c = 0; c < 8; c++) u += st[c] * kj[c];
            u += __shfl_xor_sync(0xffffffffu, u, 1); u += __shfl_xor_sync(0xffffffffu, u, 2);
            u += __shfl_xor_sync(0xffffffffu, u, 4); u += __shfl_xor_sync(0xffffffffu, u, 8);
            const float d = cb[512 + 3 * GR + 1 + j] * (cb[512 + j * GR + a] - u);
#pragma unroll
            for (int c = 0; c < 8; c++) st[c] += d * kj[c];
        }
        float o = 0.f; const float *qp = cb + part * 8;
#pragma unroll
        for (int c = 0; c < 8; c++) o += st[c] * qp[c];
        o += __shfl_xor_sync(0xffffffffu, o, 1); o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4); o += __shfl_xor_sync(0xffffffffu, o, 8);
        if (!part) Y[(size_t)t * p.H * dv + h * dv + a0 + a] = o * siluf(z);
        if (t + 1 < nt) {
            float *nb = buf[(t + 1) & 1];
#pragma unroll
            for (int u = 0; u < PER; u++) { const int i = tid + u * NT; if (i < NL) nb[i] = pre[u]; }
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 8; c++) Sr[c] = st[c];
}
/* (NC_GDP_WY) the prompt's GDP scan in chunks of 16 rows (48 of the three keys' steps): every chunk's WY form at once
 * (k_gdp_wy_prep: the Gram of its keys and queries on the bf16 tensor cores, the triangular solves for U, W, the
 * effective queries and the chunk's own output), then the chunks in order (k_gdp_wy_scan: W S^T and Q_eff S^T, the
 * state's rank-48 update, the state in f32 in the MMAs' registers). k_gdp_prep's normalized q, k and decay, betas
 * as input; out: (O_0 + Q_eff S^T) silu(z), k_gdp_seq2's Y. The state's bf16 mirror and the workspace in bf16: not the
 * sequential scan's bits */
__device__ __forceinline__ void nc_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}
constexpr size_t WY_W = 0, WY_KEND = WY_W + 12288, WY_QEFF = WY_KEND + 12288, WY_U0 = WY_QEFF + 4096, WY_O0 = WY_U0 + 6144,
                 WY_GTOT = WY_O0 + 2048, WY_BYTES = WY_GTOT + 16;   /* a (chunk, head)'s workspace */
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep(const float *Q, const float *G, int ldg, GdpP p, uint8_t *ws_base, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ch = blockIdx.x, h = blockIdx.y, H = p.H, t0 = ch * 16, tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, C = p.Cq + p.Ck + p.Cv;
    uint8_t *cws = ws_base + ((size_t)ch * H + h) * WY_BYTES;
    __nv_bfloat16 *ws_W = (__nv_bfloat16 *)(cws + WY_W), *ws_Kend = (__nv_bfloat16 *)(cws + WY_KEND), *ws_Qeff = (__nv_bfloat16 *)(cws + WY_QEFF);
    __nv_bfloat16 *ws_U0 = (__nv_bfloat16 *)(cws + WY_U0), *ws_O0 = (__nv_bfloat16 *)(cws + WY_O0);
    __shared__ float sG[64][49];
    __shared__ union { __nv_bfloat16 sKQ[64][136]; float sW[48][129]; } sh;
    __shared__ float s_beta[48], s_gp[16], s_ge[16], s_gr[16][16];
    /* the decays within the chunk: gp a row's from the chunk's start, ge to its end, gr between two rows */
    if (tid < 16) s_gp[tid] = tid < tc ? G[(size_t)(t0 + tid) * ldg + h] : 1.f;
    __syncthreads();
    if (tid < 16) {
        float f = 1.f;
        for (int b = tid; b >= 0; --b) { s_gr[tid][b] = f; f *= s_gp[b]; }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) { const float gp = s_ge[tid]; s_gp[tid] = gp; s_ge[tid] = tid < tc ? s_gr[tc - 1][tid] : 1.f; }
    __syncthreads();
    /* the keys (k_gdp_prep's normalized) and queries in bf16, K_end */
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3, u = idx - tl * 3;
                const float4 kv = *reinterpret_cast<const float4 *>(Q + (size_t)(t0 + tl) * C + p.Cq + (h * 3 + u) * 128 + lane * 4);
                sh.sKQ[idx][lane * 4 + 0] = __float2bfloat16_rn(kv.x); sh.sKQ[idx][lane * 4 + 1] = __float2bfloat16_rn(kv.y);
                sh.sKQ[idx][lane * 4 + 2] = __float2bfloat16_rn(kv.z); sh.sKQ[idx][lane * 4 + 3] = __float2bfloat16_rn(kv.w);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = __float2bfloat16_rn(kv.x * ge); ws_Kend[idx * 128 + lane * 4 + 1] = __float2bfloat16_rn(kv.y * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = __float2bfloat16_rn(kv.z * ge); ws_Kend[idx * 128 + lane * 4 + 3] = __float2bfloat16_rn(kv.w * ge);
                if (lane == 0) s_beta[idx] = G[(size_t)(t0 + tl) * ldg + H + h * 3 + u];
            } else {
                *reinterpret_cast<uint2 *>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2 *>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) s_beta[idx] = 0.f;
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const float4 qv = *reinterpret_cast<const float4 *>(Q + (size_t)(t0 + ql) * C + h * 128 + lane * 4);
                sh.sKQ[idx][lane * 4 + 0] = __float2bfloat16_rn(qv.x); sh.sKQ[idx][lane * 4 + 1] = __float2bfloat16_rn(qv.y);
                sh.sKQ[idx][lane * 4 + 2] = __float2bfloat16_rn(qv.z); sh.sKQ[idx][lane * 4 + 3] = __float2bfloat16_rn(qv.w);
            } else *reinterpret_cast<uint2 *>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();
    /* the Gram's lower tiles: KQ[64,128] K^T[128,48] */
    static constexpr uint8_t kTiles[18][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
                                              {3, 0}, {3, 1}, {3, 2}, {3, 3}, {3, 4}, {3, 5}};
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16, n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t *>(&sh.sKQ[m0 + r][k0 + 2 * c]); a[1] = *reinterpret_cast<const uint32_t *>(&sh.sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t *>(&sh.sKQ[m0 + r][k0 + 2 * c + 8]); a[3] = *reinterpret_cast<const uint32_t *>(&sh.sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sh.sKQ[n0 + r][k0 + 2 * c]), b1 = *reinterpret_cast<const uint32_t *>(&sh.sKQ[n0 + r][k0 + 2 * c + 8]);
            nc_mma_bf16(acc, a, b0, b1);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = m0 + r + (q >> 1) * 8, col = n0 + 2 * c + (q & 1);
            float val = 0.f;
            if (row < 48) { if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[q]; }
            else { const int qq = row - 48; if (col < 3 * (qq + 1)) val = s_gr[qq][col / 3] * acc[q]; }
            sG[row][col] = val;
        }
    }
    __syncthreads();
    /* U_0[48,64] and the chunk's own output O_0[16,64] */
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3, u = i - tl * 3;
            float v = s_beta[i] * Q[(size_t)(t0 + tl) * C + p.Cq + p.Ck + (h * 3 + u) * 64 + dv];
            for (int j = 0; j < i; ++j) v = fmaf(-sG[i][j], sh.sW[j][dv], v);
            sh.sW[i][dv] = v; ws_U0[i * 64 + dv] = __float2bfloat16_rn(v);
        }
        for (int i = mc; i < 48; ++i) ws_U0[i * 64 + dv] = __float2bfloat16_rn(0.f);
        for (int q = 0; q < tc; ++q) {
            float o = 0.f;
            for (int j = 0; j < 3 * (q + 1); ++j) o = fmaf(sG[48 + q][j], sh.sW[j][dv], o);
            ws_O0[q * 64 + dv] = __float2bfloat16_rn(o);
        }
    }
    __syncthreads();
    /* W[48,128] and Q_eff[16,128] */
    {
        const int dk = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3, u = i - tl * 3;
            float w = s_beta[i] * s_gp[tl] * Q[(size_t)(t0 + tl) * C + p.Cq + (h * 3 + u) * 128 + dk];
            for (int j = 0; j < i; ++j) w = fmaf(-sG[i][j], sh.sW[j][dk], w);
            sh.sW[i][dk] = w; ws_W[i * 128 + dk] = __float2bfloat16_rn(w);
        }
        for (int i = mc; i < 48; ++i) ws_W[i * 128 + dk] = __float2bfloat16_rn(0.f);
        for (int q = 0; q < tc; ++q) {
            float qe = s_gp[q] * __bfloat162float(__float2bfloat16_rn(Q[(size_t)(t0 + q) * C + h * 128 + dk]));
            for (int j = 0; j < 3 * (q + 1); ++j) qe = fmaf(-sG[48 + q][j], sh.sW[j][dk], qe);
            ws_Qeff[q * 128 + dk] = __float2bfloat16_rn(qe);
        }
        for (int q = tc; q < 16; ++q) ws_Qeff[q * 128 + dk] = __float2bfloat16_rn(0.f);
    }
    if (tid == 0) *(float *)(cws + WY_GTOT) = s_gp[tc - 1];
#else
    (void)Q; (void)G; (void)ldg; (void)p; (void)ws_base; (void)T;
#endif
}
__global__ void __launch_bounds__(128, 4) k_gdp_wy_scan(const uint8_t *__restrict__ ws_base, const float *P, int ldp, float *Y, GdpP p, int T, int nch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int h = blockIdx.x, dv0 = blockIdx.y * 8, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, H = p.H;
    const int C = p.Cq + p.Ck + p.Cv;
    __shared__ __align__(16) __nv_bfloat16 sMat[64][136];
    __shared__ __align__(16) __nv_bfloat16 sS[8][136];
    __shared__ __align__(16) __nv_bfloat16 sU[8][56];
    float *hs = p.st + (size_t)h * 64 * 128;
    float st_acc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8, a0 = 2 * c, a1 = a0 + 1;
        st_acc[t][0] = hs[(size_t)(dv0 + a0) * 128 + dk0]; st_acc[t][1] = hs[(size_t)(dv0 + a1) * 128 + dk0];
        st_acc[t][2] = hs[(size_t)(dv0 + a0) * 128 + dk1]; st_acc[t][3] = hs[(size_t)(dv0 + a1) * 128 + dk1];
        sS[a0][dk0] = __float2bfloat16_rn(st_acc[t][0]); sS[a1][dk0] = __float2bfloat16_rn(st_acc[t][1]);
        sS[a0][dk1] = __float2bfloat16_rn(st_acc[t][2]); sS[a1][dk1] = __float2bfloat16_rn(st_acc[t][3]);
    }
    __syncthreads();
    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch * 16, tc = min(16, T - t0), mc = tc * 3;
        const uint8_t *cws = ws_base + ((size_t)ch * H + h) * WY_BYTES;
        const __nv_bfloat16 *ws_W = (const __nv_bfloat16 *)(cws + WY_W), *ws_Kend = (const __nv_bfloat16 *)(cws + WY_KEND), *ws_Qeff = (const __nv_bfloat16 *)(cws + WY_QEFF);
        const __nv_bfloat16 *ws_U0 = (const __nv_bfloat16 *)(cws + WY_U0), *ws_O0 = (const __nv_bfloat16 *)(cws + WY_O0);
        const float g_tot = *(const float *)(cws + WY_GTOT);
        for (int row = wid; row < 64; row += 4) {
            const __nv_bfloat16 *src = row < 48 ? ws_W + row * 128 + lane * 4 : ws_Qeff + (row - 48) * 128 + lane * 4;
            *reinterpret_cast<uint2 *>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2 *>(src);
        }
        __syncthreads();
        /* warps 0..2 W S^T, warp 3 Q_eff S^T */
        const int m0 = wid * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t *>(&sMat[m0 + r][k0 + 2 * c]); a[1] = *reinterpret_cast<const uint32_t *>(&sMat[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t *>(&sMat[m0 + r][k0 + 2 * c + 8]); a[3] = *reinterpret_cast<const uint32_t *>(&sMat[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sS[r][k0 + 2 * c]), b1 = *reinterpret_cast<const uint32_t *>(&sS[r][k0 + 2 * c + 8]);
            nc_mma_bf16(d0, a, b0, b1);
        }
        if (wid == 3) {
            const int a0 = 2 * c, a1 = a0 + 1;
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int rr = r + 8 * hh;
                if (rr < tc) {
                    const int t = t0 + rr;
                    const float *z = P + (size_t)t * ldp + C + h * 64 + dv0;
                    float *y = Y + ((size_t)t * H + h) * 64 + dv0;
                    y[a0] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(ws_O0[rr * 64 + dv0 + a0]) + d0[2 * hh])) * siluf(z[a0]);
                    y[a1] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(ws_O0[rr * 64 + dv0 + a1]) + d0[2 * hh + 1])) * siluf(z[a1]);
                }
            }
        } else {
            const int i0 = m0 + r, i1 = i0 + 8, a0 = 2 * c, a1 = a0 + 1;
            sU[a0][i0] = i0 < mc ? __float2bfloat16_rn(__bfloat162float(ws_U0[i0 * 64 + dv0 + a0]) - d0[0]) : __float2bfloat16_rn(0.f);
            sU[a1][i0] = i0 < mc ? __float2bfloat16_rn(__bfloat162float(ws_U0[i0 * 64 + dv0 + a1]) - d0[1]) : __float2bfloat16_rn(0.f);
            sU[a0][i1] = i1 < mc ? __float2bfloat16_rn(__bfloat162float(ws_U0[i1 * 64 + dv0 + a0]) - d0[2]) : __float2bfloat16_rn(0.f);
            sU[a1][i1] = i1 < mc ? __float2bfloat16_rn(__bfloat162float(ws_U0[i1 * 64 + dv0 + a1]) - d0[3]) : __float2bfloat16_rn(0.f);
        }
        __syncthreads();
        for (int row = wid; row < 48; row += 4)
            *reinterpret_cast<uint2 *>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2 *>(ws_Kend + row * 128 + lane * 4);
        __syncthreads();
        /* S^T = g_tot S^T + K_end^T U^T */
#pragma unroll
        for (int t = 0; t < 2; ++t) { st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot; st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot; }
#pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sU[r][k0 + 2 * c]), b1 = *reinterpret_cast<const uint32_t *>(&sU[r][k0 + 2 * c + 8]);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
                uint32_t a[4];
                a[0] = (uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c][dk0]) | ((uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 1][dk0]) << 16);
                a[1] = (uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c][dk1]) | ((uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 1][dk1]) << 16);
                a[2] = (uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 8][dk0]) | ((uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 9][dk0]) << 16);
                a[3] = (uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 8][dk1]) | ((uint32_t)__bfloat16_as_ushort(sMat[k0 + 2 * c + 9][dk1]) << 16);
                nc_mma_bf16(st_acc[t], a, b0, b1);
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8, a0 = 2 * c, a1 = a0 + 1;
            sS[a0][dk0] = __float2bfloat16_rn(st_acc[t][0]); sS[a1][dk0] = __float2bfloat16_rn(st_acc[t][1]);
            sS[a0][dk1] = __float2bfloat16_rn(st_acc[t][2]); sS[a1][dk1] = __float2bfloat16_rn(st_acc[t][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8, a0 = 2 * c, a1 = a0 + 1;
        hs[(size_t)(dv0 + a0) * 128 + dk0] = st_acc[t][0]; hs[(size_t)(dv0 + a1) * 128 + dk0] = st_acc[t][1];
        hs[(size_t)(dv0 + a0) * 128 + dk1] = st_acc[t][2]; hs[(size_t)(dv0 + a1) * 128 + dk1] = st_acc[t][3];
    }
#else
    (void)ws_base; (void)P; (void)ldp; (void)Y; (void)p; (void)T; (void)nch;
#endif
}
/* the scan's rows RMS-normalized a head at a time, with the output norm's weights; a block a row of the chunk */
__global__ void __launch_bounds__(256) k_gdp_out(float *Y, GdpP p) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, dv = 64;
    for (int h = w; h < p.H; h += 8) {
        float *y = Y + ((size_t)t * p.H + h) * dv;
        const float a = y[lane], b = y[lane + 32];
        const float r = rsqrtf(wsum(a * a + b * b) / dv + p.eps);
        y[lane] = a * r * p.on[h * dv + lane]; y[lane + 32] = b * r * p.on[h * dv + lane + 32];
    }
}
/* the chunk's K/V rows into the caches */
template <typename KT>
__global__ void k_kvput_b(KT *kc, KT *vc, const float *P, int ldp, int qd, int kd, int pos0) {
    const float *r = P + (size_t)blockIdx.x * ldp;
    for (int c = threadIdx.x; c < kd; c += blockDim.x) { kvst(kc + (size_t)(pos0 + blockIdx.x) * kd + c, r[qd + c]); kvst(vc + (size_t)(pos0 + blockIdx.x) * kd + c, r[qd + kd + c]); }
}
/* a token's picks summed with their weights, the latent RMSNorm; a block a token */
__global__ void k_ex_tail_b(const float *O, const float *route, const float *nw, float *lat2, int L, int K, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x; const float *w = route + (size_t)t * 2 * KMAX + KMAX; const float *Ot = O + (size_t)t * K * L; float *l2 = lat2 + (size_t)t * L;
    float ss = 0.f;
    for (int d = threadIdx.x; d < L; d += blockDim.x) { float a = 0.f; for (int k = 0; k < K; k++) a += w[k] * Ot[(size_t)k * L + d]; l2[d] = a; ss += a * a; }
    ss = wsum(ss); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = ss; __syncthreads();
    if (threadIdx.x < 32) { float tt = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f; tt = wsum(tt); if (!threadIdx.x) red[0] = rsqrtf(tt / L + eps); }
    __syncthreads();
    for (int d = threadIdx.x; d < L; d += blockDim.x) l2[d] *= red[0] * nw[d];
}

__global__ void k_copy16(uint4 *d, const uint4 *__restrict__ s, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = s[i];
}
/* the prefill's workspace, carved from the slot pool's tail. Layer-major in super-chunks: a
 * layer runs over the whole super-chunk (N rows) before the next, the mixers in sub-chunks of C rows in order (their
 * state goes row to row), the experts over all N at once: an expert's weights read, and uploaded when missing, once
 * a super-chunk instead of once a sub-chunk */
static struct {
    int C, N, R, Rcap, wslots;
    float *S, *sc, *U, *x, *P, *G, *Y, *Q, *lat, *lat2, *H, *O, *apart, *apmd;
    int8_t *xq, *hq, *lq; float *xs, *hs, *ls; int *xsum, *hsum, *lsum;
    uint8_t *ring;
    float *h_emb, *d_emb, *h_route, *d_route; int route_n;
    int *h_plan, *d_plan, *m_plan; size_t plan_bytes; int Rmax;
    uint8_t *stage; cudaEvent_t staged;
    cudaStream_t cp; cudaEvent_t up[2], used[2]; int bank;   /* two rings (the ring and the ring ahead) */
    long long hits, ring_n, rows;
    double t_sync, t_plan, t_wait, t_copy; long long ahead;
    float *h_cin, *d_cin, *h_cout, *d_cout; int *h_cidx, *d_cidx; int cpu_rows, cpu_auto, cpu_dyn; cudaEvent_t exdone; long long cpu_ex; double t_cpu;   /* few-row misses on the CPU */
    cudaEvent_t gath;
    int early; cudaEvent_t routed; cudaStream_t gst;   /* the routing before the mixer: its event, the CPU rows' gather stream */
    float *r_dev; uint32_t *duse;   /* (k_pf_plan) the picks on the card, its counts for D.use */
} PF;
/* a prompt's rows of the latent gathered for the CPU's experts (into mapped host memory), and their outputs put back */
__global__ void k_rows_gather(float *out, const float *lat, const int *tok, int L) {
    const float *r = lat + (size_t)tok[blockIdx.x] * L; float *o = out + (size_t)blockIdx.x * L;
    for (int d = threadIdx.x; d < L; d += blockDim.x) o[d] = r[d];
}
__global__ void k_rows_scatter(float *O, const float *in, const int *ent, int L) {
    const float *r = in + (size_t)blockIdx.x * L; float *o = O + (size_t)ent[blockIdx.x] * L;
    for (int d = threadIdx.x; d < L; d += blockDim.x) o[d] = r[d];
}
static double pf_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }   /* (clock_gettime: not in MSVC's headers, hipcc's on Windows) */
static size_t pf_carve(uint8_t *base, size_t *off, size_t n) { size_t o = (*off + 255) & ~(size_t)255; *off = o + n; return base ? (size_t)(base + o) : 0; }
static size_t pf_layout(NcModel *m, uint8_t *base, int maxo, int maxI, int maxY, int maxQ) {
    const size_t C = PF.C, N = PF.N, NE = N * m->topk, Dm = m->dim, R = PF.Rcap; size_t off = 0;
#define CV(f, T, n) PF.f = (T *)pf_carve(base, &off, (size_t)(n) * sizeof(T))
    CV(S, float, N * NS * Dm); CV(sc, float, N * Dm); CV(U, float, N * Dm);
    CV(lat, float, N * m->lat); CV(lat2, float, N * m->lat); CV(O, float, NE * m->lat);
    CV(lq, int8_t, N * m->lat); CV(ls, float, N * m->lat / 32); CV(lsum, int, N * m->lat / 32);
    CV(x, float, C * Dm); CV(P, float, C * maxo); CV(G, float, std::max(C * 1024, N * (size_t)m->nexp)); CV(Y, float, C * maxY); CV(Q, float, C * maxQ);
    CV(apart, float, C * m->nh * 256); CV(apmd, float, C * m->nh * 2);
    CV(xq, int8_t, std::max(C * maxI, N * Dm)); CV(xs, float, std::max(C * maxI, N * Dm) / 32); CV(xsum, int, std::max(C * maxI, N * Dm) / 32);
    CV(H, float, R * m->einter); CV(hq, int8_t, R * m->einter); CV(hs, float, R * m->einter / 32); CV(hsum, int, R * m->einter / 32);
    CV(ring, uint8_t, (size_t)2 * PF.R * D.slot_bytes);
#undef CV
    return off + 256;
}
/* (NC_PF_RAW) the grouped products over experts as the file has them in their slots (nc_stage_one's form: the header
 * {t1, t2, w1's row words, w2's row words, w2's offset}, w1's rows from NC_GGH, w2's at its offset): k_tgemm_tc's tiles,
 * a stage's 32-weight units decoded by bdf_decode into int8, two m16n8k16 products a unit for its two 16-weight scales,
 * its min (one a unit: no Q2_K) against the rows' sums */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
__device__ __forceinline__ void mma_s8k16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
/* (NC_GG_FAST) a 32-weight unit of the grid types as packed int8 words, bd_mmq_own's expressions a whole unit at a time:
 * q[j] weights 4j .. 4j + 3, the signs through bdi_neg, IQ1's 8 grid + the delta's sign (bdm_iq1); sA, sB the two
 * runs of 16's scales. bdf_decode's integers and scales (no min), a unit without its 32-step loop of signs and bytes.
 * the grids and ksigns from the table (L1) */
template <int T>
__device__ __forceinline__ void bdq_unit(const bd_u32 *__restrict__ W, bd_u32 u, const bd_u32 *__restrict__ tab, bd_u32 (&q)[8], float &sA, float &sB) {
    const bd_u32 *__restrict__ gs = tab + bd_grid_base(T), *__restrict__ ksg = tab + BDT_KSIGNS;
    constexpr bd_u32 SBB = T == 16 ? 66u : T == 17 ? 74u : T == 22 ? 82u : T == 18 ? 98u : T == 19 ? 50u : 56u;
    const bd_u32 off = (u >> 3) * SBB, ib = u & 7u;
    if (T == 16) {
        const bd_u32 a0 = bdm_ldu<false>(W, off + 2u + 8u * ib), a1 = bdm_ldu<false>(W, off + 6u + 8u * ib), *ks = ksg;
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 idx = (a0 >> (8u * l)) & 255u, sg = ks[(a1 >> (7u * l)) & 127u];
            q[2 * l] = bdi_neg(gs[2u * idx], sg & 15u); q[2 * l + 1] = bdi_neg(gs[2u * idx + 1u], sg >> 4);
        }
        sA = sB = bdm_f16at<false>(W, off) * (0.5f + (float)(a1 >> 28)) * 0.25f;
    } else if (T == 17) {
        const bd_u32 *ks = ksg;
        const bd_u32 i0 = bdm_ldu<false>(W, off + 2u + 8u * ib), i1 = bdm_ldu<false>(W, off + 6u + 8u * ib), scb = bdm_u8at<false>(W, off + 66u + ib);
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 e = ((l < 2u ? i0 : i1) >> (16u * (l & 1u))) & 0xFFFFu, sg = ks[e >> 9];
            q[2 * l] = bdi_neg(gs[2u * (e & 511u)], sg & 15u); q[2 * l + 1] = bdi_neg(gs[2u * (e & 511u) + 1u], sg >> 4);
        }
        const float d = bdm_f16at<false>(W, off);
        sA = d * (0.5f + (float)(scb & 15u)) * 0.25f; sB = d * (0.5f + (float)(scb >> 4)) * 0.25f;
    } else if (T == 22) {
        const bd_u32 ix = bdm_ldu<false>(W, off + 2u + 4u * ib), sg = bdm_ldu<false>(W, off + 34u + 4u * ib);
        const bd_u32 hb = bdm_u8at<false>(W, off + 66u + ib), scb = bdm_u8at<false>(W, off + 74u + ib);
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 idx = ((ix >> (8u * l)) & 255u) | (((hb >> (2u * l)) & 3u) << 8), s8 = sg >> (8u * l);
            q[2 * l] = bdi_neg(gs[2u * idx], s8 & 15u); q[2 * l + 1] = bdi_neg(gs[2u * idx + 1u], (s8 >> 4) & 15u);
        }
        const float d = bdm_f16at<false>(W, off);
        sA = d * (0.5f + (float)(scb & 15u)) * 0.25f; sB = d * (0.5f + (float)(scb >> 4)) * 0.25f;
    } else if (T == 18) {
        const bd_u32 g0 = bdm_ldu<false>(W, off + 2u + 8u * ib), g1 = bdm_ldu<false>(W, off + 6u + 8u * ib);
        const bd_u32 a = bdm_ldu<false>(W, off + 66u + 4u * ib), *ks = ksg;
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 gw = l < 2u ? g0 : g1, sh = 16u * (l & 1u), sg = ks[(a >> (7u * l)) & 127u];
            q[2 * l] = bdi_neg(gs[(gw >> sh) & 255u], sg & 15u); q[2 * l + 1] = bdi_neg(gs[(gw >> (sh + 8u)) & 255u], sg >> 4);
        }
        sA = sB = bdm_f16at<false>(W, off) * (0.5f + (float)(a >> 28)) * 0.5f;
    } else if (T == 19) {
        const bd_u32 qs = bdm_ldu<false>(W, off + 2u + 4u * ib), qh = bdm_u16at<false>(W, off + 34u + 2u * ib);
        const int sg = (qh & 0x8000u) != 0u ? -1 : 1;
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 idx = ((qs >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8);
            q[2 * l] = bdm_iq1(__ldg(tab + BDT_IQ1S + 2u * idx), sg); q[2 * l + 1] = bdm_iq1(__ldg(tab + BDT_IQ1S + 2u * idx + 1u), sg);
        }
        sA = sB = bdm_f16at<false>(W, off) * (float)(2u * ((qh >> 12) & 7u) + 1u) * 0.125f;
    } else {   /* 29 IQ1_M */
        const bd_u32 s01 = bdm_ldu<false>(W, off + 48u), s23 = bdm_ldu<false>(W, off + 52u);
        const bd_u32 s0 = s01 & 0xFFFFu, s1 = s01 >> 16, s2 = s23 & 0xFFFFu, s3 = s23 >> 16;
        const float d = bd_h2f((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const bd_u32 sw = ib < 2u ? s0 : ib < 4u ? s1 : ib < 6u ? s2 : s3, k0 = 2u * (ib & 1u);
        sA = d * (float)(2u * ((sw >> (3u * k0)) & 7u) + 1u) * 0.125f; sB = d * (float)(2u * ((sw >> (3u * (k0 + 1u))) & 7u) + 1u) * 0.125f;
        const bd_u32 qs = bdm_ldu<false>(W, off + 4u * ib), hw = bdm_u16at<false>(W, off + 32u + 2u * ib);
#pragma unroll
        for (bd_u32 l = 0u; l < 4u; l++) {
            const bd_u32 h = (hw >> (4u * l)) & 15u, idx = ((qs >> (8u * l)) & 255u) | ((h & 7u) << 8);
            const int sg = (h & 8u) != 0u ? -1 : 1;
            q[2 * l] = bdm_iq1(__ldg(tab + BDT_IQ1S + 2u * idx), sg); q[2 * l + 1] = bdm_iq1(__ldg(tab + BDT_IQ1S + 2u * idx + 1u), sg);
        }
    }
}
static int gg_fast_env() { static int v = -1; if (v < 0) { const char *e = getenv("NC_GG_FAST"); v = !(e && *e == '0'); } return v; }
template <int TM>
__global__ void __launch_bounds__(256) k_tgemm_gg(GemmP p, int w2, const bd_u32 *__restrict__ tab) {
    constexpr int WR = TM / 32, WC = 8 / WR, NT = 128 / WC / 8;
    __shared__ __align__(16) int xsm[TM][TC_RS];
    __shared__ __align__(16) int wsm[128][TC_RS];
    __shared__ float wsc[128][4], wmn[128][2], xss[TM][2]; __shared__ int xsu[TM][2]; __shared__ int hdr[5];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3, o0 = blockIdx.x * 128;
    const int wr = w / WC, wc = w % WC;
    int4 it;
    if (p.ib) { const int i = p.ib[0] + (int)blockIdx.y; if (i >= p.ib[1]) return; it = p.items[i]; }   /* (the plan's count on the card) */
    else it = p.items[blockIdx.y];
    const int r0 = it.y, nr = it.z; const uint8_t *R = p.gw[it.x];
    if (tid < 5) hdr[tid] = ((const int32_t *)R)[tid];
    __syncthreads();
    const int fmt = 100 + (w2 ? hdr[1] : hdr[0]), rw = w2 ? hdr[3] : hdr[2];
    const uint8_t *Wb = R + (w2 ? (size_t)hdr[4] : (size_t)NC_GGH);
    const int ft = p.fast ? fmt - 100 : 0;   /* (NC_GG_FAST) the grid types through bdq_unit */
    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    const int I = p.I;
    for (int kk = 0; kk < I / 64; kk++) {
        {   /* a thread an output's 32-weight unit */
            const int ol = tid >> 1, h = tid & 1, o = o0 + ol;
            if (ft == 16 || ft == 17 || ft == 22 || ft == 18 || ft == 19 || ft == 29) {
                bd_u32 q[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float sA = 0.f, sB = 0.f;
                if (o < p.O) {
                    const bd_u32 *Wr = (const bd_u32 *)(Wb + (size_t)o * rw * 4), u = (bd_u32)(kk * 2 + h);
                    if (ft == 16) bdq_unit<16>(Wr, u, tab, q, sA, sB);
                    else if (ft == 17) bdq_unit<17>(Wr, u, tab, q, sA, sB);
                    else if (ft == 22) bdq_unit<22>(Wr, u, tab, q, sA, sB);
                    else if (ft == 18) bdq_unit<18>(Wr, u, tab, q, sA, sB);
                    else if (ft == 19) bdq_unit<19>(Wr, u, tab, q, sA, sB);
                    else bdq_unit<29>(Wr, u, tab, q, sA, sB);
                }
                *reinterpret_cast<int4 *>(&wsm[ol][h * 8]) = make_int4((int)q[0], (int)q[1], (int)q[2], (int)q[3]);
                *reinterpret_cast<int4 *>(&wsm[ol][h * 8 + 4]) = make_int4((int)q[4], (int)q[5], (int)q[6], (int)q[7]);
                wsc[ol][2 * h] = sA; wsc[ol][2 * h + 1] = sB; wmn[ol][h] = 0.f;
            } else {
            int wv[32]; float sA = 0.f, mA = 0.f, sB = 0.f, mB = 0.f;
            if (o < p.O) bdf_decode(fmt, (const bd_u32 *)(Wb + (size_t)o * rw * 4), (bd_u32)(kk * 2 + h), tab, wv, sA, mA, sB, mB);
            else {
#pragma unroll
                for (int i = 0; i < 32; i++) wv[i] = 0;
            }
            int q[8];
#pragma unroll
            for (int j = 0; j < 8; j++) q[j] = (wv[4 * j] & 255) | (wv[4 * j + 1] & 255) << 8 | (wv[4 * j + 2] & 255) << 16 | (wv[4 * j + 3] & 255) << 24;
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8]) = make_int4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<int4 *>(&wsm[ol][h * 8 + 4]) = make_int4(q[4], q[5], q[6], q[7]);
            wsc[ol][2 * h] = sA; wsc[ol][2 * h + 1] = sB; wmn[ol][h] = mA;
            (void)mB;
            }
        }
        for (int i = tid; i < TM * 4; i += 256) {
            const int rr = i >> 2, part = i & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; v = __ldg(reinterpret_cast<const int4 *>(p.xq + (size_t)src * I + kk * 64 + part * 16)); }
            *reinterpret_cast<int4 *>(&xsm[rr][part * 4]) = v;
        }
        for (int i = tid; i < TM * 2; i += 256) {
            const int rr = i >> 1, h = i & 1;
            float sv = 0.f; int su = 0;
            if (rr < nr) { const int src = p.xrow ? p.xrow[r0 + rr] : r0 + rr - p.rbase; sv = p.xs[(size_t)src * (I / 32) + 2 * kk + h]; su = p.xsum[(size_t)src * (I / 32) + 2 * kk + h]; }
            xss[rr][h] = sv; xsu[rr][h] = su;
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; b++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int r = wr * 32 + mt * 16 + g;
                a[mt][0] = xsm[r][b * 8 + t4]; a[mt][1] = xsm[r + 8][b * 8 + t4];
                a[mt][2] = xsm[r][b * 8 + 4 + t4]; a[mt][3] = xsm[r + 8][b * 8 + 4 + t4];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int n = wc * (NT * 8) + nt * 8 + g;
                const uint32_t b0 = wsm[n][b * 8 + t4], b1 = wsm[n][b * 8 + 4 + t4];
                const int c0 = wc * (NT * 8) + nt * 8 + 2 * t4;
                const float l0 = wsc[c0][2 * b], h0 = wsc[c0][2 * b + 1], l1 = wsc[c0 + 1][2 * b], h1 = wsc[c0 + 1][2 * b + 1];
                const float n0 = wmn[c0][b], n1 = wmn[c0 + 1][b];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                    mma_s8k16(cl, a[mt][0], a[mt][1], b0);
                    mma_s8k16(ch, a[mt][2], a[mt][3], b1);
                    const int r = wr * 32 + mt * 16 + g;
                    const float x0 = xss[r][b], x1 = xss[r + 8][b]; const float u0 = (float)xsu[r][b], u1 = (float)xsu[r + 8][b];
                    acc[mt][nt][0] += x0 * ((float)cl[0] * l0 + (float)ch[0] * h0 - n0 * u0);
                    acc[mt][nt][1] += x0 * ((float)cl[1] * l1 + (float)ch[1] * h1 - n1 * u0);
                    acc[mt][nt][2] += x1 * ((float)cl[2] * l0 + (float)ch[2] * h0 - n0 * u1);
                    acc[mt][nt][3] += x1 * ((float)cl[3] * l1 + (float)ch[3] * h1 - n1 * u1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int rr = wr * 32 + mt * 16 + g + 8 * hh;
            if (rr >= nr) continue;
            const int orow = p.yrow ? p.yrow[r0 + rr] : r0 + rr - p.rbase;
            float *yr = p.y + (size_t)orow * p.O;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int o = o0 + wc * (NT * 8) + nt * 8 + 2 * t4;
                if (o < p.O) ep_store(yr, o, acc[mt][nt][2 * hh], p.ep, p.c);
                if (o + 1 < p.O) ep_store(yr, o + 1, acc[mt][nt][2 * hh + 1], p.ep, p.c);
            }
        }
}
/* (NC_PF_IQ) the prompt's grid-type experts as a tensor-core chain: a block 128 outputs (a warp 16 rows, the MMA's A), an
 * item's 8 NT rows of x its B (in shared memory, K in chunks of TIQ_KC), each lane's A words decoded straight into
 * registers (bd_mmq_own's: lane t of a quad the words 4t / 16 + 4t of a step, or 8t .. 8t + 7 for IQ2_XXS and
 * IQ3_XXS), a super-block's 8 steps unrolled so their loads are in flight together, no stage through shared memory and
 * no barrier a step. IQ1_M's words written here the same way (bd_mmq_own has none). The sums: a scale per 16 or 32 */
constexpr int TIQ_KC = 1024;
__device__ __forceinline__ void tiq_iq1m(const bd_u32 *__restrict__ W, bd_u32 base, int jj, int t, const bd_u32 *__restrict__ gr, bd_u32 &A0, bd_u32 &A1, float *p) {
    const bd_u32 ib = (bd_u32)jj, l0 = (bd_u32)t >> 1, h = (bd_u32)t & 1u;
    const bd_u32 s01 = bdm_ldu<false>(W, base + 48u), s23 = bdm_ldu<false>(W, base + 52u);
    const bd_u32 s0 = s01 & 0xFFFFu, s1 = s01 >> 16, s2 = s23 & 0xFFFFu, s3 = s23 >> 16;
    const float d = bd_h2f((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
    const bd_u32 sw = ib < 2u ? s0 : ib < 4u ? s1 : ib < 6u ? s2 : s3, k0 = 2u * (ib & 1u);
    p[0] = d * (float)(2u * ((sw >> (3u * k0)) & 7u) + 1u) * 0.125f; p[1] = d * (float)(2u * ((sw >> (3u * (k0 + 1u))) & 7u) + 1u) * 0.125f;
    const bd_u32 qs = bdm_ldu<false>(W, base + 4u * ib), hw = bdm_u16at<false>(W, base + 32u + 2u * ib);
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const bd_u32 l = l0 + 2u * (bd_u32)r, h4 = (hw >> (4u * l)) & 15u, idx = ((qs >> (8u * l)) & 255u) | ((h4 & 7u) << 8);
        const bd_u32 v = bdm_iq1(__ldg(gr + 2u * idx + h), (h4 & 8u) != 0u ? -1 : 1);
        if (r) A1 = v; else A0 = v;
    }
}
template <int T, int NT, int KC = TIQ_KC>
__device__ __forceinline__ void tiq_steps(const bd_u32 *__restrict__ Wa, const bd_u32 *__restrict__ Wb, const BdTabs &tb, int u0, int nu, int t4, int g,
                                          const int8_t (*xsm)[KC + 16], const float (*xss)[KC / 32], int ntl, float (&acc)[NT][4]) {
    constexpr bd_u32 SBB = T == 29 ? 56u : (bd_u32)bd_mq_sb(T);
    constexpr bool TWO = T == 17 || T == 19 || T == 22 || T == 29;
    for (int s8 = 0; s8 < nu; s8 += 8) {
        const bd_u32 base = (bd_u32)((u0 + s8) >> 3) * SBB;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
            const int s = s8 + jj;
            bd_u32 A0a, A1a, A0b, A1b; float pa[4], pb[4];
            if (T == 29) { tiq_iq1m(Wa, base, jj, t4, tb.grid, A0a, A1a, pa); tiq_iq1m(Wb, base, jj, t4, tb.grid, A0b, A1b, pb); }
            else { bd_mmq_own<T, false>(Wa, base, jj, t4, tb, A0a, A1a, pa); bd_mmq_own<T, false>(Wb, base, jj, t4, tb, A0b, A1b, pb); }
            if (T == 19) { pa[1] = pa[0]; pb[1] = pb[0]; }
#pragma unroll
            for (int n = 0; n < NT; n++) {
                if (n < ntl) {
                    const int8_t *xr = xsm[n * 8 + g] + s * 32;
                    const float dx0 = xss[n * 8 + 2 * t4][s], dx1 = xss[n * 8 + 2 * t4 + 1][s];
                    if (TWO) {
                        const bd_u32 b0 = *reinterpret_cast<const bd_u32 *>(xr + 4 * t4), b1 = *reinterpret_cast<const bd_u32 *>(xr + 16 + 4 * t4);
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        bd_mma16(c0, A0a, A0b, b0); bd_mma16(c1, A1a, A1b, b1);
                        acc[n][0] += dx0 * (pa[0] * (float)c0[0] + pa[1] * (float)c1[0]); acc[n][1] += dx1 * (pa[0] * (float)c0[1] + pa[1] * (float)c1[1]);
                        acc[n][2] += dx0 * (pb[0] * (float)c0[2] + pb[1] * (float)c1[2]); acc[n][3] += dx1 * (pb[0] * (float)c0[3] + pb[1] * (float)c1[3]);
                    } else {
                        const int2 bh = *reinterpret_cast<const int2 *>(xr + 8 * t4);
                        int c[4] = {0, 0, 0, 0};
                        bd_mma32(c, A0a, A0b, A1a, A1b, (bd_u32)bh.x, (bd_u32)bh.y);
                        acc[n][0] += dx0 * pa[0] * (float)c[0]; acc[n][1] += dx1 * pa[0] * (float)c[1];
                        acc[n][2] += dx0 * pb[0] * (float)c[2]; acc[n][3] += dx1 * pb[0] * (float)c[3];
                    }
                }
            }
        }
    }
}
__host__ __device__ constexpr bool tiq_has(int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 22 || t == 29; }
template <int NT>
__global__ void __launch_bounds__(256) k_tgemm_iq(GemmP p, int w2, const bd_u32 *__restrict__ tab) {
    constexpr int R = 8 * NT, KC = NT >= 8 ? 512 : TIQ_KC;   /* (64 rows: K in chunks of 512, the static shared memory under 48 KB) */
    __shared__ __align__(16) int8_t xsm[R][KC + 16];
    __shared__ float xss[R][KC / 32];
    __shared__ __align__(16) bd_u32 ksm[256];
    __shared__ int hdr[5], src[R];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    int4 it;
    if (p.ib) { const int i = p.ib[0] + (int)blockIdx.y; if (i >= p.ib[1]) return; it = p.items[i]; }
    else it = p.items[blockIdx.y];
    const int r0 = it.y, nr = it.z; const uint8_t *Rp = p.gw[it.x];
    if (tid < 5) hdr[tid] = ((const int32_t *)Rp)[tid];
    if (tid < R) src[tid] = tid < nr ? (p.xrow ? p.xrow[r0 + tid] : r0 + tid - p.rbase) : -1;
    for (int i = tid; i < 128; i += 256) { const bd_u32 s8 = __ldg(tab + BDT_KSIGNS + i); ksm[2 * i] = bdi_smask(s8 & 15u); ksm[2 * i + 1] = bdi_smask((s8 >> 4) & 15u); }
    __syncthreads();
    const int ft = w2 ? hdr[1] : hdr[0], rw = w2 ? hdr[3] : hdr[2];
    const uint8_t *Wbase = Rp + (w2 ? (size_t)hdr[4] : (size_t)NC_GGH);
    const int I = p.I, o0 = blockIdx.x * 128 + warp * 16, oa = min(o0 + g, p.O - 1), ob = min(o0 + g + 8, p.O - 1);
    const bd_u32 *Wa = (const bd_u32 *)(Wbase + (size_t)oa * rw * 4), *Wb = (const bd_u32 *)(Wbase + (size_t)ob * rw * 4);
    BdTabs tb = {ft == 19 || ft == 29 ? tab + BDT_IQ1S : tab + bd_grid_base(ft), tab + BDT_KSIGNS, nullptr, tab, ksm};
    const int ntl = (nr + 7) >> 3;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    for (int kc = 0; kc < I; kc += KC) {
        const int kl = min(KC, I - kc);
        if (kc) __syncthreads();
        for (int i = tid; i < R * (KC / 16); i += 256) {
            const int r = i / (KC / 16), c = i - r * (KC / 16);
            int4 v = make_int4(0, 0, 0, 0);
            if (src[r] >= 0 && c * 16 < kl) v = __ldg(reinterpret_cast<const int4 *>(p.xq + (size_t)src[r] * I + kc + c * 16));
            *reinterpret_cast<int4 *>(&xsm[r][c * 16]) = v;
        }
        for (int i = tid; i < R * (KC / 32); i += 256) {
            const int r = i / (KC / 32), u = i - r * (KC / 32);
            xss[r][u] = src[r] >= 0 && u * 32 < kl ? p.xs[(size_t)src[r] * (I / 32) + kc / 32 + u] : 0.f;
        }
        __syncthreads();
        const int u0 = kc / 32, nu = kl / 32;
        switch (ft) {
            case 16: tiq_steps<16, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
            case 17: tiq_steps<17, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
            case 18: tiq_steps<18, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
            case 19: tiq_steps<19, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
            case 22: tiq_steps<22, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
            default: tiq_steps<29, NT, KC>(Wa, Wb, tb, u0, nu, t4, g, xsm, xss, ntl, acc); break;
        }
    }
    if (p.yq) {   /* (w1, NC_PF_HQ) the activated outputs through shared memory (x's, read by now), then k_q8's blocks of 32 */
        float (*hsm)[128] = reinterpret_cast<float (*)[128]>(&xsm[0][0]);
        constexpr int PT = NT > 8 ? 8 : NT;   /* (the tiles a pass: 64 rows of floats in x's shared memory) */
#pragma unroll
        for (int h = 0; h < NT; h += PT) {
        __syncthreads();
#pragma unroll
        for (int n = h; n < h + PT; n++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int tk = (n - h) * 8 + 2 * t4 + (j & 1);
                hsm[tk][warp * 16 + g + (j >> 1) * 8] = relu2c(acc[n][j], p.c);
            }
        __syncthreads();
        for (int b = warp; b < min(nr - h * 8, PT * 8) * 4; b += 8) {
            const int tk = h * 8 + (b >> 2), orow = p.yrow ? p.yrow[r0 + tk] : r0 + tk - p.rbase;
            const float v = hsm[b >> 2][(b & 3) * 32 + lane];
            const float am = wmax(fabsf(v)), sc = am / 127.f;
            const int q = sc > 0.f ? __float2int_rn(v / sc) : 0;
            const size_t at = (size_t)orow * p.O + blockIdx.x * 128 + (b & 3) * 32;
            p.yq[at + lane] = (int8_t)q;
            const float sq = wsum((float)q);
            if (!lane) { p.ys[at / 32] = sc; p.ysum[at / 32] = (int)sq; }
        }
        }
        return;
    }
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int tk = n * 8 + 2 * t4 + (j & 1), o = o0 + g + (j >> 1) * 8;
            if (tk >= nr || o >= p.O) continue;
            const int orow = p.yrow ? p.yrow[r0 + tk] : r0 + tk - p.rbase;
            ep_store(p.y + (size_t)orow * p.O, o, acc[n][j], p.ep, p.c);
        }
}
#define NC_HAVE_GG_GEMM 1
#endif
/* every expert resident (NC_PACK) and the products as the file has them: a layer's groups planned on the card from its
 * picks, no host wait for the routing. Rows grouped by expert (an expert's in any order: a row's products its own),
 * items of at most mtm rows cut at the batches' Rcap rows, ib[b] a batch's first item, ib[nbat] their count */
__global__ void __launch_bounds__(1024) k_pf_plan(const float *route, int ns, int K, int E, int mtm, int Rcap, const int *tab, const uint8_t *slots,
                                                  const size_t *off, size_t sb, uint32_t *use, int *row_tok, int *row_ent, int4 *items, const uint8_t **gp, int *ib) {
    __shared__ int cnt[1024], rbeg[1024], ibeg[1024], fill[1024];
    const int tid = threadIdx.x, ent = ns * K;
    for (int e = tid; e < E; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < ent; i += blockDim.x) { const int t = i / K; atomicAdd(&cnt[((const int *)route)[t * 2 * KMAX + (i - t * K)]], 1); }
    __syncthreads();
    if (!tid) {
        int r = 0, it = 0;
        for (int e = 0; e < E; e++) {
            rbeg[e] = r; ibeg[e] = it;
            for (int a = r, b = r + cnt[e]; a < b; it++) a = min(b, min(a + mtm, (a / Rcap + 1) * Rcap));
            r += cnt[e];
        }
        ib[(ent + Rcap - 1) / Rcap] = it;
    }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const int s = tab[e]; gp[e] = slots + (off ? off[s] : (size_t)s * sb);
        use[e] += cnt[e];
        int it = ibeg[e];
        for (int a = rbeg[e], b = rbeg[e] + cnt[e]; a < b; it++) {
            const int l = min(b, min(a + mtm, (a / Rcap + 1) * Rcap));
            items[it] = make_int4(e, a, l - a, 0);
            if (a % Rcap == 0) ib[a / Rcap] = it;
            a = l;
        }
    }
    for (int i = tid; i < ent; i += blockDim.x) {
        const int t = i / K, e = ((const int *)route)[t * 2 * KMAX + (i - t * K)], r = rbeg[e] + atomicAdd(&fill[e], 1);
        row_tok[r] = t; row_ent[r] = i;
    }
}
/* ---- the prompt's dense products on int8 tensor cores, 128 x 128 tiles, 64 inputs a stage in three stages of cp.async:
 * the 4-bit weights made int8 once (k_w4to8) into a cache of the decoded matrices the prompt keeps for its blocks, their
 * 64-group scales read as they are; the input rows int8 with a scale a 128 (k_ppq); the int32 sums of a stage scaled once
 * (sm_80 and later, CUDA; NC_PP_GEMM=0 the earlier products) ---- */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
#define PPG_BM 128
#define PPG_BN 128
#define PPG_TILE (128 * 64)
#define PPG_STAGES 3
#define PPG_GRP 8
#define PPG_STAGE_BYTES (2 * PPG_TILE + 2 * 128 * 4)
__device__ __forceinline__ uint32_t ppg_smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ppg_cp16(uint32_t dst, const void *src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#endif
}
__device__ __forceinline__ void ppg_cp4(uint32_t dst, const void *src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(ok ? 4 : 0) : "memory");
#endif
}
__device__ __forceinline__ void ppg_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void ppg_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ppg_ldsm4(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}
__device__ __forceinline__ void ppg_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
/* the int32 of a stage (|v| <= 64 * 127 * 8 < 2^22) to float through the 1.5 * 2^23 bias */
__device__ __forceinline__ float ppg_i2f(int v) { return __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.f; }
/* a 4-bit matrix (two weights a byte, the even one low, nibble - 8) to int8, a thread four bytes */
__global__ void k_w4to8(const uint32_t *__restrict__ q, uint2 *__restrict__ o, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint32_t w = q[i];
    const uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    uint32_t a = __byte_perm(lo, hi, 0x5140), b = __byte_perm(lo, hi, 0x7362);
    a = __vsub4(a, 0x08080808u); b = __vsub4(b, 0x08080808u);
    o[i] = make_uint2(a, b);
}
/* the rows int8, a scale a 128 inputs: a warp a (row, 128-block), four inputs a lane */
__global__ void k_ppq(const float *__restrict__ x, int M, int K, int8_t *__restrict__ xq, float *__restrict__ xs) {
    const int lane = threadIdx.x & 31; const long long nch = K >> 7, total = (long long)M * nch;
    for (long long it = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += (long long)gridDim.x * 8) {
        const long long r = it / nch, ch = it - r * nch;
        const size_t off = (size_t)r * K + (size_t)ch * 128 + lane * 4;
        const float4 v = *reinterpret_cast<const float4 *>(x + off);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float inv = m > 0.f ? 127.f / m : 0.f;
        const float vv[4] = {v.x, v.y, v.z, v.w}; uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) { int c = __float2int_rn(vv[i] * inv); c = max(-127, min(127, c)); w |= (uint32_t)(c & 255) << (8 * i); }
        *reinterpret_cast<uint32_t *>(xq + off) = w;
        if (lane == 0) xs[it] = m > 0.f ? m / 127.f : 1.f;
    }
}
/* y[M, N] (=, relu2c, +=) (xq * xs) . (wq * ws)^T; the tiles in groups of 8 along M that share a column block in L2 */
__global__ void __launch_bounds__(256, 1) k_ppgemm(const int8_t *__restrict__ ah, const float *__restrict__ xs, const int8_t *__restrict__ wq,
                                                    const float *__restrict__ wsc, int M, int N, int K, float *__restrict__ y, int ep, float cc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t pps[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3, g = lane >> 2, t4 = lane & 3;
    const int num_m = (M + PPG_BM - 1) / PPG_BM, num_n = (N + PPG_BN - 1) / PPG_BN, grp_sz = PPG_GRP * num_n;
    const int grp_id = blockIdx.x / grp_sz, first_m = grp_id * PPG_GRP, cur_m = min(PPG_GRP, num_m - first_m), in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + in_grp % cur_m, bn = in_grp / cur_m, m0 = bm * PPG_BM, n0 = bn * PPG_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sb0 = ppg_smem(pps);
    auto load = [&](int st, int kb) {
        const uint32_t sb = sb0 + st * PPG_STAGE_BYTES;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int idx = tid + it * 256, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row; const bool okm = gm < M;
            ppg_cp16(sb + so, ah + (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16, okm);
            const int gn = n0 + row; const bool okn = gn < N;
            ppg_cp16(sb + PPG_TILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc = sb + 2 * PPG_TILE;
        if (tid < 128) { const int gm = m0 + tid; const bool ok = gm < M; ppg_cp4(sc + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok); }
        else { const int r = tid - 128, gn = n0 + r; const bool ok = gn < N; ppg_cp4(sc + 512 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok); }
    };
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int st = 0; st < PPG_STAGES - 1; st++) { if (st < KB) load(st, st); ppg_commit(); }
    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; kb++) {
        ppg_wait<PPG_STAGES - 2>();
        __syncthreads();
        { const int nk = kb + PPG_STAGES - 1; if (nk < KB) load(nk % PPG_STAGES, nk); ppg_commit(); }
        const uint32_t sb = sb0 + (kb % PPG_STAGES) * PPG_STAGE_BYTES;
        const float *sxs = reinterpret_cast<const float *>(pps + (kb % PPG_STAGES) * PPG_STAGE_BYTES + 2 * PPG_TILE), *sws = sxs + 128;
        int t[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) t[i][j][e] = 0;
        uint32_t b[2][4][2];
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int np = 0; np < 2; np++) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr, c = ks * 2 + (lmi & 1);
                ppg_ldsm4(sb + PPG_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t a[4];
                const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr, c = ks * 2 + (lmi >> 1);
                ppg_ldsm4(sb + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
#pragma unroll
                for (int j = 0; j < 4; j++) ppg_mma(t[i][j], a, b[ks][j][0], b[ks][j][1]);
            }
        float swc[4][2];
#pragma unroll
        for (int j = 0; j < 4; j++) { const int c = wn * 32 + j * 8 + 2 * t4; swc[j][0] = sws[c]; swc[j][1] = sws[c + 1]; }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r = wm * 64 + i * 16 + g; const float s0 = sxs[r], s1 = sxs[r + 8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[i][j][0] = fmaf(ppg_i2f(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(ppg_i2f(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(ppg_i2f(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(ppg_i2f(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
    }
    ppg_wait<0>();
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row >= M) continue;
                float *yr = y + (size_t)row * N;
                if (col < N) ep_store(yr, col, acc[i][j][2 * h], ep, cc);
                if (col + 1 < N) ep_store(yr, col + 1, acc[i][j][2 * h + 1], ep, cc);
            }
        }
#endif
}
/* the decoded matrices' cache (NC_PP_WCACHE_MB, 192): a matrix's int8 form made once while it stays, the cache emptied
 * when one does not fit (the stream's order keeps the products that read it ahead of the decode that overwrites it) */
static struct { int on, sm80; int8_t *w8; float *s8; size_t cap, used; std::vector<std::pair<const uint8_t *, size_t>> at; int8_t *xq; float *xs; size_t xcap; } PPG;
/* a gg matrix's rows (rw words each, ggml type fmt - 100) as int8 with a scale a 64 inputs, k_ppgemm's form: a thread a
 * 64, its two units decoded (bdf_decode) */
__global__ void k_gg2i8(const uint8_t *__restrict__ W, int rw, int fmt, const bd_u32 *__restrict__ tab, int O, int I, int8_t *__restrict__ w8, float *__restrict__ s8) {
    const int ng = I / 64;
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)O * ng) return;
    const int r = (int)(g / ng), k = (int)(g % ng);
    const bd_u32 *R = (const bd_u32 *)(W + (size_t)r * rw * 4);
    float v[64], am = 0.f;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int wv[32]; float sA, mA, sB, mB;
        bdf_decode(fmt, R, (bd_u32)(2 * k + h), tab, wv, sA, mA, sB, mB);
#pragma unroll
        for (int i = 0; i < 32; i++) { const float x = i < 16 ? sA * (float)wv[i] - mA : sB * (float)wv[i] - mB; v[h * 32 + i] = x; am = fmaxf(am, fabsf(x)); }
    }
    float sc = am / 127.f; if (sc < 1e-12f) sc = 1e-12f;
    const float inv = 1.f / sc;
    int8_t *o = w8 + (size_t)r * I + (size_t)k * 64;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
        int q[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { const int t = __float2int_rn(v[i + j] * inv); q[j] = t < -127 ? -127 : t > 127 ? 127 : t; }
        *(char4 *)(o + i) = make_char4((signed char)q[0], (signed char)q[1], (signed char)q[2], (signed char)q[3]);
    }
    s8[(size_t)r * ng + k] = sc;
}
/* (NC_PP_GATES) a float matrix's rows as int8 with a scale a 64 inputs (k_gg2i8's form): the GDP's decay and beta
 * projections in the prompt's int8 products, as the other projections of the mixer's input */
__global__ void k_f2i8(const float *__restrict__ W, int O, int I, int8_t *__restrict__ w8, float *__restrict__ s8) {
    const int ng = I / 64;
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)O * ng) return;
    const int r = (int)(g / ng), k = (int)(g % ng);
    const float *v = W + (size_t)r * I + (size_t)k * 64;
    float am = 0.f;
    for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(v[i]));
    float sc = am / 127.f; if (sc < 1e-12f) sc = 1e-12f;
    const float inv = 1.f / sc;
    int8_t *o = w8 + (size_t)r * I + (size_t)k * 64;
    for (int i = 0; i < 64; i++) { const int t = __float2int_rn(v[i] * inv); o[i] = (int8_t)(t < -127 ? -127 : t > 127 ? 127 : t); }
    s8[(size_t)r * ng + k] = sc;
}
static int g_ppg_f32;
static bool dm_gg(const DMat &m) {
    if (m.np) { for (int i = 0; i < m.np; i++) if (!dm_gg(m.pt[i])) return false; return true; }
    return m.kind >= NC_GGML;
}
static bool ppg_gemm(float *y, const float *x, const DMat &m, int nt, int ep) {
    if (PPG.on < 0) return false;
    if (!PPG.on) {
        const char *e = getenv("NC_PP_GEMM"); int dev = 0, mj = 0;
        cudaGetDevice(&dev); cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        if ((e && !atoi(e)) || mj < 8) { PPG.on = -1; return false; }
        const char *c = getenv("NC_PP_WCACHE_MB"); PPG.cap = (size_t)(c ? atoi(c) : 192) << 20;
        if (cudaMalloc((void **)&PPG.w8, PPG.cap) != cudaSuccess || cudaMalloc((void **)&PPG.s8, PPG.cap / 16) != cudaSuccess) { cudaGetLastError(); PPG.on = -1; return false; }
        CK(cudaFuncSetAttribute(k_ppgemm, cudaFuncAttributeMaxDynamicSharedMemorySize, PPG_STAGES * PPG_STAGE_BYTES));
        PPG.on = 1;
        fprintf(stderr, "nemochonk cuda: the prompt's dense products on int8 tiles of 128 x 128, the 4-bit matrices made int8 in a cache of %zu MB (NC_PP_GEMM=0: the earlier products)\n", PPG.cap >> 20);
    }
    const bool f32 = g_ppg_f32 && m.kind == 32 && !m.np && m.f;
    const bool gg = f32 || dm_gg(m);
    if ((m.kind != 4 && !gg) || nt < 64 || m.I % 128 || m.O % 8) return false;
    const size_t wb = (size_t)m.O * m.I;
    if (wb > PPG.cap) return false;
    const size_t need = (size_t)nt * m.I;
    if (need > PPG.xcap) {
        if (PPG.xq) { CK(cudaStreamSynchronize(D.st)); CK(cudaFree(PPG.xq)); CK(cudaFree(PPG.xs)); }
        PPG.xcap = need + need / 4;
        if (cudaMalloc((void **)&PPG.xq, PPG.xcap) != cudaSuccess || cudaMalloc((void **)&PPG.xs, PPG.xcap / 128 * 4) != cudaSuccess) {
            cudaGetLastError(); PPG.xq = nullptr; PPG.xs = nullptr; PPG.xcap = 0; return false;
        }
    }
    const int8_t *w8 = nullptr; const float *ws = m.s;
    const uint8_t *key = m.np ? m.pt[0].q : f32 ? (const uint8_t *)m.f : m.q;
    for (auto &a : PPG.at) if (a.first == key) { w8 = PPG.w8 + a.second; if (gg) ws = PPG.s8 + a.second / 64; break; }
    if (!w8) {
        if (PPG.used + wb > PPG.cap) { PPG.at.clear(); PPG.used = 0; }
        w8 = PPG.w8 + PPG.used; if (gg) ws = PPG.s8 + PPG.used / 64; PPG.at.push_back({key, PPG.used}); PPG.used += (wb + 255) & ~(size_t)255;
        if (f32) {
            const size_t ngr = (size_t)m.O * (m.I / 64);
            k_f2i8<<<(unsigned)((ngr + 127) / 128), 128, 0, D.st>>>(m.f, m.O, m.I, (int8_t *)w8, (float *)ws);
        } else if (gg) {
            const int n = m.np ? m.np : 1; size_t r0 = 0;
            for (int i = 0; i < n; i++) {
                const DMat &x = m.np ? m.pt[i] : m; const size_t ngr = (size_t)x.O * (x.I / 64);
                k_gg2i8<<<(unsigned)((ngr + 127) / 128), 128, 0, D.st>>>(x.q, x.rw, 100 + x.kind - NC_GGML, g_gtab, x.O, x.I,
                                                                     (int8_t *)w8 + r0 * m.I, (float *)ws + r0 * (m.I / 64));
                r0 += x.O;
            }
        } else {
            const size_t n4 = wb / 8;
            k_w4to8<<<(unsigned)((n4 + 255) / 256), 256, 0, D.st>>>((const uint32_t *)m.q, (uint2 *)w8, n4);
        }
    }
    const long long items = (long long)nt * (m.I / 128);
    k_ppq<<<(unsigned)std::min<long long>((items + 7) / 8, 1 << 20), 256, 0, D.st>>>(x, nt, m.I, PPG.xq, PPG.xs);
    const int nblk = ((nt + PPG_BM - 1) / PPG_BM) * ((m.O + PPG_BN - 1) / PPG_BN);
    k_ppgemm<<<nblk, 256, PPG_STAGES * PPG_STAGE_BYTES, D.st>>>(PPG.xq, PPG.xs, (const int8_t *)w8, ws, nt, m.O, m.I, y, ep, g_m->clamp);
    return true;
}
/* the prompt's float matrices (the router's gate, the GDP gates) on TF32 tensor cores: 64 x 64 tiles, 32 inputs a stage,
 * m16n8k8 (NC_TF32=0: k_sgemm's float products); each input split in a TF32 part and the TF32 of what it leaves, three
 * products (big x big, big x small, small x big) for a float's precision: the router picks the experts it picked */
__device__ __forceinline__ uint32_t tf32_of(float f) { uint32_t r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f)); return r; }
__global__ void __launch_bounds__(128) k_tfgemm(float *__restrict__ y, const float *__restrict__ x, const float *__restrict__ w, int M, int N, int K, int ep, float cc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float xs[64][36], ws[64][36];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1, g = lane >> 2, t4 = lane & 3;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int idx = tid + it * 128, r = idx >> 3, c = (idx & 7) * 4;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
            if (m0 + r < M && k0 + c < K) a = *reinterpret_cast<const float4 *>(x + (size_t)(m0 + r) * K + k0 + c);
            if (n0 + r < N && k0 + c < K) b = *reinterpret_cast<const float4 *>(w + (size_t)(n0 + r) * K + k0 + c);
            *reinterpret_cast<float4 *>(&xs[r][c]) = a; *reinterpret_cast<float4 *>(&ws[r][c]) = b;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            uint32_t a[2][4], al[2][4], b[4][2], bl[4][2];
#define NC_TFSPLIT(v, hi, lo) { const float f_ = (v); hi = tf32_of(f_); lo = tf32_of(f_ - __uint_as_float(hi)); }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int r = wm * 32 + i * 16 + g;
                NC_TFSPLIT(xs[r][kk + t4], a[i][0], al[i][0]); NC_TFSPLIT(xs[r + 8][kk + t4], a[i][1], al[i][1]);
                NC_TFSPLIT(xs[r][kk + t4 + 4], a[i][2], al[i][2]); NC_TFSPLIT(xs[r + 8][kk + t4 + 4], a[i][3], al[i][3]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) { const int n = wn * 32 + j * 8 + g; NC_TFSPLIT(ws[n][kk + t4], b[j][0], bl[j][0]); NC_TFSPLIT(ws[n][kk + t4 + 4], b[j][1], bl[j][1]); }
#undef NC_TFSPLIT
#define NC_TFMMA(A, B) asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                                 : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                                 : "r"(A[i][0]), "r"(A[i][1]), "r"(A[i][2]), "r"(A[i][3]), "r"(B[j][0]), "r"(B[j][1]))
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) { NC_TFMMA(al, b); NC_TFMMA(a, bl); NC_TFMMA(a, b); }
#undef NC_TFMMA
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int row = m0 + wm * 32 + i * 16 + g + 8 * h;
                if (row >= M) continue;
                float *yr = y + (size_t)row * N;
                if (col < N) ep_store(yr, col, acc[i][j][2 * h], ep, cc);
                if (col + 1 < N) ep_store(yr, col + 1, acc[i][j][2 * h + 1], ep, cc);
            }
        }
#endif
}
static bool tf_gemm(float *y, const float *x, const DMat &m, int nt, int ep) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("NC_TF32"); int dev = 0, mj = 0;
        cudaGetDevice(&dev); cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        on = mj >= 8 && !(e && !atoi(e));
    }
    if (!on || m.kind != 32 || nt < 16 || m.I % 4) return false;
    k_tfgemm<<<dim3((m.O + 63) / 64, (nt + 63) / 64), 128, 0, D.st>>>(y, x, m.f, nt, m.O, m.I, ep, g_m->clamp);
    return true;
}
#else
static bool ppg_gemm(float *, const float *, const DMat &, int, int) { return false; }
static bool tf_gemm(float *, const float *, const DMat &, int, int) { return false; }
#endif
/* t's [nt, Op] into y's columns off .. off + Op of [nt, O] */
__global__ void k_cols(float *y, const float *t, int nt, int O, int Op, int off) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)nt * Op) return;
    y[(i / Op) * O + off + i % Op] = t[i];
}
__global__ void k_ep2(float *y, const float *t, size_t n, int ep, float c) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = ep == EP_ADD ? y[i] + t[i] : ep == EP_RELU2C ? relu2c(t[i], c) : t[i];
}
static void gemm_b(float *y, const float *x, const DMat &m, int nt, int ep = EP_STORE);
/* a gg matrix (or one of parts) where the int8 tiles do not take it: bd_gemv_launch's rows, the parts one at a time */
static void gemm_gg_fb(float *y, const float *x, const DMat &m, int nt, int ep) {
    static float *tb[2]; static size_t tc[2];
    auto buf = [&](int i, size_t n) { if (n > tc[i]) { CK(cudaStreamSynchronize(D.st)); if (tb[i]) CK(cudaFree(tb[i])); tb[i] = (float *)dmalloc(n * 4); tc[i] = n; } return tb[i]; };
    float *t = buf(0, (size_t)nt * m.O);
    if (m.np) {
        for (int i = 0, o = 0; i < m.np; o += m.pt[i].O, i++) {
            float *tp = buf(1, (size_t)nt * m.pt[i].O);
            gemm_b(tp, x, m.pt[i], nt, EP_STORE);
            const size_t n = (size_t)nt * m.pt[i].O;
            k_cols<<<(unsigned)((n + 255) / 256), 256, 0, D.st>>>(t, tp, nt, m.O, m.pt[i].O, o);
        }
    } else {
        if (!g_smem_max) { int dv = 0, v = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dv); g_smem_max = (size_t)v; }
        if (!bd_gemv_launch(t, x, (const bd_u32 *)m.q, g_gtab, 100 + m.kind - NC_GGML, m.I, m.O, m.rw, nt, g_smem_max, 0, D.st)) {
            fprintf(stderr, "nemochonk cuda: no product for ggml type %d of %d inputs\n", m.kind - NC_GGML, m.I); exit(1);
        }
    }
    const size_t n = (size_t)nt * m.O;
    k_ep2<<<(unsigned)((n + 255) / 256), 256, 0, D.st>>>(y, t, n, ep, g_m->clamp);
}
static void gemm_b(float *y, const float *x, const DMat &m, int nt, int ep) {
    if (ppg_gemm(y, x, m, nt, ep)) return;
    if (m.np || m.kind >= NC_GGML) { gemm_gg_fb(y, x, m, nt, ep); return; }
    if (tf_gemm(y, x, m, nt, ep)) return;
    if (m.kind == 4) {
        const int n32 = nt * m.I / 32;
        if (D.gemm_tc) k_q8<<<(n32 + 7) / 8, 256, 0, D.st>>>(x, n32 * 32, PF.xq, PF.xs, PF.xsum);
        else k_q8p<<<(n32 + 7) / 8, 256, 0, D.st>>>(x, n32, PF.xq, PF.xs, PF.xsum);
        GemmP p = {}; p.xq = PF.xq; p.xs = PF.xs; p.xsum = PF.xsum; p.y = y; p.I = m.I; p.O = m.O; p.nrows = nt; p.ep = ep; p.c = g_m->clamp; p.w = m.q; p.s = m.s;
        if (D.gemm_tc && D.gemm_db) k_tgemm_tc2<64, false><<<dim3((m.O + 127) / 128, (nt + 63) / 64), 256, 0, D.st>>>(p);
        else if (D.gemm_tc) k_tgemm_tc<64, false><<<dim3((m.O + 127) / 128, (nt + 63) / 64), 256, 0, D.st>>>(p);
        else k_tgemm<32, false><<<dim3((m.O + 63) / 64, (nt + 31) / 32), 256, 0, D.st>>>(p);
    } else if (m.kind == 16 && D.sgemm && m.I % 16 == 0) k_sgemm<true><<<dim3((m.O + 63) / 64, (nt + 63) / 64), 256, 0, D.st>>>(y, x, m.q, nt, m.O, m.I);
    else if (m.kind == 32 && D.sgemm && m.I % 16 == 0) k_sgemm<false><<<dim3((m.O + 63) / 64, (nt + 63) / 64), 256, 0, D.st>>>(y, x, m.f, nt, m.O, m.I);
    else if (m.kind == 16) k_gemv_bf16<<<dim3((m.O + 7) / 8, nt), 256, (size_t)m.I * 4, D.st>>>(y, x, (const uint16_t *)m.q, m.O, m.I);
    else if (m.kind == 32) k_gemv_f32<<<dim3((m.O + 7) / 8, nt), 256, (size_t)m.I * 4, D.st>>>(y, x, m.f, m.O, m.I);
    else { fprintf(stderr, "nemochonk cuda: no batched product for kind %d\n", m.kind); exit(1); }
}

/* the prompt's tokens toks[0..n) from position m->pos; the logits are the caller's next step's */
extern "C" void nc_cuda_prefill(NcModel *m, const int *toks, int n) {
    const int Dm = m->dim, K = m->topk;
    nc_promo_flush(m);   /* the promotions' copies done before the prompt borrows slots */
    if (!PF.C) {
        const char *e = getenv("NC_PCHUNK"); PF.C = e ? atoi(e) : 512; if (PF.C < 32) PF.C = 32;
        e = getenv("NC_PSUPER"); PF.route_n = e ? atoi(e) : 16384; if (PF.route_n < PF.C) PF.route_n = PF.C;
        e = getenv("NC_PRING"); PF.Rmax = PF.R = e ? atoi(e) : 64; if (PF.R < 1) PF.Rmax = PF.R = 1;
        e = getenv("NC_PROWS"); PF.Rcap = e ? atoi(e) : 16384; if (PF.Rcap < PF.C * K) PF.Rcap = PF.C * K;
        CK(cudaHostAlloc((void **)&PF.h_emb, (size_t)PF.C * Dm * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.d_emb, PF.h_emb, 0));
        CK(cudaHostAlloc((void **)&PF.h_route, (size_t)PF.route_n * 2 * KMAX * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.d_route, PF.h_route, 0));
        const size_t NE = (size_t)PF.route_n * K;
        PF.plan_bytes = 8 * NE + 16 * (NE + m->nexp) + 32 * (size_t)m->nexp + 256;
        CK(cudaHostAlloc((void **)&PF.h_plan, PF.plan_bytes, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.m_plan, PF.h_plan, 0));
        PF.d_plan = (int *)dmalloc(PF.plan_bytes);
        /* the staging buffer only without the pinned copy (the fills come from it): page-locking 2 x 64 slots costs a process's
         * first prompt about 0.1 s */
        if (!D.pin) CK(cudaHostAlloc((void **)&PF.stage, (size_t)2 * PF.R * D.slot_bytes, 0));
        CK(cudaEventCreateWithFlags(&PF.staged, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&PF.cp, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) { CK(cudaEventCreateWithFlags(&PF.up[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&PF.used[i], cudaEventDisableTiming)); }
        /* NC_PF_CPU_ROWS (unset: by the prompt, see cpu_lim; at most 16): a missing expert of at most that many rows computed by the CPU while the ring's uploads run (it
         * reads the 3.4 MB the staging would), not staged and uploaded; 0 off */
        {   /* NC_PF_RAW: the ring's experts as the file has them (a GGUF's, the tensor-core products, no Q2_K) */
            const char *r = getenv("NC_PF_RAW");
#ifdef NC_HAVE_GG_GEMM
            int mj = 0, dv = 0; cudaGetDevice(&dv); cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dv);
            g_pf_raw = D.gg && D.gemm_tc && !g_pf_raw_bad && mj >= 8 && D.up_bytes <= D.slot_bytes && !(r && !atoi(r));
#else
            g_pf_raw = 0; (void)r;
#endif
            if (g_pf_raw) fprintf(stderr, "nemochonk cuda: a prompt's experts through the ring computed as the file has them, not made MXFP4 (NC_PF_RAW=0 converts them)\n");
        }
        e = getenv("NC_PF_CPU_ROWS"); PF.cpu_auto = !e; PF.cpu_rows = e ? atoi(e) : 16; if (PF.cpu_rows < 0) PF.cpu_rows = 0; if (PF.cpu_rows > 16) PF.cpu_rows = 16;
        if (PF.cpu_rows) {
            const size_t cr = (size_t)m->nexp * PF.cpu_rows;
            CK(cudaHostAlloc((void **)&PF.h_cin, cr * m->lat * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.d_cin, PF.h_cin, 0));
            CK(cudaHostAlloc((void **)&PF.h_cout, cr * m->lat * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.d_cout, PF.h_cout, 0));
            CK(cudaHostAlloc((void **)&PF.h_cidx, 2 * cr * 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&PF.d_cidx, PF.h_cidx, 0));
            CK(cudaEventCreateWithFlags(&PF.gath, cudaEventDisableTiming));
        }
        /* NC_PF_EARLY (1): a routed block's picks made before its mixer (the routed experts read the block's input, the
         * shortcut), so the host plans and stages the misses while the card runs the mixer, not after it; 0 the old order */
        e = getenv("NC_PF_EARLY"); PF.early = e ? atoi(e) : 1;
        CK(cudaEventCreateWithFlags(&PF.routed, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&PF.exdone, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&PF.gst, cudaStreamNonBlocking));
    }
    /* a short prompt's ring half as wide: under 64 picks an expert a layer the staged-ahead fills carry experts its
     * rows never pick and the borrowed slots cost residents (1075 tokens 2.22 -> 1.96 s, 2170 2.52 -> 2.39; from
     * 4267 the whole ring is faster) */
    PF.R = getenv("NC_PRING") || (size_t)std::min(n, PF.route_n) * K >= (size_t)64 * m->nexp ? PF.Rmax : std::max(1, PF.Rmax / 2);
    PF.N = std::min(PF.route_n, ((n + PF.C - 1) / PF.C) * PF.C);
    if (PF.Rcap < PF.N) PF.Rcap = PF.N;   /* an expert's rows fit a batch */
    int maxo = 0, maxI = 0, maxY = m->nh * m->hd, maxQ = 1;
    for (int i = 0; i < m->nb; i++) {
        DBlock *d = &D.b[i]; Block *B = &m->b[i];
        for (const DMat *x : {&d->qkvg, &d->gates, &d->wo, &d->qkv, &d->w1, &d->w2, &d->gate, &d->down, &d->up, &d->sw1, &d->sw2}) { maxo = std::max(maxo, x->O); maxI = std::max(maxI, x->I); }
        if (B->mixer == 'M') { maxY = std::max(maxY, m->gH * m->gdv); maxQ = std::max(maxQ, B->wq.O + B->wk.O + B->wv.O); }
    }
    /* borrow the pool's tail: its experts out, the hand kept off it; the
     * super-chunk halved until the workspace takes at most half the pool */
    size_t need = pf_layout(m, nullptr, maxo, maxI, maxY, maxQ);
    const size_t cap = D.packed ? D.pws_bytes : D.fit ? D.fit_bytes / 2 : (size_t)D.nslots * D.slot_bytes / 2;
    while (need > cap && PF.N > PF.C) {
        PF.N = std::max(PF.C, (PF.N / 2 + PF.C - 1) / PF.C * PF.C); PF.Rcap = std::max(PF.Rcap / 2, std::max(PF.N, PF.C * K));
        need = pf_layout(m, nullptr, maxo, maxI, maxY, maxQ);
    }
    PF.wslots = D.packed ? 0 : (int)((need + D.slot_bytes - 1) / D.slot_bytes);
    if (D.fit) { int a = D.nslots; while (a > 0 && D.fit_bytes - D.soff[a - 1] < need) a--; PF.wslots = D.nslots - (a > 0 ? a - 1 : 0); }
    if (D.packed ? need > D.pws_bytes : PF.wslots > D.nslots - m->topk) { fprintf(stderr, "nemochonk cuda: no room for the prefill's %.0f MB, a token at a time\n", need / 1e6); return; }
    if (!D.packed) {
        D.nact = D.nslots - PF.wslots; D.res = 0;
        for (int s = D.nact; s < D.nslots; s++) { if (D.slot_layer[s] >= 0) D.b[D.slot_layer[s]].slot_of[D.slot_exp[s]] = -1; D.slot_layer[s] = -1; D.slot_used[s] = 0; }
        if (D.hand >= D.nact) D.hand = 0;
        if (D.next_free > D.nact) D.next_free = D.nact;
        for (int c = 0; c < D.ncls; c++) D.fc_nf[c] = std::min(D.fc_nf[c], std::max(D.fc_lo[c], D.nact));
    }
    pf_layout(m, D.packed ? D.pws : D.fit ? D.slots + D.soff[D.nact] : D.slots + (size_t)D.nact * D.slot_bytes, maxo, maxI, maxY, maxQ);
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    const float scl = 1.f / sqrtf((float)m->hd);
    PF.cpu_dyn = 0;   /* the prompt's first block starts from the rows a pick */
    /* every expert resident in its own slot and the products as the file has them: the groups planned on the card
     * (k_pf_plan), the host never waits for a layer's routing (NC_PF_GPU=0: the host's plan) */
#ifdef NC_HAVE_GG_GEMM
    static const int pf_gpu_env = !getenv("NC_PF_GPU") || atoi(getenv("NC_PF_GPU"));
    const bool gpl = pf_gpu_env && D.packed && D.res && D.graw && g_pf_raw > 0 && D.stab;
#else
    const bool gpl = false;
#endif
    if (gpl && !PF.r_dev) {
        PF.r_dev = (float *)dmalloc((size_t)PF.route_n * 2 * KMAX * 4);
        PF.duse = (uint32_t *)dmalloc((size_t)m->nb * m->nexp * 4); CK(cudaMemset(PF.duse, 0, (size_t)m->nb * m->nexp * 4));
    }
    float *const rte = gpl ? PF.r_dev : PF.d_route;
    if (g_qprof < 0) { const char *e = getenv("NC_PF_PROF"); g_qprof = e && atoi(e); }
    g_qn = 0; qmark(0);
    for (int s0 = 0; s0 < n; s0 += PF.N) {
        const int ns = std::min(PF.N, n - s0), pos0 = m->pos;
        /* (NC_EMB_BF) the super-chunk's bf16 rows gathered as the file has them into a pinned buffer, one copy to the card
         * (only the previous copy waited for, not the stream), made float on the card; a picture's rows the old way. One
         * thread: the 28 of an omp loop took 20-60 ms to wake for the 1.2 ms the copy takes */
        static int embf = -1; static uint16_t *emb_h = nullptr, *emb_d = nullptr; static size_t emb_cap = 0; static cudaEvent_t emb_ev; static bool emb_fl = false;
        if (embf < 0) { const char *e = getenv("NC_EMB_BF"); embf = !(e && *e == '0'); if (embf) CK(cudaEventCreateWithFlags(&emb_ev, cudaEventDisableTiming)); }
        if (embf && !m->vis_map) {
            const size_t need_e = (size_t)ns * Dm;
            if (need_e > emb_cap) {
                if (emb_fl) { CK(cudaEventSynchronize(emb_ev)); emb_fl = false; }
                CK(cudaStreamSynchronize(D.st));
                if (emb_h) { CK(cudaFreeHost(emb_h)); CK(cudaFree(emb_d)); }
                emb_cap = need_e; CK(cudaHostAlloc((void **)&emb_h, emb_cap * 2, 0)); emb_d = (uint16_t *)dmalloc(emb_cap * 2);
            }
            const double hs0 = pf_now();
            if (emb_fl) { CK(cudaEventSynchronize(emb_ev)); emb_fl = false; }
            const double hs1 = pf_now();
            for (int t = 0; t < ns; t++) memcpy(emb_h + (size_t)t * Dm, m->emb + (size_t)toks[s0 + t] * Dm, (size_t)Dm * 2);
            g_emb_sync += hs1 - hs0; g_emb_fill += pf_now() - hs1;
            CK(cudaMemcpyAsync(emb_d, emb_h, need_e * 2, cudaMemcpyHostToDevice, D.st));
            CK(cudaEventRecord(emb_ev, D.st)); emb_fl = true;
            for (int c0 = 0; c0 < ns; c0 += PF.C) {
                const int nt = std::min(PF.C, ns - c0);
                k_embed_bf<<<nt, 256, 0, D.st>>>(PF.S + (size_t)c0 * NS * Dm, emb_d + (size_t)c0 * Dm, Dm);
            }
            qmark(1);
        } else
        for (int c0 = 0; c0 < ns; c0 += PF.C) {   /* the rows into the streams, a sub-chunk through the mapped buffer */
            const int nt = std::min(PF.C, ns - c0);
            const double hs0 = pf_now();
            CK(cudaStreamSynchronize(D.st));
            const double hs1 = pf_now();
            for (int t = 0; t < nt; t++) nc_embed_row(m, toks[s0 + c0 + t], pos0 + c0 + t, PF.h_emb + (size_t)t * Dm);
            g_emb_sync += hs1 - hs0; g_emb_fill += pf_now() - hs1;
            /* the rows to the card in one copy (PF.x is free before the blocks), not read across the bus by the kernel */
            CK(cudaMemcpyAsync(PF.x, PF.h_emb, (size_t)nt * Dm * 4, cudaMemcpyHostToDevice, D.st));
            k_embed_b<<<nt, 256, 0, D.st>>>(PF.S + (size_t)c0 * NS * Dm, PF.x, Dm); qmark(1);
        }
        for (int bi = 0; bi < m->nb; bi++) {
            Block *B = &m->b[bi]; DBlock *d = &D.b[bi];
            const float *pw = nullptr, *pr = nullptr;
            if (bi) { Block *Pb = &m->b[bi - 1]; if (Pb->ffn) { pw = Pb->wr_ffn; pr = Pb->rt_ffn; } else { pw = Pb->wr_att; pr = Pb->rt_att; } }
            const bool early = PF.early && B->ffn == 'E';
            auto route_down = [&]() {   /* the routed experts' picks and their input (the down projection of the shortcut), over the super-chunk */
                qmark(2);
                gemm_b(PF.G, PF.sc, d->gate, ns);
                k_route<<<ns, 512, 0, D.st>>>(PF.G, d->bias, rte, m->nexp, K, m->rscale, m->rb_logit);
                gemm_b(PF.lat, PF.sc, d->down, ns);
                const int n32 = ns * m->lat / 32;
                if (D.gemm_tc) k_q8<<<(n32 + 7) / 8, 256, 0, D.st>>>(PF.lat, n32 * 32, PF.lq, PF.ls, PF.lsum);
                else k_q8p<<<(n32 + 7) / 8, 256, 0, D.st>>>(PF.lat, n32, PF.lq, PF.ls, PF.lsum);
                qmark(6);
            };
            if (early) {   /* the streams' update and the shortcut first, every sub-chunk; the mixer's input (x) again below from the updated streams */
                for (int c0 = 0; c0 < ns; c0 += PF.C) {
                    const int nt = std::min(PF.C, ns - c0);
                    ResP p = {}; p.eps = m->eps; p.write = bi > 0; p.two = 1;
                    for (int s = 0; s < NS; s++) { p.wr[s] = bi ? pw[s] : 0.f; p.rt[s] = bi ? pr[s] : 0.f; p.f1[s] = B->rd_att[s]; p.f2[s] = B->rd_sc[s]; }
                    p.n1 = d->att_norm; p.o1 = PF.x; p.n2 = d->sc_norm; p.o2 = PF.sc + (size_t)c0 * Dm;
                    k_res<<<nt, 1024, 0, D.st>>>(PF.S + (size_t)c0 * NS * Dm, PF.U + (size_t)c0 * Dm, p, Dm);
                }
                route_down();
                CK(cudaEventRecord(PF.routed, D.st));
            }
            for (int c0 = 0; c0 < ns; c0 += PF.C) {
                const int nt = std::min(PF.C, ns - c0), pos = pos0 + c0;
                float *S = PF.S + (size_t)c0 * NS * Dm, *U = PF.U + (size_t)c0 * Dm, *sc = PF.sc + (size_t)c0 * Dm;
                auto res = [&](int write, const float *wr, const float *rt, const float *f1, const float *n1, float *o1, const float *f2, const float *n2, float *o2) {
                    ResP p = {}; p.eps = m->eps; p.write = write; p.two = f2 != nullptr;
                    for (int s = 0; s < NS; s++) { p.wr[s] = write ? wr[s] : 0.f; p.rt[s] = write ? rt[s] : 0.f; p.f1[s] = f1[s]; p.f2[s] = f2 ? f2[s] : 0.f; }
                    p.n1 = n1; p.o1 = o1; p.n2 = n2; p.o2 = o2;
                    k_res<<<nt, 1024, 0, D.st>>>(S, U, p, Dm);
                };
                if (early) res(0, pw, pr, B->rd_att, d->att_norm, PF.x, nullptr, nullptr, nullptr);   /* the streams written above */
                else res(bi > 0, pw, pr, B->rd_att, d->att_norm, PF.x, B->ffn == 'E' ? B->rd_sc : nullptr, d->sc_norm, sc);
                qmark(2);
                if (B->mixer == 'M') {
                    gemm_b(PF.P, PF.x, d->qkvg, nt); qmark(13); static int ppgates = -1; if (ppgates < 0) { const char *e = getenv("NC_PP_GATES"); ppgates = !(e && *e == '0'); }
                    g_ppg_f32 = ppgates; gemm_b(PF.G, PF.x, d->gates, nt); g_ppg_f32 = 0; qmark(12);
                    GdpP g = {d->qconv, d->kconv, d->vconv, d->A, d->dtb, d->onorm, d->hq, d->hk, d->hv, d->st, m->gH, m->gdk, m->gdv, m->gnh, B->wq.O, B->wk.O, B->wv.O, m->eps, m->gmin};
                    const int Cc = B->wq.O + B->wk.O + B->wv.O;
                    static int cvt = -1; if (cvt < 0) { const char *e = getenv("NC_GDP_CONV_T"); cvt = !(e && *e == '0'); }
                    if (cvt && nt > GDP_CT) {
                        k_gdp_conv_t<<<dim3((Cc + 255) / 256, (nt + GDP_CT - 1) / GDP_CT), 256, 0, D.st>>>(PF.P, d->qkvg.O, PF.Q, g, nt);
                        k_gdp_conv_hist<<<(Cc + 255) / 256, 256, 0, D.st>>>(PF.P, d->qkvg.O, g, nt);
                    } else k_gdp_conv_b<<<(Cc + 255) / 256, 256, 0, D.st>>>(PF.P, d->qkvg.O, PF.Q, g, nt);
                    qmark(14);
                    if (D.gdp2 && m->gdk == 128 && m->gdv == 64 && m->gnh == 3) {
                        k_gdp_prep<<<dim3(nt, m->gH), 128, 0, D.st>>>(PF.Q, PF.G, d->gates.O, g);
                        static uint8_t *wy_ws = nullptr; static int wy_on = -1;
                        if (wy_on < 0) { const char *e = getenv("NC_GDP_WY"); int maj = 0, dv_ = 0; cudaGetDevice(&dv_); cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dv_);
                                         wy_on = !(e && *e == '0') && maj >= 8; }
                        if (wy_on && nt >= 32) {   /* (NC_GDP_WY) the chunked scan: a chunk's 16 rows a step */
                            const int nch = (nt + 15) / 16;
                            if (!wy_ws) wy_ws = (uint8_t *)dmalloc((size_t)((PF.C + 15) / 16) * m->gH * WY_BYTES);
                            k_gdp_wy_prep<<<dim3(nch, m->gH), 128, 0, D.st>>>(PF.Q, PF.G, d->gates.O, g, wy_ws, nt);
                            k_gdp_wy_scan<<<dim3(m->gH, 8), 128, 0, D.st>>>(wy_ws, PF.P, d->qkvg.O, PF.Y, g, nt, nch);
                        } else if (D.gdp2 == 8) k_gdp_seq2<8><<<dim3(m->gH, 8), 128, 0, D.st>>>(PF.Q, PF.P, d->qkvg.O, PF.G, d->gates.O, PF.Y, g, nt);
                        else if (D.gdp2 == 32) k_gdp_seq2<32><<<dim3(m->gH, 2), 512, 0, D.st>>>(PF.Q, PF.P, d->qkvg.O, PF.G, d->gates.O, PF.Y, g, nt);
                        else k_gdp_seq2<16><<<dim3(m->gH, 4), 256, 0, D.st>>>(PF.Q, PF.P, d->qkvg.O, PF.G, d->gates.O, PF.Y, g, nt);
                        k_gdp_out<<<nt, 256, 0, D.st>>>(PF.Y, g);
                    } else k_gdp_seq<<<m->gH, 256, 0, D.st>>>(PF.Q, PF.P, d->qkvg.O, PF.G, d->gates.O, PF.Y, g, nt);
                    qmark(15); gemm_b(U, PF.Y, d->wo, nt); qmark(3);
                } else {
                    gemm_b(PF.P, PF.x, d->qkv, nt);
                    const int qd = B->wq.O, kd = B->wk.O;
                    if (D.kv16) {
                        k_kvput_b<<<nt, 256, 0, D.st>>>((__half *)d->kc, (__half *)d->vc, PF.P, d->qkv.O, qd, kd, pos);
                        /* the rows with at most topk keys attend to all of them; past them (the DSA) a row its topk, groups of DSA_QB */
                        const int rs = d->ik8 && D.dmma ? std::max(0, std::min(nt, D.dsa_k - pos)) : nt;
                        if (rs > 0) for (int h0 = 0; h0 < m->nh; h0 += 16) k_attn_tc<<<(rs + AQ_T - 1) / AQ_T, 256, ATC_SMEM, D.st>>>(PF.P + (size_t)h0 * 256, d->qkv.O, (const __half *)d->kc, (const __half *)d->vc, pos + 1, rs, scl, PF.Y + (size_t)h0 * 256, m->nh * 256);
                        if (d->ik8) {   /* the indexer whole-chunk (its keys every row's, its queries the DSA rows'), then the DSA rows in groups of DSA_QB */
                            static float *bxn, *bqv, *bkv, *bwv; static int bcap;
                            if (nt > bcap) {
                                CK(cudaStreamSynchronize(D.st));
                                for (float *f : {bxn, bqv, bkv, bwv}) if (f) CK(cudaFree(f));
                                bcap = nt; bxn = dzero((size_t)nt * Dm); bqv = dzero((size_t)nt * d->iq.O); bkv = dzero((size_t)nt * 128); bwv = dzero((size_t)nt * D.dsa_nh);
                            }
                            gemm_b(bkv, PF.x, d->ik, nt);
                            k_dsa_kput<<<nt, 128, 0, D.st>>>(d->ik8, d->iks, bkv, 128, d->ikn_w, d->ikn_b, pos);
                            if (nt > rs) {
                                const float *xq = PF.x + (size_t)rs * Dm;
                                k_lnorm<<<nt - rs, 1024, 0, D.st>>>(bxn, xq, d->iqn_w, d->iqn_b, Dm, 1e-6f);
                                gemm_b(bqv, bxn, d->iq, nt - rs); k_dsa_w<<<nt - rs, 32 * D.dsa_nh, 0, D.st>>>(bwv, xq, d->iw.f, Dm, D.dsa_nh);
                            }
                            for (int a = rs; a < nt; a += DSA_QB) {
                                const int nsr = std::min(DSA_QB, nt - a), so = a - rs, T0 = pos + a + 1;
                                static const int lmma = !getenv("NC_DSA_MMA") || atoi(getenv("NC_DSA_MMA"));
                                if (lmma && D.dsa_nh == 4) {
                                    k_dsa_qprep<<<nsr, 128, 0, D.st>>>(D.iq8, D.iwq, bqv + (size_t)so * d->iq.O, d->iq.O, bwv + (size_t)so * 4, 4, 4);
                                    k_dsa_logits_mma<<<dim3((T0 + nsr - 1 + 127) / 128, (nsr + 31) / 32), 256, 0, D.st>>>(D.ilg, m->ctx, D.iq8, D.iwq, d->ik8, d->iks, T0, nsr);
                                } else
                                k_dsa_logits<<<dim3((T0 + nsr - 1 + 255) / 256, nsr), 256, 0, D.st>>>(D.ilg, m->ctx, bqv + (size_t)so * d->iq.O, d->iq.O, bwv + (size_t)so * D.dsa_nh, D.dsa_nh, d->ik8, d->iks, T0, D.dsa_nh);
                                k_dsa_select<<<nsr, 1024, 0, D.st>>>(D.ilg, m->ctx, T0, D.dsa_k, D.isel, D.dsa_k, D.insel);
                                static const int pnb = getenv("NC_DSA_PSPLIT") ? atoi(getenv("NC_DSA_PSPLIT")) : 1;   /* blocks a query: its partials few */
                                for (int h0 = 0; h0 < m->nh; h0 += 16) {
                                    k_attn_dmma<<<dim3(pnb, nsr), 256, 0, D.st>>>(PF.P + (size_t)a * d->qkv.O + (size_t)h0 * 256, d->qkv.O, (const __half *)d->kc, (const __half *)d->vc, 0, 0, scl, D.dpart, D.dpmd, D.isel, D.dsa_k, D.insel);
                                    k_attn_merge2<<<dim3(16, 4, nsr), 64, 0, D.st>>>(D.dpart, D.dpmd, PF.Y + ((size_t)a * m->nh + h0) * 256, 16, 4 * pnb, m->nh * 256);
                                }
                            }
                        }
                    } else {
                    k_kvput_b<<<nt, 256, 0, D.st>>>(d->kc, d->vc, PF.P, d->qkv.O, qd, kd, pos);
                    if (D.attn_tc && m->nh % 16 == 0) for (int h0 = 0; h0 < m->nh; h0 += 16) k_attn_tc<<<(nt + AQ_T - 1) / AQ_T, 256, ATC_SMEM, D.st>>>(PF.P + (size_t)h0 * 256, d->qkv.O, (const float *)d->kc, (const float *)d->vc, pos + 1, nt, scl, PF.Y + (size_t)h0 * 256, m->nh * 256);
                    else if (m->nh <= AT_H) {
                        k_attn_part<<<dim3(1, nt), 256, 0, D.st>>>(PF.P, (const float *)d->kc, (const float *)d->vc, pos + 1, m->nh, scl, PF.apart, PF.apmd, 1, d->qkv.O);
                        k_attn_merge<<<dim3(m->nh, nt), 256, 0, D.st>>>(PF.apart, PF.apmd, PF.Y, m->nh, 1);
                    } else for (int h0 = 0; h0 < m->nh; h0 += AT_H) {
                        const int H = std::min(AT_H, m->nh - h0);
                        k_attn_part<<<dim3(1, nt), 256, 0, D.st>>>(PF.P + (size_t)h0 * 256, (const float *)d->kc, (const float *)d->vc, pos + 1, H, scl, PF.apart, PF.apmd, 1, d->qkv.O);
                        k_attn_merge2<<<dim3(H, 4, nt), 64, 0, D.st>>>(PF.apart, PF.apmd, PF.Y + (size_t)h0 * 256, H, 1, m->nh * 256);
                    }
                    }
                    gemm_b(U, PF.Y, d->wo, nt); qmark(4);
                }
                if (!B->ffn) continue;
                res(1, B->wr_att, B->rt_att, B->rd_ffn, d->ffn_norm, PF.x, nullptr, nullptr, nullptr); qmark(2);
                if (B->ffn == '-') { gemm_b(PF.P, PF.x, d->w1, nt, EP_RELU2C); gemm_b(U, PF.P, d->w2, nt); qmark(5); continue; }
                gemm_b(PF.P, PF.x, d->sw1, nt, EP_RELU2C); gemm_b(U, PF.P, d->sw2, nt); qmark(5);   /* the shared expert, a sub-chunk */
            }
            if (B->ffn != 'E') continue;
            /* the routed experts over the super-chunk */
            if (!early) route_down();
#ifdef NC_HAVE_GG_GEMM
            if (gpl) {   /* the plan on the card: a batch's grid its most items, the ones past the plan's count return */
                const int ent = ns * K;
                /* (NC_PF_IQ, default on) the layer's expert types (the file's) all grid types: k_tgemm_iq, items of 32 rows
                 * (NC_PF_IQ=2: of 16, NT 2) */
                static int pfiq = -1; if (pfiq < 0) { const char *e = getenv("NC_PF_IQ"); pfiq = e && *e ? atoi(e) : 1; }
                const bool iqc = pfiq && B->ex && tiq_has(B->ex[0].t1) && tiq_has(B->ex[0].t2);
                /* (items of 64 rows where a layer's experts average 64 rows or more: each weight decoded half as often;
                 * NC_PF_IQ=3: of 32 always) */
                const int mtm = iqc ? (pfiq == 2 ? 16 : pfiq != 3 && (size_t)ent >= (size_t)64 * m->nexp ? 64 : 32) : 64, nbat = (ent + PF.Rcap - 1) / PF.Rcap;
                const size_t it_cap = (size_t)ent + m->nexp;
                int *d_tok = PF.d_plan, *d_ent = d_tok + ent; int4 *d_items = (int4 *)(PF.d_plan + 2 * (size_t)((ent + 3) & ~3));
                const uint8_t **d_gp = (const uint8_t **)(d_items + it_cap); int *d_ib = (int *)(d_gp + m->nexp);
                k_pf_plan<<<1, 1024, 0, D.st>>>(rte, ns, K, m->nexp, mtm, PF.Rcap, D.stab + (size_t)bi * m->nexp, D.slots, D.dsoff, D.slot_bytes,
                                                PF.duse + (size_t)bi * m->nexp, d_tok, d_ent, d_items, d_gp, d_ib); qmark(7);
                for (int b = 0; b < nbat; b++) {
                    const int ra = b * PF.Rcap, nrw = std::min(PF.Rcap, ent - ra), gy = (int)std::min<size_t>(it_cap, (size_t)(nrw + mtm - 1) / mtm + m->nexp);
                    GemmP p = {}; p.items = d_items; p.ib = d_ib + b; p.fast = gg_fast_env(); p.I = m->lat; p.O = m->einter; p.ep = EP_RELU2C; p.c = m->clamp; p.rbase = ra;
                    p.xq = PF.lq; p.xs = PF.ls; p.xsum = PF.lsum; p.xrow = d_tok; p.y = PF.H; p.gw = d_gp;
                    static int pfhq = -1; if (pfhq < 0) { const char *e = getenv("NC_PF_HQ"); pfhq = !(e && *e == '0'); }
                    const bool fq = iqc && pfiq != 2 && pfhq && m->einter % 128 == 0;   /* (NC_PF_HQ) w1's outputs made int8 in its own epilogue */
                    if (fq) { p.yq = PF.hq; p.ys = PF.hs; p.ysum = PF.hsum; }
                    if (iqc && pfiq == 2) k_tgemm_iq<2><<<dim3((m->einter + 127) / 128, gy), 256, 0, D.st>>>(p, 0, D.gtab);
                    else if (iqc && mtm == 64) k_tgemm_iq<8><<<dim3((m->einter + 127) / 128, gy), 256, 0, D.st>>>(p, 0, D.gtab);
                    else if (iqc) k_tgemm_iq<4><<<dim3((m->einter + 127) / 128, gy), 256, 0, D.st>>>(p, 0, D.gtab);
                    else k_tgemm_gg<64><<<dim3((m->einter + 127) / 128, gy), 256, 0, D.st>>>(p, 0, D.gtab);
                    qmark(8);
                    const int n32 = nrw * m->einter / 32;
                    if (!fq) k_q8<<<(n32 + 7) / 8, 256, 0, D.st>>>(PF.H, n32 * 32, PF.hq, PF.hs, PF.hsum);
                    qmark(9);
                    GemmP q = {}; q.items = d_items; q.ib = d_ib + b; q.fast = gg_fast_env(); q.I = m->einter; q.O = m->lat; q.ep = EP_STORE; q.rbase = ra;
                    q.xq = PF.hq; q.xs = PF.hs; q.xsum = PF.hsum; q.y = PF.O; q.yrow = d_ent; q.gw = d_gp;
                    if (iqc && pfiq == 2) k_tgemm_iq<2><<<dim3((m->lat + 127) / 128, gy), 256, 0, D.st>>>(q, 1, D.gtab);
                    else if (iqc && mtm == 64) k_tgemm_iq<8><<<dim3((m->lat + 127) / 128, gy), 256, 0, D.st>>>(q, 1, D.gtab);
                    else if (iqc) k_tgemm_iq<4><<<dim3((m->lat + 127) / 128, gy), 256, 0, D.st>>>(q, 1, D.gtab);
                    else k_tgemm_gg<64><<<dim3((m->lat + 127) / 128, gy), 256, 0, D.st>>>(q, 1, D.gtab);
                    qmark(10);
                }
                PF.rows += ent; PF.hits += m->nexp;
                k_ex_tail_b<<<ns, 768, 0, D.st>>>(PF.O, rte, d->renorm, PF.lat2, m->lat, K, m->eps);
                gemm_b(PF.U, PF.lat2, d->up, ns, EP_ADD); qmark(11);
                continue;
            }
#endif
            /* the ring ahead: a long prompt picks nearly every expert of a layer, so the missing
             * ones the history picks most are staged and uploaded into both banks while the card still runs the mixer
             * and the router; after the routing the picked ones among them go first, the rest the ring's usual way */
            const int bankA = PF.bank;
            std::vector<int> pre_e[2]; std::vector<int> pre_at((size_t)m->nexp, -1);   /* fill * R + position */
            if (D.pf_ahead && (size_t)ns * K >= (size_t)D.pf_ahead * m->nexp) {
                std::vector<int> cand;
                for (int e = 0; e < m->nexp; e++) if (d->slot_of[e] < 0) cand.push_back(e);
                const uint32_t *u = D.use + (size_t)bi * m->nexp;
                std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return u[a] > u[b]; });
                for (int f = 0; f < 2 && (size_t)f * PF.R < cand.size(); f++) {
                    const int bk = bankA ^ f, c0 = f * PF.R, c1 = std::min((int)cand.size(), c0 + PF.R);
                    if (D.pin) {   /* straight from the pinned copy: no staging buffer to wait for */
                        std::vector<const uint8_t *> src;
                        for (int i = c0; i < c1; i++) { src.push_back(D.pin + D.pin_off[(size_t)bi * m->nexp + cand[i]]); pre_e[f].push_back(cand[i]); pre_at[cand[i]] = f * PF.R + i - c0; }
                        CK(cudaStreamWaitEvent(PF.cp, PF.used[bk], 0));
                        nc_up_list(PF.ring + (size_t)bk * PF.R * D.slot_bytes, src.data(), c1 - c0, PF.cp, g_pf_raw > 0);
                        CK(cudaEventRecord(PF.up[bk], PF.cp));
                        PF.ahead += c1 - c0;
                        continue;
                    }
                    { const double a = pf_now(); CK(cudaEventSynchronize(PF.up[bk])); PF.t_wait += pf_now() - a; }
                    const double a = pf_now();
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int i = c0; i < c1; i++) nc_advise(m, &B->ex[cand[i]]);
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int i = c0; i < c1; i++) {
                        const Expert *X = &B->ex[cand[i]]; uint8_t *st = PF.stage + ((size_t)bk * PF.R + (i - c0)) * D.up_bytes;
                        nc_stage_one(m, X, st);
                    }
                    PF.t_copy += pf_now() - a;
                    for (int i = c0; i < c1; i++) { pre_e[f].push_back(cand[i]); pre_at[cand[i]] = f * PF.R + i - c0; }
                    CK(cudaStreamWaitEvent(PF.cp, PF.used[bk], 0));
                    nc_up(PF.ring + (size_t)bk * PF.R * D.slot_bytes, PF.stage + (size_t)bk * PF.R * D.up_bytes, c1 - c0, PF.cp, g_pf_raw > 0);
                    CK(cudaEventRecord(PF.up[bk], PF.cp));
                    PF.ahead += c1 - c0;
                }
            }
            { const double a = pf_now(); CK(early ? cudaEventSynchronize(PF.routed) : cudaStreamSynchronize(D.st)); PF.t_sync += pf_now() - a; }
            const double tplan = pf_now();
            const int ent = ns * K;
            std::vector<std::vector<int>> by((size_t)m->nexp);
            for (int t = 0; t < ns; t++) for (int k = 0; k < K; k++) {
                const int e = ((volatile int *)PF.h_route)[t * 2 * KMAX + k];
                by[e].push_back(t * K + k); D.use[(size_t)bi * m->nexp + e]++;
            }
            /* the groups: the resident experts first, then the missing ones a fill of the ring at a time (fills 0 and 1
             * the ones staged ahead, both banks; 2 on the ones left, R a fill, the banks in turn) */
            /* the CPU's few-row misses: their rows' latent to the host now, their products while the ring's uploads run */
            std::vector<int> ce, cbeg; int ncr = 0;
            /* unset NC_PF_CPU_ROWS: a quarter of the super-chunk's rows an expert, 2 to 16 (an L4 at 8 GB, the ring's experts
             * as the file has them: a 512-token prompt 1.05-1.08 s at 2 and 4 against 1.58-1.82 at 8 and 12; a 4096 one
             * 2.64 s at 12 against 2.78 at 4) */
            /* unset NC_PF_CPU_ROWS: the first block a quarter of the rows an expert has on average, then block by block one
             * more while the card still has the ring's products when the CPU is done, one fewer when it waited for the CPU */
            if (PF.cpu_auto && !PF.cpu_dyn) PF.cpu_dyn = std::max(2, std::min(PF.cpu_rows, (int)(((long long)ns * K / m->nexp + 2) / 4)));
            const int cpu_lim = PF.cpu_auto ? PF.cpu_dyn : PF.cpu_rows;
            if (PF.cpu_rows) {
                for (int e = 0; e < m->nexp; e++)
                    if (!by[e].empty() && (int)by[e].size() <= cpu_lim && d->slot_of[e] < 0 && pre_at[e] < 0) {
                        ce.push_back(e); cbeg.push_back(ncr);
                        for (int r : by[e]) { PF.h_cidx[ncr] = r / K; PF.h_cidx[(size_t)m->nexp * PF.cpu_rows + ncr] = r; ncr++; }
                    }
                cbeg.push_back(ncr);
                if (ncr) {   /* early: beside the mixer (the latent is the routing's) */
                    cudaStream_t gs = early ? PF.gst : D.st;
                    if (early) CK(cudaStreamWaitEvent(gs, PF.routed, 0));
                    k_rows_gather<<<ncr, 256, 0, gs>>>(PF.d_cin, PF.lat, PF.d_cidx, m->lat); CK(cudaEventRecord(PF.gath, gs));
                }
                PF.cpu_ex += ce.size();
            }
            std::vector<char> on_cpu((size_t)m->nexp, 0); for (int e : ce) on_cpu[e] = 1;
            size_t ci = 0; bool gathered = false;
            auto cpu_one = [&]() {
                if (!gathered) { CK(cudaEventSynchronize(PF.gath)); gathered = true; }
                const double a = pf_now();
                const int e = ce[ci], b0 = cbeg[ci], nrw = cbeg[ci + 1] - b0;
                nc_cpu_expert_rows(m, &B->ex[e], PF.h_cin + (size_t)b0 * m->lat, nrw, PF.h_cout + (size_t)b0 * m->lat);
                ci++; PF.t_cpu += pf_now() - a;
            };
            std::vector<int> ge, fill_of, pos_of;
            int nres = 0;
            for (int e = 0; e < m->nexp; e++) if (!by[e].empty() && d->slot_of[e] >= 0) { ge.push_back(e); fill_of.push_back(-1); pos_of.push_back(-1); D.slot_used[d->slot_of[e]] = 1; nres++; }
            for (int f = 0; f < 2; f++) for (size_t i = 0; i < pre_e[f].size(); i++) if (!by[pre_e[f][i]].empty()) { ge.push_back(pre_e[f][i]); fill_of.push_back(f); pos_of.push_back((int)i); }
            int nrest = 0;
            for (int e = 0; e < m->nexp; e++) if (!by[e].empty() && d->slot_of[e] < 0 && pre_at[e] < 0 && !on_cpu[e]) { ge.push_back(e); fill_of.push_back(2 + nrest / PF.R); pos_of.push_back(nrest % PF.R); nrest++; }
            const int nfill = 2 + (nrest + PF.R - 1) / PF.R;
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < ce.size(); i++) nc_advise(m, &B->ex[ce[i]]);
            auto advise_fill = [&](int f) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t g = 0; g < ge.size(); g++) if (fill_of[g] == f) nc_advise(m, &B->ex[ge[g]]);
            };
            advise_fill(2);   /* each of the next ones while the one before is staged */
            auto fbank = [&](int f) { return bankA ^ (f & 1); };
            PF.bank = bankA ^ (nfill & 1);
            const int ng = (int)ge.size();
            PF.hits += nres; PF.ring_n += ng - nres; PF.rows += ent;
            /* batches: at most Rcap rows (the hidden rows' room), within one fill of the ring */
            std::vector<int> bstart; { int rows = 0; bstart.push_back(0);
                for (int g = 0; g < ng; g++) {
                    const int cnt = (int)by[ge[g]].size();
                    if (g > bstart.back() && (rows + cnt > PF.Rcap || fill_of[g] != fill_of[g - 1])) { bstart.push_back(g); rows = 0; }
                    rows += cnt;
                }
                bstart.push_back(ng); }
            const size_t it_cap = (size_t)ent + m->nexp;
            const int mtm = D.mtm == 64 && (size_t)ent >= (size_t)64 * m->nexp ? 64 : 32;
            int *row_tok = PF.h_plan, *row_ent = row_tok + ent; int4 *items = (int4 *)(PF.h_plan + 2 * (size_t)((ent + 3) & ~3)); const uint8_t **gp = (const uint8_t **)(items + it_cap);
            std::vector<int> it_beg(ng + 1), row_beg(ng + 1);
            int nr = 0, ni = 0;
            for (size_t b = 0; b + 1 < bstart.size(); b++) {
                for (int g = bstart[b]; g < bstart[b + 1]; g++) {
                    const int e = ge[g];
                    const uint8_t *base = g < nres ? slot_ptr(d->slot_of[e]) : PF.ring + ((size_t)fbank(fill_of[g]) * PF.R + pos_of[g]) * D.slot_bytes;
                    gp[g] = base; gp[m->nexp + g] = base + s1o; gp[2 * m->nexp + g] = base + w2o; gp[3 * m->nexp + g] = base + s2o;
                    it_beg[g] = ni; row_beg[g] = nr;
                    const int cnt = (int)by[e].size();
                    for (int r = 0; r < cnt; r += mtm) items[ni++] = make_int4(g, nr + r, std::min(mtm, cnt - r), 0);
                    for (int r : by[e]) { row_tok[nr] = r / K; row_ent[nr] = r; nr++; }
                }
            }
            it_beg[ng] = ni; row_beg[ng] = nr;
            int *d_tok = PF.d_plan, *d_ent = d_tok + ent; int4 *d_items = (int4 *)(PF.d_plan + 2 * (size_t)((ent + 3) & ~3)); const uint8_t **d_gp = (const uint8_t **)(d_items + it_cap);
            PF.t_plan += pf_now() - tplan;
            {   /* the plan read by the card from the mapped buffer: a DMA copy would queue behind the ring's uploads (one
                 * engine, in order) and the products wait for the experts ahead of it (17 ms a layer at 4k) */
                const size_t pb = (size_t)((uint8_t *)(gp + 4 * m->nexp) - (uint8_t *)PF.h_plan), n16 = (pb + 15) / 16;
                k_copy16<<<(unsigned)std::min<size_t>(256, (n16 + 255) / 256), 256, 0, D.st>>>((uint4 *)PF.d_plan, (const uint4 *)PF.m_plan, n16);
            }
            for (size_t b = 0; b + 1 < bstart.size(); b++) {
                if (bstart[b + 1] <= bstart[b]) continue;   /* no group on the card (every pick the CPU's): bstart {0, 0} */
                const int g0 = bstart[b], g1 = bstart[b + 1], f = fill_of[g0];
                if (f >= 0 && (g0 == nres || fill_of[g0 - 1] != f)) {   /* a fill's first batch: the fill on the card */
                    const int bk = fbank(f);
                    if (f >= 2 && D.pin) {   /* straight from the pinned copy, ordered on the card alone (the products that read this ring before) */
                        int ge1 = g0; while (ge1 < ng && fill_of[ge1] == f) ge1++;
                        std::vector<const uint8_t *> src((size_t)(ge1 - g0));
                        for (int g = g0; g < ge1; g++) src[(size_t)pos_of[g]] = D.pin + D.pin_off[(size_t)bi * m->nexp + ge[g]];
                        CK(cudaStreamWaitEvent(PF.cp, PF.used[bk], 0));
                        nc_up_list(PF.ring + (size_t)bk * PF.R * D.slot_bytes, src.data(), ge1 - g0, PF.cp, g_pf_raw > 0);
                        CK(cudaEventRecord(PF.up[bk], PF.cp));
                    } else if (f >= 2) {   /* staged while the card runs the batch before */
                        int ge1 = g0; while (ge1 < ng && fill_of[ge1] == f) ge1++;
                        while (ci < ce.size() && cudaEventQuery(PF.up[bk]) == cudaErrorNotReady) cpu_one();   /* the wait's time to the CPU's experts */
                        cudaGetLastError();
                        { const double a = pf_now(); CK(cudaEventSynchronize(PF.up[bk])); PF.t_wait += pf_now() - a; }   /* the stage's last upload done */
                        const double a = pf_now();
                        advise_fill(f + 1);
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (int g = g0; g < ge1; g++) {
                            const Expert *X = &B->ex[ge[g]]; uint8_t *st = PF.stage + ((size_t)bk * PF.R + pos_of[g]) * D.up_bytes;
                            nc_stage_one(m, X, st);
                        }
                        PF.t_copy += pf_now() - a;
                        CK(cudaStreamWaitEvent(PF.cp, PF.used[bk], 0));   /* the products that read this ring before */
                        nc_up(PF.ring + (size_t)bk * PF.R * D.slot_bytes, PF.stage + (size_t)bk * PF.R * D.up_bytes, ge1 - g0, PF.cp, g_pf_raw > 0);
                        CK(cudaEventRecord(PF.up[bk], PF.cp));
                    }
                    CK(cudaStreamWaitEvent(D.st, PF.up[bk], 0));
                }
                const int i0 = it_beg[g0], i1 = it_beg[g1], ra = row_beg[g0], rb = row_beg[g1];
                if (i1 <= i0) continue;
                GemmP p = {}; p.items = d_items + i0; p.fast = gg_fast_env(); p.I = m->lat; p.O = m->einter; p.ep = EP_RELU2C; p.c = m->clamp; p.rbase = ra;
                p.xq = PF.lq; p.xs = PF.ls; p.xsum = PF.lsum; p.xrow = d_tok; p.y = PF.H; p.gw = d_gp; p.gs = d_gp + m->nexp;
                const bool rawg = (f >= 0 || D.graw) && g_pf_raw > 0;   /* (NC_GG_RAW: the slots as the file has them too) */
#ifdef NC_HAVE_GG_GEMM
                /* (NC_PF_IQ) a layer of grid types on the grid kernel, as the card's plan's */
                static int rpfiq = -1; if (rpfiq < 0) { const char *e = getenv("NC_PF_IQ"); rpfiq = e && *e ? atoi(e) : 1; }
                const bool riq = rawg && rpfiq && B->ex && tiq_has(B->ex[0].t1) && tiq_has(B->ex[0].t2);
                static int rpfhq = -1; if (rpfhq < 0) { const char *e = getenv("NC_PF_HQ"); rpfhq = !(e && *e == '0'); }
                const bool rfq = riq && rpfhq && m->einter % 128 == 0 && D.gemm_tc;
                if (rfq) { p.yq = PF.hq; p.ys = PF.hs; p.ysum = PF.hsum; }
                if (riq && mtm == 64) k_tgemm_iq<8><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p, 0, D.gtab);
                else if (riq) k_tgemm_iq<4><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p, 0, D.gtab);
                else if (rawg) k_tgemm_gg<64><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p, 0, D.gtab);
                else
#endif
                if (D.gemm_tc && D.gemm_db && mtm == 64) k_tgemm_tc2<64, true><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p);
                else if (D.gemm_tc && mtm == 64) k_tgemm_tc<64, true><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p);
                else if (D.gemm_tc) k_tgemm_tc<32, true><<<dim3((m->einter + 127) / 128, i1 - i0), 256, 0, D.st>>>(p);
                else k_tgemm<32, true><<<dim3((m->einter + 63) / 64, i1 - i0), 256, 0, D.st>>>(p);
                const int n32 = (rb - ra) * m->einter / 32;
#ifdef NC_HAVE_GG_GEMM
                if (rfq) {} else
#endif
                if (D.gemm_tc) k_q8<<<(n32 + 7) / 8, 256, 0, D.st>>>(PF.H, n32 * 32, PF.hq, PF.hs, PF.hsum);
                else k_q8p<<<(n32 + 7) / 8, 256, 0, D.st>>>(PF.H, n32, PF.hq, PF.hs, PF.hsum);
                GemmP q = {}; q.items = d_items + i0; q.fast = gg_fast_env(); q.I = m->einter; q.O = m->lat; q.ep = EP_STORE; q.rbase = ra;
                q.xq = PF.hq; q.xs = PF.hs; q.xsum = PF.hsum; q.y = PF.O; q.yrow = d_ent; q.gw = d_gp + 2 * m->nexp; q.gs = d_gp + 3 * m->nexp;
#ifdef NC_HAVE_GG_GEMM
                if (riq) { q.gw = d_gp; if (mtm == 64) k_tgemm_iq<8><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q, 1, D.gtab); else k_tgemm_iq<4><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q, 1, D.gtab); }
                else if (rawg) { q.gw = d_gp; k_tgemm_gg<64><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q, 1, D.gtab); }
                else
#endif
                if (D.gemm_tc && D.gemm_db && mtm == 64) k_tgemm_tc2<64, true><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q);
                else if (D.gemm_tc && mtm == 64) k_tgemm_tc<64, true><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q);
                else if (D.gemm_tc) k_tgemm_tc<32, true><<<dim3((m->lat + 127) / 128, i1 - i0), 256, 0, D.st>>>(q);
                else k_tgemm<32, true><<<dim3((m->lat + 63) / 64, i1 - i0), 256, 0, D.st>>>(q);
                if (f >= 0) CK(cudaEventRecord(PF.used[fbank(f)], D.st));
            }
            if (PF.cpu_auto) CK(cudaEventRecord(PF.exdone, D.st));
            const bool cpu_had = ci < ce.size();
            if (ci < ce.size()) {   /* the rest at once, an expert a thread (a short prompt's: a few rows each, hundreds of them; an RTX PRO 4000 server's CPU reads MXFP4 experts at 42 GB/s so, its RAM's rate, against 32 with the threads inside one) */
                if (!gathered) { CK(cudaEventSynchronize(PF.gath)); gathered = true; }
                const double a = pf_now(); const int c0 = (int)ci, c1 = (int)ce.size();
                #pragma omp parallel for schedule(dynamic, 1)
                for (int c = c0; c < c1; c++)
                    nc_cpu_expert_rows(m, &B->ex[ce[c]], PF.h_cin + (size_t)cbeg[c] * m->lat, cbeg[c + 1] - cbeg[c], PF.h_cout + (size_t)cbeg[c] * m->lat);
                ci = ce.size(); PF.t_cpu += pf_now() - a;
            }
            if (PF.cpu_auto) {
                const bool card_done = cudaEventQuery(PF.exdone) == cudaSuccess;
                cudaGetLastError();
                if (card_done && cpu_had) PF.cpu_dyn = std::max(1, PF.cpu_dyn - 1);
                else if (!card_done) PF.cpu_dyn = std::min(PF.cpu_rows, PF.cpu_dyn + 1);
            }
            if (ncr) k_rows_scatter<<<ncr, 256, 0, D.st>>>(PF.O, PF.d_cout, PF.d_cidx + (size_t)m->nexp * PF.cpu_rows, m->lat);
            k_ex_tail_b<<<ns, 768, 0, D.st>>>(PF.O, rte, d->renorm, PF.lat2, m->lat, K, m->eps);
            gemm_b(PF.U, PF.lat2, d->up, ns, EP_ADD);
        }
        m->pos += ns;
    }
    CK(cudaStreamSynchronize(D.st));
    if (g_qprof > 0 && g_qn > 1) {
        double t[16] = {0}, tt = 0;
        for (int i = 1; i < g_qn; i++) { float ms = 0; CK(cudaEventElapsedTime(&ms, g_qe[i - 1], g_qe[i])); t[g_qc[i]] += ms; tt += ms; }
        fprintf(stderr, "nemochonk cuda: the prompt's card time %.2f ms:", tt);
        for (int i = 1; i < 16; i++) fprintf(stderr, " %s %.2f", g_qnm[i], t[i]);
        fprintf(stderr, " (host: wait %.2f ms, rows %.2f ms)\n", 1e3 * g_emb_sync, 1e3 * g_emb_fill); g_emb_sync = g_emb_fill = 0;
    }
    if (gpl) {   /* the card's counts into the history */
        std::vector<uint32_t> u((size_t)m->nb * m->nexp);
        CK(cudaMemcpy(u.data(), PF.duse, u.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemset(PF.duse, 0, u.size() * 4));
        for (size_t i = 0; i < u.size(); i++) D.use[i] += u[i];
    }
    D.nact = D.nslots;   /* the borrowed slots back, empty: the hand takes them in its turn */
    if (D.res_want) res_on(m);   /* every expert resident: the borrowed ones back now */
    if (getenv("NC_PF_LOG")) fprintf(stderr, "nemochonk cuda: prefill %d slots borrowed, %lld groups resident, %lld through the ring (%lld staged ahead, %lld few-row ones on the CPU in %.2f s); host: routing wait %.2f s, plan %.2f s, ring wait %.2f s, staging %.2f s\n",
                                     PF.wslots, PF.hits, PF.ring_n, PF.ahead, PF.cpu_ex, PF.t_cpu, PF.t_sync, PF.t_plan, PF.t_wait, PF.t_copy);
}

/* the routing history (as .coli_usage): a count a block and expert,
 * summed over runs. The warm start fills the slots with the most chosen experts, the most chosen first */
/* every expert resident for good (the slots hold them all): any one out (the prefill borrowed its slot) back in a free
 * slot, the expert -> slot table to the card, the steps with no host wait (k_ex1q_r) */
static void res_on(NcModel *m) {
    const int nbm = m->nb + (m->mtp ? 1 : 0);
    const size_t n = (size_t)nbm * m->nexp;
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    std::vector<int> out, fr;
    for (int i = 0; i < nbm; i++) if (m->b[i].ffn == 'E') for (int e = 0; e < m->nexp; e++) if (D.b[i].slot_of[e] < 0) out.push_back(i * m->nexp + e);
    for (int sl = 0; sl < D.nact && fr.size() < out.size(); sl++) if (D.slot_layer[sl] < 0) fr.push_back(sl);
    D.res = 0;
    if (fr.size() < out.size()) return;
    for (size_t b0 = 0; b0 < out.size(); b0 += KMAX) {
        const int nb = (int)std::min((size_t)KMAX, out.size() - b0);
        CK(cudaStreamSynchronize(D.st));
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nb; i++) {
            const Expert *X = &m->b[out[b0 + i] / m->nexp].ex[out[b0 + i] % m->nexp]; uint8_t *st = D.stage + (size_t)i * D.up_bytes;
            nc_stage_one(m, X, st);
        }
        for (int i = 0; i < nb; i++) {
            const int bi = out[b0 + i] / m->nexp, e = out[b0 + i] % m->nexp, sl = fr[b0 + i];
            nc_up(slot_ptr(sl), D.stage + (size_t)i * D.up_bytes, 1, D.st);
            D.slot_layer[sl] = bi; D.slot_exp[sl] = e; D.b[bi].slot_of[e] = sl;
        }
    }
    CK(cudaStreamSynchronize(D.st));
    if (D.next_free < D.nact) D.next_free = D.nact;
    std::vector<int> tab(n, 0);
    for (int i = 0; i < nbm; i++) if (m->b[i].ffn == 'E') for (int e = 0; e < m->nexp; e++) tab[(size_t)i * m->nexp + e] = D.b[i].slot_of[e];
    if (!D.stab) { D.stab = (int *)dmalloc(n * 4); D.rdev = dzero(2 * KMAX); }
    CK(cudaMemcpy(D.stab, tab.data(), n * 4, cudaMemcpyHostToDevice));
    D.res = 1;
}
extern "C" void nc_cuda_warm(NcModel *m, const char *path) {
    /* the slots hold every expert (a GB10's 48 GB: 25 tok/s cold, 40 once the hits had filled them): all of them now,
     * the history or not; else the history's most used */
    const int nbm = m->nb + (m->mtp ? 1 : 0);   /* (the MTP head's block too: its experts after the file's) */
    const size_t n = (size_t)nbm * m->nexp, nf = (size_t)m->nb * m->nexp;
    int nmoe = 0; for (int i = 0; i < nbm; i++) nmoe += m->b[i].ffn == 'E';
    const bool every = D.nslots >= nmoe * m->nexp;
    FILE *f = fopen(path, "rb");
    if (!f && !every) return;
    if (f) { if (fread(D.use, 4, nf, f) != nf) memset(D.use, 0, nf * 4); fclose(f); }
    std::vector<std::pair<uint32_t, int>> all;
    for (size_t i = 0; i < n; i++) if ((every || D.use[i]) && m->b[i / m->nexp].ffn == 'E') all.push_back({D.use[i], (int)i});
    std::sort(all.begin(), all.end(), [](const std::pair<uint32_t, int> &a, const std::pair<uint32_t, int> &b) { return a.first > b.first; });
    if (D.fit) {   /* each class its own most used, as many as its slots */
        int left[16]; for (int c = 0; c < D.ncls; c++) left[c] = D.fc_hi[c] - D.fc_nf[c];
        size_t w = 0;
        for (size_t i = 0; i < all.size(); i++) if (left[D.blk_cls[all[i].second / m->nexp]]-- > 0) all[w++] = all[i];
        all.resize(w);
    }
    if ((int)all.size() > D.nslots) all.resize(D.nslots);
    std::vector<int> pk(nbm, -1); { int c = 0; for (int i = 0; i < nbm; i++) if (m->b[i].ffn == 'E') pk[i] = c++; }   /* (packed: a block's slots) */
    if (D.packed) D.next_free = D.nslots;
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    const double t0 = pf_now();
    for (size_t b0 = 0; b0 < all.size(); b0 += KMAX) {
        const int nb = (int)std::min((size_t)KMAX, all.size() - b0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nb; i++) {
            const int bi = all[b0 + i].second / m->nexp, e = all[b0 + i].second % m->nexp;
            const Expert *X = &m->b[bi].ex[e]; uint8_t *st = D.stage + (size_t)i * D.up_bytes;
            nc_stage_one(m, X, st);
        }
        for (int i = 0; i < nb; i++) {
            const int bi = all[b0 + i].second / m->nexp, e = all[b0 + i].second % m->nexp, sl = D.packed ? pk[bi] * m->nexp + e : D.fit ? D.fc_nf[D.blk_cls[bi]]++ : D.next_free++;
            nc_up(slot_ptr(sl), D.stage + (size_t)i * D.up_bytes, 1, D.st);
            D.slot_layer[sl] = bi; D.slot_exp[sl] = e; D.b[bi].slot_of[e] = sl;
        }
        CK(cudaStreamSynchronize(D.st));
    }
    fprintf(stderr, "nemochonk cuda: warm start, %zu experts %s in %.1f s\n", all.size(), every ? "(every one)" : "from the history", pf_now() - t0);
    const char *re = getenv("NC_RESIDENT");
    if (every && (int)all.size() == nmoe * m->nexp && D.q8 == 2 && D.hit_first && D.early && D.tail_skip <= 0 && (!re || atoi(re))) {
        D.res_want = 1; res_on(m);
        { const char *g = getenv("NC_GRAPH"); D.graph = !g || atoi(g); }
        for (int i = 0; i < m->nb; i++) D.nmoe_n += m->b[i].ffn == 'E';
        if (D.res) fprintf(stderr, "nemochonk cuda: every expert resident, the steps run without host waits (NC_RESIDENT=0: with)\n");
    }
}
/* the vision tower's products on the card (mistral_vision.h's device hook):
 * nothing kept beside the model, a matrix up for its products and the buffers freed after the picture. A picture's
 * buffers grow to its largest product; an allocation the card has no room for leaves the product to the CPU */
static struct { void *w; float *x, *y, *q, *k, *v, *o, *s, *qh, *kp, *vt, *oh; size_t nw, nx, ny, nq, nk, nv, no, ns, nqh, nkp, nvt, noh; } VB;
static int vb_grow(void **p, size_t *have, size_t need) {
    if (*have >= need) return 1;
    if (*p) cudaFree(*p);
    *p = NULL; *have = 0;
    if (cudaMalloc(p, need) != cudaSuccess) { cudaGetLastError(); *p = NULL; return 0; }
    *have = need; return 1;
}
extern "C" int nc_cuda_vis_mm(const void *w, int bf16, int O, int I, const float *x, int S, float *y) {
    if (I % 16) return 0;
    const size_t bw = (size_t)O * I * (bf16 ? 2 : 4), bx = (size_t)S * I * 4, by = (size_t)S * O * 4;
    if (!vb_grow(&VB.w, &VB.nw, bw) || !vb_grow((void **)&VB.x, &VB.nx, bx) || !vb_grow((void **)&VB.y, &VB.ny, by)) return 0;
    CK(cudaMemcpyAsync(VB.w, w, bw, cudaMemcpyHostToDevice, D.st));
    CK(cudaMemcpyAsync(VB.x, x, bx, cudaMemcpyHostToDevice, D.st));
    const dim3 g((O + 63) / 64, (S + 63) / 64);
    if (bf16) k_sgemm<true><<<g, 256, 0, D.st>>>(VB.y, VB.x, VB.w, S, O, I);
    else k_sgemm<false><<<g, 256, 0, D.st>>>(VB.y, VB.x, VB.w, S, O, I);
    CK(cudaMemcpyAsync(y, VB.y, by, cudaMemcpyDeviceToHost, D.st));
    CK(cudaStreamSynchronize(D.st));
    return 1;
}
/* a head's columns of x [N, D] as rows [N, hd] (t = 0) or as a transposed [hd, ld] (t = 1); rows past N zero */
__global__ void k_vis_head(float *out, const float *x, int N, int D, int hd, int h, int ld, int t) {
    const int i = blockIdx.x, d = threadIdx.x;
    if (d >= hd) return;
    const float val = i < N ? x[(size_t)i * D + h * hd + d] : 0.f;
    if (t) out[(size_t)d * ld + i] = val; else out[(size_t)i * hd + d] = val;
}
/* a row of scores: scale, softmax over its N keys, the padding to ld zero */
__global__ void k_vis_softmax(float *s, int N, int ld, float scale) {
    float *r = s + (size_t)blockIdx.x * ld;
    __shared__ float red[32];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, r[j] * scale);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { const float e = __expf(r[j] * scale - mx); r[j] = e; sum += e; }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = 1.f / red[0];
    for (int j = threadIdx.x; j < ld; j += blockDim.x) r[j] = j < N ? r[j] * inv : 0.f;
}
/* a head's [N, hd] output into its columns of att [N, D] */
__global__ void k_vis_put(float *att, const float *oh, int D, int hd, int h) {
    const int i = blockIdx.x, d = threadIdx.x;
    if (d < hd) att[(size_t)i * D + h * hd + d] = oh[(size_t)i * hd + d];
}
extern "C" int nc_cuda_vis_attn(const float *q, const float *k, const float *v, float *att, int N, int H, int hd, float scale) {
    if (hd % 16 || hd > 1024) return 0;
    const int Dm = H * hd, ld = (N + 15) / 16 * 16;
    const size_t bn = (size_t)N * Dm * 4;
    if (!vb_grow((void **)&VB.q, &VB.nq, bn) || !vb_grow((void **)&VB.k, &VB.nk, bn) || !vb_grow((void **)&VB.v, &VB.nv, bn) ||
        !vb_grow((void **)&VB.o, &VB.no, bn) || !vb_grow((void **)&VB.s, &VB.ns, (size_t)N * ld * 4) ||
        !vb_grow((void **)&VB.qh, &VB.nqh, (size_t)N * hd * 4) || !vb_grow((void **)&VB.kp, &VB.nkp, (size_t)ld * hd * 4) ||
        !vb_grow((void **)&VB.vt, &VB.nvt, (size_t)hd * ld * 4) || !vb_grow((void **)&VB.oh, &VB.noh, (size_t)N * hd * 4)) return 0;
    CK(cudaMemcpyAsync(VB.q, q, bn, cudaMemcpyHostToDevice, D.st));
    CK(cudaMemcpyAsync(VB.k, k, bn, cudaMemcpyHostToDevice, D.st));
    CK(cudaMemcpyAsync(VB.v, v, bn, cudaMemcpyHostToDevice, D.st));
    for (int h = 0; h < H; h++) {
        k_vis_head<<<N, hd, 0, D.st>>>(VB.qh, VB.q, N, Dm, hd, h, 0, 0);
        k_vis_head<<<ld, hd, 0, D.st>>>(VB.kp, VB.k, N, Dm, hd, h, 0, 0);
        k_vis_head<<<ld, hd, 0, D.st>>>(VB.vt, VB.v, N, Dm, hd, h, ld, 1);
        k_sgemm<false><<<dim3((ld + 63) / 64, (N + 63) / 64), 256, 0, D.st>>>(VB.s, VB.qh, VB.kp, N, ld, hd);   /* S [N, ld] */
        k_vis_softmax<<<N, 256, 0, D.st>>>(VB.s, N, ld, scale);
        k_sgemm<false><<<dim3((hd + 63) / 64, (N + 63) / 64), 256, 0, D.st>>>(VB.oh, VB.s, VB.vt, N, hd, ld);   /* O [N, hd] */
        k_vis_put<<<N, hd, 0, D.st>>>(VB.o, VB.oh, Dm, hd, h);
    }
    CK(cudaMemcpyAsync(att, VB.o, bn, cudaMemcpyDeviceToHost, D.st));
    CK(cudaStreamSynchronize(D.st));
    return 1;
}
extern "C" void nc_cuda_vis_free(void) {
    void *p[] = {VB.w, VB.x, VB.y, VB.q, VB.k, VB.v, VB.o, VB.s, VB.qh, VB.kp, VB.vt, VB.oh};
    for (unsigned i = 0; i < sizeof p / sizeof p[0]; i++) if (p[i]) cudaFree(p[i]);
    memset(&VB, 0, sizeof VB);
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
    snprintf(out, n, "experts: %lld hits, %lld misses (%.1f%% hit), %lld of them on the CPU, %lld promoted%s", D.hits, D.misses, D.hits + D.misses ? 100.0 * D.hits / (D.hits + D.misses) : 0.0, D.cpu_n, D.promos, D.skipped ? ", some skipped (NC_TAIL_SKIP)" : "");
    if (D.scr_n) fprintf(stderr, "nemochonk cuda: screen check: %lld tokens, %lld with other picks than the whole product\n", D.scr_n, D.scr_bad);
}

#ifdef NC_GPU_LIB
#ifdef _WIN32
#define NC_EXPORT __declspec(dllexport)
#else
#define NC_EXPORT __attribute__((visibility("default")))
#endif
extern "C" NC_EXPORT int nc_gpu_open(int abi, const NcHost *host, NcGpu *gpu) {
    if (abi != NC_GPU_ABI || !host || !host->expert || !host->expert_rows || !host->experts || !gpu) return 0;
    g_host = *host;
    gpu->init = nc_cuda_init; gpu->forward = nc_cuda_forward; gpu->stats = nc_cuda_stats; gpu->forward_t = nc_cuda_forward_t;
    gpu->keep = nc_cuda_keep; gpu->mtp = nc_cuda_mtp; gpu->state = nc_cuda_state; gpu->prefill = nc_cuda_prefill;
    gpu->warm = nc_cuda_warm; gpu->save_usage = nc_cuda_save_usage;
    gpu->vis_mm = nc_cuda_vis_mm; gpu->vis_attn = nc_cuda_vis_attn; gpu->vis_free = nc_cuda_vis_free;
    gpu->cache = nc_cuda_cache; gpu->cache_copy = nc_cuda_cache_copy;
    return 1;
}
#endif
