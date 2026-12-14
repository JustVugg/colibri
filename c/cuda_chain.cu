/* cuda_chain.cu -- the dense chain on a CUDA device: cuda_chain.h's table.
 *
 * Buffers, frames and the chain's kernels. Each kernel is the arithmetic of the
 * shader of the same name in shaders/chain_*.comp, ported line for line (the sums in
 * the same order, the same sentinels), so the two chains give the same bits for the
 * same bits in and tests/test_vk_chain.c's references hold here too. Not so for the
 * attention decode (blocks of 32 positions, four threads a position) and the one-warp
 * router (cc_route_warp_k: a softmax over the picked K at norm_eps 0), which keep the
 * references' picks and their values to rounding, not their bits. The matmul is
 * the backend's own GEMV / GEMM kernel (coli_cuda_tensor_gemm_async) on the chain's
 * stream.
 *
 * One context per CUDA device: a non-blocking stream (the backend's synchronous
 * cudaMemcpy on the legacy default stream must not serialize the chain behind the
 * expert tier's work), one event per frame, the lost flag. UP and DOWN buffers are
 * page-locked host memory mapped into the device (cudaHostAlloc, cudaHostAllocMapped):
 * the kernels read or write them over the bus, the host through cc_ptr, nothing
 * copied. A CUDA error in any call marks the context lost: every later call returns
 * 0 and the engine rebuilds on the CPU, as with the Vulkan chain. */
#include "backend_cuda.h"
#include "backend_gpu_compat.h"
#define COLI_CUDA_CHAIN_NO_WRAPPERS
#include "cuda_chain.h"
#include "cuda_route.cuh"   /* cc_route_256w_k's picks (cr_route_256w), backend_cuda.cu's router_route_k's too */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#ifndef _WIN32
#include <unistd.h>   /* access: WSL2's /dev/dxg (cc_flush_on) */
#endif

/* Two of backend_cuda.cu's, for this file alone (the same DLL / object set, never the
 * host's: not in backend_cuda.h, not in the loader): a resident tensor's format and
 * shape, and its GEMV / GEMM on a stream the caller owns (a cudaStream_t, NULL = the
 * device's default) with device pointers, no transfer, no synchronization. */
extern "C" int coli_cuda_tensor_shape(const ColiCudaTensor *t, int *fmt, int *I, int *O);
extern "C" int coli_cuda_tensor_gemm_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream);
extern "C" int coli_cuda_tensor_glu_async(ColiCudaTensor *tg, ColiCudaTensor *tu, float *y_dev, const float *x_dev, int S, void *stream);
extern "C" int coli_cuda_tensor_multi_async(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *x_dev, int S, void *stream,
                                            const int *ep, const float *fc);
/* the caller's word for this thread's next matmul: x as it was at the stream's last one (its
 * quantization kept) */
extern "C" void coli_cuda_bd_x_same(int on);
extern "C" const void *coli_cuda_bd_scratch_of(void *stream);
extern "C" int coli_cuda_tensor_gemv_rows_async(ColiCudaTensor *t, const int *ids_dev, float *y_dev, const float *x_dev, int n, void *stream);
/* and the routed experts' kernels (cc_moe), on the same terms, and a resident tensor's device copy */
extern "C" int coli_cuda_tensor_dev(const ColiCudaTensor *t, const void **w, const float **sc, int *gs);
extern "C" int coli_cuda_load_module(void);
extern "C" int coli_cuda_tensor_gemm_hcmix_async(ColiCudaTensor *t, float *mixed, const float *x, const float *hn, int S, int H, int C,
                                                 float fc, void *stream);
extern "C" int coli_cuda_moe_cols_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                        float *hid, float *y, const CcMoe *p, int cols, void *stream);
extern "C" int coli_cuda_moe_stage(int device, void *stage, size_t slot_bytes, int slots);
extern "C" int coli_cuda_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream);

extern "C" int coli_cuda_qwen36_gemm_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream);
extern "C" int coli_cuda_swiglu_formats_supported(const ColiCudaTensor *g, const ColiCudaTensor *u);
extern "C" int coli_cuda_tensor_swiglu_async(ColiCudaTensor *tg, ColiCudaTensor *tu, float *y_dev, const float *x_dev, int S, void *stream);
extern "C" int coli_cuda_tensor_swiglu_weights_async(ColiCudaTensor *tg, ColiCudaTensor *tu, float *y_dev,
                                                    const float *x_dev, int S, void *stream, int pair_codes);
extern "C" int coli_cuda_qwen36_moe_async(int device, const CcExpert *tab, const float *x, const int *ids, const float *w,
                                   float *hid, float *y, const float *hy, const CcMoe *p, void *stream, size_t hid_floats);
extern "C" void coli_cuda_qx_invalidate(int device, const float *y_dev, size_t n_floats);
extern "C" int coli_cuda_qx_prepare(int device, const float *y_dev, int S, int I, int8_t **xq_out, float **xs_out, int s0 = 0, int only_i8 = 0);
#include "qwen36_cuda_profile.h"
extern "C" int coli_cuda_enable_qwen36(int device, int enabled);
extern "C" void coli_cuda_set_qwen36_mask(int device, unsigned mask);
extern "C" void coli_cuda_set_l2_fetch(int device, int enabled);
extern "C" int coli_cuda_qwen36_gemm_seq_async(ColiCudaTensor *, float *, const float *, int, void *, uint64_t);

struct CcBuf { int kind, dev; size_t bytes; float *d; void *h; unsigned long long down_seq, wgen; int view; };   /* view: memory the caller owns */

namespace {
#define CC_UP_MARKS 1024   /* host_up's marks in flight (three a promoted expert) */
struct CcCtx {
    unsigned kernel_mask;
    int device, up, lost, in_frame, device_profile, qx_warmed;
    int capturing, cap_broke;   /* graph_begin..graph_end: the stream records; an error then breaks the capture */
    int major, minor, sm_count;   /* the device's compute capability and SM count */
    int f2_big;  /* cc_attn_f2's head dim 256 (66 KiB of shared memory): 1 allowed, -1 refused, 0 not asked */
    int f2_big_h;   /* the same for its float16 cache's kernel */
    int tiled_f2_big[2];
    int f2_mid, f2_mid_h;   /* the same for head dim 256's blocks of 16 keys (49.5 KiB: a T4 gives 64) */
    int f2_b3[2], f2_m3[2], f2_b6[2];   /* the same for its three- and six-warp kernels (12 query heads a kv head), [float16 cache] */
    int f2_w8[2], f2_w8m[2];   /* the eight-warp kernels' (128 rows a block; keys in blocks of 32, of 16), [float16 cache] */
    cudaStream_t stream;
    /* side_begin .. side_end: the ops in between on side_st (forked off the frames' stream at side_f), the frames'
     * stream back after them; side_join: the frames' stream waits for them (side_j) */
    cudaStream_t side_st, side_main; cudaEvent_t side_f, side_j; int side_made, side_on, side_pend;
    cudaEvent_t ev; int ev_ok, ev_pending;
    cudaEvent_t mark_ev[2]; int mark_made;   /* cc_mark's two marks on the frames' stream */
    /* staging (cc_fetch): the copy stream, and for each of its two banks the copies' event and the
     * buffer's last reader's */
    cudaStream_t cs; cudaEvent_t ev_fetched[2], ev_free[2]; int cs_ok;
    cudaEvent_t ev_down, ev_down_done;
    unsigned long long down_seq, down_joined;
    int pend_norm; CcBuf *pend_nx, *pend_nw; CcNorm pend_np;
    /* host_up: the copies' marks, a ring of CC_UP_MARKS events on the copy stream */
    cudaEvent_t up_ev[CC_UP_MARKS]; unsigned up_seq, up_made; cudaEvent_t up_after;
    float *adec; size_t adec_bytes;   /* cc_attn_dec_k's blocks */
    float *dn_scr; size_t dn_scr_bytes;   /* cc_dnrec_split_k persistent qk/bd scratch */
    float *pick_scr; size_t pick_scr_bytes;   /* cc_pick_launch multi-block scratch */
    unsigned long long adec_gen;      /* incremented on every adec realloc for graph fingerprinting */
    unsigned *rr_count;   /* cc_router_route's word: its blocks' count, 0 between launches */
    /* the scratch a resize retired: freed once a later frame has been waited for (a stream
     * sync here could wait on a cc_wait_host kernel whose host side comes after this frame) */
    float *adec_old[4]; int adec_n_old;
    float *sdec; size_t sdec_bytes;
    void *pick_tmp; size_t pick_tmp_bytes;   /* multi-block pick scratch (allocated once in cc_init, never inside capture) */
    float *dn_tmp; size_t dn_tmp_bytes;   /* persistent qk+bd scratch for cc_dnrec_split_k */
    unsigned long long dn_tmp_gen;        /* incremented on every dn_tmp realloc for graph fingerprinting */
};
static inline bool cc_uses_feature(const CcCtx *c, unsigned feature) {
    return c->device_profile && (c->kernel_mask & feature);
}

/* The L4 and RTX 4090 activation cache packs the ordered float norm. */
static inline bool cc_pack_float_norm(const CcCtx *c) {
    return (c->device_profile == Q36_GPU_L4 || c->device_profile == Q36_GPU_4090) && cc_uses_feature(c, Q36_ACTIVATION_CACHE);
}

CcCtx g_cc[COLI_CUDA_MAX_DEVICES];
/* the retired attention scratches, after the stream was seen to pass the frames that read them */
static void cc_adec_reap(CcCtx *c) {
    for (int i = 0; i < c->adec_n_old; i++) cudaFree(c->adec_old[i]);
    c->adec_n_old = 0;
}
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
/* persistent qk+bd scratch for cc_dnrec_split_k (retires old buffers via adec_old, never allocs in capture) */
static float *cc_dn_tmp_get(CcCtx *c, size_t need) {
    if (need <= c->dn_tmp_bytes && c->dn_tmp) return c->dn_tmp;
    if (c->capturing) return nullptr;
    if (c->dn_tmp) {
        if (c->adec_n_old == 4) {
            if (cudaStreamSynchronize(c->stream) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            cc_adec_reap(c);
        }
        c->adec_old[c->adec_n_old++] = c->dn_tmp;
    }
    c->dn_tmp = nullptr; c->dn_tmp_bytes = 0; c->dn_tmp_gen++;
    const size_t want = need + need / 2;
    if (cudaMalloc((void **)&c->dn_tmp, want) == cudaSuccess) c->dn_tmp_bytes = want;
    else { c->dn_tmp = nullptr; (void)cudaGetLastError(); return nullptr; }
    return c->dn_tmp;
}
#endif
int g_ncc, g_cur = -1;   /* g_cur: index into g_cc of the current context */
CcStats g_st;

double cc_now_ms(void) {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
/* a count of the calls that reach a context (each op's first step): two matmuls with nothing
 * between them see consecutive counts (cc_matmul: its input unchanged since the last) */
static std::atomic<unsigned long long> g_cc_seq{0};
static thread_local unsigned long long t_cc_seq = 0;   /* this thread's last count */
/* the input of the chain's last matmul on this thread (cc_matmul: its quantization and f16 copy stay for the next) */
struct CcMmLast { const float *x; int S, I; unsigned long long seq; cudaStream_t st; };
static thread_local CcMmLast g_mm_last = {nullptr, 0, 0, 0, nullptr};
CcCtx *cur(void) { t_cc_seq = ++g_cc_seq; return g_cur >= 0 ? &g_cc[g_cur] : nullptr; }
CcCtx *ctx_of(int device) { t_cc_seq = ++g_cc_seq; for (int i = 0; i < g_ncc; i++) if (g_cc[i].device == device) return &g_cc[i]; return nullptr; }
/* every call: the context's device current (the backend's other calls switch it) */
static int cc_flush_norm(CcCtx *c);
static int cc_join_down(CcCtx *c);
enum CcOrdering { CC_ORDERED, CC_OVERLAP_DOWN, CC_FUSE_ROPE };
/* An operation taking CC_OVERLAP_DOWN orders writes to a pending readback's source and reads
 * of its destination through fpw/fp. Other operations (including submit and signal) join all
 * previous readbacks: a host that sees their completion can consume the downloaded data. */
CcCtx *live(CcCtx *c, CcOrdering order) {
    if (!c || !c->up || c->lost) return nullptr;
    if (cudaSetDevice(c->device) != cudaSuccess) { c->lost = 1; (void)cudaGetLastError(); return nullptr; }
    if (order == CC_ORDERED && c->down_seq != c->down_joined && !cc_join_down(c)) return nullptr;
    if (c->pend_norm && order != CC_FUSE_ROPE && !cc_flush_norm(c)) return nullptr;
    return c;
}
CcCtx *live(CcOrdering order = CC_ORDERED) { return live(cur(), order); }
int cc_ok(CcCtx *c, cudaError_t e, const char *what) {
    if (e == cudaSuccess) return 1;
    if (c && c->capturing) {   /* graph_end reports it; the caller runs the ops again without a graph */
        std::fprintf(stderr, "[CUDA] chain: %s: %s -- during a graph capture\n", what, cudaGetErrorString(e));
        (void)cudaGetLastError();
        c->cap_broke = 1;
        return 0;
    }
    std::fprintf(stderr, "[CUDA] chain: %s: %s -- the device is lost to the chain\n", what, cudaGetErrorString(e));
    (void)cudaGetLastError();
    if (c) c->lost = 1;
    return 0;
}
int launched(CcCtx *c, const char *what) { g_st.ops++; return !c->lost && cc_ok(c, cudaGetLastError(), what); }
static int cc_join_down(CcCtx *c) {
    if (!cc_ok(c, cudaStreamWaitEvent(c->stream, c->ev_down_done, 0), "copy down order")) return 0;
    c->down_joined = c->down_seq;
    return 1;
}
static void cc_down_access(const CcBuf *b) {
    if (b && b->down_seq && g_cur >= 0 && b->down_seq > g_cc[g_cur].down_joined)
        (void)cc_join_down(&g_cc[g_cur]);
}
unsigned grid1(size_t n, unsigned block) { size_t g = (n + block - 1) / block; return g > 0x7fffffffu ? 0x7fffffffu : (unsigned)g; }
const float *fp(const CcBuf *b) {
    if (b && b->kind == CC_DOWN) cc_down_access(b);
    return b ? b->d : nullptr;
}
float *fpw(CcBuf *b) {
    if (b && g_cur >= 0) {
        cc_down_access(b);
        b->wgen++;
        coli_cuda_qx_invalidate(b->dev, b->d, b->bytes / sizeof(float));
    }
    return b ? b->d : nullptr;
}
}

/* ---- kernels: shaders/chain_*.comp, line for line --------------------------- */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define cc_shfl_xor(v, o)  __shfl_xor((v), (o), 32)   /* 32-lane groups on a wave64 device too */
#define cc_shfl_down(v, o) __shfl_down((v), (o), 32)
#define cc_shfl(v, l)      __shfl((v), (l), 32)
__device__ __forceinline__ int cc_any32(int p) {
    int v = p ? 1 : 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor(v, o, 32);
    return v;
}
__device__ static __forceinline__ unsigned cc_ballot32(int pred) {
    const unsigned long long m = __ballot(pred);
    return (unsigned)((warpSize == 64 && (threadIdx.x & 32)) ? (m >> 32) : (m & 0xffffffffull));
}
#else
#define cc_shfl_xor(v, o)  __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#define cc_shfl_down(v, o) __shfl_down_sync(0xffffffffu, (v), (o), 32)
#define cc_shfl(v, l)      __shfl_sync(0xffffffffu, (v), (l), 32)
#define cc_any32(p)        __any_sync(0xffffffffu, (p))
__device__ static __forceinline__ unsigned cc_ballot32(int pred) {
    return __ballot_sync(0xffffffffu, pred);
}
#endif
/* red[0..255]'s binary tree sum: 2-barrier 1-warp 8-way fold (exact pair order of 128, 64, 32
 * halvings), then five shfl_downs (off = 16, 8, 4, 2, 1), bit-identical (0 ULP) to eight halvings */
__device__ __forceinline__ float cc_norm_reduce(float *red, float acc, int tid) {
    red[tid] = acc;
    __syncthreads();
    if (tid < 32) {
        float a0 = __fadd_rn(red[tid],      red[tid + 128]);
        float a1 = __fadd_rn(red[tid + 64], red[tid + 192]);
        float a2 = __fadd_rn(red[tid + 32], red[tid + 160]);
        float a3 = __fadd_rn(red[tid + 96], red[tid + 224]);
        float v = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, cc_shfl_down(v, off));
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ int8_t cc_f_s8(float x) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned b;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b) : "f"(x));
    return (int8_t)b;
#else
    float r = rintf(x);
    return (int8_t)(r < -128.f ? -128 : (r > 127.f ? 127 : (int)r));
#endif
}
__device__ __forceinline__ uint32_t cc_f4_s8x4(float4 v, float sc) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned b0, b1, b2, b3;
    float x0 = v.x * sc, x1 = v.y * sc, x2 = v.z * sc, x3 = v.w * sc;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b0) : "f"(x0));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b1) : "f"(x1));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b2) : "f"(x2));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(b3) : "f"(x3));
    unsigned p01 = __byte_perm(b0, b1, 0x1040u);
    unsigned p23 = __byte_perm(b2, b3, 0x1040u);
    return __byte_perm(p01, p23, 0x5410u);
#else
    uint32_t b0 = (uint8_t)cc_f_s8(v.x * sc);
    uint32_t b1 = (uint8_t)cc_f_s8(v.y * sc);
    uint32_t b2 = (uint8_t)cc_f_s8(v.z * sc);
    uint32_t b3 = (uint8_t)cc_f_s8(v.w * sc);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}
template <int OUT_I8 = 0>
__global__ static void cc_norm_pack_k(const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y, CcNorm p,
                                 int8_t *__restrict__ xq = nullptr, float *__restrict__ xs = nullptr) {
    __shared__ float red[OUT_I8 ? 8 : 256];
    int g = blockIdx.x;
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    int tid = threadIdx.x;
    float acc = 0.f, rv[8];
    const bool pre = (p.flags & 8) != 0;
    if (OUT_I8) {
        /* D == 2048, per_row == 1, !pre, 16B-aligned: 2 float4s per thread, 1 barrier, half-warp Q8_1 group */
        float4 xv[2];
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int d0 = k * 1024 + tid * 4;
            xv[k] = *reinterpret_cast<const float4 *>(x + xb + d0);
            acc += xv[k].x * xv[k].x + xv[k].y * xv[k].y + xv[k].z * xv[k].z + xv[k].w * xv[k].w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += cc_shfl_xor(acc, off);
        if ((tid & 31) == 0) red[tid >> 5] = acc;
        __syncthreads();
        float sum = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
        float r = ((p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum * (1.f / 2048.f) + p.eps)) * p.post;
        float bias = (p.flags & 1) ? 1.f : 0.f;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int d0 = k * 1024 + tid * 4;
            float4 wv = (p.flags & 2) ? make_float4(1.f, 1.f, 1.f, 1.f) : *reinterpret_cast<const float4 *>(w + wb + d0);
            float4 yv = make_float4(xv[k].x * (wv.x + bias) * r, xv[k].y * (wv.y + bias) * r,
                                    xv[k].z * (wv.z + bias) * r, xv[k].w * (wv.w + bias) * r);
            if (OUT_I8 == 1) *reinterpret_cast<float4 *>(y + yb + d0) = yv;
            float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, cc_shfl_xor(amax, off));
            float inv_sx = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
            *reinterpret_cast<uint32_t *>(xq + yb + d0) = cc_f4_s8x4(yv, inv_sx);
            if ((tid & 15) == 0) xs[(size_t)(yb + d0) >> 6] = amax * (1.f / 127.f);
        }
        return;
    }
    if (p.D == 256) {
        float xi = x[xb + tid], v = pre ? xi * w[wb + tid] : xi;
        float sum = cc_norm_reduce(red, v * v, tid);
        float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum * (1.f / 256.f) + p.eps);
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + tid] : w[wb + tid]);
        y[yb + tid] = xi * (pre ? w[wb + tid] : wv) * r * p.post;
        return;
    }
    if (p.D <= 2048) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < p.D) {
                float xi = x[xb + i], v = pre ? xi * w[wb + i] : xi;
                rv[k] = xi; acc += v * v;
            }
        }
        float sum = cc_norm_reduce(red, acc, tid);
        float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int i = tid + k * 256;
            if (i < p.D) {
                float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + i] : w[wb + i]);
                y[yb + i] = rv[k] * (pre ? w[wb + i] : wv) * r * p.post;
            }
        }
        return;
    }
    for (int i = tid; i < p.D; i += 256) { float v = pre ? x[xb + i] * w[wb + i] : x[xb + i]; acc += v * v; }
    float sum = cc_norm_reduce(red, acc, tid);
    float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
    for (int i = tid; i < p.D; i += 256) {
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + i] : w[wb + i]);
        y[yb + i] = x[xb + i] * (pre ? w[wb + i] : wv) * r * p.post;
    }
}
/* Single-pass bit-exact RMSNorm up to D <= NV * 256 (NV=8: 2048, NV=12: 3072 covering D=2304/2560,
 * NV=16: 4096, NV=20: 5120, NV=24: 6144; NV=0: arbitrary D 2-pass fallback). Preserves the exact
 * tid + 256*k accumulation order and 256-lane binary-tree reduction while avoiding a second memory
 * trip on x/w and cutting the reduction to 2 barriers. */
template<int NV>
__global__ static void cc_norm_k(const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y, CcNorm p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    int g = blockIdx.x;
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    int tid = threadIdx.x;
    float acc = 0.f;
    const bool pre = (p.flags & 8) != 0;
    constexpr int NARR = NV > 0 ? NV : 1;
    float xv[NARR], wv[NARR];
    if constexpr (NV > 0) {
        const bool wt = pre || !(p.flags & 2);
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            xv[k] = i < p.D ? x[xb + i] : 0.f;
            wv[k] = wt && i < p.D ? w[wb + i] : 0.f;
        }
        #pragma unroll
        for (int k = 0; k < NV; k++)
            if (tid + 256 * k < p.D) { float v = pre ? xv[k] * wv[k] : xv[k]; acc += v * v; }
    } else {
        (void)xv; (void)wv;
        for (int i = tid; i < p.D; i += 256) { float v = pre ? x[xb + i] * w[wb + i] : x[xb + i]; acc += v * v; }
    }
    const float sum = cc_norm_reduce(red, acc, tid);
    float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
    if constexpr (NV > 0) {
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (i >= p.D) continue;
            float wf = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wv[k] : wv[k]);
            y[yb + i] = xv[k] * (pre ? wv[k] : wf) * r * p.post;
        }
    } else {
        for (int i = tid; i < p.D; i += 256) {
            float wf = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + i] : w[wb + i]);
            y[yb + i] = x[xb + i] * (pre ? w[wb + i] : wf) * r * p.post;
        }
    }
}
/* 1-warp 0-ULP RMSNorm for D == 256: 0 smem, 0 barriers, exact 256-lane binary tree matching
 * cc_norm_k and exact cc_norm_k multiply order (xi * (pre ? wv : wf) * r * post). */
__global__ static void __launch_bounds__(32) cc_norm_256_exact_k(const float *__restrict__ x, const float *__restrict__ w,
                                                                 float *__restrict__ y, CcNorm p) {
    COLI_PDL_WAIT();
    const int g = (int)blockIdx.x, lane = threadIdx.x;
    if (g >= p.nseg) return;
    const int row = g / p.per_row, j = g - row * p.per_row;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg;
    const int yb = p.y_off + row * p.y_row + j * p.y_seg;
    const int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * 256 : 0);
    const bool pre = (p.flags & 8) != 0;
    const bool wt = pre || !(p.flags & 2);
    float xv[8], wv[8], sq[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int d = lane + k * 32;
        xv[k] = x[xb + d];
        wv[k] = wt ? w[wb + d] : 0.f;
        const float v = pre ? __fmul_rn(xv[k], wv[k]) : xv[k];
        sq[k] = __fmul_rn(v, v);
    }
    float a0 = __fadd_rn(sq[0], sq[4]);
    float a1 = __fadd_rn(sq[2], sq[6]);
    float a2 = __fadd_rn(sq[1], sq[5]);
    float a3 = __fadd_rn(sq[3], sq[7]);
    float sum = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum = __fadd_rn(sum, cc_shfl_down(sum, off));
    sum = cc_shfl(sum, 0);
    const float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / 256.f + p.eps);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int d = lane + k * 32;
        const float wf = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wv[k] : wv[k]);
        y[yb + d] = xv[k] * (pre ? wv[k] : wf) * r * p.post;
    }
}
/* cc_norm_k (D <= 2048) then cc_rope_k on the segment it wrote (r: the rope's segments are the norm's), then with F16 each
 * value rounded to float16 (ew's CC_EW_F16): the norm's sums, tree and products, the rope's pairs and the rounding as the
 * three kernels apart, so the same bits; a decode step's q, k and index heads (qwen38's attention layers) */
__device__ static inline void cc_rope_pair(float a, float b, float c, float s, float *ra, float *rb);   /* below */
__device__ static inline float cc_f16_round(float x);
template <bool F16>
__global__ static void __launch_bounds__(256) cc_norm_rope_k(const float *x, const float *__restrict__ w, float *y, CcNorm p,
                                                            const float *__restrict__ cs, CcRope rp) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    int g = blockIdx.x;
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    int tid = threadIdx.x;
    float acc = 0.f;
    const bool pre = (p.flags & 8) != 0, wt = pre || !(p.flags & 2);
    float xv[8], wv8[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = tid + 256 * k;
        xv[k] = i < p.D ? x[xb + i] : 0.f;
        wv8[k] = wt && i < p.D ? w[wb + i] : 0.f;
    }
    #pragma unroll
    for (int k = 0; k < 8; k++)
        if (tid + 256 * k < p.D) { float v = pre ? xv[k] * wv8[k] : xv[k]; acc += v * v; }
    red[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float r = (p.flags & 4) ? 1.f / sqrtf(red[0] + p.eps) : 1.f / sqrtf(red[0] / (float)p.D + p.eps);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = tid + 256 * k;
        if (i >= p.D) continue;
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wv8[k] : wv8[k]);
        y[yb + i] = xv[k] * (pre ? wv8[k] : wv) * r * p.post;
    }
    __syncthreads();   /* the segment written: its pairs read back as cc_rope_k reads them */
    const int rrow = g / rp.per_row, hh = g - rrow * rp.per_row, base = rp.x_off + rrow * rp.x_row + hh * rp.x_seg;
    for (int jj = tid; jj < rp.half_; jj += 256) {
        const int cb = rp.cs_off + rrow * rp.cs_row + 2 * jj;
        cc_rope_pair(y[base + jj], y[base + jj + rp.half_], cs[cb], cs[cb + 1], &y[base + jj], &y[base + jj + rp.half_]);
    }
    if (F16) {
        __syncthreads();
        for (int i = tid; i < p.D; i += 256) y[yb + i] = cc_f16_round(y[yb + i]);
    }
}
/* cc_norm_k for D <= 2048 with a warp a segment, eight segments a block: lane l holds cc_norm_k's threads
 * t = l + 32 m (m < 8), each partial summed over the same elements t + 256 k in the same order, then the same tree
 * (its levels 128, 64 and 32 inside a lane, 16 to 1 by shfl_down, each add red[t] + red[t + off]): the same r, the
 * same products, the same bits, without a block's eight barriers a segment (a prompt's hyper-connection norms:
 * 40,000 segments of 2048 a site) */
/* the backend's hcg_h: a float to the nearest half, within its range, a NaN staying one (hcm_half_k's rounding) */
__device__ __forceinline__ __half cc_h16(float f) { return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f)); }
/* yh: each output also as a half at its index (norm_half: the f16 copy hcm_half_k would make of y for the GEMM after) */
__global__ static void __launch_bounds__(256) cc_norm_wk(const float *__restrict__ x, const float *__restrict__ w,
                                                         float *__restrict__ y, CcNorm p, __half *__restrict__ yh) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, g = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    const bool pre = (p.flags & 8) != 0, wt = pre || !(p.flags & 2);
    float xv[8][8], part[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = lane + 32 * m + 256 * k;
            xv[m][k] = i < p.D ? x[xb + i] : 0.f;
            const float wk = wt && i < p.D ? w[wb + i] : 0.f;
            if (i < p.D) { float v = pre ? xv[m][k] * wk : xv[m][k]; acc += v * v; }
        }
        part[m] = acc;
    }
    #pragma unroll
    for (int m = 0; m < 4; m++) part[m] += part[m + 4];
    #pragma unroll
    for (int m = 0; m < 2; m++) part[m] += part[m + 2];
    part[0] += part[1];
    float v = part[0];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = v + __shfl_down_sync(0xffffffffu, v, off);
    const float tot = __shfl_sync(0xffffffffu, v, 0);
    float r = (p.flags & 4) ? 1.f / sqrtf(tot + p.eps) : 1.f / sqrtf(tot / (float)p.D + p.eps);
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = lane + 32 * m + 256 * k;
            if (i >= p.D) continue;
            const float wk = wt ? w[wb + i] : 0.f;
            float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wk : wk);
            const float o = xv[m][k] * (pre ? wk : wv) * r * p.post;
            y[yb + i] = o;
            if (yh) yh[yb + i] = cc_h16(o);
        }
    }
}
/* cc_addnorm: a block a row, a thread elements tid + 256 k as cc_norm_k's loops take them and its
 * tree, so each sum, scale and product is cc_norm_k's and the add cc_ew_k's (the products and the
 * add spelled out: an fma would round once where the kernels apart round twice). NV: D <= 256 NV. */
template<int NV, bool PRE, bool EXACT_D>
__global__ static void cc_addnorm_k(float *__restrict__ x, const float *__restrict__ t, const float *__restrict__ w,
                                    float *__restrict__ y, CcAddNorm p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int row = blockIdx.x, tid = threadIdx.x, D = p.D;
    float wn[NV];
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        const int i = tid + 256 * k;
        if constexpr (EXACT_D) wn[k] = __ldg(&w[p.w_off + i]);
        else wn[k] = i < D ? __ldg(&w[p.w_off + i]) : 0.f;
    }
    float *xr = x + p.x_off + (size_t)row * D, *yr = y + p.y_off + (size_t)row * D;
    const float *tr = t + p.t_off + (size_t)row * D;
    if constexpr (!PRE) {
        float v[NV];
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) v[k] = __fadd_rn(xr[i], tr[i]);
        }
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) { xr[i] = v[k]; acc += v[k] * v[k]; }
        }
        const float sum = cc_norm_reduce(red, acc, tid);
        const float r = 1.f / sqrtf(sum / (float)D + p.eps);
        COLI_PDL_LAUNCH_DEPENDENTS();
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) yr[i] = __fmul_rn(__fmul_rn(v[k], 1.f + wn[k]), r);
        }
    } else {
        float wp[NV];
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if constexpr (EXACT_D) wp[k] = __ldg(&w[p.wp_off + i]);
            else wp[k] = i < D ? __ldg(&w[p.wp_off + i]) : 0.f;
        }
        float v[NV], xv[NV];
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) { v[k] = tr[i]; xv[k] = xr[i]; }
            else { v[k] = 0.f; xv[k] = 0.f; }
        }
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) acc += v[k] * v[k];
        }
        const float sum1 = cc_norm_reduce(red, acc, tid);
        const float r1 = 1.f / sqrtf(sum1 / (float)D + p.eps);
        __syncthreads();
        acc = 0.f;
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) {
                float vk = __fmul_rn(__fmul_rn(v[k], 1.f + wp[k]), r1);
                vk = __fadd_rn(xv[k], vk);
                xr[i] = vk;
                v[k] = vk;
                acc += vk * vk;
            }
        }
        const float sum2 = cc_norm_reduce(red, acc, tid);
        const float r2 = 1.f / sqrtf(sum2 / (float)D + p.eps);
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (EXACT_D || i < D) yr[i] = __fmul_rn(__fmul_rn(v[k], 1.f + wn[k]), r2);
        }
    }
}
/* kv16.h's kv16_round_bits line for line: clamped, the nearest float16 (ew's CC_EW_F16) */
__device__ static inline float cc_f16_round(float x) {
    if (x > 65504.f) x = 65504.f; else if (x < -65504.f) x = -65504.f;
    unsigned u = __float_as_uint(x), s = u & 0x80000000u, m = u & 0x7fffffffu;
    if (m > 0x7f800000u) u = u | 0x400000u;
    else if (m >= 0x38800000u) u = s | ((m + 0xfffu + ((m >> 13) & 1u)) & 0xffffe000u);
    else {
        unsigned e = m >> 23, mm = (m & 0x7fffffu) | 0x800000u;
        if (e < 102u) u = s;
        else {
            unsigned sh = 126u - e, n = (mm + (1u << (sh - 1u)) - 1u + ((mm >> sh) & 1u)) >> sh;
            u = s | __float_as_uint(__fmul_rn((float)n, 5.9604644775390625e-8f));
        }
    }
    return __uint_as_float(u);
}
/* one rotate-half pair, its roundings spelled out: a * c - b * s and b * c + a * s leave the
 * compiler free to fuse either product, and it fused a different one once the pair moved here.
 * These are the ones nvcc picked for cc_rope_k on sm_120 before, for cc_rope_k and cc_rope_f16_k
 * alike, so their bits agree on every target and, on sm_120, are the rope's of before */
__device__ static inline void cc_rope_pair(float a, float b, float c, float s, float *ra, float *rb) {
    *ra = __fmaf_rn(a, c, -__fmul_rn(b, s));
    *rb = __fmaf_rn(a, s, __fmul_rn(b, c));
}
/* 8 segments of D == 256 per 256-thread block (1 warp per segment, 0 shared memory, 0 barriers):
 * tree reduction ((sq[0]+sq[4])+(sq[2]+sq[6]))+((sq[1]+sq[5])+(sq[3]+sq[7])) matches cc_norm_reduce
 * bit-for-bit (0 ULP). ROPE == 1 fuses in-register half=32 RoPE; ROPE == 2 also rounds K and V to f16.
 * M_SEG == 4 processes 4 segments per warp, caching w[0..255] (and RoPE cos/sin when per_row % 4 == 0) in registers. */
template <int ROPE = 0, int M_SEG = 1>
__global__ static void __launch_bounds__(256) cc_norm_256_k(const float *__restrict__ x, const float *__restrict__ w,
                                                            float *__restrict__ y, CcNorm p,
                                                            const float *__restrict__ cs = nullptr,
                                                            int cs_off = 0, int cs_row = 0,
                                                            float *__restrict__ v_f16 = nullptr) {
    int g0 = ((int)blockIdx.x * 8 + (int)(threadIdx.x >> 5)) * M_SEG, lane = threadIdx.x & 31;
    if (g0 >= p.nseg) return;
    const bool pre = (p.flags & 8) != 0;
    const bool needs_weights = pre || !(p.flags & CC_NORM_NOW);
    float wk[8];
    if (M_SEG > 1 && p.w_mod == 0) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = lane + k * 32;
            float wraw = needs_weights && w ? __ldg(&w[p.w_off + d]) : 1.f;
            wk[k] = pre ? wraw : ((p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wraw : wraw));
        }
    }
    float c_re = 0.f, c_im = 0.f;
    if (ROPE == 1 && M_SEG == 4 && (p.per_row & 3) == 0) {
        int row0 = g0 / p.per_row, cb0 = cs_off + row0 * cs_row + 2 * lane;
        c_re = __ldg(&cs[cb0]);
        c_im = __ldg(&cs[cb0 + 1]);
    }
    #pragma unroll
    for (int m = 0; m < M_SEG; m++) {
        int g = g0 + m;
        if (M_SEG == 1 && g >= p.nseg) return;
        int row = g / p.per_row, j = g - row * p.per_row;
        int xb = p.x_off + row * p.x_row + j * p.x_seg;
        int yb = p.y_off + row * p.y_row + j * p.y_seg;
        int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * 256 : 0);
        float xi[8], sq[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = lane + k * 32;
            float xk = x[xb + d];
            float v = xk;
            if (pre) v *= (M_SEG > 1 && p.w_mod == 0) ? wk[k] : w[wb + d];
            xi[k] = xk;
            sq[k] = __fmul_rn(v, v);
        }
        float sum = ((sq[0] + sq[4]) + (sq[2] + sq[6])) + ((sq[1] + sq[5]) + (sq[3] + sq[7]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += cc_shfl_xor(sum, off);
        float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum * (1.f / 256.f) + p.eps);
        if (ROPE >= 1) {
            int d0 = lane, d1 = lane + 32;
            float w0 = (M_SEG > 1 && p.w_mod == 0) ? wk[0] : ((p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d0] : w[wb + d0]));
            float w1 = (M_SEG > 1 && p.w_mod == 0) ? wk[1] : ((p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d1] : w[wb + d1]));
            float y0 = xi[0] * (pre && !(M_SEG > 1 && p.w_mod == 0) ? w[wb + d0] : w0) * r * p.post;
            float y1 = xi[1] * (pre && !(M_SEG > 1 && p.w_mod == 0) ? w[wb + d1] : w1) * r * p.post;
            if (ROPE == 1 && M_SEG == 4 && (p.per_row & 3) == 0) {
                cc_rope_pair(y0, y1, c_re, c_im, &y0, &y1);
            } else {
                int cb = cs_off + row * cs_row + 2 * lane;
                cc_rope_pair(y0, y1, cs[cb], cs[cb + 1], &y0, &y1);
            }
            if (ROPE == 2) {
                y0 = cc_f16_round(y0);
                y1 = cc_f16_round(y1);
                v_f16[yb + d0] = cc_f16_round(v_f16[yb + d0]);
                v_f16[yb + d1] = cc_f16_round(v_f16[yb + d1]);
            }
            y[yb + d0] = y0;
            y[yb + d1] = y1;
            #pragma unroll
            for (int k = 2; k < 8; k++) {
                int d = lane + k * 32;
                float wv = (M_SEG > 1 && p.w_mod == 0) ? wk[k] : ((p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d] : w[wb + d]));
                float yk = xi[k] * (pre && !(M_SEG > 1 && p.w_mod == 0) ? w[wb + d] : wv) * r * p.post;
                if (ROPE == 2) {
                    yk = cc_f16_round(yk);
                    v_f16[yb + d] = cc_f16_round(v_f16[yb + d]);
                }
                y[yb + d] = yk;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int d = lane + k * 32;
                float wv = (M_SEG > 1 && p.w_mod == 0) ? wk[k] : ((p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d] : w[wb + d]));
                y[yb + d] = xi[k] * (pre && !(M_SEG > 1 && p.w_mod == 0) ? w[wb + d] : wv) * r * p.post;
            }
        }
    }
}
__global__ static void cc_rope_k(float *__restrict__ x, const float *__restrict__ cs, CcRope p) {
    COLI_PDL_WAIT();
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)p.nseg * p.half_) return;
    int seg = (int)(gid / p.half_), j = (int)(gid - (long long)seg * p.half_);
    int row = seg / p.per_row, hh = seg - row * p.per_row;
    int base = p.x_off + row * p.x_row + hh * p.x_seg;
    int cb = p.cs_off + row * p.cs_row + 2 * j;
    cc_rope_pair(x[base + j], x[base + j + p.half_], cs[cb], cs[cb + 1], &x[base + j], &x[base + j + p.half_]);
}
/* cc_rope_k, then each of a segment's seg values rounded to float16 (cc_f16_round), and the
 * same values of v (at x's offsets) too: a float16 KV cache's new K and V rows in one launch
 * where the rope and two ew took three. A thread a value: below half_ its pair, from 2 * half_
 * the values past the rotation. */
__global__ static void cc_rope_f16_k(float *__restrict__ x, float *__restrict__ v, const float *__restrict__ cs, CcRope p, int seg) {
    COLI_PDL_WAIT();
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)p.nseg * seg) return;
    int sg = (int)(gid / seg), j = (int)(gid - (long long)sg * seg);
    int row = sg / p.per_row, hh = sg - row * p.per_row;
    int base = p.x_off + row * p.x_row + hh * p.x_seg;
    if (j < p.half_) {
        int cb = p.cs_off + row * p.cs_row + 2 * j;
        float ra, rb;
        cc_rope_pair(x[base + j], x[base + j + p.half_], cs[cb], cs[cb + 1], &ra, &rb);
        x[base + j] = cc_f16_round(ra);
        x[base + j + p.half_] = cc_f16_round(rb);
    } else if (j >= 2 * p.half_) x[base + j] = cc_f16_round(x[base + j]);
    v[base + j] = cc_f16_round(v[base + j]);
}
/* A cache's elements as floats: float32, or float16 (attn_h: a float16 KV cache holds the
 * numbers a float16 host cache holds, so the attention reads the same values). cc_kv4: four
 * of them at an offset that is a multiple of four. */
__device__ __forceinline__ float cc_kvf(const float *p, size_t i) { return p[i]; }
__device__ __forceinline__ float4 cc_kv4(const float *p, size_t i) { return *reinterpret_cast<const float4 *>(p + i); }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float cc_kvf(const __half *p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float4 cc_kv4(const __half *p, size_t i) {
    uint2 u = *reinterpret_cast<const uint2 *>(p + i);
    float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
#endif
/* INT8 KV cache with trailing per-(head,pos) FP32 scales at byte offset sc_off = KVH * cap * hd
 * inside the same CcBuf (2x VRAM & bandwidth savings vs FP16). */
__device__ __forceinline__ float cc_kvf_s(const float *p, size_t i, size_t, int) { return p[i]; }
__device__ __forceinline__ float4 cc_kv4_s(const float *p, size_t i, size_t, int) { return *reinterpret_cast<const float4 *>(p + i); }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float cc_kvf_s(const __half *p, size_t i, size_t, int) { return __half2float(p[i]); }
__device__ __forceinline__ float4 cc_kv4_s(const __half *p, size_t i, size_t, int) { return cc_kv4(p, i); }
#endif
__device__ __forceinline__ float cc_kvf_s(const int8_t *p, size_t i, size_t sc_off, int hd) {
    const float *sc = reinterpret_cast<const float *>(p + sc_off);
    return (float)p[i] * sc[i / (size_t)hd];
}
__device__ __forceinline__ float4 cc_kv4_s(const int8_t *p, size_t i, size_t sc_off, int hd) {
    char4 c = *reinterpret_cast<const char4 *>(p + i);
    const float *sc = reinterpret_cast<const float *>(p + sc_off);
    float s = sc[i / (size_t)hd];
    return make_float4((float)c.x * s, (float)c.y * s, (float)c.z * s, (float)c.w * s);
}
template <typename KT> static const KT *kvp(CcBuf *b) { return reinterpret_cast<const KT *>(fp(b)); }
/* one block of 128 per (head, row); K and V rows read once per tile of 128 positions;
 * hd <= 256: two dims per thread */
/* win > 0: a sliding window, the row's last win positions; snk: a sink logit per head at
 * snk[sink_off + h], in the denominator only (CcAttnW); ring > 0: the cache a ring of that
 * many rows, position t in row t % ring (a sliding layer's, cc_attn_wr) */
template <typename KT>
static __device__ __forceinline__ void cc_attn_dev(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p,
        int win, const float *__restrict__ snk, int sink_off, int ring) {
    __shared__ float qs[256];
    __shared__ float pe[128];
    __shared__ int   pt[128];
    __shared__ float red[128];
    int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    int kvh = h / (p.H / p.KVH);
    int qb = p.q_off + s * p.q_row + h * p.q_seg;
    for (int d = tid; d < p.hd; d += 128) qs[d] = q[qb + d];
    int n = p.pos_base + s + 1;
    bool list = false;
    int lb = 0;
    if (p.sel_row > 0) {
        lb = p.sel_off + s * p.sel_row;
        int c = sel[lb];
        if (c >= 0) { n = c; list = true; }
    }
    __syncthreads();
    float m = -3.0e38f, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    int kbase = kvh * p.cap;
    const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)p.hd;
    int first = win > 0 && !list && n > win ? n - win : 0;
    for (int t0 = first; t0 < n; t0 += 128) {
        int i = t0 + tid;
        float sv = -3.0e38f;
        if (i < n) {
            int t = list ? sel[lb + 1 + i] : i;
            if (ring) t %= ring;
            pt[tid] = t;
            size_t kb = (size_t)p.k_off + (size_t)(kbase + t) * (size_t)p.hd;
            float a = 0.f;
            for (int d = 0; d < p.hd; d++) a += qs[d] * cc_kvf_s(kc, kb + d, sc_off, p.hd);
            sv = a * p.scale;
        }
        red[tid] = sv;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
            __syncthreads();
        }
        float mn = fmaxf(m, red[0]);
        __syncthreads();
        float e = i < n ? expf(sv - mn) : 0.f;
        pe[tid] = e;
        red[tid] = e;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        float corr = expf(m - mn);
        l = l * corr + red[0];
        acc0 *= corr; acc1 *= corr;
        int cnt = min(128, n - t0);
        int d0 = tid, d1 = tid + 128;
        for (int j = 0; j < cnt; j++) {
            size_t vb = (size_t)p.v_off + (size_t)(kbase + pt[j]) * (size_t)p.hd;
            float w = pe[j];
            if (d0 < p.hd) acc0 += w * cc_kvf_s(vc, vb + d0, sc_off, p.hd);
            if (d1 < p.hd) acc1 += w * cc_kvf_s(vc, vb + d1, sc_off, p.hd);
        }
        m = mn;
        __syncthreads();
    }
    if (snk) {   /* the sink: one more term of the denominator, with no value */
        float sv = snk[sink_off + h], mn = fmaxf(m, sv), corr = expf(m - mn);
        l = l * corr + expf(sv - mn);
        acc0 *= corr; acc1 *= corr;
    }
    float inv = l > 0.f ? 1.f / l : 0.f;
    int ob = p.o_off + s * p.o_row + h * p.hd;
    int gb = p.g_off + s * p.g_row + h * p.g_seg;
    COLI_PDL_LAUNCH_DEPENDENTS();
    for (int k = 0; k < 2; k++) {
        int d = tid + 128 * k;
        if (d >= p.hd) break;
        float v = (k == 0 ? acc0 : acc1) * inv;
        if (p.has_gate) v *= 1.f / (1.f + expf(-gt[gb + d]));
        o[ob + d] = v;
    }
}
template <typename KT = float>
__global__ static void __launch_bounds__(128) cc_attn_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p,
        int win = 0, const float *__restrict__ snk = nullptr, int sink_off = 0, int ring = 0) {
    COLI_PDL_WAIT();
    cc_attn_dev<KT>(q, kc, vc, o, gt, sel, p, win, snk, sink_off, ring);
}
/* cc_attn_k for a prompt chunk's rows with a selection list (QSA), a block per (kv head, row):
 * the G query heads of a kv head read the row's selected keys and values once for all of them,
 * where a block per query head read them G times (Qwen3.8: 12, the keys from L2 every time).
 * Each head's arithmetic is cc_attn_k's, in its order (the dot over d, the two trees, the
 * values in position order), so its bits are the same. Grid: x = kv heads, y = rows. */
template <int G, typename KT = float>
__global__ static void __launch_bounds__(128) cc_attn_gk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p) {
    COLI_PDL_WAIT();
    __shared__ float qs[G][256];
    __shared__ float pe[G][128];
    __shared__ int   pt[128];
    /* a tile's 128 selected keys, 32 of their elements at a time, in the cache's type with a pad word
     * (a thread's row reads no bank another of its warp reads); the reductions' red after them */
    constexpr int KS = sizeof(KT) == 2 ? 34 : 33;
    constexpr size_t KSB = (size_t)128 * KS * sizeof(KT), RDB = (size_t)G * 128 * sizeof(float);
    __shared__ __align__(16) unsigned char ksm[KSB > RDB ? KSB : RDB];
    KT (*Ks)[KS] = reinterpret_cast<KT (*)[KS]>(ksm);
    float (*red)[128] = reinterpret_cast<float (*)[128]>(ksm);
    const int kvh = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, h0 = kvh * G;
    #pragma unroll
    for (int g = 0; g < G; g++) {
        const int qb = p.q_off + s * p.q_row + (h0 + g) * p.q_seg;
        for (int d = tid; d < p.hd; d += 128) qs[g][d] = q[qb + d];
    }
    int n = p.pos_base + s + 1;
    bool list = false;
    int lb = 0;
    if (p.sel_row > 0) {
        lb = p.sel_off + s * p.sel_row;
        int c = sel[lb];
        if (c >= 0) { n = c; list = true; }
    }
    __syncthreads();
    float m[G], l[G], acc0[G], acc1[G];
    #pragma unroll
    for (int g = 0; g < G; g++) { m[g] = -3.0e38f; l[g] = 0.f; acc0[g] = 0.f; acc1[g] = 0.f; }
    const int kbase = kvh * p.cap;
    for (int t0 = 0; t0 < n; t0 += 128) {
        const int i = t0 + tid;
        float sv[G];
        #pragma unroll
        for (int g = 0; g < G; g++) sv[g] = -3.0e38f;
        if (i < n) pt[tid] = list ? sel[lb + 1 + i] : i;
        __syncthreads();
        /* each thread its position's dot over d in order (cc_attn_k's), the keys staged in Ks: a thread
         * reading its own key's 256 elements in turn left the warps' loads 32 lines apart, the kernel
         * bound by L1 (82% of it, the multiprocessors at 43%: Qwen3.8's prompt on an RTX PRO 4000) */
        const int cnt = min(128, n - t0), vec = (p.hd & 7) == 0 && (p.k_off & 7) == 0;
        float a[G];
        #pragma unroll
        for (int g = 0; g < G; g++) a[g] = 0.f;
        for (int d0 = 0; d0 < p.hd; d0 += 32) {
            #pragma unroll
            for (int pass = 0; pass < 4; pass++) {   /* four threads a key, eight elements each */
                const int r = (tid >> 2) + 32 * pass, e0 = 8 * (tid & 3);
                if (r >= cnt) continue;
                const size_t kb = (size_t)p.k_off + (size_t)(kbase + pt[r]) * p.hd + d0 + e0;
                if (vec && d0 + e0 + 8 <= p.hd) {
                    if (sizeof(KT) == 2) {
                        const uint4 v = *reinterpret_cast<const uint4 *>(kc + kb);
                        unsigned *dst = reinterpret_cast<unsigned *>(&Ks[r][e0]);
                        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                    } else {
                        const float4 v0 = *reinterpret_cast<const float4 *>(kc + kb), v1 = *reinterpret_cast<const float4 *>(kc + kb + 4);
                        float *dst = reinterpret_cast<float *>(&Ks[r][e0]);
                        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w; dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
                    }
                } else {
                    for (int e = 0; e < 8 && d0 + e0 + e < p.hd; e++) Ks[r][e0 + e] = kc[kb + e];
                }
            }
            __syncthreads();
            if (i < n) {
                const int dn = p.hd - d0 < 32 ? p.hd - d0 : 32;
                for (int d = 0; d < dn; d++) {
                    const float kv = cc_kvf(Ks[tid], d);
                    #pragma unroll
                    for (int g = 0; g < G; g++) a[g] += qs[g][d0 + d] * kv;
                }
            }
            __syncthreads();
        }
        if (i < n) {
            #pragma unroll
            for (int g = 0; g < G; g++) sv[g] = a[g] * p.scale;
        }
        #pragma unroll
        for (int g = 0; g < G; g++) red[g][tid] = sv[g];
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) {
                #pragma unroll
                for (int g = 0; g < G; g++) red[g][tid] = fmaxf(red[g][tid], red[g][tid + off]);
            }
            __syncthreads();
        }
        float mn[G];
        #pragma unroll
        for (int g = 0; g < G; g++) mn[g] = fmaxf(m[g], red[g][0]);
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; g++) { const float e = i < n ? expf(sv[g] - mn[g]) : 0.f; pe[g][tid] = e; red[g][tid] = e; }
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) {
                #pragma unroll
                for (int g = 0; g < G; g++) red[g][tid] += red[g][tid + off];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < G; g++) { const float corr = expf(m[g] - mn[g]); l[g] = l[g] * corr + red[g][0]; acc0[g] *= corr; acc1[g] *= corr; }
        const int d0 = tid, d1 = tid + 128;   /* cnt: the tile's positions, above */
        for (int j = 0; j < cnt; j++) {
            const int vb = p.v_off + (kbase + pt[j]) * p.hd;
            const float v0 = d0 < p.hd ? cc_kvf(vc, vb + d0) : 0.f, v1 = d1 < p.hd ? cc_kvf(vc, vb + d1) : 0.f;
            #pragma unroll
            for (int g = 0; g < G; g++) {
                const float w = pe[g][j];
                if (d0 < p.hd) acc0[g] += w * v0;
                if (d1 < p.hd) acc1[g] += w * v1;
            }
        }
        #pragma unroll
        for (int g = 0; g < G; g++) m[g] = mn[g];
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < G; g++) {
        const float inv = l[g] > 0.f ? 1.f / l[g] : 0.f;
        const int h = h0 + g, ob = p.o_off + s * p.o_row + h * p.hd, gb = p.g_off + s * p.g_row + h * p.g_seg;
        for (int k = 0; k < 2; k++) {
            const int d = tid + 128 * k;
            if (d >= p.hd) break;
            float v = (k == 0 ? acc0[g] : acc1[g]) * inv;
            if (p.has_gate) v *= 1.f / (1.f + expf(-gt[gb + d]));
            o[ob + d] = v;
        }
    }
}
/* A prompt chunk's plain causal attention on the tensor cores (cc_attn with no selection
 * list, from COLI_CUDA_CHAIN_FLASH rows): chain_attn_flash.comp's way, WMMA f16 x f16 ->
 * f32. A block of 128 (four warps) takes 16 query rows: TPW = 16 / GQ tokens x the GQ query
 * heads of one kv head, so each K and V block is staged once for all of them. Two passes
 * over the keys in blocks of 64: the first finds each row's max m and sum l, the second adds
 * exp(s - m) * V into the accumulators, divided by l at the end (no rescaling: the output
 * stays in the fragments). Q is scaled before its f16 rounding and kept in registers; K and
 * V are rounded to f16 as they are staged, row-major with a stride of HD + 8. Key t is
 * valid for row r iff t <= pos_base + token(r). Not bit-identical to cc_attn_k (f16 operands).
 * Grid: x = ceil(S / TPW) token groups, y = kv heads. */
#define CC_FA_BC 64
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CC_FA_BODY 1
#else
#define CC_FA_BODY 0
#endif
#if CC_FA_BODY
/* 16 bytes of a cache into skv as halves: four floats rounded as the scalar loop rounds them
 * (__float2half, to nearest even), or eight halves as they are (half -> float -> half is the
 * same number) */
template<typename KT> __device__ static inline void cc_fa_put16(__half *d, uint4 r);
template<> __device__ inline void cc_fa_put16<float>(__half *d, uint4 r) {
    __half2 lo = __floats2half2_rn(__uint_as_float(r.x), __uint_as_float(r.y)),
            hi = __floats2half2_rn(__uint_as_float(r.z), __uint_as_float(r.w));
    *reinterpret_cast<uint2 *>(d) = make_uint2(*reinterpret_cast<unsigned *>(&lo), *reinterpret_cast<unsigned *>(&hi));
}
template<> __device__ inline void cc_fa_put16<__half>(__half *d, uint4 r) { *reinterpret_cast<uint4 *>(d) = r; }
/* cc_attn_fk<HD, KT, true>: a key block of K or V (keys k0 .. k0 + 63) into skv 16 bytes a
 * load. Each thread starts a group of 8 loads before it stores any: the scalar loop waits on
 * each element's load as it uses it, with few warps to cover the wait. The same layout and
 * rounding as the scalar loop: the same bits. The groups one after the other, not unrolled:
 * the kernel holds 230 registers on sm_70 at head dim 256, and groups of 16 spilled there
 * (255 and 392 bytes of stack, slower than the scalar loop). Needs src + off 16-byte aligned
 * (cc_attn_t checks). */
template<int HD, typename KT>
__device__ static inline void cc_fa_stage16(__half *skv, const KT *__restrict__ src, int off, int g, int cap, int k0,
                                            int nt, int ring, int tid) {
    constexpr int LD = HD + 8, EL = 16 / (int)sizeof(KT), NV = CC_FA_BC * HD / EL / 128,
                  NB = NV < 8 ? NV : NV % 8 == 0 ? 8 : NV % 6 == 0 ? 6 : 4;   /* 6: head dim 192 in float16 */
    static_assert(HD % EL == 0 && NV % NB == 0, "whole 16-byte loads and whole groups");
    #pragma unroll 1
    for (int b0 = 0; b0 < NV; b0 += NB) {
        uint4 r[NB];
        #pragma unroll
        for (int i = 0; i < NB; i++) {
            int e = (tid + 128 * (b0 + i)) * EL, kl = e / HD, d = e - kl * HD, key = k0 + kl;
            r[i] = key < nt ? __ldg(reinterpret_cast<const uint4 *>(src + off + (size_t)(g * cap + (ring ? key % ring : key)) * HD + d))
                            : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int i = 0; i < NB; i++) {
            int e = (tid + 128 * (b0 + i)) * EL, kl = e / HD, d = e - kl * HD;
            cc_fa_put16<KT>(skv + kl * LD + d, r[i]);
        }
    }
}
#endif
template<int HD, typename KT = float, bool L16 = false>   /* L16: K and V staged 16 bytes a load (cc_fa_stage16) */
__global__ static void __launch_bounds__(128) cc_attn_fk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ,
        int win = 0, const float *__restrict__ snk = nullptr, int sink_off = 0, int ring = 0) {   /* CcAttnW's window and sinks, a ring */
    COLI_PDL_WAIT();
#if CC_FA_BODY
    using namespace nvcuda;
    constexpr int LD = HD + 8, NDT = HD / 16, NDS = NDT / 4, LS = CC_FA_BC + 4, LP = CC_FA_BC + 8;
    __shared__ __align__(32) __half skv[CC_FA_BC * LD];     /* K, then V, of a key block; Q first; the output last */
    __shared__ __align__(32) float ss[16 * LS];              /* the block's scores, row r key c at r * LS + c */
    __shared__ __align__(32) __half sp[16 * LP];             /* exp(s - m) */
    __shared__ float sm[16], sl[16];
    int tid = threadIdx.x, warp = tid >> 5;
    int TPW = 16 / GQ, g = blockIdx.y, t0 = blockIdx.x * TPW, S = p.S;
    int tlast = min(t0 + TPW, S) - 1, nt = p.pos_base + S;
    int nkb = (p.pos_base + tlast) / CC_FA_BC + 1;
    /* a window: the blocks before the first row's first position hold no key of any row here */
    int kb_lo = win > 0 && p.pos_base + t0 - win + 1 > 0 ? (p.pos_base + t0 - win + 1) / CC_FA_BC : 0;
    /* Q, scaled, into the fragments (staged through skv) */
    for (int e = tid; e < 16 * HD; e += 128) {
        int r = e / HD, d = e - r * HD, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        float v = tk < S ? q[p.q_off + tk * p.q_row + h * p.q_seg + d] * p.scale : 0.f;
        skv[r * LD + d] = __float2half(v);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> A[NDT];
    #pragma unroll
    for (int j = 0; j < NDT; j++) wmma::load_matrix_sync(A[j], skv + j * 16, LD);
    __syncthreads();
    /* the softmax's layout: row r = tid / 8, keys c = (tid % 8) * 8 .. + 7 */
    int row = tid >> 3, cl = (tid & 7) * 8;
    int qpos = p.pos_base + min(t0 + row / GQ, S - 1);
    float m = -3.0e38f, l = 0.f;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> Bk;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> Sc;
    for (int pass = 0; pass < 2; pass++) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> Oa[NDS > 0 ? NDS : 1];
        #pragma unroll
        for (int u = 0; u < NDS; u++) wmma::fill_fragment(Oa[u], 0.f);
        if (pass == 1) {
            if (snk) {   /* the head's sink: one more term of the denominator, with no value */
                float sv = snk[sink_off + g * GQ + row % GQ], mn = fmaxf(m, sv);
                l = l * __expf(m - mn) + __expf(sv - mn);
                m = mn;
            }
            if ((tid & 7) == 0) { sm[row] = m; sl[row] = l; }
            __syncthreads();
            m = sm[row];
        }
        for (int kb = kb_lo; kb < nkb; kb++) {
            int k0 = kb * CC_FA_BC;
            if (L16) cc_fa_stage16<HD>(skv, kc, p.k_off, g, p.cap, k0, nt, ring, tid);
            else for (int e = tid; e < CC_FA_BC * HD; e += 128) {   /* K of keys k0 .. k0 + 63, zero past nt */
                int kl = e / HD, d = e - kl * HD, key = k0 + kl;
                float v = key < nt ? cc_kvf(kc, p.k_off + (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d) : 0.f;
                skv[kl * LD + d] = __float2half(v);
            }
            __syncthreads();
            wmma::fill_fragment(Sc, 0.f);
            #pragma unroll
            for (int j = 0; j < NDT; j++) {   /* warp w: keys k0 + 16w .. + 15 */
                wmma::load_matrix_sync(Bk, skv + (warp * 16) * LD + j * 16, LD);
                wmma::mma_sync(Sc, A[j], Bk, Sc);
            }
            wmma::store_matrix_sync(ss + warp * 16, Sc, LS, wmma::mem_row_major);
            __syncthreads();
            if (pass == 0) {
                float sv[8], bm = -3.0e38f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int key = k0 + cl + i;
                    sv[i] = key <= qpos && (win <= 0 || key > qpos - win) ? ss[row * LS + cl + i] : -3.0e38f;
                    bm = fmaxf(bm, sv[i]);
                }
                for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off, 8));
                float mn = fmaxf(m, bm), part = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; i++) part += sv[i] > -1e38f ? __expf(sv[i] - mn) : 0.f;
                for (int off = 4; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off, 8);
                l = l * __expf(m - mn) + part;
                m = mn;
                __syncthreads();   /* skv and ss are rewritten next block */
                continue;
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int key = k0 + cl + i;
                float sv = ss[row * LS + cl + i];
                sp[row * LP + cl + i] = __float2half(key <= qpos && (win <= 0 || key > qpos - win) ? __expf(sv - m) : 0.f);
            }
            __syncthreads();   /* P complete, K consumed */
            if (L16) cc_fa_stage16<HD>(skv, vc, p.v_off, g, p.cap, k0, nt, ring, tid);
            else for (int e = tid; e < CC_FA_BC * HD; e += 128) {   /* V of the same keys */
                int kl = e / HD, d = e - kl * HD, key = k0 + kl;
                float v = key < nt ? cc_kvf(vc, p.v_off + (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d) : 0.f;
                skv[kl * LD + d] = __float2half(v);
            }
            __syncthreads();
            #pragma unroll
            for (int kt = 0; kt < 4; kt++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> Pa;
                wmma::load_matrix_sync(Pa, sp + kt * 16, LP);
                #pragma unroll
                for (int u = 0; u < NDS; u++) {   /* warp w: dims (w * NDS + u) * 16 .. + 15 */
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> Bv;
                    wmma::load_matrix_sync(Bv, skv + (kt * 16) * LD + (warp * NDS + u) * 16, LD);
                    wmma::mma_sync(Oa[u], Pa, Bv, Oa[u]);
                }
            }
            __syncthreads();
        }
        if (pass == 0) continue;
        /* out: rows map to (token, head); through skv as floats, divided by l, the gate */
        float *so = reinterpret_cast<float *>(skv);
        #pragma unroll
        for (int u = 0; u < NDS; u++) wmma::store_matrix_sync(so + (warp * NDS + u) * 16, Oa[u], HD + 4, wmma::mem_row_major);
        __syncthreads();
        for (int e = tid; e < 16 * HD; e += 128) {
            int r = e / HD, d = e - r * HD, tk = t0 + r / GQ, h = g * GQ + r % GQ;
            if (tk >= S) continue;
            float lv = sl[r], v = lv > 0.f ? so[r * (HD + 4) + d] / lv : 0.f;
            if (p.has_gate) v *= 1.f / (1.f + __expf(-gt[p.g_off + tk * p.g_row + h * p.g_seg + d]));
            o[p.o_off + tk * p.o_row + h * HD + d] = v;
        }
    }
#endif
}
/* A prompt chunk's causal attention in one pass on the tensor cores' m16n8k16 f16 MMA (sm_80
 * and later; on sm_75 each is two m16n8k8), FlashAttention-2's online softmax. A block of NW
 * warps takes 16 * NW query rows: 16 * NW / GQ tokens x the GQ query heads of one kv head,
 * warp w rows 16w .. 16w + 15, so each
 * key block of BC keys is staged once for all of them (K and V rounded to f16 as they are
 * staged, rows of HD + 8 halves). A warp's scores stay in its registers: per row the running
 * max m and sum l rescale its output fragments as the blocks go by, and P = exp(s - m) goes
 * from the score fragments straight into the A operand of P V (the accumulator's layout is
 * the A operand's, two key tiles a k-step). Q is scaled before its f16 rounding and held in
 * registers (QREG), or read from shared memory each block (HD 256: the registers hold O).
 * Keys: t <= pos_base + token(r), with a window t > pos_base + token(r) - win, none past nt;
 * a warp skips the blocks none of its rows sees. A sink joins the denominator from the start
 * (m = sink, l = 1); key t of the cache at row t % ring with a ring. cc_attn_fk took 9.6 s of
 * a 16K prompt on Flint (RTX PRO 4000): 16 rows a block re-read K and V from L2 for every 16
 * rows, twice. Not bit-identical to cc_attn_fk (one pass, the sums in another order).
 * Grid: x = ceil(S / (16 * NW / GQ)) token groups, y = kv heads; dynamic shared memory
 * cc_f2_smem_bytes. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CC_F2_BODY 1
__device__ __forceinline__ void cc_f2_mma(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else   /* sm_75 has no k16: an m16n8k8's A is a0 a1 (k 0-7) and its B b0, the k16's a2 a3 and b1 are k 8-15 */
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
/* 2x-rate FP16-accumulate MMA on sm_80+ (default ON on sm_120 via COLI_CUDA_FA_F16ACC),
 * flushed to FP32 per 32-dim pair (QK^T) and per key-block tile (PV) to prevent FP16 overflow
 * while doubling Tensor Core throughput. */
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cc_f2_mma_hacc(uint32_t *h, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(h[0]), "+r"(h[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cc_f2_hacc_flush(float *c, const uint32_t *h) {
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h[0]));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h[1]));
    c[0] += f0.x; c[1] += f0.y; c[2] += f1.x; c[3] += f1.y;
}
#endif
__device__ __forceinline__ void cc_f2_ldm(uint32_t *r, const __half *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void cc_f2_ldmt(uint32_t *r, const __half *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ uint32_t cc_f2_pack(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t *>(&h);
}
/* four floats as four halves at d (8-byte aligned) */
__device__ __forceinline__ void cc_f2_put(__half *d, float4 v, float s) {
    uint2 u = make_uint2(cc_f2_pack(v.x * s, v.y * s), cc_f2_pack(v.z * s, v.w * s));
    *reinterpret_cast<uint2 *>(d) = u;
}
#else
#define CC_F2_BODY 0
#endif
template<int HD, int NW, int BC, bool QREG>
static constexpr size_t cc_f2_smem_bytes() { return ((size_t)2 * BC * (HD + 8) + (QREG ? 0 : (size_t)16 * NW * (HD + 8))) * 2; }
enum CcF2Pass { CC_F2_DIRECT, CC_F2_WRITE_QK, CC_F2_READ_QK };
template<int HD, int NW, int BC, bool QREG, typename KT = float, CcF2Pass pass = CC_F2_DIRECT>
__global__ static void __launch_bounds__(32 * NW) cc_attn_f2(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ,
        int win, const float *__restrict__ snk, int sink_off, int ring, const int *__restrict__ sel_, int f16acc = 0) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int LD = HD + 8, BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    static_assert(!QREG || BR <= 2 * BC, "Q is staged where K and V go");
    extern __shared__ __align__(16) unsigned char cc_f2_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_f2_sm), *sV = pass == CC_F2_READ_QK ? sK : sK + BC * LD;
    __half *sQ = QREG || pass == CC_F2_READ_QK ? sK : sV + BC * LD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int bx = (pass == CC_F2_DIRECT) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
    const int TPB = BR / GQ, g = blockIdx.y, t0 = bx * TPB, S = p.S, pb = p.pos_base, nt = pb + S;
    const int tlast = min(t0 + TPB, S) - 1;
    if constexpr (pass != CC_F2_READ_QK) for (int e = tid; e < BR * HD / 4; e += NT) {   /* Q, scaled, row r = (token t0 + r / GQ, head g * GQ + r % GQ) */
        int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        float4 v = tk < S ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)tk * p.q_row + (size_t)h * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + r * LD + d, v, p.scale);
    }
    __syncthreads();
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac = (lane >> 4) * 8;   /* an A operand's ldmatrix row and column */
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;  /* K's: two key tiles, two halves of a k-step */
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3; /* V's (transposed): two halves of 16 keys, two dim tiles */
    uint32_t qa[QREG ? KS : 1][4];
    if (QREG) {
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) cc_f2_ldm(qa[ks], sQ + (warp * 16 + ar) * LD + ks * 16 + ac);
        __syncthreads();   /* sQ is where the first K block goes */
    }
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int qp0 = pb + min(t0 + r0 / GQ, S - 1), qp1 = pb + min(t0 + r1 / GQ, S - 1);
    const int wlo = pb + min(t0 + (warp * 16) / GQ, S - 1), whi = pb + min(t0 + (warp * 16 + 15) / GQ, S - 1);
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    if (snk) {   /* the sink: m = its logit, and one term of l (on one lane of the four that share a row) */
        m0 = snk[sink_off + g * GQ + r0 % GQ]; m1 = snk[sink_off + g * GQ + r1 % GQ];
        if (tig == 0) { l0 = 1.f; l1 = 1.f; }
    }
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    /* sel (QSA): each token's list of positions in ascending order (CcAttn.sel_off, sel_row: its
     * count, -1 none, then the positions); a key block's mask a token (smk, bit i: key k0 + i) from
     * the part of the list the block covers (scur, the list's next entry); a block no token of the
     * block selects from is skipped */
    const int *sel = pass == CC_F2_DIRECT && BC <= 32 ? sel_ : nullptr;   /* a token's mask of a key block is a word: blocks of 32 keys or fewer */
    __shared__ unsigned smk[64];
    __shared__ int scur[64], slen[64], snext[64];
    const int wt0 = (warp * 16) / GQ, wt1 = (warp * 16 + 15) / GQ;   /* the warp's rows' tokens, of the block's */
    if (sel) {
        for (int j = tid; j < TPB; j += NT) {
            const int tk = t0 + j;
            slen[j] = tk < S ? sel[p.sel_off + (size_t)tk * p.sel_row] : 0; scur[j] = 0;
        }
        __syncthreads();
    }
    const int kb_lo = win > 0 && pb + t0 - win + 1 > 0 ? (pb + t0 - win + 1) / BC : 0, kb_hi = (pb + tlast) / BC;
    int first_tile = pass == CC_F2_WRITE_QK ? (int)blockIdx.z : kb_lo;
    int last_tile = pass == CC_F2_WRITE_QK ? min(first_tile, kb_hi) : kb_hi;
    for (int kb = first_tile; kb <= last_tile; kb++) {
        const int k0 = kb * BC;
        unsigned any = 0xffffffffu;
        if (sel) {
            for (int j = warp; j < TPB; j += NW) {
                const int n = slen[j], cur = scur[j];
                unsigned mk = 0u;
                if (n < 0) {
                    mk = BC >= 32 ? 0xFFFFFFFFu : ((1u << (BC & 31)) - 1u);   /* no list: every position */
                    if (lane == 0) { smk[j] = mk; snext[j] = k0 + BC; }
                } else {
                    const int e = cur + lane;
                    const int pos = e < n ? sel[p.sel_off + (size_t)(t0 + j) * p.sel_row + 1 + e] : 0x7fffffff;
                    const bool in = pos >= k0 && pos < k0 + BC;
                    unsigned bit = in ? 1u << (pos - k0) : 0u;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) bit |= __shfl_xor_sync(0xffffffffu, bit, off);
                    mk = bit;
                    const unsigned cnt = __popc(__ballot_sync(0xffffffffu, in));
                    int nxt = 0x7fffffff;
                    if (cnt < 32u) nxt = __shfl_sync(0xffffffffu, pos, (int)cnt);
                    else nxt = cur + 32 < n ? sel[p.sel_off + (size_t)(t0 + j) * p.sel_row + 1 + cur + 32] : 0x7fffffff;
                    if (lane == 0) { scur[j] = cur + (int)cnt; smk[j] = mk; snext[j] = nxt; }
                }
            }
            __syncthreads();
            any = 0u;
            for (int j = 0; j < TPB; j++) any |= smk[j];
            if (!any) {
                int min_next = 0x7fffffff;
                for (int j = 0; j < TPB; j++) min_next = min(min_next, snext[j]);
                __syncthreads();
                if (min_next == 0x7fffffff) break;
                int next_kb = min_next / BC;
                if (next_kb > kb) kb = next_kb - 1;
                continue;
            }
        }
        for (int e = tid; e < BC * HD / 4; e += NT) {   /* K and V of keys k0 .. k0 + BC - 1, zero past nt */
            int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = k0 + kl;
            if constexpr (sizeof(KT) == 2) {
                [[maybe_unused]] uint2 kv = make_uint2(0u, 0u), vv = kv;   /* one is unread in the write and read passes */
                if (key < nt && (!sel || ((any >> kl) & 1u))) {
                    size_t at = (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d;
                    if constexpr (pass != CC_F2_READ_QK) kv = *reinterpret_cast<const uint2 *>(kc + p.k_off + at);
                    if constexpr (pass != CC_F2_WRITE_QK) vv = *reinterpret_cast<const uint2 *>(vc + p.v_off + at);
                }
                if constexpr (pass != CC_F2_READ_QK) *reinterpret_cast<uint2 *>(sK + kl * LD + d) = kv;
                if constexpr (pass != CC_F2_WRITE_QK) *reinterpret_cast<uint2 *>(sV + kl * LD + d) = vv;
            } else {
                [[maybe_unused]] float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
                if (key < nt && (!sel || ((any >> kl) & 1u))) {
                    size_t at = (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d;
                    const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)HD;
                    if constexpr (pass != CC_F2_READ_QK) kv = cc_kv4_s(kc, p.k_off + at, sc_off, HD);
                    if constexpr (pass != CC_F2_WRITE_QK) vv = cc_kv4_s(vc, p.v_off + at, sc_off, HD);
                }
                if constexpr (pass != CC_F2_READ_QK) cc_f2_put(sK + kl * LD + d, kv, 1.f);
                if constexpr (pass != CC_F2_WRITE_QK) cc_f2_put(sV + kl * LD + d, vv, 1.f);
            }
        }
        __syncthreads();
        /* none of this warp's rows sees a key of the block: past its last row, or before its
         * first row's window, or none of its tokens selects one */
        unsigned wsel = sel ? 0u : 1u;
        if (sel) for (int j = wt0; j <= wt1 && j < TPB; j++) wsel |= smk[j];
        if (k0 <= whi && (win <= 0 || k0 + BC - 1 + win > wlo) && wsel) {
            __align__(16) float sc[NKT][4];
            // Each lane's four MMA results are stored together, in the same warp and key order.
            size_t slot = ((((size_t)g * gridDim.x + blockIdx.x) * (1 + (nt - 1) / BC) + kb) * NW + warp) * NKT * 32 + lane;
            if constexpr (pass == CC_F2_READ_QK) {
                #pragma unroll
                for (int j = 0; j < NKT; j++)
                    *reinterpret_cast<float4 *>(sc[j]) = reinterpret_cast<const float4 *>(q)[slot + j * 32];
            } else {
                #pragma unroll
                for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#if __CUDA_ARCH__ >= 800
                if (f16acc) {
                    #pragma unroll
                    for (int ks = 0; ks < KS; ks += 2) {
                        uint32_t a0[4], a1[4];
                        if (QREG) {
                            a0[0] = qa[ks][0]; a0[1] = qa[ks][1]; a0[2] = qa[ks][2]; a0[3] = qa[ks][3];
                            a1[0] = qa[ks + 1][0]; a1[1] = qa[ks + 1][1]; a1[2] = qa[ks + 1][2]; a1[3] = qa[ks + 1][3];
                        } else {
                            cc_f2_ldm(a0, sQ + (warp * 16 + ar) * LD + ks * 16 + ac);
                            cc_f2_ldm(a1, sQ + (warp * 16 + ar) * LD + (ks + 1) * 16 + ac);
                        }
                        #pragma unroll
                        for (int j = 0; j < NKT; j += 2) {
                            uint32_t b0[4], b1[4], h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                            cc_f2_ldm(b0, sK + (j * 8 + br) * LD + ks * 16 + bc);
                            cc_f2_mma_hacc(h0, a0, b0[0], b0[1]);
                            cc_f2_mma_hacc(h1, a0, b0[2], b0[3]);
                            cc_f2_ldm(b1, sK + (j * 8 + br) * LD + (ks + 1) * 16 + bc);
                            cc_f2_mma_hacc(h0, a1, b1[0], b1[1]);
                            cc_f2_mma_hacc(h1, a1, b1[2], b1[3]);
                            cc_f2_hacc_flush(sc[j], h0);
                            cc_f2_hacc_flush(sc[j + 1], h1);
                        }
                    }
                } else
#endif
                {
                    #pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        uint32_t a[4];
                        if (QREG) { a[0] = qa[ks][0]; a[1] = qa[ks][1]; a[2] = qa[ks][2]; a[3] = qa[ks][3]; }
                        else cc_f2_ldm(a, sQ + (warp * 16 + ar) * LD + ks * 16 + ac);
                        #pragma unroll
                        for (int j = 0; j < NKT; j += 2) {
                            uint32_t b[4];
                            cc_f2_ldm(b, sK + (j * 8 + br) * LD + ks * 16 + bc);
                            cc_f2_mma(sc[j], a, b[0], b[1]);
                            cc_f2_mma(sc[j + 1], a, b[2], b[3]);
                        }
                    }
                }
            }
            if constexpr (pass == CC_F2_WRITE_QK) {
                #pragma unroll
                for (int j = 0; j < NKT; j++)
                    reinterpret_cast<float4 *>(o)[slot + j * 32] = *reinterpret_cast<const float4 *>(sc[j]);
                break;
            }
            /* the masks only where a row's position or window cuts the block */
            const bool edge = !(k0 + BC - 1 <= wlo && (win <= 0 || k0 + win > whi));
            const int j0 = r0 / GQ < TPB ? r0 / GQ : TPB - 1, j1 = r1 / GQ < TPB ? r1 / GQ : TPB - 1;
            const unsigned mk0 = sel ? smk[j0] : 0xFFFFFFFFu, mk1 = sel ? smk[j1] : 0xFFFFFFFFu;
            float x0 = -1e30f, x1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < NKT; j++)
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    if (edge || sel) {
                        int key = k0 + j * 8 + tig * 2 + u, kl = j * 8 + tig * 2 + u;
                        if (key > qp0 || (win > 0 && key + win <= qp0) || (sel && !((mk0 >> kl) & 1u))) sc[j][u] = -1e30f;
                        if (key > qp1 || (win > 0 && key + win <= qp1) || (sel && !((mk1 >> kl) & 1u))) sc[j][2 + u] = -1e30f;
                    }
                    x0 = fmaxf(x0, sc[j][u]); x1 = fmaxf(x1, sc[j][2 + u]);
                }
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1), c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
            m0 = n0; m1 = n1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            if constexpr (pass == CC_F2_READ_QK) {
                l0 = __fmul_rn(l0, c0); l1 = __fmul_rn(l1, c1);
            } else
#endif
            { l0 *= c0; l1 *= c1; }
            if (c0 != 1.f) {
                #pragma unroll
                for (int dt = 0; dt < NDT; dt++) { oa[dt][0] *= c0; oa[dt][1] *= c0; }
            }
            if (c1 != 1.f) {
                #pragma unroll
                for (int dt = 0; dt < NDT; dt++) { oa[dt][2] *= c1; oa[dt][3] *= c1; }
            }
            uint32_t pa[BC / 16][4];
            #pragma unroll
            for (int j = 0; j < NKT; j++) {
                float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j >> 1][(j & 1) * 2] = cc_f2_pack(p0, p1);
                pa[j >> 1][(j & 1) * 2 + 1] = cc_f2_pack(p2, p3);
            }
#if __CUDA_ARCH__ >= 800
            if (f16acc) {
                #pragma unroll
                for (int dt = 0; dt < NDT; dt += 2) {
                    uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                    #pragma unroll
                    for (int kk = 0; kk < BC / 16; kk++) {
                        uint32_t b[4];
                        cc_f2_ldmt(b, sV + (kk * 16 + vr) * LD + dt * 8 + vcol);
                        cc_f2_mma_hacc(h0, pa[kk], b[0], b[1]);
                        cc_f2_mma_hacc(h1, pa[kk], b[2], b[3]);
                    }
                    cc_f2_hacc_flush(oa[dt], h0);
                    cc_f2_hacc_flush(oa[dt + 1], h1);
                }
            } else
#endif
            {
                #pragma unroll
                for (int kk = 0; kk < BC / 16; kk++)
                    #pragma unroll
                    for (int dt = 0; dt < NDT; dt += 2) {
                        uint32_t b[4];
                        cc_f2_ldmt(b, sV + (kk * 16 + vr) * LD + dt * 8 + vcol);
                        cc_f2_mma(oa[dt], pa[kk], b[0], b[1]);
                        cc_f2_mma(oa[dt + 1], pa[kk], b[2], b[3]);
                    }
            }
        }
        if constexpr (pass != CC_F2_WRITE_QK) __syncthreads();   /* sK and sV are rewritten next block */
    }
    if constexpr (pass == CC_F2_WRITE_QK) return;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        const int r = half ? r1 : r0, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        if (tk >= S) continue;
        const float inv = half ? i1 : i0;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h * HD;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h * p.g_seg;
        #pragma unroll
        for (int dt = 0; dt < NDT; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][half * 2] * inv, v1 = oa[dt][half * 2 + 1] * inv;
            if (p.has_gate) { v0 *= 1.f / (1.f + __expf(-grow[d])); v1 *= 1.f / (1.f + __expf(-grow[d + 1])); }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
#endif
}
/* Full attention (attn_full, vk_chain.h's VkcAttnFull): every query row of a head over every key of T, no
 * causal limit, the rows as an encoder or a diffusion transformer holds them (q[q_off + i q_row + h hd + d],
 * k and v at k_off and v_off + t kv_row + h hd + d, no grouped heads). cc_attn_f2's arithmetic: f16 operands
 * on mma.sync m16n8k16, the softmax online in float with the scores in the warp's registers, Q scaled before
 * its rounding and held in registers after one pass through the place K and V take. 16 NW query rows a block
 * (the keys and values a block reads once for all of them), BC keys a tile. Qwen-Image's step at 1024 x 1024:
 * 4096 image rows over 4096 + the prompt's keys, 24 heads of 128, 60 blocks. Grid x = ceil(S / (16 NW)), y = H. */
template<int HD, int NW, int BC>
static constexpr size_t cc_fa_smem_bytes() { return (size_t)2 * BC * (HD + 8) * 2; }
template<int HD, int NW, int BC>
__global__ static void __launch_bounds__(32 * NW) cc_attn_full_k(const float *__restrict__ qkv, float *__restrict__ o, CcAttnFull p) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int LD = HD + 8, BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    static_assert(BR <= 2 * BC, "Q is staged where K and V go");
    extern __shared__ __align__(16) unsigned char cc_fa_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_fa_sm), *sV = sK + BC * LD, *sQ = sK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int h = blockIdx.y, q0 = blockIdx.x * BR, S = p.S, T = p.T;
    for (int e = tid; e < BR * HD / 4; e += NT) {   /* the block's query rows of head h, scaled */
        const int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4, row = q0 + r;
        const float4 v = row < S ? *reinterpret_cast<const float4 *>(qkv + p.q_off + (size_t)row * p.q_row + (size_t)h * HD + d)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + r * LD + d, v, p.scale);
    }
    __syncthreads();
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac = (lane >> 4) * 8;   /* an A operand's ldmatrix row and column */
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;  /* K's: two key tiles, two halves of a k-step */
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3; /* V's (transposed) */
    uint32_t qa[KS][4];
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) cc_f2_ldm(qa[ks], sQ + (warp * 16 + ar) * LD + ks * 16 + ac);
    __syncthreads();   /* sQ is where the first K tile goes */
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    for (int k0 = 0; k0 < T; k0 += BC) {
        for (int e = tid; e < BC * HD / 4; e += NT) {   /* K and V of keys k0 .. k0 + BC - 1, zero past T */
            const int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = k0 + kl;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (key < T) {
                const size_t at = (size_t)key * p.kv_row + (size_t)h * HD + d;
                kv = *reinterpret_cast<const float4 *>(qkv + p.k_off + at);
                vv = *reinterpret_cast<const float4 *>(qkv + p.v_off + at);
            }
            cc_f2_put(sK + kl * LD + d, kv, 1.f);
            cc_f2_put(sV + kl * LD + d, vv, 1.f);
        }
        __syncthreads();
        __align__(16) float sc[NKT][4];
        #pragma unroll
        for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < KS; ks++)
            #pragma unroll
            for (int j = 0; j < NKT; j += 2) {
                uint32_t b[4];
                cc_f2_ldm(b, sK + (j * 8 + br) * LD + ks * 16 + bc);
                cc_f2_mma(sc[j], qa[ks], b[0], b[1]);
                cc_f2_mma(sc[j + 1], qa[ks], b[2], b[3]);
            }
        float x0 = -1e30f, x1 = -1e30f;
        const bool edge = k0 + BC > T;   /* the last tile: its keys past T out */
        #pragma unroll
        for (int j = 0; j < NKT; j++)
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                if (edge && k0 + j * 8 + tig * 2 + u >= T) { sc[j][u] = -1e30f; sc[j][2 + u] = -1e30f; }
                x0 = fmaxf(x0, sc[j][u]); x1 = fmaxf(x1, sc[j][2 + u]);
            }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1), c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
        m0 = n0; m1 = n1; l0 *= c0; l1 *= c1;
        #pragma unroll
        for (int dt = 0; dt < NDT; dt++) { oa[dt][0] *= c0; oa[dt][1] *= c0; oa[dt][2] *= c1; oa[dt][3] *= c1; }
        uint32_t pa[BC / 16][4];
        #pragma unroll
        for (int j = 0; j < NKT; j++) {
            const float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
            const float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
            l0 += p0 + p1; l1 += p2 + p3;
            pa[j >> 1][(j & 1) * 2] = cc_f2_pack(p0, p1);
            pa[j >> 1][(j & 1) * 2 + 1] = cc_f2_pack(p2, p3);
        }
        #pragma unroll
        for (int kk = 0; kk < BC / 16; kk++)
            #pragma unroll
            for (int dt = 0; dt < NDT; dt += 2) {
                uint32_t b[4];
                cc_f2_ldmt(b, sV + (kk * 16 + vr) * LD + dt * 8 + vcol);
                cc_f2_mma(oa[dt], pa[kk], b[0], b[1]);
                cc_f2_mma(oa[dt + 1], pa[kk], b[2], b[3]);
            }
        __syncthreads();   /* sK and sV are written again for the next tile */
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        const int row = q0 + warp * 16 + gid + 8 * half;
        if (row >= S) continue;
        const float inv = half ? i1 : i0;
        float *orow = o + p.o_off + (size_t)row * p.o_row + (size_t)h * HD;
        #pragma unroll
        for (int dt = 0; dt < NDT; dt++) {
            const int d = dt * 8 + tig * 2;
            *reinterpret_cast<float2 *>(orow + d) = make_float2(oa[dt][half * 2] * inv, oa[dt][half * 2 + 1] * inv);
        }
    }
#else
    (void)qkv; (void)o; (void)p;
#endif
}
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)   /* the opt-in limit's attribute is CUDA's */
/* cc_attn_f2 at head dim 256 with blocks of BC keys (1: launched); ok says whether the card gives
 * its shared memory, asked once: 1 allowed, -1 refused, 0 not asked */
static int cc_fa_f16acc(const CcCtx *c) {
    static int env = -2;
    if (env == -2) {
        const char *e = getenv("COLI_CUDA_FA_F16ACC");
        env = (e && *e) ? (*e != '0') : -1;
    }
    if (c->major < 8) return 0;
    return env >= 0 ? env : (c->major >= 12 ? 1 : 0);
}
template <int BC, typename KT, int NW = 4>
static int cc_f2_256(CcCtx *c, int &ok, dim3 fg, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const CcAttn *p,
                     int G, int win, const float *sk, int so, int ring, const int *sel) {
    const size_t sm = cc_f2_smem_bytes<256, NW, BC, false>();
    if (!ok) {
        int optin = 0;
        ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, c->device) == cudaSuccess &&
             (size_t)optin >= sm &&
             cudaFuncSetAttribute(cc_attn_f2<256, NW, BC, false, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess
             ? 1 : -1;
        (void)cudaGetLastError();
    }
    if (ok < 0) return 0;
    coli_launch(cc_attn_f2<256, NW, BC, false, KT>, fg, 32 * NW, sm, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so,
                ring, sel, cc_fa_f16acc(c));
    return 1;
}

/* A short continuation at a long prefix: only the independent QK tiles are split across CTAs.
 * P, its f16 conversion, PV and all accumulated output visit the original 32-key tiles in sequence.
 * Return 0 if the direct Flash fallback also declined, -1 after a CUDA error. */
template<typename KT>
static int cc_attn_long_f2(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate,
                           const CcAttn *p, int G) {
    constexpr int nw = 4, bc = 32, ld = 256 + 8;
    const unsigned nt = (unsigned)p->pos_base + (unsigned)p->S, tiles = 1 + (nt - 1) / bc;
    const dim3 fg((unsigned)((p->S + 64 / G - 1) / (64 / G)), (unsigned)p->KVH);
    const char *direct = getenv("COLI_CUDA_PR13_FLASH_DEV");
    if (!(direct && *direct == '1') && tiles <= 65535 && nt <= 0x7fffffffu) {
        const size_t bytes = (size_t)fg.x * fg.y * tiles * (16 * nw) * bc * sizeof(float);
        float *scores = nullptr;
        const cudaError_t alloc = cudaMallocAsync((void **)&scores, bytes, c->stream);
        if (alloc == cudaSuccess) {
            const int hacc = cc_fa_f16acc(c);
            const dim3 kg(fg.x, fg.y, tiles);
            coli_launch(cc_attn_f2<256, nw, bc, true, KT, CC_F2_WRITE_QK>, kg, 32 * nw,
                        cc_f2_smem_bytes<256, nw, bc, true>(), c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc),
                        scores, fp(gate), *p, G, 0, (const float *)nullptr, 0, 0, (const int *)nullptr, hacc);
            int ok = launched(c, "attn long QK tiles");
            if (ok) {
                coli_launch(cc_attn_f2<256, nw, bc, false, KT, CC_F2_READ_QK>, fg, 32 * nw,
                            (size_t)bc * ld * sizeof(__half), c->stream, (const float *)scores, kvp<KT>(kc),
                            kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, (const float *)nullptr, 0, 0, (const int *)nullptr, hacc);
                ok = launched(c, "attn long ordered Flash");
            }
            const bool freed = cc_ok(c, cudaFreeAsync(scores, c->stream), "attn long QK free");
            return ok && freed ? 1 : -1;
        }
        if (alloc != cudaErrorMemoryAllocation && alloc != cudaErrorNotSupported) {
            cc_ok(c, alloc, "attn long QK allocation");
            return -1;
        }
        (void)cudaGetLastError();
    }
    int &big = sizeof(KT) == 2 ? c->f2_big_h : c->f2_big;
    int &mid = sizeof(KT) == 2 ? c->f2_mid_h : c->f2_mid;
    if (cc_f2_256<32, KT>(c, big, fg, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0, nullptr) ||
        cc_f2_256<16, KT>(c, mid, fg, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0, nullptr))
        return launched(c, "attn long direct Flash") ? 1 : -1;
    return 0;
}
#endif
/* whether cc_attn_f2_go takes a prompt chunk of this attention (no selection list): its gate
 * without the launch */
static int cc_attn_f2_fits(const CcCtx *c, const CcAttn *p, int G) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH2"); on = !(e && *e == '0'); }
    if (!on || c->major * 10 + c->minor < 75 || (p->hd != 64 && p->hd != 128 && p->hd != 256) ||
        (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) return 0;
    return 64 % G == 0 || (p->hd == 256 && 48 % G == 0);
#else
    (void)c; (void)p; (void)G;
    return 0;
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void cc_cp_async_16(__half *dst, const void *src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cc_cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void cc_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
#endif
template<int HD, int NW, int BC, bool QREG, bool SV_SEP = true>
static constexpr size_t cc_tiled_f2_smem_bytes() {
    constexpr size_t kv = (size_t)(SV_SEP ? 2 : 1) * BC * HD;
    constexpr size_t qr = (size_t)16 * NW * HD;
    return (QREG ? (kv > qr ? kv : qr) : (kv + qr)) * 2;
}
template<int HD>
__device__ __forceinline__ int cc_f2_swz(int r, int c) { return r * HD + (c ^ ((r & 7) << 3)); }
template<int HD, int NW, int BC, bool QREG, typename KT = float, bool SV_SEP = true, bool CP_ASYNC = true>
__global__ static void __launch_bounds__(32 * NW) cc_tiled_attn_f2(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ,
        int win, const float *__restrict__ snk, int sink_off, int ring) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    constexpr int KV16_STEPS = (BC + NW - 1) / NW;
    extern __shared__ __align__(16) unsigned char cc_f2_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_f2_sm), *sV = SV_SEP ? sK + BC * HD : sK;
    __half *sQ = QREG ? sK : sK + (SV_SEP ? 2 : 1) * BC * HD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int TPB = BR / GQ, g = blockIdx.y, t0 = ((int)gridDim.x - 1 - (int)blockIdx.x) * TPB, S = p.S, pb = p.pos_base, nt = pb + S;
    const int tlast = min(t0 + TPB, S) - 1;
    for (int e = tid; e < BR * HD / 4; e += NT) {   /* Q, scaled, row r = (token t0 + r / GQ, head g * GQ + r % GQ) */
        int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        float4 v = tk < S ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)tk * p.q_row + (size_t)h * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + cc_f2_swz<HD>(r, d), v, p.scale);
    }
    __syncthreads();
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac = (lane >> 4) * 8;   /* an A operand's ldmatrix row and column */
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;  /* K's: two key tiles, two halves of a k-step */
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3; /* V's (transposed): two halves of 16 keys, two dim tiles */
    uint32_t qa[QREG ? KS : 1][4];
    if (QREG) {
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) cc_f2_ldm(qa[ks], sQ + cc_f2_swz<HD>(warp * 16 + ar, ks * 16 + ac));
        __syncthreads();   /* sQ is where the first K block goes */
    }
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int qp0 = pb + min(t0 + r0 / GQ, S - 1), qp1 = pb + min(t0 + r1 / GQ, S - 1);
    const int wlo = pb + min(t0 + (warp * 16) / GQ, S - 1), whi = pb + min(t0 + (warp * 16 + 15) / GQ, S - 1);
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    if (snk) {   /* the sink: m = its logit, and one term of l (on one lane of the four that share a row) */
        m0 = snk[sink_off + g * GQ + r0 % GQ]; m1 = snk[sink_off + g * GQ + r1 % GQ];
        if (tig == 0) { l0 = 1.f; l1 = 1.f; }
    }
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    const int kb_lo = win > 0 && pb + t0 - win + 1 > 0 ? (pb + t0 - win + 1) / BC : 0, kb_hi = (pb + tlast) / BC;
    const bool pipe_kv16 = QREG && SV_SEP && CP_ASYNC && sizeof(KT) == 2 && HD == 256 && BC == 32 && !ring &&
                           ((p.k_off | p.v_off) & 7) == 0 && (((uintptr_t)kc | (uintptr_t)vc) & 15) == 0;
    if (pipe_kv16 && kb_lo <= kb_hi && kb_lo * BC + BC <= nt) {
        const int d8 = lane << 3;
        size_t at = (size_t)(g * p.cap + kb_lo * BC + warp) * 256 + d8;
        #pragma unroll
        for (int s = 0; s < KV16_STEPS; s++, at += (size_t)NW * 256) {
            const int kl = warp + s * NW;
            if (BC % NW == 0 || kl < BC)
                cc_cp_async_16(sK + cc_f2_swz<256>(kl, d8), kc + p.k_off + at);
        }
        cc_cp_async_commit();
    }
    for (int kb = kb_lo; kb <= kb_hi; kb++) {
        const int k0 = kb * BC;
        const bool fast_kv16 = CP_ASYNC && sizeof(KT) == 2 && HD == 256 && BC == 32 && !ring &&
                               k0 + BC <= nt && ((p.k_off | p.v_off) & 7) == 0 && (((uintptr_t)kc | (uintptr_t)vc) & 15) == 0;
        if (pipe_kv16 && k0 + BC <= nt) {
            const int d8 = lane << 3;
            size_t at = (size_t)(g * p.cap + k0 + warp) * 256 + d8;
            #pragma unroll
            for (int s = 0; s < KV16_STEPS; s++, at += (size_t)NW * 256) {
                const int kl = warp + s * NW;
                if (BC % NW == 0 || kl < BC)
                    cc_cp_async_16(sV + cc_f2_swz<256>(kl, d8), vc + p.v_off + at);
            }
            cc_cp_async_commit();
            cc_cp_async_wait_1();
        } else if (fast_kv16) {
            const int d8 = lane << 3;
            size_t at = (size_t)(g * p.cap + k0 + warp) * 256 + d8;
            #pragma unroll
            for (int s = 0; s < KV16_STEPS; s++, at += (size_t)NW * 256) {
                const int kl = warp + s * NW;
                if (BC % NW == 0 || kl < BC) {
                    int sw = cc_f2_swz<256>(kl, d8);
                    cc_cp_async_16(sK + sw, kc + p.k_off + at);
                    if (SV_SEP) cc_cp_async_16(sV + sw, vc + p.v_off + at);
                }
            }
            cc_cp_async_commit();
            cc_cp_async_wait();
        } else if (HD == 256 && BC == 32 && NT == 128 && !ring && k0 + BC <= nt) {
            const int kl0 = tid >> 6, d0 = (tid & 63) << 2;
            size_t at = (size_t)(g * p.cap + k0 + kl0) * 256 + d0;
            for (int s = 0; s < 16; s++, at += 512) {
                int sw = cc_f2_swz<256>(kl0 + s * 2, d0);
                if (sizeof(KT) == 2) {
                    *(uint2 *)(sK + sw) = *(const uint2 *)(kc + p.k_off + at);
                    if (SV_SEP) *(uint2 *)(sV + sw) = *(const uint2 *)(vc + p.v_off + at);
                } else {
                    cc_f2_put(sK + sw, cc_kv4(kc, p.k_off + at), 1.f);
                    if (SV_SEP) cc_f2_put(sV + sw, cc_kv4(vc, p.v_off + at), 1.f);
                }
            }
        } else {
            for (int e = tid; e < BC * HD / 4; e += NT) {   /* K (and V when SV_SEP) of keys k0 .. k0 + BC - 1, zero past nt */
                int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = k0 + kl, sw = cc_f2_swz<HD>(kl, d);
                if (sizeof(KT) == 2) {
                    uint2 kv = make_uint2(0, 0), vv = kv;
                    if (key < nt) {
                        size_t at = (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d;
                        kv = *(const uint2 *)(kc + p.k_off + at);
                        if (SV_SEP) vv = *(const uint2 *)(vc + p.v_off + at);
                    }
                    *(uint2 *)(sK + sw) = kv;
                    if (SV_SEP) *(uint2 *)(sV + sw) = vv;
                } else {
                    float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
                    if (key < nt) {
                        size_t at = (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d;
                        kv = cc_kv4(kc, p.k_off + at);
                        if (SV_SEP) vv = cc_kv4(vc, p.v_off + at);
                    }
                    cc_f2_put(sK + sw, kv, 1.f);
                    if (SV_SEP) cc_f2_put(sV + sw, vv, 1.f);
                }
            }
        }
        __syncthreads();
        /* none of this warp's rows sees a key of the block: past its last row, or before its
         * first row's window */
        const bool active = k0 <= whi && (win <= 0 || k0 + BC - 1 + win > wlo);
        uint32_t pa[BC / 16][4];
        float sc[NKT][4];
        if (active) {
            #pragma unroll
            for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                uint32_t a[4];
                if (QREG) { a[0] = qa[ks][0]; a[1] = qa[ks][1]; a[2] = qa[ks][2]; a[3] = qa[ks][3]; }
                else cc_f2_ldm(a, sQ + cc_f2_swz<HD>(warp * 16 + ar, ks * 16 + ac));
                #pragma unroll
                for (int j = 0; j < NKT; j += 2) {
                    uint32_t b[4];
                    cc_f2_ldm(b, sK + cc_f2_swz<HD>(j * 8 + br, ks * 16 + bc));
                    cc_f2_mma(sc[j], a, b[0], b[1]);
                    cc_f2_mma(sc[j + 1], a, b[2], b[3]);
                }
            }
        }
        if (!SV_SEP && fast_kv16) {
            __syncthreads();
            const int d8 = lane << 3;
            size_t at = (size_t)(g * p.cap + k0 + warp) * 256 + d8;
            #pragma unroll
            for (int s = 0; s < KV16_STEPS; s++, at += (size_t)NW * 256) {
                const int kl = warp + s * NW;
                if (BC % NW == 0 || kl < BC)
                    cc_cp_async_16(sV + cc_f2_swz<256>(kl, d8), vc + p.v_off + at);
            }
            cc_cp_async_commit();
        }
        if (active) {
            /* the masks only where a row's position or window cuts the block */
            const bool edge = !(k0 + BC - 1 <= wlo && (win <= 0 || k0 + win > whi));
            float x0 = -1e30f, x1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < NKT; j++)
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    if (edge) {
                        int key = k0 + j * 8 + tig * 2 + u;
                        if (key > qp0 || (win > 0 && key + win <= qp0)) sc[j][u] = -1e30f;
                        if (key > qp1 || (win > 0 && key + win <= qp1)) sc[j][2 + u] = -1e30f;
                    }
                    x0 = fmaxf(x0, sc[j][u]); x1 = fmaxf(x1, sc[j][2 + u]);
                }
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1), c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
            m0 = n0; m1 = n1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            if constexpr (HD == 256) {
                // Match the historical kernel's rounded softmax rescale before adding new weights.
                l0 = __fmul_rn(l0, c0); l1 = __fmul_rn(l1, c1);
            } else
#endif
            {
                l0 *= c0; l1 *= c1;
            }
            if (c0 != 1.f) {
                #pragma unroll
                for (int dt = 0; dt < NDT; dt++) { oa[dt][0] *= c0; oa[dt][1] *= c0; }
            }
            if (c1 != 1.f) {
                #pragma unroll
                for (int dt = 0; dt < NDT; dt++) { oa[dt][2] *= c1; oa[dt][3] *= c1; }
            }
            #pragma unroll
            for (int j = 0; j < NKT; j++) {
                float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j >> 1][(j & 1) * 2] = cc_f2_pack(p0, p1);
                pa[j >> 1][(j & 1) * 2 + 1] = cc_f2_pack(p2, p3);
            }
        }
        if (pipe_kv16 && k0 + BC <= nt) {
            cc_cp_async_wait();
            __syncthreads();
            if (kb + 1 <= kb_hi && (kb + 1) * BC + BC <= nt) {
                const int d8 = lane << 3;
                size_t at = (size_t)(g * p.cap + (kb + 1) * BC + warp) * 256 + d8;
                #pragma unroll
                for (int s = 0; s < KV16_STEPS; s++, at += (size_t)NW * 256) {
                    const int kl = warp + s * NW;
                    if (BC % NW == 0 || kl < BC)
                        cc_cp_async_16(sK + cc_f2_swz<256>(kl, d8), kc + p.k_off + at);
                }
                cc_cp_async_commit();
            }
        } else if (!SV_SEP) {
            if (fast_kv16) {
                cc_cp_async_wait();
                __syncthreads();
            } else {
                __syncthreads();
                if (HD == 256 && BC == 32 && NT == 128 && !ring && k0 + BC <= nt) {
                    const int kl0 = tid >> 6, d0 = (tid & 63) << 2;
                    size_t at = (size_t)(g * p.cap + k0 + kl0) * 256 + d0;
                    for (int s = 0; s < 16; s++, at += 512) {
                        int sw = cc_f2_swz<256>(kl0 + s * 2, d0);
                        if (sizeof(KT) == 2) *(uint2 *)(sV + sw) = *(const uint2 *)(vc + p.v_off + at);
                        else cc_f2_put(sV + sw, cc_kv4(vc, p.v_off + at), 1.f);
                    }
                } else {
                    for (int e = tid; e < BC * HD / 4; e += NT) {
                        int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = k0 + kl, sw = cc_f2_swz<HD>(kl, d);
                        if (sizeof(KT) == 2) {
                            uint2 vv = key < nt ? *(const uint2 *)(vc + p.v_off + (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d)
                                                : make_uint2(0, 0);
                            *(uint2 *)(sV + sw) = vv;
                        } else {
                            float4 vv = key < nt ? cc_kv4(vc, p.v_off + (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d)
                                                 : make_float4(0.f, 0.f, 0.f, 0.f);
                            cc_f2_put(sV + sw, vv, 1.f);
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (active) {
            #pragma unroll
            for (int kk = 0; kk < BC / 16; kk++)
                #pragma unroll
                for (int dt = 0; dt < NDT; dt += 2) {
                    uint32_t b[4];
                    cc_f2_ldmt(b, sV + cc_f2_swz<HD>(kk * 16 + vr, dt * 8 + vcol));
                    cc_f2_mma(oa[dt], pa[kk], b[0], b[1]);
                    cc_f2_mma(oa[dt + 1], pa[kk], b[2], b[3]);
                }
        }
        __syncthreads();   /* sK and sV are rewritten next block */
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        const int r = half ? r1 : r0, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        if (tk >= S) continue;
        const float inv = half ? i1 : i0;
        float *orow = o + p.o_off + (size_t)tk * p.o_row + (size_t)h * HD;
        const float *grow = gt + p.g_off + (size_t)tk * p.g_row + (size_t)h * p.g_seg;
        #pragma unroll
        for (int dt = 0; dt < NDT; dt++) {
            const int d = dt * 8 + tig * 2;
            float v0 = oa[dt][half * 2] * inv, v1 = oa[dt][half * 2 + 1] * inv;
            if (p.has_gate) { v0 *= 1.f / (1.f + __expf(-grow[d])); v1 *= 1.f / (1.f + __expf(-grow[d + 1])); }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
#endif
}
/* cc_tiled_attn_f2 for a prompt chunk where it applies (1: launched): sm_80 and later, head dim 64,
 * 128 or 256, the query heads of a kv head dividing 64, rows and caches at float4 offsets;
 * COLI_CUDA_CHAIN_FLASH2=0 keeps cc_attn_fk */
template <typename KT>
static int cc_tiled_attn_f2_go(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const CcAttn *p, int G,
                         int win, const float *sk, int so, int ring, bool use_two_warps) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    static int on = -1, f2m = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (on < 0 || bench) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH2"); on = !(e && *e == '0'); }
    if (f2m < 0 || bench) { const char *e = getenv("COLI_CUDA_F2_MODE"); f2m = e && *e ? atoi(e) : 0; }
    if (!on || c->major < 8 || (64 % G && !(p->hd == 256 && 48 % G == 0)) ||
        (p->hd != 64 && p->hd != 128 && p->hd != 256) ||
        (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) return 0;
    if (p->hd == 256 && 64 % G && 48 % G == 0) {
        /* G = 6 (Qwen3.8-27B), G = 12 (Qwen3.8): NW = 3 for short/medium S, NW = 6 for long S >= 1024 */
        static int fw = -1;
        if (fw < 0 || bench) { const char *e = getenv("COLI_CUDA_ATTN_F2_WARPS"); fw = e && *e ? atoi(e) : 0; }
        const bool use6 = (fw == 6 || (fw == 0 && p->S >= 1024)) && 96 % G == 0;
        if (use6) {
            dim3 fg6((unsigned)((p->S + 96 / G - 1) / (96 / G)), (unsigned)p->KVH);
            const size_t sm6 = cc_tiled_f2_smem_bytes<256, 6, 32, true, true>();
            coli_launch(cc_tiled_attn_f2<256, 6, 32, true, KT, true, true>, fg6, 192, sm6, c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        dim3 fg3((unsigned)((p->S + 48 / G - 1) / (48 / G)), (unsigned)p->KVH);
        const size_t sm3 = cc_tiled_f2_smem_bytes<256, 3, 32, true, true>();
        coli_launch(cc_tiled_attn_f2<256, 3, 32, true, KT, true, true>, fg3, 96, sm3, c->stream,
                    fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
        return 1;
    }
    dim3 fg((unsigned)((p->S + 64 / G - 1) / (64 / G)), (unsigned)p->KVH);
    if (p->hd == 64) {
        coli_launch(cc_tiled_attn_f2<64, 4, 64, true, KT>, fg, 128, cc_tiled_f2_smem_bytes<64, 4, 64, true>(), c->stream,
                    fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
    } else if (p->hd == 128) {
        coli_launch(cc_tiled_attn_f2<128, 4, 64, true, KT>, fg, 128, cc_tiled_f2_smem_bytes<128, 4, 64, true>(), c->stream,
                    fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
    } else {
        /* For HD = 256:
         * - mode 0 (default) or mode 6: NW = 4, QREG = true, SV_SEP = true, CP_ASYNC = true (32 KiB smem, 2-group cp.async K/V pipeline)
         * - mode 3: NW = 4, SV_SEP = false, CP_ASYNC = true (48 KiB smem + 16B cp.async + sV overlap)
         * - mode 5: NW = 4, SV_SEP = false, CP_ASYNC = false (48 KiB smem, uint2 loads without cp.async)
         * - mode 1: NW = 1 (24 KiB smem, 4 blocks/SM, 1 warp/block)
         * - mode 2: NW = 2 (32 KiB smem, 3 blocks/SM, 2 warps/block)
         * - mode 4: NW = 4, SV_SEP = true (66 KiB smem, 1 block/SM) */
        int m = f2m ? f2m : 6;
        if (m == 6 || m == 7 || m == 8) {
            if constexpr (sizeof(KT) == 2) {
                if (use_two_warps && m == 6 && ((p->k_off | p->v_off) & 7) == 0 &&
                    (((uintptr_t)kc->d | (uintptr_t)vc->d) & 15) == 0) {
                    dim3 fg2((unsigned)((p->S + 32 / G - 1) / (32 / G)), (unsigned)p->KVH);
                    const size_t sm2 = cc_tiled_f2_smem_bytes<256, 2, 32, true, true>();
                    coli_launch(cc_tiled_attn_f2<256, 2, 32, true, KT, true, true>, fg2, 64, sm2, c->stream,
                                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
                    return 1;
                }
            }
            const size_t sm6 = cc_tiled_f2_smem_bytes<256, 4, 32, true, true>();
            coli_launch(cc_tiled_attn_f2<256, 4, 32, true, KT, true, true>, fg, 128, sm6, c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 1 && 16 % G == 0) {
            dim3 fg1((unsigned)((p->S + 16 / G - 1) / (16 / G)), (unsigned)p->KVH);
            coli_launch(cc_tiled_attn_f2<256, 1, 32, false, KT, false>, fg1, 32, cc_tiled_f2_smem_bytes<256, 1, 32, false, false>(), c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 2 && 32 % G == 0) {
            dim3 fg2((unsigned)((p->S + 32 / G - 1) / (32 / G)), (unsigned)p->KVH);
            coli_launch(cc_tiled_attn_f2<256, 2, 32, false, KT, false>, fg2, 64, cc_tiled_f2_smem_bytes<256, 2, 32, false, false>(), c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 3) {
            const size_t sm3 = cc_tiled_f2_smem_bytes<256, 4, 32, false, false>();
            coli_launch(cc_tiled_attn_f2<256, 4, 32, false, KT, false, true>, fg, 128, sm3, c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 5) {
            const size_t sm5 = cc_tiled_f2_smem_bytes<256, 4, 32, false, false>();
            coli_launch(cc_tiled_attn_f2<256, 4, 32, false, KT, false, false>, fg, 128, sm5, c->stream,
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        const size_t sm = cc_tiled_f2_smem_bytes<256, 4, 32, false, true>();
        int &big = c->tiled_f2_big[sizeof(KT) == 2];   /* a float16 cache's kernel is another function */
        if (!big) {
            int optin = 0;
            big = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, c->device) == cudaSuccess &&
                  (size_t)optin >= sm &&
                  cudaFuncSetAttribute(cc_tiled_attn_f2<256, 4, 32, false, KT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess
                  ? 1 : -1;
            (void)cudaGetLastError();
        }
        if (big < 0) return 0;
        coli_launch(cc_tiled_attn_f2<256, 4, 32, false, KT, true>, fg, 128, sm, c->stream,
                    fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
    }
    return 1;
#else
    (void)c; (void)q; (void)kc; (void)vc; (void)o; (void)gate; (void)p; (void)G; (void)win; (void)sk; (void)so; (void)ring; (void)use_two_warps;
    return 0;
#endif
}
/* cc_attn_f2 for a prompt chunk where it applies (1: launched): sm_75 and later, head dim 64,
 * 128 or 256, the query heads of a kv head dividing 64 (head dim 256: or 48, three or six warps a
 * block: Qwen3.8's 12, Qwen3.8-27B's 6), rows and caches at float4 offsets; sel, a selection list a
 * row (QSA; NULL none, head dim 256 only). COLI_CUDA_CHAIN_FLASH2=0 keeps cc_attn_fk */
template <typename KT>
static int cc_attn_f2_go(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const CcAttn *p, int G,
                         int win, const float *sk, int so, int ring, const int *sel = nullptr, bool use_two_warps = false) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (c->major >= 8 && (!c->device_profile || cc_uses_feature(c, Q36_FLASH_ATTN)) &&
        !sel && !win && !sk && !ring && (64 % G == 0 || (p->hd == 256 && 48 % G == 0))) {
        if (cc_tiled_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, win, sk, so, ring, use_two_warps)) return 1;
    }
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH2"); on = !(e && *e == '0'); }
    if (!on || c->major * 10 + c->minor < 75 || (p->hd != 64 && p->hd != 128 && p->hd != 256) ||
        (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) return 0;
    /* three warps: 48 rows, 48 / G tokens a block, with a selection list or without (the 27B's six
     * query heads a kv head: their prompt rows took cc_attn_k, a block a (head, row) on the CUDA cores) */
    if (p->hd == 256 && 64 % G && 48 % G == 0) {
        static int w6 = -1;   /* COLI_CUDA_ATTN_F2_WARPS=3: three warps a block */
        if (w6 < 0) { const char *e = getenv("COLI_CUDA_ATTN_F2_WARPS"); w6 = !(e && atoi(e) == 3); }
        const int h = sizeof(KT) == 2;
        if (w6 && 96 % G == 0) {   /* six: 96 rows, each block of keys read once for twice the tokens (Qwen3.8's prompt
                                    * 2-3% faster than three on an RTX PRO 4000) */
            dim3 f6((unsigned)((p->S + 96 / G - 1) / (96 / G)), (unsigned)p->KVH);
            if (cc_f2_256<32, KT, 6>(c, c->f2_b6[h], f6, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel)) return 1;
        }
        dim3 f3((unsigned)((p->S + 48 / G - 1) / (48 / G)), (unsigned)p->KVH);
        return cc_f2_256<32, KT, 3>(c, c->f2_b3[h], f3, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel) ||
               cc_f2_256<16, KT, 3>(c, c->f2_m3[h], f3, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel);
    }
    if (64 % G || (sel && p->hd != 256)) return 0;
    dim3 fg((unsigned)((p->S + 64 / G - 1) / (64 / G)), (unsigned)p->KVH);
    const int hacc = cc_fa_f16acc(c);
    if (p->hd == 64) {
        coli_launch(cc_attn_f2<64, 4, 64, true, KT>, fg, 128, cc_f2_smem_bytes<64, 4, 64, true>(), c->stream,
            fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring, (const int *)nullptr, hacc);
    } else if (p->hd == 128) {
        coli_launch(cc_attn_f2<128, 4, 64, true, KT>, fg, 128, cc_f2_smem_bytes<128, 4, 64, true>(), c->stream,
            fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring, (const int *)nullptr, hacc);
    } else {   /* blocks of 32 keys where the card gives 66 KiB, else of 16 (49.5 KiB: a T4 gives 64) */
        /* eight warps a block, 128 rows (16 tokens at 8 query heads a kv head), each block of keys read once for twice
         * the tokens of the four-warp block, keys in blocks of 32 (99 KiB of shared memory) where the card gives it, else of
         * 16: Qwen4's 10.6k-token prompt 2901 -> 3006 tok/s on an RTX PRO 4000 (its bits are not the four-warp kernel's,
         * cuda-chain-check's references hold). COLI_CUDA_ATTN_F2_NW8=0 keeps four warps, 16 asks for blocks of 16 */
        static int nw8 = -1;
        if (nw8 < 0) { const char *e = getenv("COLI_CUDA_ATTN_F2_NW8"); nw8 = e && *e ? atoi(e) : 32; }
        if (nw8 && 128 % G == 0) {
            const int h = sizeof(KT) == 2;
            dim3 f8((unsigned)((p->S + 128 / G - 1) / (128 / G)), (unsigned)p->KVH);
            if (nw8 == 32 && cc_f2_256<32, KT, 8>(c, c->f2_w8[h], f8, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel)) return 1;
            if (cc_f2_256<16, KT, 8>(c, c->f2_w8m[h], f8, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel)) return 1;
        }
        int &big = sizeof(KT) == 2 ? c->f2_big_h : c->f2_big;   /* a float16 cache's kernels are other functions */
        int &mid = sizeof(KT) == 2 ? c->f2_mid_h : c->f2_mid;
        if (!cc_f2_256<32, KT>(c, big, fg, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel) &&
            !cc_f2_256<16, KT>(c, mid, fg, q, kc, vc, o, gate, p, G, win, sk, so, ring, sel)) return 0;
    }
    return 1;
#else
    (void)c; (void)q; (void)kc; (void)vc; (void)o; (void)gate; (void)p; (void)G; (void)win; (void)sk; (void)so; (void)ring; (void)sel; (void)use_two_warps;
    return 0;
#endif
}
/* one thread per channel, the rows in order, the channel's ring in registers. SN: a verify's rows each
 * with its own copy (snap_n > 0), a kernel apart so that a decode step's has no such code (#2757) */
template <bool SN>
__global__ static void cc_dnconv_k(const float *__restrict__ xin, const float *__restrict__ w, float *__restrict__ ring,
                                   float *__restrict__ o, float *__restrict__ snap, CcDnConv p) {
    COLI_PDL_WAIT();
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.CD) return;
    int nh = p.CK - 1;
    float hist[8];
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    int wb = p.w_off + (int)c * p.CK;
    float wl = w[wb + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        long long ib = p.in_off + (long long)s * p.in_row;   /* order 2 (LFM3): the row is B | C | x */
        float cur = p.order == 2 ? xin[ib + c] * xin[ib + c + 2LL * p.CD] : xin[ib + c];
        float acc;
        if (p.order != 1) {
            acc = 0.f;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
            acc += wl * cur;
        } else {
            acc = wl * cur;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
        }
        o[p.out_off + s * p.out_row + c] = p.order == 2 ? xin[ib + c + p.CD] * acc : acc / (1.f + expf(-acc));
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        if (s == p.snap_row)
            for (int k = 0; k < 8; k++) if (k < nh) snap[p.snap_off + c * nh + k] = hist[k];
        if (SN && s < p.snap_n) {   /* a verify's row s: its own copy (the table's address s) */
            float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s];
            for (int k = 0; k < 8; k++) if (k < nh) dst[c * nh + k] = hist[k];
        }
    }
    if (threadIdx.x == 0) COLI_PDL_TRIGGER();
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}
/* a prompt's rows apart: one thread per row and channel, the channel's rows before the chunk from
 * its ring (the same sums in the same order as cc_dnconv_k's); cc_dnconv_ring_k then moves the
 * ring and the snapshot past the chunk. One thread per channel took the chunk's rows one after
 * another: LFM3's 2048 channels were 32 blocks, 0.23 ms a 512-row layer on an RTX PRO 4000. */
__device__ static float cc_dnconv_val(const float *__restrict__ xin, const float *__restrict__ ring, long long c, int r, int nh, const CcDnConv &p) {
    if (r < 0) return ring[p.ring_off + c * nh + nh + r];   /* the ring's last nh, the newest last */
    long long ib = p.in_off + (long long)r * p.in_row;
    return p.order == 2 ? xin[ib + c] * xin[ib + c + 2LL * p.CD] : xin[ib + c];
}
__global__ static void cc_dnconv_rows_k(const float *__restrict__ xin, const float *__restrict__ w, const float *__restrict__ ring,
                                        float *__restrict__ o, CcDnConv p) {
    COLI_PDL_WAIT();
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    if (c >= p.CD) return;
    int nh = p.CK - 1, wb = p.w_off + (int)c * p.CK;
    float cur = cc_dnconv_val(xin, ring, c, s, nh, p), wl = w[wb + p.CK - 1], acc;
    if (p.order != 1) {
        acc = 0.f;
        for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * cc_dnconv_val(xin, ring, c, s - nh + k, nh, p);
        acc += wl * cur;
    } else {
        acc = wl * cur;
        for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * cc_dnconv_val(xin, ring, c, s - nh + k, nh, p);
    }
    long long ib = p.in_off + (long long)s * p.in_row;
    o[p.out_off + (long long)s * p.out_row + c] = p.order == 2 ? xin[ib + c + p.CD] * acc : acc / (1.f + expf(-acc));
}
__global__ static void cc_dnconv_ring_k(const float *__restrict__ xin, float *__restrict__ ring, float *__restrict__ snap, CcDnConv p) {
    COLI_PDL_WAIT();
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.CD) return;
    int nh = p.CK - 1;
    float h[8];
    if (p.snap_row >= 0 && p.snap_row < p.S)   /* the ring after row snap_row */
        for (int k = 0; k < 8; k++) if (k < nh) snap[p.snap_off + c * nh + k] = cc_dnconv_val(xin, ring, c, p.snap_row + 1 - nh + k, nh, p);
    for (int s = 0; s < p.snap_n && s < p.S; s++) {   /* a verify's rows: the ring after each, its own copy */
        float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s];
        for (int k = 0; k < 8; k++) if (k < nh) dst[c * nh + k] = cc_dnconv_val(xin, ring, c, s + 1 - nh + k, nh, p);
    }
    for (int k = 0; k < 8; k++) if (k < nh) h[k] = cc_dnconv_val(xin, ring, c, p.S - nh + k, nh, p);
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = h[k];
}
/* Fused decode & verify depthwise conv for CK == 4, order != 2 (S <= 16):
 * float4 weight load when 16B-aligned, shared 64x3 transpose for coalesced ring/snap/snap_n
 * transfers (gcd(3, 32) == 1 -> bank-conflict-free), exact cc_dnconv_k FMA order (0 ULP). */
template <bool SN, int ORD>
__global__ static void __launch_bounds__(64) cc_dnconv_ck4_k(const float *__restrict__ xin, const float *__restrict__ w,
        float *__restrict__ ring, float *__restrict__ o, float *__restrict__ snap, CcDnConv p) {
    COLI_PDL_WAIT();
    __shared__ float sh[64 * 3];
    const int tid = threadIdx.x;
    const long long c0 = (long long)blockIdx.x * 64, c = c0 + tid;
    if (c0 >= p.CD) return;
    const int n = (int)(p.CD - c0 < 64 ? p.CD - c0 : 64), n3 = n * 3;
    const long long ring_base = (long long)p.ring_off + c0 * 3;
    for (int i = tid; i < n3; i += 64) sh[i] = ring[ring_base + i];
    __syncthreads();
    float h0 = 0.f, h1 = 0.f, h2 = 0.f;
    if (tid < n) { h0 = sh[tid * 3 + 0]; h1 = sh[tid * 3 + 1]; h2 = sh[tid * 3 + 2]; }
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;
    if (tid < n) {
        const long long wb = (long long)p.w_off + c * 4;
        if ((p.w_off & 3) == 0 && (((uintptr_t)w & 15) == 0)) {
            const float4 wv = __ldg(reinterpret_cast<const float4 *>(w + wb));
            w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
        } else {
            w0 = __ldg(&w[wb + 0]); w1 = __ldg(&w[wb + 1]);
            w2 = __ldg(&w[wb + 2]); w3 = __ldg(&w[wb + 3]);
        }
    }
    for (int s = 0; s < p.S; s++) {
        if (tid < n) {
            const float cur = __ldg(&xin[(long long)p.in_off + (long long)s * p.in_row + c]);
            float acc;
            if constexpr (ORD == 0) {
                acc = __fmaf_rn(w0, h0, 0.f);
                acc = fmaf(w1, h1, acc);
                acc = fmaf(w2, h2, acc);
                acc = fmaf(w3, cur, acc);
            } else {
                acc = __fmul_rn(w3, cur);
                acc = fmaf(w0, h0, acc);
                acc = fmaf(w1, h1, acc);
                acc = fmaf(w2, h2, acc);
            }
            o[(long long)p.out_off + (long long)s * p.out_row + c] = acc / (1.f + expf(-acc));
            h0 = h1; h1 = h2; h2 = cur;
        }
        if (s == p.snap_row) {
            __syncthreads();
            if (tid < n) { sh[tid * 3 + 0] = h0; sh[tid * 3 + 1] = h1; sh[tid * 3 + 2] = h2; }
            __syncthreads();
            const long long sb = (long long)p.snap_off + c0 * 3;
            for (int i = tid; i < n3; i += 64) snap[sb + i] = sh[i];
        }
        if constexpr (SN) {
            if (s < p.snap_n) {
                __syncthreads();
                if (tid < n) { sh[tid * 3 + 0] = h0; sh[tid * 3 + 1] = h1; sh[tid * 3 + 2] = h2; }
                __syncthreads();
                float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + c0 * 3;
                for (int i = tid; i < n3; i += 64) dst[i] = sh[i];
            }
        }
    }
    __syncthreads();
    if (tid < n) { sh[tid * 3 + 0] = h0; sh[tid * 3 + 1] = h1; sh[tid * 3 + 2] = h2; }
    __syncthreads();
    for (int i = tid; i < n3; i += 64) ring[ring_base + i] = sh[i];
}
__device__ static float cc_softplus(float x) {
    if (x > 20.f) return x;
    float e = expf(x);
    return e < 1e-4f ? e - 0.5f * e * e : logf(1.f + e);
}
/* one block of 128 per value head, thread v's column of the state in registers. SN: a verify's rows each
 * with its own copy (snap_n > 0), a kernel apart: compiled into the decode step's kernel, that copy took
 * its call on an R9700 from 16 to 68 us, the scratch from 1092 to 2600 bytes (#2757) */
template <int KD, bool SN>
__global__ static void __launch_bounds__(128) cc_dnrec_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ z, float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    __shared__ float red[128];
    __shared__ float red2[128];
    int h = blockIdx.x, v = threadIdx.x;
    bool own = v < p.VD;
    int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);   /* flags 4: a GGUF's value heads, tiled */
    float col[KD];
    int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * p.VD + v] : 0.f;
    float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    float nw = own ? prm[p.prm_off + 2 * p.VH + v] : 0.f;
    for (int s = 0; s < p.S; s++) {
        int cb = p.cv_off + s * p.cv_row;
        float qa = 0.f, ka = 0.f;
        for (int k = v; k < KD; k += 128) {
            float qv = cv[cb + kh * KD + k], kv = cv[cb + p.Ktot + kh * KD + k];
            qn[k] = qv; kn[k] = kv;
            qa += qv * qv; ka += kv * kv;
        }
        red[v] = qa; red2[v] = ka;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (v < off) { red[v] += red[v + off]; red2[v] += red2[v + off]; }
            __syncthreads();
        }
        float qsc = 1.f / sqrtf(red[0] + 1e-6f) * p.qscale;
        float ksc = 1.f / sqrtf(red2[0] + 1e-6f);
        __syncthreads();
        for (int k = v; k < KD; k += 128) { qn[k] *= qsc; kn[k] *= ksc; }
        __syncthreads();
        float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        float beta = 1.f / (1.f + expf(-bv));
        float decay = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));   /* flags 2: a GGUF's A itself */
        float o = 0.f;
        if (own) {
            float vin = cv[cb + 2 * p.Ktot + h * p.VD + v];
            float kvs = 0.f;
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] *= decay; kvs += kn[k] * col[k]; }
            float delta = (vin - kvs) * beta;
            #pragma unroll
            for (int k = 0; k < KD; k++) col[k] += kn[k] * delta;
            #pragma unroll
            for (int k = 0; k < KD; k++) o += qn[k] * col[k];
        }
        red[v] = o * o;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (v < off) red[v] += red[v + off];
            __syncthreads();
        }
        float r = 1.f / sqrtf(red[0] / (float)p.VD + p.eps);
        if (own) {
            float zv = z[p.z_off + s * p.z_row + h * p.VD + v];
            float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            y[p.y_off + s * p.y_row + h * p.VD + v] = o * r * nw * g;
            if (s == p.snap_row) {
                #pragma unroll
                for (int k = 0; k < KD; k++) snap[nb + k * p.VD + v] = col[k];
            }
            if (SN && s < p.snap_n) {   /* a verify's row s: its own copy (the table's address s) */
                float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + h * KD * p.VD;
                #pragma unroll
                for (int k = 0; k < KD; k++) dst[k * p.VD + v] = col[k];
            }
        }
        __syncthreads();
    }
    if (v == 0) COLI_PDL_TRIGGER();
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * p.VD + v] = col[k];
    }
}
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
/* cc_dnrec_k with the column split (COLI_CUDA_DNREC_SMEM): k < KR in registers, the rest in
 * dynamic shared memory, [k - KR][128] so a warp's 32 columns are 32 banks. The same operations
 * in the same order as cc_dnrec_k, eliminating local-memory spilling for KD 128 and 256. */
template <int KD, int KR>
__global__ static void __launch_bounds__(128) cc_dnrec_sm_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ z, float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    __shared__ float red[128];
    __shared__ float red2[128];
    extern __shared__ float cc_dnrec_cs[];
    int h = blockIdx.x, v = threadIdx.x;
    bool own = v < p.VD;
    int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    float colr[KR];
    float *cs = cc_dnrec_cs + v;
#define CC_COLS(BODY) do { _Pragma("unroll") for (int k = 0; k < KR; k++) { float &c_ = colr[k]; BODY; } \
                           _Pragma("unroll 4") for (int k = KR; k < KD; k++) { float &c_ = cs[(k - KR) * 128]; BODY; } } while (0)
    int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    CC_COLS(c_ = own ? st[sb + k * p.VD + v] : 0.f);
    float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    float nw = own ? prm[p.prm_off + 2 * p.VH + v] : 0.f;
    for (int s = 0; s < p.S; s++) {
        int cb = p.cv_off + s * p.cv_row;
        float qa = 0.f, ka = 0.f;
        for (int k = v; k < KD; k += 128) {
            float qv = cv[cb + kh * KD + k], kv = cv[cb + p.Ktot + kh * KD + k];
            qn[k] = qv; kn[k] = kv;
            qa += qv * qv; ka += kv * kv;
        }
        red[v] = qa; red2[v] = ka;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (v < off) { red[v] += red[v + off]; red2[v] += red2[v + off]; }
            __syncthreads();
        }
        float qsc = 1.f / sqrtf(red[0] + 1e-6f) * p.qscale;
        float ksc = 1.f / sqrtf(red2[0] + 1e-6f);
        __syncthreads();
        for (int k = v; k < KD; k += 128) { qn[k] *= qsc; kn[k] *= ksc; }
        __syncthreads();
        float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        float beta = 1.f / (1.f + expf(-bv));
        float decay = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
        float o = 0.f;
        if (own) {
            float vin = cv[cb + 2 * p.Ktot + h * p.VD + v];
            float kvs = 0.f;
            CC_COLS(c_ *= decay; kvs += kn[k] * c_);
            float delta = (vin - kvs) * beta;
            CC_COLS(c_ += kn[k] * delta);
            CC_COLS(o += qn[k] * c_);
        }
        red[v] = o * o;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (v < off) red[v] += red[v + off];
            __syncthreads();
        }
        float r = 1.f / sqrtf(red[0] / (float)p.VD + p.eps);
        if (own) {
            float zv = z[p.z_off + s * p.z_row + h * p.VD + v];
            float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            y[p.y_off + s * p.y_row + h * p.VD + v] = o * r * nw * g;
            if (s == p.snap_row) {
                CC_COLS(snap[nb + k * p.VD + v] = c_);
            }
            if (s < p.snap_n) {
                float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + h * KD * p.VD;
                CC_COLS(dst[k * p.VD + v] = c_);
            }
        }
        __syncthreads();
    }
    if (own) {
        COLI_PDL_LAUNCH_DEPENDENTS();
        CC_COLS(st[sb + k * p.VD + v] = c_);
    }
#undef CC_COLS
}
#define CC_DNREC_SM_KR(KD) 96
template <int KD>
static int cc_dnrec_sm_launch(dim3 g, cudaStream_t st, const float *a, const float *b, const float *zz, float *s,
                              const float *pr, float *yy, float *sn, const CcDnRec &p) {
    constexpr int KR = CC_DNREC_SM_KR(KD);
    const size_t sm = (size_t)(KD - KR) * 128 * sizeof(float);
    static unsigned tried, raised;   /* past 48 KiB the kernel asks for it, once a device (the attribute is a context's) */
    if (sm > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev > 31) { (void)cudaGetLastError(); return 0; }
        if (!(tried >> dev & 1u)) {
            tried |= 1u << dev;
            if (cudaFuncSetAttribute(cc_dnrec_sm_k<KD, KR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess)
                raised |= 1u << dev;
            else (void)cudaGetLastError();
        }
        if (!(raised >> dev & 1u)) return 0;
    }
    coli_launch(cc_dnrec_sm_k<KD, KR>, g, 128, sm, st, a, b, zz, s, pr, yy, sn, p);
    return 1;
}
/* 2-kernel 0-ULP V-dimension split (100% CUDA-Graph native, zero extra scratch):
 * Kernel 1: 1 warp (32 V-columns) per block -> VH * ceil(VD/32) blocks (128 Cyber-Tiel, 192 27B),
 * dynamic smem (KD - KR) * 32 * 4 bytes (4 KiB for KD=128, KR=96), exact 128-lane binary tree
 * L2-norm for q/k, fused load+decay+kvs on s==0 and fused update+o+snap+snap_n+st write on s==S-1,
 * raw o written into y. Kernel 2: exact 128-lane binary tree RMSNorm + gate in place on y. */
template <int KD, int KR, bool SN>
__global__ static void __launch_bounds__(32) cc_dnrec_vsplit_k(const float *__restrict__ cv, const float *__restrict__ ab,
        float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    static_assert(KD == 128 || KD == 256, "cc_dnrec_vsplit_k supports KD == 128 or 256");
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    extern __shared__ float cc_dnrec_vcs[];
    const int h = (int)blockIdx.x, lane = threadIdx.x, v = (int)blockIdx.y * 32 + lane;
    const bool own = v < p.VD;
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    float colr[KR];
    float *cs = cc_dnrec_vcs + lane;
    const size_t sb = (size_t)p.st_off + (size_t)h * KD * p.VD;
    const size_t nb = (size_t)p.snap_off + (size_t)h * KD * p.VD;
    const float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    const float a_coeff = (p.flags & 2) ? alog : -expf(alog);
    for (int s = 0; s < p.S; s++) {
        const size_t cb = (size_t)p.cv_off + (size_t)s * p.cv_row;
        const float *qp = cv + cb + (size_t)kh * KD;
        const float *kp = cv + cb + (size_t)p.Ktot + (size_t)kh * KD;
        float qv[KD / 32], kv[KD / 32], qa[4], ka[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            qv[j] = qp[lane + j * 32]; kv[j] = kp[lane + j * 32];
            qa[j] = __fmul_rn(qv[j], qv[j]); ka[j] = __fmul_rn(kv[j], kv[j]);
        }
        if constexpr (KD == 256) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                qv[4 + j] = qp[lane + 128 + j * 32]; kv[4 + j] = kp[lane + 128 + j * 32];
                qa[j] = __fmaf_rn(qv[4 + j], qv[4 + j], qa[j]);
                ka[j] = __fmaf_rn(kv[4 + j], kv[4 + j], ka[j]);
            }
        }
        float qs = __fadd_rn(__fadd_rn(qa[0], qa[2]), __fadd_rn(qa[1], qa[3]));
        float ks = __fadd_rn(__fadd_rn(ka[0], ka[2]), __fadd_rn(ka[1], ka[3]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qs = __fadd_rn(qs, cc_shfl_down(qs, off));
            ks = __fadd_rn(ks, cc_shfl_down(ks, off));
        }
        qs = cc_shfl(qs, 0);
        ks = cc_shfl(ks, 0);
        const float qsc = 1.f / sqrtf(qs + 1e-6f) * p.qscale;
        const float ksc = 1.f / sqrtf(ks + 1e-6f);
        #pragma unroll
        for (int j = 0; j < KD / 32; j++) {
            qn[lane + j * 32] = qv[j] * qsc;
            kn[lane + j * 32] = kv[j] * ksc;
        }
        __syncwarp();
        const float bv = ab[(size_t)p.b_off + (size_t)s * p.b_row + h];
        const float av = ab[(size_t)p.a_off + (size_t)s * p.a_row + h];
        const float beta = 1.f / (1.f + expf(-bv));
        const float decay = expf(a_coeff * cc_softplus(av + dtb));
        if (own) {
            const float vin = cv[cb + (size_t)2 * p.Ktot + (size_t)h * p.VD + v];
            float kvs = 0.f;
            if (s == 0) {
                #pragma unroll
                for (int k = 0; k < KR; k++) {
                    float c_ = st[sb + (size_t)k * p.VD + v];
                    c_ *= decay;
                    kvs += kn[k] * c_;
                    colr[k] = c_;
                }
                #pragma unroll 4
                for (int k = KR; k < KD; k++) {
                    float c_ = st[sb + (size_t)k * p.VD + v];
                    c_ *= decay;
                    kvs += kn[k] * c_;
                    cs[(k - KR) * 32] = c_;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < KR; k++) {
                    colr[k] *= decay;
                    kvs += kn[k] * colr[k];
                }
                #pragma unroll 4
                for (int k = KR; k < KD; k++) {
                    float c_ = cs[(k - KR) * 32];
                    c_ *= decay;
                    kvs += kn[k] * c_;
                    cs[(k - KR) * 32] = c_;
                }
            }
            const float delta = (vin - kvs) * beta;
            const bool do_snap = (s == p.snap_row);
            const bool do_snap_n = SN && (s < p.snap_n);
            const bool is_last = (s == p.S - 1);
            float *dst_sn = nullptr;
            if constexpr (SN) {
                if (do_snap_n)
                    dst_sn = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + (size_t)h * KD * p.VD;
            }
            float o = 0.f;
            #pragma unroll
            for (int k = 0; k < KR; k++) {
                float c_ = colr[k];
                c_ += kn[k] * delta;
                if (!is_last) colr[k] = c_;
                o += qn[k] * c_;
                if (do_snap) snap[nb + (size_t)k * p.VD + v] = c_;
                if (do_snap_n) dst_sn[(size_t)k * p.VD + v] = c_;   /* do_snap_n is false without SN */
                if (is_last) st[sb + (size_t)k * p.VD + v] = c_;
            }
            #pragma unroll 4
            for (int k = KR; k < KD; k++) {
                float c_ = cs[(k - KR) * 32];
                c_ += kn[k] * delta;
                if (!is_last) cs[(k - KR) * 32] = c_;
                o += qn[k] * c_;
                if (do_snap) snap[nb + (size_t)k * p.VD + v] = c_;
                if (do_snap_n) dst_sn[(size_t)k * p.VD + v] = c_;   /* do_snap_n is false without SN */
                if (is_last) st[sb + (size_t)k * p.VD + v] = c_;
            }
            y[(size_t)p.y_off + (size_t)s * p.y_row + (size_t)h * p.VD + v] = o;
        }
        if (s + 1 < p.S) __syncwarp();
    }
    COLI_PDL_LAUNCH_DEPENDENTS();
}
__global__ static void __launch_bounds__(32) cc_dnrec_norm_exact_k(const float *__restrict__ z,
        const float *__restrict__ prm, float *__restrict__ y, CcDnRec p) {
    COLI_PDL_WAIT();
    const int idx = (int)blockIdx.x, lane = threadIdx.x;
    if (idx >= p.S * p.VH) return;
    const int s = idx / p.VH, h = idx - s * p.VH;
    float *yr = y + (size_t)p.y_off + (size_t)s * p.y_row + (size_t)h * p.VD;
    const float *zr = z + (size_t)p.z_off + (size_t)s * p.z_row + (size_t)h * p.VD;
    const float *pw = prm + p.prm_off + 2 * p.VH;
    float ov[4], sq[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = lane + j * 32;
        const float o = c < p.VD ? yr[c] : 0.f;
        ov[j] = o;
        sq[j] = __fmul_rn(o, o);
    }
    float oo = __fadd_rn(__fadd_rn(sq[0], sq[2]), __fadd_rn(sq[1], sq[3]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) oo = __fadd_rn(oo, cc_shfl_down(oo, off));
    oo = cc_shfl(oo, 0);
    const float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
    COLI_PDL_LAUNCH_DEPENDENTS();
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = lane + j * 32;
        if (c < p.VD) {
            const float zv = zr[c];
            const float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            yr[c] = ov[j] * rr * pw[c] * g;
        }
    }
}
template <int KD>
static void cc_dnrec_vsplit_launch(dim3 vg, unsigned ng, cudaStream_t st, const float *a, const float *b,
                                   const float *zz, float *s, const float *pr, float *yy, float *sn, const CcDnRec &p) {
    constexpr int KR = CC_DNREC_SM_KR(KD);
    const size_t sm = (size_t)(KD - KR) * 32 * sizeof(float);
    if (p.snap_n > 0)
        coli_launch(cc_dnrec_vsplit_k<KD, KR, true>, vg, 32, sm, st, a, b, s, pr, yy, sn, p);
    else
        coli_launch(cc_dnrec_vsplit_k<KD, KR, false>, vg, 32, sm, st, a, b, s, pr, yy, sn, p);
    coli_launch(cc_dnrec_norm_exact_k, dim3(ng), 32, 0, st, zz, pr, yy, p);
}
#endif
#define CC_DNREC_ROWS 8   /* rows from which cc_dnrec takes cc_dnrec_rows_k (COLI_CUDA_DNREC_ROWS=0 never) */
/* A prompt chunk's rows (cc_dnrec from CC_DNREC_ROWS rows): cc_dnrec_k's arithmetic, R
 * rows at a time. cc_dnrec_k takes about eighteen barriers a row (the tree sums of the q, k
 * and output norms); here, per block: the q and k norms, beta, decay and v in parallel (a
 * warp a vector), the rows in order with no barrier (each thread's column in registers,
 * its dots over the block's shared q and k), then each row's gated RMSNorm (a warp a row):
 * three barriers a block. The norms' sums run in a warp's order, the state's as before. */
template <int KD, int R>
__global__ static void __launch_bounds__(128) cc_dnrec_rows_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ z, float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    __shared__ float qs[R][KD];
    __shared__ float ks[R][KD];
    __shared__ float vs[R][128];
    __shared__ float os[R][128];
    __shared__ float bs[R], ds[R];
    int h = blockIdx.x, v = threadIdx.x, wp = v >> 5, lane = v & 31;
    bool own = v < p.VD;
    int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);   /* flags 4: a GGUF's value heads, tiled */
    float col[KD];
    int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * p.VD + v] : 0.f;
    float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    for (int s0 = 0; s0 < p.S; s0 += R) {
        int nr = min(R, p.S - s0);
        for (int w = wp; w < 2 * nr; w += 4) {
            int r = w >> 1, isk = w & 1, cb = p.cv_off + (s0 + r) * p.cv_row + isk * p.Ktot + kh * KD;
            float a = 0.f;
            for (int k = lane; k < KD; k += 32) { float x = cv[cb + k]; a += x * x; }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
            float sc = 1.f / sqrtf(a + 1e-6f) * (isk ? 1.f : p.qscale);
            for (int k = lane; k < KD; k += 32) { float x = cv[cb + k] * sc; if (isk) ks[r][k] = x; else qs[r][k] = x; }
        }
        for (int i = v; i < nr * p.VD; i += 128) {
            int r = i / p.VD, c = i - r * p.VD;
            vs[r][c] = cv[p.cv_off + (s0 + r) * p.cv_row + 2 * p.Ktot + h * p.VD + c];
        }
        if (v < nr) {
            int s = s0 + v;
            float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
            bs[v] = 1.f / (1.f + expf(-bv));
            ds[v] = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
        }
        __syncthreads();
        if (own)
            for (int r = 0; r < nr; r++) {
                float decay = ds[r], kvs = 0.f, o = 0.f;
                #pragma unroll
                for (int k = 0; k < KD; k++) { col[k] *= decay; kvs += ks[r][k] * col[k]; }
                float delta = (vs[r][v] - kvs) * bs[r];
                #pragma unroll
                for (int k = 0; k < KD; k++) col[k] += ks[r][k] * delta;
                #pragma unroll
                for (int k = 0; k < KD; k++) o += qs[r][k] * col[k];
                os[r][v] = o;
                if (s0 + r == p.snap_row) {
                    #pragma unroll
                    for (int k = 0; k < KD; k++) snap[nb + k * p.VD + v] = col[k];
                }
            }
        __syncthreads();
        for (int r = wp; r < nr; r += 4) {
            int s = s0 + r;
            float oo = 0.f;
            for (int c = lane; c < p.VD; c += 32) oo += os[r][c] * os[r][c];
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
            float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
            for (int c = lane; c < p.VD; c += 32) {
                float zv = z[p.z_off + s * p.z_row + h * p.VD + c];
                float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
                y[p.y_off + s * p.y_row + h * p.VD + c] = os[r][c] * rr * prm[p.prm_off + 2 * p.VH + c] * g;
            }
        }
        __syncthreads();
    }
    if (v == 0) COLI_PDL_TRIGGER();
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * p.VD + v] = col[k];
    }
}
/* cc_dnrec_split_k's inputs for every row at once, the device full: each row's q and k of every key
 * head l2-normalised (q times qscale) into qk[row][q, k][KH][KD], a warp a vector (cc_dnrec_rows_k's
 * sums), and each (row, head)'s beta and decay into bd[row][VH][2] */
__global__ static void __launch_bounds__(128) cc_dnprep_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ prm, float *__restrict__ qk, float *__restrict__ bd, int KD, int nvb, CcDnRec p) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31;
    if ((int)blockIdx.x < nvb) {
        const int g = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (g >= p.S * 2 * p.KH) return;
        const int s = g / (2 * p.KH), rem = g - s * 2 * p.KH, isk = rem / p.KH, kh = rem - isk * p.KH;
        const int cb = p.cv_off + s * p.cv_row + isk * p.Ktot + kh * KD;
        float a = 0.f;
        for (int k = lane; k < KD; k += 32) { float x = cv[cb + k]; a += x * x; }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
        const float sc = 1.f / sqrtf(a + 1e-6f) * (isk ? 1.f : p.qscale);
        float *o = qk + (size_t)g * KD;
        for (int k = lane; k < KD; k += 32) o[k] = cv[cb + k] * sc;
        return;
    }
    const int i = ((int)blockIdx.x - nvb) * 128 + threadIdx.x;
    if (i >= p.S * p.VH) return;
    const int s = i / p.VH, h = i - s * p.VH;
    const float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    const float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
    bd[2 * i] = 1.f / (1.f + expf(-bv));
    bd[2 * i + 1] = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
}
/* A prompt chunk's rows with the state spread over the device and in registers: cc_dnrec_rows_k gives
 * a value head one block of 128 (a column of the state a thread, every row's KD products in turn
 * against q and k in shared memory, and one block on each of 32 multiprocessors). Here P threads
 * share C columns, each the KD / P products k = P i + part of the C columns: one read of k[i] (or
 * q[i]) serves C products, and the parts join by shuffles that leave every lane the same sum. A block
 * of 128 threads takes 128 / P x C of a head's columns: VH x VD / (128 / P x C) blocks. The rows'
 * q, k, beta and decay come from cc_dnprep_k, R rows at a time, the next R loaded into registers
 * while these R run. The rows' outputs go to y as they are; cc_dnnorm_k takes each head's gated
 * RMSNorm after (it needs the head's every column). */
template <int KD, int R, int P, int C>
__global__ static void __launch_bounds__(128) cc_dnrec_split_k(const float *__restrict__ cv, const float *__restrict__ qk,
        const float *__restrict__ bd, float *__restrict__ st, float *__restrict__ y, float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int KQ = KD / P, CB = 128 / P * C, QF = 2 * R * KD / 4 / 128, VF = R * CB / 4 / 128 > 0 ? R * CB / 4 / 128 : 1;
    static_assert(2 * R * KD % 512 == 0, "q and k: whole float4s a thread");
    __shared__ __align__(16) float qk_s[2][R][2][KD];   /* [buffer][row][q, k][KD] */
    __shared__ __align__(16) float vs[2][R][CB];
    __shared__ float bs[2][R], ds[2][R];
    const int h = blockIdx.x, c0 = blockIdx.y * CB, t = threadIdx.x;
    const int grp = t / P, qt = t % P, v0 = c0 + grp * C;   /* the thread's columns v0 .. v0 + C - 1 and part */
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    const int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    const bool cv_a16 = (((uintptr_t)cv & 15) == 0) && ((p.cv_off | p.cv_row | p.Ktot | p.VD) & 3) == 0;
    float4 rq[QF], rv[VF]; float rb = 0.f, rd = 0.f;
    /* the R rows from s0 into registers (rows past S as zeros) */
    auto fetch = [&](int s0) {
        #pragma unroll
        for (int j = 0; j < QF; j++) {
            const int f = t + 128 * j, r = f / (KD / 2), w = f % (KD / 2), isk = w / (KD / 4), k4 = w % (KD / 4);
            rq[j] = s0 + r < p.S ? reinterpret_cast<const float4 *>(qk + (((size_t)(s0 + r) * 2 + isk) * p.KH + kh) * KD)[k4]
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int j = 0; j < VF; j++) {
            const int f = t + 128 * j, r = f / (CB / 4), c4 = f % (CB / 4);
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            if (f < R * CB / 4 && s0 + r < p.S) {
                const float *src = cv + p.cv_off + (size_t)(s0 + r) * p.cv_row + 2 * p.Ktot + h * p.VD + c0 + 4 * c4;
                if (c0 + 4 * c4 + 3 < p.VD)
                    z = cv_a16 ? *reinterpret_cast<const float4 *>(src) : make_float4(src[0], src[1], src[2], src[3]);
                else { float e[4] = {0.f, 0.f, 0.f, 0.f}; for (int u = 0; u < 4; u++) if (c0 + 4 * c4 + u < p.VD) e[u] = src[u]; z = make_float4(e[0], e[1], e[2], e[3]); }
            }
            rv[j] = z;
        }
        if (t < R && s0 + t < p.S) { rb = bd[2 * ((size_t)(s0 + t) * p.VH + h)]; rd = bd[2 * ((size_t)(s0 + t) * p.VH + h) + 1]; }
    };
    auto store = [&](int b) {
        #pragma unroll
        for (int j = 0; j < QF; j++) {
            const int f = t + 128 * j, r = f / (KD / 2), w = f % (KD / 2), isk = w / (KD / 4), k4 = w % (KD / 4);
            reinterpret_cast<float4 *>(qk_s[b][r][isk])[k4] = rq[j];
        }
        #pragma unroll
        for (int j = 0; j < VF; j++) {
            const int f = t + 128 * j, r = f / (CB / 4), c4 = f % (CB / 4);
            if (f < R * CB / 4) reinterpret_cast<float4 *>(vs[b][r])[c4] = rv[j];
        }
        if (t < R) { bs[b][t] = rb; ds[b][t] = rd; }
    };
    float col[C][KQ];
    #pragma unroll
    for (int c = 0; c < C; c++)
        #pragma unroll
        for (int i = 0; i < KQ; i++) col[c][i] = v0 + c < p.VD ? st[sb + (P * i + qt) * p.VD + v0 + c] : 0.f;
    fetch(0); store(0);
    __syncthreads();
    for (int s0 = 0, b = 0; s0 < p.S; s0 += R, b ^= 1) {
        const int nr = min(R, p.S - s0);
        if (s0 + R < p.S) fetch(s0 + R);   /* in flight while these rows run */
        for (int r = 0; r < nr; r++) {
            const float decay = ds[b][r], beta = bs[b][r];
            const float *qs = qk_s[b][r][0], *ks = qk_s[b][r][1];
            float kv[C], o[C], kreg[KQ];
            #pragma unroll
            for (int c = 0; c < C; c++) kv[c] = 0.f;
            #pragma unroll
            for (int i = 0; i < KQ; i++) {
                const float kk = ks[P * i + qt];
                kreg[i] = kk;
                #pragma unroll
                for (int c = 0; c < C; c++) { col[c][i] *= decay; kv[c] += kk * col[c][i]; }
            }
            #pragma unroll
            for (int c = 0; c < C; c++) {
                #pragma unroll
                for (int m = 1; m < P; m <<= 1) kv[c] += cc_shfl_xor(kv[c], m);
                kv[c] = (vs[b][r][grp * C + c] - kv[c]) * beta;   /* the column's delta */
                o[c] = 0.f;
            }
            #pragma unroll
            for (int i = 0; i < KQ; i++) {
                const float kk = kreg[i], qq = qs[P * i + qt];
                #pragma unroll
                for (int c = 0; c < C; c++) { col[c][i] += kk * kv[c]; o[c] += qq * col[c][i]; }
            }
            #pragma unroll
            for (int c = 0; c < C; c++) {
                #pragma unroll
                for (int m = 1; m < P; m <<= 1) o[c] += cc_shfl_xor(o[c], m);
                if (qt == 0 && v0 + c < p.VD) y[p.y_off + (s0 + r) * p.y_row + h * p.VD + v0 + c] = o[c];
            }
            if (s0 + r == p.snap_row)
                #pragma unroll
                for (int c = 0; c < C; c++)
                    #pragma unroll
                    for (int i = 0; i < KQ; i++) if (v0 + c < p.VD) snap[nb + (P * i + qt) * p.VD + v0 + c] = col[c][i];
        }
        if (s0 + R < p.S) store(b ^ 1);   /* the other buffer: nobody reads it this round */
        __syncthreads();
    }
    if (t == 0) COLI_PDL_TRIGGER();
    #pragma unroll
    for (int c = 0; c < C; c++)
        #pragma unroll
        for (int i = 0; i < KQ; i++) if (v0 + c < p.VD) st[sb + (P * i + qt) * p.VD + v0 + c] = col[c][i];
}
/* one thread per channel, the rows in order, the channel's ring in registers */
__global__ static void cc_dnconv_tiled_k(const float *__restrict__ xin, const float *__restrict__ w, float *__restrict__ ring,
                                   float *__restrict__ o, float *__restrict__ snap, CcDnConv p, int fast = 1) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.CD) return;
    int nh = p.CK - 1;
    int wb = p.w_off + (int)c * p.CK;
    if (fast && p.CK == 4) {
        size_t rb = (size_t)p.ring_off + (size_t)c * 3;
        size_t inb = (size_t)p.in_off + (size_t)c, outb = (size_t)p.out_off + (size_t)c;
        int s0 = (int)blockIdx.y * 64, s1 = gridDim.y > 1 ? min(s0 + 64, p.S) : p.S;
        if (s0 >= p.S) return;
        float h0, h1, h2;
        if (s0 == 0) {
            h0 = ring[rb]; h1 = ring[rb + 1]; h2 = ring[rb + 2];
        } else {
            h0 = __ldg(&xin[inb + (size_t)(s0 - 3) * p.in_row]);
            h1 = __ldg(&xin[inb + (size_t)(s0 - 2) * p.in_row]);
            h2 = __ldg(&xin[inb + (size_t)(s0 - 1) * p.in_row]);
        }
        float w0 = __ldg(&w[wb]), w1 = __ldg(&w[wb + 1]), w2 = __ldg(&w[wb + 2]), w3 = __ldg(&w[wb + 3]);
        int s = s0;
        if (p.order == 0 && p.snap_row < 0) {
            for (; s + 3 < s1; s += 4) {
                float c0 = __ldg(&xin[inb + (size_t)s * p.in_row]);
                float c1 = __ldg(&xin[inb + (size_t)(s + 1) * p.in_row]);
                float c2 = __ldg(&xin[inb + (size_t)(s + 2) * p.in_row]);
                float c3 = __ldg(&xin[inb + (size_t)(s + 3) * p.in_row]);
                // Dev accumulates the first tap into +0, including when the product is -0.
                float a0 = __fmaf_rn(w0, h0, 0.f); a0 = fmaf(w1, h1, a0); a0 = fmaf(w2, h2, a0); a0 = fmaf(w3, c0, a0);
                float a1 = __fmaf_rn(w0, h1, 0.f); a1 = fmaf(w1, h2, a1); a1 = fmaf(w2, c0, a1); a1 = fmaf(w3, c1, a1);
                float a2 = __fmaf_rn(w0, h2, 0.f); a2 = fmaf(w1, c0, a2); a2 = fmaf(w2, c1, a2); a2 = fmaf(w3, c2, a2);
                float a3 = __fmaf_rn(w0, c0, 0.f); a3 = fmaf(w1, c1, a3); a3 = fmaf(w2, c2, a3); a3 = fmaf(w3, c3, a3);
                o[outb + (size_t)s * p.out_row]       = a0 / (1.f + expf(-a0));
                o[outb + (size_t)(s + 1) * p.out_row] = a1 / (1.f + expf(-a1));
                o[outb + (size_t)(s + 2) * p.out_row] = a2 / (1.f + expf(-a2));
                o[outb + (size_t)(s + 3) * p.out_row] = a3 / (1.f + expf(-a3));
                h0 = c1; h1 = c2; h2 = c3;
            }
        }
        for (; s < s1; s++) {
            float cur = __ldg(&xin[inb + (size_t)s * p.in_row]);
            float acc;
            if (p.order == 0) {
                acc = __fmaf_rn(w0, h0, 0.f); acc = fmaf(w1, h1, acc); acc = fmaf(w2, h2, acc); acc = fmaf(w3, cur, acc);
            } else {
                acc = w3 * cur; acc = fmaf(w0, h0, acc); acc = fmaf(w1, h1, acc); acc = fmaf(w2, h2, acc);
            }
            o[outb + (size_t)s * p.out_row] = acc / (1.f + expf(-acc));
            h0 = h1; h1 = h2; h2 = cur;
            if (s == p.snap_row) {
                size_t sb = (size_t)p.snap_off + (size_t)c * 3;
                snap[sb] = h0; snap[sb + 1] = h1; snap[sb + 2] = h2;
            }
        }
        if (blockIdx.y == 0) {
            if (gridDim.y > 1 && p.S >= 3) {
                ring[rb]     = __ldg(&xin[inb + (size_t)(p.S - 3) * p.in_row]);
                ring[rb + 1] = __ldg(&xin[inb + (size_t)(p.S - 2) * p.in_row]);
                ring[rb + 2] = __ldg(&xin[inb + (size_t)(p.S - 1) * p.in_row]);
            } else {
                ring[rb] = h0; ring[rb + 1] = h1; ring[rb + 2] = h2;
            }
        }
        return;
    }
    float hist[8];
    for (int k = 0; k < 8; k++) hist[k] = k < nh ? ring[p.ring_off + c * nh + k] : 0.f;
    float wl = w[wb + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        float cur = xin[p.in_off + s * p.in_row + c];
        float acc;
        if (p.order == 0) {
            acc = 0.f;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
            acc += wl * cur;
        } else {
            acc = wl * cur;
            for (int k = 0; k < 8; k++) if (k < nh) acc += w[wb + k] * hist[k];
        }
        o[p.out_off + s * p.out_row + c] = acc / (1.f + expf(-acc));
        for (int k = 0; k < 7; k++) if (k + 1 < nh) hist[k] = hist[k + 1];
        for (int k = 0; k < 8; k++) if (k == nh - 1) hist[k] = cur;
        if (s == p.snap_row)
            for (int k = 0; k < 8; k++) if (k < nh) snap[p.snap_off + c * nh + k] = hist[k];
    }
    if (threadIdx.x == 0) COLI_PDL_TRIGGER();
    for (int k = 0; k < 8; k++) if (k < nh) ring[p.ring_off + c * nh + k] = hist[k];
}
/* 4 contiguous channels per thread (float4 loads/stores, BS rows/block) when CK == 4, order != 2 */
template <int BS = 32, int ORD = 0, bool HAS_SNAP = false>
__global__ static void __launch_bounds__(128) cc_dnconv_f4_k(const float *__restrict__ xin, const float *__restrict__ w,
                                                             float *__restrict__ ring, float *__restrict__ o, CcDnConv p,
                                                             float *__restrict__ snap = nullptr) {
    COLI_PDL_WAIT();
    int c0 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 4;
    if (c0 + 3 >= p.CD) return;
    int s0 = (int)blockIdx.y * BS, s1 = gridDim.y > 1 ? min(s0 + BS, p.S) : p.S;
    if (s0 >= p.S) return;
    size_t rb0 = (size_t)p.ring_off + (size_t)c0 * 3;
    size_t inb = (size_t)p.in_off + (size_t)c0, outb = (size_t)p.out_off + (size_t)c0;
    float4 h0, h1, h2;
    if (s0 == 0) {
        h0 = make_float4(ring[rb0 + 0], ring[rb0 + 3], ring[rb0 + 6], ring[rb0 + 9]);
        h1 = make_float4(ring[rb0 + 1], ring[rb0 + 4], ring[rb0 + 7], ring[rb0 + 10]);
        h2 = make_float4(ring[rb0 + 2], ring[rb0 + 5], ring[rb0 + 8], ring[rb0 + 11]);
    } else {
        h0 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(s0 - 3) * p.in_row]));
        h1 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(s0 - 2) * p.in_row]));
        h2 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(s0 - 1) * p.in_row]));
    }
    int wb = p.w_off + c0 * 4;
    float4 wc0 = __ldg(reinterpret_cast<const float4 *>(&w[wb + 0]));
    float4 wc1 = __ldg(reinterpret_cast<const float4 *>(&w[wb + 4]));
    float4 wc2 = __ldg(reinterpret_cast<const float4 *>(&w[wb + 8]));
    float4 wc3 = __ldg(reinterpret_cast<const float4 *>(&w[wb + 12]));
    float4 w0 = make_float4(wc0.x, wc1.x, wc2.x, wc3.x);
    float4 w1 = make_float4(wc0.y, wc1.y, wc2.y, wc3.y);
    float4 w2 = make_float4(wc0.z, wc1.z, wc2.z, wc3.z);
    float4 w3 = make_float4(wc0.w, wc1.w, wc2.w, wc3.w);
    for (int s = s0; s < s1; s++) {
        float4 cur = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)s * p.in_row]));
        float ax, ay, az, aw;
        if constexpr (ORD == 0) {
            ax = __fmaf_rn(w0.x, h0.x, 0.f); ax = fmaf(w1.x, h1.x, ax); ax = fmaf(w2.x, h2.x, ax); ax = fmaf(w3.x, cur.x, ax);
            ay = __fmaf_rn(w0.y, h0.y, 0.f); ay = fmaf(w1.y, h1.y, ay); ay = fmaf(w2.y, h2.y, ay); ay = fmaf(w3.y, cur.y, ay);
            az = __fmaf_rn(w0.z, h0.z, 0.f); az = fmaf(w1.z, h1.z, az); az = fmaf(w2.z, h2.z, az); az = fmaf(w3.z, cur.z, az);
            aw = __fmaf_rn(w0.w, h0.w, 0.f); aw = fmaf(w1.w, h1.w, aw); aw = fmaf(w2.w, h2.w, aw); aw = fmaf(w3.w, cur.w, aw);
        } else {
            ax = __fmul_rn(w3.x, cur.x); ax = fmaf(w0.x, h0.x, ax); ax = fmaf(w1.x, h1.x, ax); ax = fmaf(w2.x, h2.x, ax);
            ay = __fmul_rn(w3.y, cur.y); ay = fmaf(w0.y, h0.y, ay); ay = fmaf(w1.y, h1.y, ay); ay = fmaf(w2.y, h2.y, ay);
            az = __fmul_rn(w3.z, cur.z); az = fmaf(w0.z, h0.z, az); az = fmaf(w1.z, h1.z, az); az = fmaf(w2.z, h2.z, az);
            aw = __fmul_rn(w3.w, cur.w); aw = fmaf(w0.w, h0.w, aw); aw = fmaf(w1.w, h1.w, aw); aw = fmaf(w2.w, h2.w, aw);
        }
        *reinterpret_cast<float4 *>(&o[outb + (size_t)s * p.out_row]) = make_float4(
            ax / (1.f + expf(-ax)), ay / (1.f + expf(-ay)), az / (1.f + expf(-az)), aw / (1.f + expf(-aw)));
        h0 = h1; h1 = h2; h2 = cur;
        if constexpr (HAS_SNAP) {
            if (s == p.snap_row) {
                size_t sb0 = (size_t)p.snap_off + (size_t)c0 * 3;
                snap[sb0 + 0] = h0.x; snap[sb0 + 1] = h1.x; snap[sb0 + 2] = h2.x;
                snap[sb0 + 3] = h0.y; snap[sb0 + 4] = h1.y; snap[sb0 + 5] = h2.y;
                snap[sb0 + 6] = h0.z; snap[sb0 + 7] = h1.z; snap[sb0 + 8] = h2.z;
                snap[sb0 + 9] = h0.w; snap[sb0 + 10] = h1.w; snap[sb0 + 11] = h2.w;
            }
        }
    }
    if (blockIdx.y == 0) {
        if (gridDim.y > 1 && p.S >= 3) {
            h0 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(p.S - 3) * p.in_row]));
            h1 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(p.S - 2) * p.in_row]));
            h2 = __ldg(reinterpret_cast<const float4 *>(&xin[inb + (size_t)(p.S - 1) * p.in_row]));
        }
        ring[rb0 + 0] = h0.x; ring[rb0 + 1] = h1.x; ring[rb0 + 2] = h2.x;
        ring[rb0 + 3] = h0.y; ring[rb0 + 4] = h1.y; ring[rb0 + 5] = h2.y;
        ring[rb0 + 6] = h0.z; ring[rb0 + 7] = h1.z; ring[rb0 + 8] = h2.z;
        ring[rb0 + 9] = h0.w; ring[rb0 + 10] = h1.w; ring[rb0 + 11] = h2.w;
    }
}
__device__ __forceinline__ float4 cc_lds128(const float *p) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float4 v;
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(s));
    return v;
#else
    return *reinterpret_cast<const float4 *>(p);
#endif
}
/* one block of 128 per value head, thread v's column of the state in registers */
template <int KD, int FAST = 1, bool SNAP = true>
__global__ static void __launch_bounds__(128) cc_dnrec_prepared_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ z, float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p) {
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    __shared__ float red[128];
    __shared__ float red2[128];
    int h = blockIdx.x, v = threadIdx.x;
    bool own = (FAST && KD == 128) ? true : (v < p.VD);
    int vd = (FAST && KD == 128) ? 128 : p.VD;
    int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);   /* flags 4: a GGUF's value heads, tiled */
    float col[KD];
    int sb = p.st_off + h * KD * vd + v, nb = p.snap_off + h * KD * vd + v;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * vd] : 0.f;
    float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    float nw = own ? prm[p.prm_off + 2 * p.VH + v] : 0.f;
    for (int s = 0; s < p.S; s++) {
        int cb = p.cv_off + s * p.cv_row;
        float qa = 0.f, ka = 0.f;
        for (int k = v; k < KD; k += 128) {
            float qv = cv[cb + kh * KD + k], kv = cv[cb + p.Ktot + kh * KD + k];
            qn[k] = qv; kn[k] = kv;
            qa += qv * qv; ka += kv * kv;
        }
        red[v] = qa; red2[v] = ka;
        __syncthreads();
        if (v < 64) { red[v] += red[v + 64]; red2[v] += red2[v + 64]; }
        __syncthreads();
        if (v < 32) {
            float qv = red[v] + red[v + 32], kv = red2[v] + red2[v + 32];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) { qv += cc_shfl_xor(qv, off); kv += cc_shfl_xor(kv, off); }
            if (v == 0) {
                red[0] = 1.f / sqrtf(qv + 1e-6f) * p.qscale;
                red2[0] = 1.f / sqrtf(kv + 1e-6f);
            }
        }
        __syncthreads();
        float qsc = red[0], ksc = red2[0];
        for (int k = v; k < KD; k += 128) { qn[k] *= qsc; kn[k] *= ksc; }
        __syncthreads();
        float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        float beta = 1.f / (1.f + expf(-bv));
        float decay = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));   /* flags 2: a GGUF's A itself */
        float o = 0.f;
        if (own) {
            float vin = cv[cb + 2 * p.Ktot + h * vd + v];
            float kvs = 0.f;
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] *= decay; kvs += kn[k] * col[k]; }
            float delta = (vin - kvs) * beta;
            #pragma unroll
            for (int k = 0; k < KD; k++) col[k] += kn[k] * delta;
            #pragma unroll
            for (int k = 0; k < KD; k++) o += qn[k] * col[k];
        }
        red[v] = o * o;
        __syncthreads();
        if (v < 64) red[v] += red[v + 64];
        __syncthreads();
        if (v < 32) {
            float ov = red[v] + red[v + 32];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ov += cc_shfl_xor(ov, off);
            if (v == 0) red[0] = 1.f / sqrtf(ov / (float)p.VD + p.eps);
        }
        __syncthreads();
        float r = red[0];
        if (own) {
            float zv = z[p.z_off + s * p.z_row + h * vd + v];
            float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            y[p.y_off + s * p.y_row + h * vd + v] = o * r * nw * g;
            if (SNAP && s == p.snap_row) {
                #pragma unroll
                for (int k = 0; k < KD; k++) snap[nb + k * vd] = col[k];
            }
        }
        __syncthreads();
    }
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * vd] = col[k];
    }
}
/* Prepare normalized queries and keys, beta and decay for the ordered split recurrence. */
__global__ static void __launch_bounds__(256) cc_dnrec_prep_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ prm, float *__restrict__ prep, CcDnRec p) {
    int seg = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5), lane = threadIdx.x & 31;
    int tot_qk = p.S * 2 * p.KH;
    if (seg >= tot_qk) return;
    int kh = seg % p.KH, rem = seg / p.KH, isk = rem & 1, r = rem >> 1;
    int cb = p.cv_off + r * p.cv_row + isk * p.Ktot + kh * 128;
    float x[4], a = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) { float xv = cv[cb + lane + j * 32]; x[j] = xv; a += xv * xv; }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
    float sc = 1.f / sqrtf(a + 1e-6f) * (isk ? 1.f : p.qscale);
    float *out_qk = prep + (size_t)seg * 128;
    #pragma unroll
    for (int j = 0; j < 4; j++) out_qk[lane + j * 32] = x[j] * sc;
    if (isk == 0 && kh == 0) {
        float *bd = prep + (size_t)tot_qk * 128 + (size_t)r * p.VH * 2;
        for (int h = lane; h < p.VH; h += 32) {
            float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
            float bv = ab[p.b_off + r * p.b_row + h], av = ab[p.a_off + r * p.a_row + h];
            float bval = 1.f / (1.f + expf(-bv));
            float dval = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
            *reinterpret_cast<float2 *>(bd + h * 2) = make_float2(bval, dval);
        }
    }
}
template <int FAST = 1>
__global__ static void __launch_bounds__(256) cc_dnrec_norm_k(const float *__restrict__ z, const float *__restrict__ prm,
        float *__restrict__ y, CcDnRec p, int8_t *__restrict__ xq = nullptr, float *__restrict__ xs = nullptr) {
    int wp = (blockIdx.x * 8) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (wp >= p.S * p.VH) return;
    int s = wp / p.VH, h = wp - s * p.VH;
    int yb = p.y_off + s * p.y_row + h * 128, zb = p.z_off + s * p.z_row + h * 128;
    if (FAST) {
        float o[4], oo = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) { float v = y[yb + lane + j * 32]; o[j] = v; oo += v * v; }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
        float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
        const float *pw = prm + p.prm_off + 2 * p.VH;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int c = lane + j * 32;
            float zv = __ldg(&z[zb + c]);
            float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            float val = o[j] * rr * __ldg(&pw[c]) * g;
            if (FAST < 2) y[yb + c] = val;
            o[j] = val;
        }
        if (xq) {
            float amax0 = fmaxf(fabsf(o[0]), fabsf(o[1]));
            float amax1 = fmaxf(fabsf(o[2]), fabsf(o[3]));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                amax0 = fmaxf(amax0, cc_shfl_xor(amax0, m));
                amax1 = fmaxf(amax1, cc_shfl_xor(amax1, m));
            }
            size_t g0 = (size_t)yb >> 6;
            if (lane == 0) {
                xs[g0] = amax0 * (1.f / 127.f);
                xs[g0 + 1] = amax1 * (1.f / 127.f);
            }
            float inv0 = amax0 > 0.f ? __fdividef(127.f, amax0) : 0.f;
            float inv1 = amax1 > 0.f ? __fdividef(127.f, amax1) : 0.f;
            xq[yb + lane] = cc_f_s8(o[0] * inv0);
            xq[yb + lane + 32] = cc_f_s8(o[1] * inv0);
            xq[yb + lane + 64] = cc_f_s8(o[2] * inv1);
            xq[yb + lane + 96] = cc_f_s8(o[3] * inv1);
        }
        return;
    }
    float oo = 0.f;
    for (int c = lane; c < 128; c += 32) { float o = y[yb + c]; oo += o * o; }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
    float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
    for (int c = lane; c < 128; c += 32) {
        float zv = z[zb + c];
        float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
        y[yb + c] = y[yb + c] * rr * prm[p.prm_off + 2 * p.VH + c] * g;
    }
}
/* cc_dnrec_split_k's rows: each (row, head)'s gated RMSNorm in place, a warp each, cc_dnrec_rows_k's sums */
__global__ static void __launch_bounds__(128) cc_dnnorm_k(const float *__restrict__ z, const float *__restrict__ prm,
                                                           float *__restrict__ y, CcDnRec p) {
    COLI_PDL_WAIT();
    const int g = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= p.S * p.VH) return;
    const int s = g / p.VH, h = g - s * p.VH;
    float *yr = y + p.y_off + s * p.y_row + h * p.VD;
    float oo = 0.f;
    for (int c = lane; c < p.VD; c += 32) oo += yr[c] * yr[c];
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
    const float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
    for (int c = lane; c < p.VD; c += 32) {
        float zv = z[p.z_off + s * p.z_row + h * p.VD + c];
        float gt = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
        yr[c] = yr[c] * rr * prm[p.prm_off + 2 * p.VH + c] * gt;
    }
}
__device__ static float cc_sig(float x) { return 1.f / (1.f + expf(-x)); }
/* a score's order as an unsigned key: a larger float, a larger key (equal floats, equal keys but
 * for -0 and +0, and a selection's scores are sums of positive products: never -0) */
__device__ static inline unsigned cc_qsa_key(float v) { unsigned u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
/* x's exclusive prefix over a block of 128 threads in buf (128 ints), *tot their sum */
__device__ static int cc_scan128(int x, int *buf, int *tot) {
    const int tid = threadIdx.x;
    buf[tid] = x;
    __syncthreads();
    for (int o = 1; o < 128; o <<= 1) {
        const int v = tid >= o ? buf[tid - o] : 0;
        __syncthreads();
        buf[tid] += v;
        __syncthreads();
    }
    const int incl = buf[tid];
    *tot = buf[127];
    __syncthreads();
    return incl - x;
}
/* mode 1's scores, cc_qsa's first launch: a thread a block of keys of a row, over a grid of the rows' blocks
 * (x) and the rows (y), the dot over d in the CPU's order. One block of 128 threads a row scored its 1100 blocks
 * of 4400 positions in 197 us (Qwen3.8-Flash-Next on an RTX PRO 4000, a decode step's 1-4 rows: as many SMs) */
static __device__ __forceinline__ void cc_qsa_score_dev(const float *__restrict__ src, const float *__restrict__ pk,
                                                        float *__restrict__ sc, const CcQsa &p) {
    const int s = blockIdx.y, b = blockIdx.x * 128 + threadIdx.x;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    if (take >= blocks || b >= blocks) return;
    const int qb = p.q_off + s * p.q_row;
    float score = 0.f;
    for (int h = 0; h < p.IQ; h++) {
        float a = 0.f;
        for (int d = 0; d < p.ID; d++) a += src[qb + h * p.ID + d] * pk[p.pk_off + b * p.ID + d];
        if (a > 0.f) score += a;
    }
    sc[s * 2 * p.nbmax + b] = score / sqrtf((float)p.ID);
}
__global__ static void __launch_bounds__(128) cc_qsa_score_k(const float *__restrict__ src, const float *__restrict__ pk,
                                                             float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
    cc_qsa_score_dev(src, pk, sc, p);
}
/* cc_qsa_score_k's scores for a prompt chunk's rows in tiles: 64 rows by 64 blocks of keys a block
 * of 256 threads, each thread 4 rows by 4 blocks, the rows' index queries and the blocks' keys staged
 * 32 dims at a time. Each score is cc_qsa_score_k's: a head's dot over d in order from 0, its
 * positive part added head by head, so the same bits and the same selections. cc_qsa_score_k's
 * thread a (row, block) read its block's 128 dims alone, a chunk of 2048 rows 2 ms a layer on an
 * RTX PRO 4000. Grid: x = the rows' most blocks / 64, y = rows / 64. */
#define CC_QST 64
__global__ static void __launch_bounds__(256) cc_qsa_score_t(const float *__restrict__ src, const float *__restrict__ pk,
                                                             float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
    __shared__ float qs[32][CC_QST + 1], ks[32][CC_QST + 1];   /* d by row, d by block */
    const int tid = threadIdx.x, tr = tid >> 4, tb = tid & 15;   /* the thread's rows tr + 16 i, blocks tb + 16 j */
    const int s0 = blockIdx.y * CC_QST, b0 = blockIdx.x * CC_QST;
    float score[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) score[i][j] = 0.f;
    for (int h = 0; h < p.IQ; h++) {
        float a[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = 0.f;
        for (int d0 = 0; d0 < p.ID; d0 += 32) {
            for (int e = tid; e < 32 * CC_QST; e += 256) {
                const int r = e >> 5, d = e & 31, s = s0 + r, b = b0 + r, dd = d0 + d;
                qs[d][r] = s < p.S && dd < p.ID ? src[p.q_off + s * p.q_row + h * p.ID + dd] : 0.f;
                ks[d][r] = dd < p.ID ? pk[p.pk_off + (size_t)b * p.ID + dd] : 0.f;
            }
            __syncthreads();
            const int dn = p.ID - d0 < 32 ? p.ID - d0 : 32;
            for (int d = 0; d < dn; d++) {
                float qv[4], kv[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) { qv[i] = qs[d][tr + 16 * i]; kv[i] = ks[d][tb + 16 * i]; }
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int j = 0; j < 4; j++) a[i][j] += qv[i] * kv[j];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (a[i][j] > 0.f) score[i][j] += a[i][j];
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int s = s0 + tr + 16 * i;
        if (s >= p.S) continue;
        const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
        if (take >= blocks) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int b = b0 + tb + 16 * j;
            if (b < blocks) sc[s * 2 * p.nbmax + b] = score[i][j] / sqrtf((float)p.ID);
        }
    }
}
/* chain_qsa.comp: mode 0 one block of 128 per block key; mode 1 one block per query row (its scores
 * cc_qsa_score_k's) */
static __device__ __forceinline__ void cc_qsa_pool_dev(const float *__restrict__ src, const float *__restrict__ w,
        float *__restrict__ pk, const float *__restrict__ cs, const CcQsa &p, int b, int cb) {
    __shared__ float pool[256];
    __shared__ float red[128];
    int tid = threadIdx.x;
    float ss = 0.f;
    for (int d = tid; d < p.ID; d += 128) {
        float v = 0.f;
        for (int r = 0; r < p.R; r++) v += src[p.src_off + (b * p.R + r) * p.ID + d] / (float)p.R;
        pool[d] = v;
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float rr = 1.f / sqrtf(red[0] / (float)p.ID + p.eps);
    __syncthreads();
    for (int d = tid; d < p.ID; d += 128) pool[d] = pool[d] * rr * (1.f + w[p.w_off + d]);
    __syncthreads();
    for (int d = tid; d < p.ID; d += 128) {
        float v = pool[d];
        if (d < p.half_) {
            float c = cs[cb + 2 * d], sn = cs[cb + 2 * d + 1];
            v = pool[d] * c - pool[d + p.half_] * sn;
        } else if (d < 2 * p.half_) {
            int j = d - p.half_;
            float c = cs[cb + 2 * j], sn = cs[cb + 2 * j + 1];
            v = pool[d] * c + pool[j] * sn;
        }
        pk[p.pk_off + b * p.ID + d] = v;
    }
}
static __device__ __forceinline__ void cc_qsa_sel_dev(float *__restrict__ sc, int *__restrict__ sel, const CcQsa &p) {
    int tid = threadIdx.x;
    int s = blockIdx.x;
    int visible = p.pos_base + s + 1, blocks = visible / p.R;
    int take = min(blocks, p.budget / p.R);
    int lb = p.sel_out + s * p.sel_row;
    if (take >= blocks) {
        if (tid == 0) sel[lb] = -1;
        return;
    }
    int sb = s * 2 * p.nbmax;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_pre;
    __shared__ int s_rem, s_eq, s_out, sbuf[128];
    unsigned pre = 0u, msk = 0u;
    int rem = take;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = tid; i < 256; i += 128) hist[i] = 0u;
        __syncthreads();
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        /* Warp-aggregated histogram atomics: collapses duplicate bins per warp via __match_any_sync. */
        const int lim_b = (blocks + 31) & ~31;
        for (int b = tid; b < lim_b; b += 128) {
            int ok = 0;
            unsigned bin = 0u;
            if (b < blocks) {
                const unsigned k = cc_qsa_key(sc[sb + b]);
                if ((k & msk) == pre) { ok = 1; bin = (k >> sh) & 255u; }
            }
            const unsigned act = __ballot_sync(0xffffffffu, ok);
            if (ok) {
                const unsigned m = __match_any_sync(act, bin);
                if ((tid & 31) == __ffs(m) - 1) atomicAdd(&hist[bin], (unsigned)__popc(m));
            }
        }
#else
        for (int b = tid; b < blocks; b += 128) {
            const unsigned k = cc_qsa_key(sc[sb + b]);
            if ((k & msk) == pre) atomicAdd(&hist[(k >> sh) & 255u], 1u);
        }
#endif
        __syncthreads();
        if (tid == 0) {   /* the byte where the count from the top reaches rem */
            int acc = 0, d = 255;
            for (; d > 0 && acc + (int)hist[d] < rem; d--) acc += (int)hist[d];
            s_pre = pre | ((unsigned)d << sh); s_rem = rem - acc;
        }
        __syncthreads();
        pre = s_pre; rem = s_rem; msk |= 255u << sh;
        __syncthreads();
    }
    if (tid == 0) { s_eq = 0; s_out = 0; }   /* pre: the take-th key; rem: how many of that key to take */
    __syncthreads();
    for (int base = 0; base < blocks; base += 128) {
        const int b = base + tid;
        const unsigned k = b < blocks ? cc_qsa_key(sc[sb + b]) : 0u;
        const int eq = b < blocks && k == pre;
        int te, to;
        const int eb = cc_scan128(eq, sbuf, &te);
        const int tk = b < blocks && (k > pre || (eq && s_eq + eb < rem));
        const int ob = cc_scan128(tk, sbuf, &to);
        const int o0 = s_out;
        if (tk) for (int r = 0; r < p.R; r++) sel[lb + 1 + o0 + ob * p.R + r] = b * p.R + r;
        __syncthreads();
        if (tid == 0) { s_eq += te; s_out += to * p.R; }
        __syncthreads();
    }
    const int n0 = s_out, t0 = blocks * p.R;
    for (int t = t0 + tid; t < visible; t += 128) sel[lb + 1 + n0 + t - t0] = t;
    if (tid == 0) sel[lb] = n0 + visible - t0;
}
__global__ static void __launch_bounds__(128) cc_qsa_k(const float *__restrict__ src, const float *__restrict__ w,
        float *__restrict__ pk, const float *__restrict__ cs, float *__restrict__ sc, int *__restrict__ sel, CcQsa p) {
    COLI_PDL_WAIT();
    if (p.mode == 0) cc_qsa_pool_dev(src, w, pk, cs, p, p.b0 + blockIdx.x, blockIdx.x * 2 * p.half_);
    else cc_qsa_sel_dev(sc, sel, p);
}
__global__ static void __launch_bounds__(128) cc_qsa_score_v4_k(const float *__restrict__ src, const float *__restrict__ pk,
                                                                float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
    const int s = blockIdx.y, bk = blockIdx.x * 16 + (threadIdx.x >> 3), sub = threadIdx.x & 7;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    if (take >= blocks || bk >= blocks) return;
    const int n4 = p.ID >> 2, qb = p.q_off + s * p.q_row;
    const float4 *pk4 = reinterpret_cast<const float4 *>(pk + p.pk_off + (size_t)bk * p.ID);
    float4 kreg[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int d4 = sub + 8 * j;
        kreg[j] = d4 < n4 ? pk4[d4] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float score = 0.f;
    for (int h = 0; h < p.IQ; h++) {
        const float4 *q4 = reinterpret_cast<const float4 *>(src + qb + h * p.ID);
        float a = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int d4 = sub + 8 * j;
            if (d4 < n4) {
                float4 qv = q4[d4];
                a += qv.x * kreg[j].x + qv.y * kreg[j].y + qv.z * kreg[j].z + qv.w * kreg[j].w;
            }
        }
        a += cc_shfl_xor(a, 4);
        a += cc_shfl_xor(a, 2);
        a += cc_shfl_xor(a, 1);
        if (a > 0.f) score += a;
    }
    if (sub == 0) sc[s * 2 * p.nbmax + bk] = score / sqrtf((float)p.ID);
}
/* a row's selection from its scores in three passes of 11, 11 and 10 bits (2048 bins), each bin's walk and the list's
 * offsets by warp ballots and shuffles: the same take-th key and the same list in the blocks' order as cc_qsa_k's mode 1.
 * cc_qsa's choice where the row's scores do not fit cc_qsa_sel_k's shared memory (past 8192 blocks) */
__global__ static void __launch_bounds__(256) cc_qsa_sel_w_k(const float *__restrict__ sc, int *__restrict__ sel, CcQsa p) {
    COLI_PDL_WAIT();
    const int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, s = blockIdx.x;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    const int lb = p.sel_out + s * p.sel_row;
    if (take >= blocks) {
        if (tid == 0) sel[lb] = -1;
        return;
    }
    const int sb = s * 2 * p.nbmax;
    __shared__ unsigned hist[2048], warp_tot[8], s_pre;
    __shared__ int s_rem, s_eq, s_out, ws_eq[8], ws_out[8];
    unsigned pre = 0u, msk = 0u;
    int rem = take;
    const int shifts[3] = {21, 10, 0};
    const int nbins_arr[3] = {2048, 2048, 1024};
    for (int pass = 0; pass < 3; pass++) {
        const int sh = shifts[pass], nbins = nbins_arr[pass], K = nbins >> 8;
        const unsigned bmask = (unsigned)(nbins - 1);
        for (int i = tid; i < nbins; i += 256) hist[i] = 0u;
        __syncthreads();
        for (int b = tid; b < blocks; b += 256) {
            const unsigned k = cc_qsa_key(sc[sb + b]);
            if ((k & msk) == pre) atomicAdd(&hist[(k >> sh) & bmask], 1u);
        }
        __syncthreads();
        unsigned loc = 0u;
        for (int k = 0; k < K; k++) loc += hist[(nbins - 1) - (tid * K + k)];
        unsigned psum = loc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            unsigned v = __shfl_up_sync(0xffffffffu, psum, o);
            if (lane >= o) psum += v;
        }
        if (lane == 31) warp_tot[sg] = psum;
        __syncthreads();
        if (sg == 0 && lane < 8) {
            unsigned wt = warp_tot[lane];
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                unsigned v = __shfl_up_sync(0xffu, wt, o);
                if (lane >= o) wt += v;
            }
            warp_tot[lane] = wt;
        }
        __syncthreads();
        unsigned incl = psum + (sg > 0 ? warp_tot[sg - 1] : 0u), excl = incl - loc;
        if (excl < (unsigned)rem && incl >= (unsigned)rem) {
            int acc = (int)excl;
            for (int k = 0; k < K; k++) {
                int d = (nbins - 1) - (tid * K + k);
                int h = (int)hist[d];
                if (acc + h >= rem) {
                    s_pre = pre | ((unsigned)d << sh);
                    s_rem = rem - acc;
                    break;
                }
                acc += h;
            }
        }
        __syncthreads();
        pre = s_pre; rem = s_rem; msk |= bmask << sh;
        __syncthreads();
    }
    if (tid == 0) { s_eq = 0; s_out = 0; }
    __syncthreads();
    const unsigned lmask = (1u << lane) - 1u;
    for (int base = 0; base < blocks; base += 256) {
        const int b = base + tid;
        const unsigned k = b < blocks ? cc_qsa_key(sc[sb + b]) : 0u;
        const int eq = b < blocks && k == pre;
        unsigned meq = cc_ballot32(eq);
        int peq = __popc(meq & lmask);
        if (lane == 31) ws_eq[sg] = __popc(meq);
        __syncthreads();
        int weq = 0; for (int g = 0; g < sg; g++) weq += ws_eq[g];
        int eb = weq + peq, te = 0;
        for (int g = 0; g < 8; g++) te += ws_eq[g];
        const int tk = b < blocks && (k > pre || (eq && s_eq + eb < rem));
        unsigned mout = cc_ballot32(tk);
        int pout = __popc(mout & lmask);
        if (lane == 31) ws_out[sg] = __popc(mout);
        __syncthreads();
        int wout = 0; for (int g = 0; g < sg; g++) wout += ws_out[g];
        int ob = wout + pout, to = 0;
        for (int g = 0; g < 8; g++) to += ws_out[g];
        if (tk) for (int r = 0; r < p.R; r++) sel[lb + 1 + s_out + ob * p.R + r] = b * p.R + r;
        __syncthreads();
        if (tid == 0) { s_eq += te; s_out += to * p.R; }
        __syncthreads();
    }
    const int n0 = s_out, t0 = blocks * p.R;
    for (int t = t0 + tid; t < visible; t += 256) sel[lb + 1 + n0 + t - t0] = t;
    if (tid == 0) sel[lb] = n0 + visible - t0;
}
/* cc_qsa_score_k for a decode step's or a verify's rows (COLI_CUDA_QSA_FAST): a block of 128 threads takes 32 blocks of
 * keys of a row, staged into shared memory in whole rows (cc_qsa_score_k's thread read its block's ID dims alone, 512
 * bytes apart from its neighbour's: Qwen4's 2657 blocks at 10.6k positions 40 us a layer on an RTX PRO 4000 SFF), and
 * warp w the heads w, w + 4, ..: each (block, head) dot over d in order from 0 as there, then each block's positive
 * parts added head by head in order. The same scores, bit for bit; IQ up to CC_QSA_IQ_MAX */
#define CC_QSA_IQ_MAX 16
__global__ static void __launch_bounds__(128) cc_qsa_score_d(const float *__restrict__ src, const float *__restrict__ pk,
                                                             float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
    extern __shared__ float qsd[];   /* 32 blocks' keys (ID + 1 a row), then the row's IQ queries (ID each) */
    __shared__ float rh[CC_QSA_IQ_MAX][32];
    const int s = blockIdx.y, b0 = blockIdx.x * 32, tid = threadIdx.x;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    if (take >= blocks || b0 >= blocks) return;
    const int ID = p.ID, kr = ID + 1;
    float *ks = qsd, *qv = qsd + 32 * kr;
    for (int e = tid; e < 32 * ID; e += 128) {
        const int r = e / ID, d = e - r * ID, b = b0 + r;
        ks[r * kr + d] = b < blocks ? pk[p.pk_off + (size_t)b * ID + d] : 0.f;
    }
    const int qb = p.q_off + s * p.q_row;
    for (int e = tid; e < p.IQ * ID; e += 128) qv[e] = src[qb + e];
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    for (int h = warp; h < p.IQ; h += 4) {
        float a = 0.f;
        for (int d = 0; d < ID; d++) a += qv[h * ID + d] * ks[lane * kr + d];
        rh[h][lane] = a;
    }
    __syncthreads();
    const int b = b0 + lane;
    if (warp == 0 && b < blocks) {
        float score = 0.f;
        for (int h = 0; h < p.IQ; h++) { const float a = rh[h][lane]; if (a > 0.f) score += a; }
        sc[s * 2 * p.nbmax + b] = score / sqrtf((float)ID);
    }
}
/* x's exclusive prefix over a block of 256 threads (warp shuffles, then the warps' totals), *tot their sum */
__device__ static int cc_scan256(int x, int *wbuf, int *tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int v = x;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += u; }
    if (lane == 31) wbuf[warp] = v;
    __syncthreads();
    int before = 0, all = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) { const int t = wbuf[w]; if (w < warp) before += t; all += t; }
    *tot = all;
    __syncthreads();
    return before + v - x;
}
/* cc_qsa_k's mode 1 (a row's selection from its scores) on 256 threads (COLI_CUDA_QSA_FAST): the same radix select of the
 * take-th key, each byte's bin found by a scan of the histogram from the top (cc_qsa_k's thread 0 walked its 256 bins
 * alone, four times), then the same list in the blocks' order. One block of 128 took 28 us a layer at 10.6k positions */
__global__ static void __launch_bounds__(256) cc_qsa_sel_k(const float *__restrict__ scg, int *__restrict__ sel, CcQsa p, int cap) {
    COLI_PDL_WAIT();
    extern __shared__ float scs[];   /* cap: the row's scores here when they fit (read five times below) */
    __shared__ unsigned hist[256];
    __shared__ int suf[257], wbuf[8];
    __shared__ unsigned s_pre;
    __shared__ int s_rem, s_eq, s_out;
    const int tid = threadIdx.x, s = blockIdx.x;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    const int lb = p.sel_out + s * p.sel_row;
    if (take >= blocks) {
        if (tid == 0) sel[lb] = -1;
        return;
    }
    const float *sc = scg;
    int sb = s * 2 * p.nbmax;
    if (blocks <= cap) {
        for (int b = tid; b < blocks; b += 256) scs[b] = scg[sb + b];
        sc = scs; sb = 0;   /* the barrier below orders it */
    }
    unsigned pre = 0u, msk = 0u;
    int rem = take;
    for (int sh = 24; sh >= 0; sh -= 8) {
        __syncthreads();
        hist[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < blocks; b += 256) {
            const unsigned k = cc_qsa_key(sc[sb + b]);
            if ((k & msk) == pre) atomicAdd(&hist[(k >> sh) & 255u], 1u);
        }
        __syncthreads();
        /* suf[j]: the count of bins j.. 255; the bin d: the highest j >= 1 with suf[j] >= rem, else 0 (cc_qsa_k's walk) */
        int tot;
        const int hv = (int)hist[255 - tid], ex = cc_scan256(hv, wbuf, &tot);
        suf[255 - tid] = ex + hv;
        if (tid == 0) suf[256] = 0;
        __syncthreads();
        const int d = __syncthreads_count(tid >= 1 && suf[tid] >= rem);
        if (tid == 0) { s_pre = pre | ((unsigned)d << sh); s_rem = rem - suf[d + 1]; }
        __syncthreads();
        pre = s_pre; rem = s_rem; msk |= 255u << sh;
        __syncthreads();
    }
    if (tid == 0) { s_eq = 0; s_out = 0; }
    __syncthreads();
    for (int base = 0; base < blocks; base += 256) {
        const int b = base + tid;
        const unsigned k = b < blocks ? cc_qsa_key(sc[sb + b]) : 0u;
        const int eq = b < blocks && k == pre;
        int te, to;
        const int eb = cc_scan256(eq, wbuf, &te);
        const int tk = b < blocks && (k > pre || (eq && s_eq + eb < rem));
        const int ob = cc_scan256(tk, wbuf, &to);
        const int o0 = s_out;
        if (tk) for (int r = 0; r < p.R; r++) sel[lb + 1 + o0 + ob * p.R + r] = b * p.R + r;
        __syncthreads();
        if (tid == 0) { s_eq += te; s_out += to * p.R; }
        __syncthreads();
    }
    const int n0 = s_out, t0 = blocks * p.R;
    for (int t = t0 + tid; t < visible; t += 256) sel[lb + 1 + n0 + t - t0] = t;
    if (tid == 0) sel[lb] = n0 + visible - t0;
}
/* chain_ple.comp: mode 0 one block of 256 per (row, stream); mode 1 one thread per channel */
__device__ static void cc_ple_reduce2(float *r1, float *r2, int tid) {
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) { r1[tid] += r1[tid + off]; r2[tid] += r2[tid + off]; }
        __syncthreads();
    }
}
__global__ static void __launch_bounds__(256) cc_ple_k(const float *__restrict__ keys, float *__restrict__ hyp,
        const float *__restrict__ val, const float *__restrict__ prm, float *__restrict__ gated, float *__restrict__ normv,
        const float *__restrict__ conv, float *__restrict__ ring, CcPle p) {
    COLI_PDL_WAIT();
    __shared__ float r1[256];
    __shared__ float r2[256];
    int W = p.C * p.H, tid = threadIdx.x;
    if (p.mode == 0) {
        int g = blockIdx.x, s = g / p.C, k = g - s * p.C;
        int kb = p.keys_off + s * W + k * p.H, hb = p.hyp_off + s * W + k * p.H, vb = p.val_off + s * p.H;
        int wk = p.prm_off + k * p.H, wq = p.prm_off + W + k * p.H, wc = p.prm_off + 2 * W + k * p.H;
        float a = 0.f, b = 0.f;
        for (int d = tid; d < p.H; d += 256) { float u = keys[kb + d], v = hyp[hb + d]; a += u * u; b += v * v; }
        r1[tid] = a; r2[tid] = b;
        cc_ple_reduce2(r1, r2, tid);
        float rk = 1.f / sqrtf(r1[0] / (float)p.H + p.eps), rq = 1.f / sqrtf(r2[0] / (float)p.H + p.eps);
        __syncthreads();
        float dt = 0.f;
        for (int d = tid; d < p.H; d += 256)
            dt += (keys[kb + d] * rk * (1.f + prm[wk + d])) * (hyp[hb + d] * rq * (1.f + prm[wq + d]));
        r1[tid] = dt; r2[tid] = 0.f;
        cc_ple_reduce2(r1, r2, tid);
        float dot = r1[0] / sqrtf((float)p.H);
        float shaped = (dot > 0.f ? 1.f : dot < 0.f ? -1.f : 0.f) * sqrtf(fmaxf(fabsf(dot), 1e-6f));
        if (dot == 0.f) shaped = sqrtf(1e-6f);   /* copysign(x, +0) is +x */
        float gt = cc_sig(shaped);
        __syncthreads();
        float c3 = 0.f;
        for (int d = tid; d < p.H; d += 256) {
            float u = gt * val[vb + d];
            gated[s * W + k * p.H + d] = u;
            c3 += u * u;
        }
        r1[tid] = c3; r2[tid] = 0.f;
        cc_ple_reduce2(r1, r2, tid);
        float rc = 1.f / sqrtf(r1[0] / (float)p.H + p.eps);
        for (int d = tid; d < p.H; d += 256)
            normv[s * W + k * p.H + d] = gated[s * W + k * p.H + d] * rc * (1.f + prm[wc + d]);
        return;
    }
    long long d = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= W) return;
    int SL = (p.CK - 1) * p.NG;
    float rg[32];
    for (int t = 0; t < 32; t++) rg[t] = t < SL ? ring[p.ring_off + d * SL + t] : 0.f;
    int cw = p.conv_off + (int)d * p.CK;
    float wl = conv[cw + p.CK - 1];
    for (int s = 0; s < p.S; s++) {
        float nv = normv[s * W + d];
        float a = wl * nv;
        for (int t = 0; t < 31; t++)
            if (t < p.CK - 1) a += conv[cw + t] * rg[t * p.NG < 32 ? t * p.NG : 0];
        hyp[p.hyp_off + s * W + d] += gated[s * W + d] + a * cc_sig(a);
        for (int t = 0; t < 31; t++) if (t + 1 < SL) rg[t] = rg[t + 1];
        for (int t = 0; t < 32; t++) if (t == SL - 1) rg[t] = nv;
        if (s == p.snap_row)
            for (int t = 0; t < 32; t++) if (t < SL) ring[p.snap_off + d * SL + t] = rg[t];
    }
    for (int t = 0; t < 32; t++) if (t < SL) ring[p.ring_off + d * SL + t] = rg[t];
}
__global__ static void cc_ew_k(float *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b,
                               const float *__restrict__ c, const float *__restrict__ e, CcEw p) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    if (p.op == 0) {
        y[p.y_off + i] = a[p.a_off + i] + b[p.b_off + i];
    } else if (p.op == 1) {
        int r = (int)(i / p.D), d = (int)(i - (long long)r * p.D);
        float t = (p.flags & 1) ? b[p.b_off + r * p.D + d] : 0.f;
        if (p.flags & 2) {
            float g = (p.flags & 4) ? cc_sig(e[p.e_off + r * p.e_row]) : 1.f;
            t = t + g * c[p.c_off + r * p.D + d];
        }
        y[p.y_off + i] = (p.flags & 8) ? t : a[p.a_off + i] + t;
    } else if (p.op == 2) {
        float g = a[p.a_off + i];
        y[p.y_off + i] = (g / (1.f + expf(-g))) * b[p.b_off + i];
    } else if (p.op == 3) {
        float v = a[p.a_off + i] / p.fc;
        y[p.y_off + i] = v * cc_sig(v);
    } else if (p.op == 4) {
        int r = (int)(i / p.D), d = (int)(i - (long long)r * p.D), W = p.C * p.D;
        float v = 0.f;
        for (int k = 0; k < p.C; k++) {
            int j = r * W + k * p.D + d;
            v += cc_sig(a[p.a_off + j]) * b[p.b_off + j];
        }
        y[p.y_off + i] = v / p.fc;
    } else if (p.op == 5) {
        y[p.y_off + i] = 2.f * cc_sig(a[p.a_off + i] / p.fc);
    } else if (p.op == 6) {
        int W = p.C * p.D;
        int r = (int)(i / W), rem = (int)(i - (long long)r * W), k = rem / p.D, d = rem - k * p.D;
        y[p.y_off + i] += a[p.a_off + r * p.C + k] * b[p.b_off + r * p.D + d];
    } else if (p.op == 7) {
        y[p.y_off + i] = a[p.a_off + i] * p.fc;
    } else if (p.op == 8) {
        y[p.y_off + i] = a[p.a_off + i] + e[p.e_off + (int)(i % p.D)] * b[p.b_off + i];
    } else if (p.op == 9) {
        y[p.y_off + i] = a[p.a_off + i] * cc_sig(b[p.b_off + i]);
    } else if (p.op == 10) {
        int d = (int)(i % p.D);
        y[p.y_off + i] = e[p.e_off + d] * a[p.a_off + i] + c[p.c_off + d] * b[p.b_off + i];
    } else if (p.op == 11) {   /* kv16.h's kv16_round_bits line for line (cc_f16_round) */
        y[p.y_off + i] = cc_f16_round(a[p.a_off + i]);
    } else if (p.op == 12) {   /* LFM3's head gate: one logit a head of D values */
        y[p.y_off + i] = a[p.a_off + i] * cc_sig(b[p.b_off + i / p.D]);
    } else if (p.op == 13) {   /* Inkling-2-Mini's loop gate, ink2_loop_gate's last line: y may be c */
        float h = c[p.c_off + i];
        y[p.y_off + i] = (1.f - tanhf(a[p.a_off + i])) * h + tanhf(b[p.b_off + i]) * e[p.e_off + i];
    } else if (p.op == 15) {   /* Ergo's relu(x)^2 (ergo.c relu2) */
        float v = a[p.a_off + i];
        y[p.y_off + i] = v > 0.f ? v * v : 0.f;
    } else if (p.op == 14) {   /* fused CC_EW_COMBINE + CC_EW_HC_APPLY */
        int W = p.C * p.D;
        int r = (int)(i / W), rem = (int)(i - (long long)r * W), k = rem / p.D, d = rem - k * p.D;
        float t = (p.flags & 1) ? b[p.b_off + r * p.D + d] : 0.f;
        if (p.flags & 2) {
            float g = (p.flags & 4) ? cc_sig(e[p.e_off + r * p.e_row]) : 1.f;
            t = t + g * c[p.c_off + r * p.D + d];
        }
        y[p.y_off + i] += a[p.a_off + r * p.C + k] * t;
    }
}

/* Update the residual y in place, then normalize it, one block per row.
 * OUT_I8 == 0 uses cc_norm_k's sum-of-squares order. The packed paths
 * reduce float4 lanes by warp and write INT8 groups with their scales.
 * Mode 1 also writes the normalized floats to yn. Mode 2 skips that store.
 * y may alias a. */
template <int OUT_I8 = 0>
__global__ static void cc_ew_norm_k(float *y, const float *a, const float *__restrict__ b, const float *__restrict__ c,
                                    float *__restrict__ e, CcEw pe, const float *__restrict__ w,
                                    float *__restrict__ yn, CcNorm p, int8_t *__restrict__ xq = nullptr, float *__restrict__ xs = nullptr) {
    __shared__ float red[OUT_I8 ? 8 : 256];
    int row = blockIdx.x, tid = threadIdx.x, D = p.D;
    if (row >= p.nseg) return;
    float acc = 0.f, rv[8];
    int xb = p.x_off + row * p.x_row, yb = p.y_off + row * p.y_row;
    const int r_row = p.per_row > 1 ? row / p.per_row : row;
    const int k_s = p.per_row > 1 ? row - r_row * p.per_row : 0;
    if (p.per_row > 1) {
        xb = p.x_off + r_row * p.x_row + k_s * p.x_seg;
        yb = p.y_off + r_row * p.y_row + k_s * p.y_seg;
    }
    const int wb = p.w_off + (p.w_mod ? (row % p.w_mod) * D : 0);
    if (OUT_I8) {
        /* D == 2048, per_row == 1, !pre, 16B-aligned: 2 float4s per thread, 1 barrier, half-warp Q8_1 group */
        float4 rv4[2];
        long long base = (long long)row * 2048;
        float g = ((pe.op != CC_EW_ADD) && (pe.flags & 2)) ? ((pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f) : 1.f;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int d0 = k * 1024 + tid * 4;
            long long i0 = base + d0;
            float4 v4;
            if (pe.op == CC_EW_ADD) {
                float4 a4 = *reinterpret_cast<const float4 *>(a + pe.a_off + i0);
                float4 b4 = *reinterpret_cast<const float4 *>(b + pe.b_off + i0);
                v4 = make_float4(a4.x + b4.x, a4.y + b4.y, a4.z + b4.z, a4.w + b4.w);
            } else {
                float4 t4 = (pe.flags & 1) ? *reinterpret_cast<const float4 *>(b + pe.b_off + i0) : make_float4(0.f, 0.f, 0.f, 0.f);
                if (pe.flags & 2) {
                    float4 c4 = *reinterpret_cast<const float4 *>(c + pe.c_off + i0);
                    t4.x += g * c4.x; t4.y += g * c4.y; t4.z += g * c4.z; t4.w += g * c4.w;
                }
                if (pe.flags & 8) v4 = t4;
                else {
                    float4 a4 = *reinterpret_cast<const float4 *>(a + pe.a_off + i0);
                    v4 = make_float4(a4.x + t4.x, a4.y + t4.y, a4.z + t4.z, a4.w + t4.w);
                }
            }
            *reinterpret_cast<float4 *>(y + pe.y_off + i0) = v4;
            rv4[k] = v4;
            acc += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += cc_shfl_xor(acc, off);
        if ((tid & 31) == 0) red[tid >> 5] = acc;
        __syncthreads();
        float sum = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
        float r = ((p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum * (1.f / 2048.f) + p.eps)) * p.post;
        float bias = (p.flags & 1) ? 1.f : 0.f, sg = 0.f;
        const bool fuse_sg = pe.op == CC_EW_ADD && (pe.flags & 4);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int d0 = k * 1024 + tid * 4;
            float4 w4 = (p.flags & 2) ? make_float4(1.f, 1.f, 1.f, 1.f) : *reinterpret_cast<const float4 *>(w + p.w_off + d0);
            float4 o4 = make_float4(rv4[k].x * (w4.x + bias) * r, rv4[k].y * (w4.y + bias) * r,
                                    rv4[k].z * (w4.z + bias) * r, rv4[k].w * (w4.w + bias) * r);
            if (OUT_I8 == 1) *reinterpret_cast<float4 *>(yn + yb + d0) = o4;
            if (fuse_sg) {
                float4 gw = *reinterpret_cast<const float4 *>(w + p.w_off + 2048 + d0);
                sg = fmaf(o4.x, gw.x, fmaf(o4.y, gw.y, fmaf(o4.z, gw.z, fmaf(o4.w, gw.w, sg))));
            }
            float amax = fmaxf(fmaxf(fabsf(o4.x), fabsf(o4.y)), fmaxf(fabsf(o4.z), fabsf(o4.w)));
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, cc_shfl_xor(amax, off));
            float inv_sx = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
            *reinterpret_cast<uint32_t *>(xq + yb + d0) = cc_f4_s8x4(o4, inv_sx);
            if ((tid & 15) == 0) xs[(size_t)(yb + d0) >> 6] = amax * (1.f / 127.f);
        }
        if (fuse_sg) {
            __shared__ float red_sg[8];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sg += cc_shfl_xor(sg, off);
            if ((tid & 31) == 0) red_sg[tid >> 5] = sg;
            __syncthreads();
            if (!tid) e[pe.e_off + row * pe.e_row] = ((red_sg[0] + red_sg[1]) + (red_sg[2] + red_sg[3])) + ((red_sg[4] + red_sg[5]) + (red_sg[6] + red_sg[7]));
        }
        return;
    }
    if (D <= 2048) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = tid + k * 256;
            if (d < D) {
                long long i = (long long)r_row * D + d;
                float v;
                if (pe.op == CC_EW_ADD) v = a[pe.a_off + i] + b[pe.b_off + i];
                else if (pe.op == CC_EW_HC_APPLY) {
                    v = y[xb + d] + a[pe.a_off + (long long)r_row * pe.C + k_s] * b[pe.b_off + i];
                } else if (pe.op == CC_EW_COMBINE_HC_APPLY) {
                    float t = (pe.flags & 1) ? b[pe.b_off + i] : 0.f;
                    if (pe.flags & 2) {
                        float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + r_row * pe.e_row]) : 1.f;
                        t = t + g * c[pe.c_off + i];
                    }
                    v = y[xb + d] + a[pe.a_off + (long long)r_row * pe.C + k_s] * t;
                } else {
                    float t = (pe.flags & 1) ? b[pe.b_off + i] : 0.f;
                    if (pe.flags & 2) {
                        float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + r_row * pe.e_row]) : 1.f;
                        t = t + g * c[pe.c_off + i];
                    }
                    v = (pe.flags & 8) ? t : a[pe.a_off + i] + t;
                }
                y[xb + d] = v;
                rv[k] = v;
                acc += v * v;
            }
        }
        float sum = cc_norm_reduce(red, acc, tid);
        float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int d = tid + k * 256;
            if (d < D) {
                float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d] : w[wb + d]);
                yn[yb + d] = rv[k] * wv * r * p.post;
            }
        }
        if (pe.op == CC_EW_ADD && (pe.flags & 4)) {
            __syncthreads();
            float sg = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int d = tid + k * 256;
                if (d < D) {
                    float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d] : w[wb + d]);
                    sg = fmaf(rv[k] * wv * r * p.post, w[wb + D + d], sg);
                }
            }
            sg = cc_norm_reduce(red, sg, tid);
            if (!tid) e[pe.e_off + row * pe.e_row] = sg;
        }
        return;
    }
    for (int d = tid; d < D; d += 256) {
        long long i = (long long)r_row * D + d;
        float v;
        if (pe.op == CC_EW_ADD) v = a[pe.a_off + i] + b[pe.b_off + i];
        else if (pe.op == CC_EW_HC_APPLY) {
            v = y[xb + d] + a[pe.a_off + (long long)r_row * pe.C + k_s] * b[pe.b_off + i];
        } else if (pe.op == CC_EW_COMBINE_HC_APPLY) {
            float t = (pe.flags & 1) ? b[pe.b_off + i] : 0.f;
            if (pe.flags & 2) {
                float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + r_row * pe.e_row]) : 1.f;
                t = t + g * c[pe.c_off + i];
            }
            v = y[xb + d] + a[pe.a_off + (long long)r_row * pe.C + k_s] * t;
        } else {
            float t = (pe.flags & 1) ? b[pe.b_off + i] : 0.f;
            if (pe.flags & 2) {
                float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + r_row * pe.e_row]) : 1.f;
                t = t + g * c[pe.c_off + i];
            }
            v = (pe.flags & 8) ? t : a[pe.a_off + i] + t;
        }
        y[xb + d] = v;
        acc += v * v;
    }
    float sum = cc_norm_reduce(red, acc, tid);
    float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
    for (int d = tid; d < D; d += 256) {
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + d] : w[wb + d]);
        yn[yb + d] = y[xb + d] * wv * r * p.post;
    }
}

/* chain_route.comp: one block per row, its 8 warps the shader's subgroups (the row's max
 * and sum: each warp's, then theirs in warp order) */
__device__ __forceinline__ float cc_wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, cc_shfl_xor(v, o)); return v; }
__device__ __forceinline__ float cc_wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += cc_shfl_xor(v, o); return v; }
__device__ __forceinline__ int cc_wmin(int v) { for (int o = 16; o > 0; o >>= 1) v = min(v, cc_shfl_xor(v, o)); return v; }
__device__ __forceinline__ uint32_t cc_f32_ord(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;   /* normalize -0.0f to +0.0f so ties break by lower ID */
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ uint32_t cc_wmax_u32(uint32_t v) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, v);
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uint32_t other = cc_shfl_xor(v, o);
        if (other > v) v = other;
    }
    return v;
#endif
}
__device__ __forceinline__ int cc_wmin_i32(int v) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, v);
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, cc_shfl_xor(v, o));
    return v;
#endif
}
/* 1 warp per token row (0 smem, 0 __syncthreads()) for n_group <= 1 && E <= 512:
 * single coalesced load (float4 when 16B-aligned, else __ldg), pre-softmax top-K fast path
 * when kind==0 && has_bias!=1 && norm==1 && norm_eps==0, hardware redux max/min on sm_80+. */
template <int MAX_PER_LANE>
__global__ static void __launch_bounds__(256) cc_route_warp_k(const float *__restrict__ l, const float *__restrict__ bias,
                                                              int *__restrict__ ids, float *__restrict__ w, CcRoute p) {
    COLI_PDL_WAIT();
    const float NEG = -3.402823466e38f;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int s = (int)blockIdx.x * 8 + wp;
    if (s >= p.S) return;
    const size_t lb = (size_t)p.l_off + (size_t)s * p.l_row;
    const float *lr = l + lb;
    const bool use_f4 = (MAX_PER_LANE >= 4) && ((p.E & 3) == 0) && ((((uintptr_t)lr) & 15) == 0);
    const bool do_temp = (p.temp != 1.f);
    auto e_of = [&](int j) -> int {
        if (use_f4) return ((((j >> 2) << 5) + lane) << 2) + (j & 3);
        return lane + 32 * j;
    };
    float lv[MAX_PER_LANE];
    if (use_f4) {
        if constexpr (MAX_PER_LANE >= 4) {
            #pragma unroll
            for (int ch = 0; ch < MAX_PER_LANE / 4; ch++) {
                const int e0 = ((ch * 32 + lane) << 2);
                float4 v4 = make_float4(NEG, NEG, NEG, NEG);
                if (e0 < p.E) v4 = __ldg(reinterpret_cast<const float4 *>(lr + e0));
                lv[ch * 4 + 0] = v4.x; lv[ch * 4 + 1] = v4.y;
                lv[ch * 4 + 2] = v4.z; lv[ch * 4 + 3] = v4.w;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = lane + 32 * j;
            lv[j] = e < p.E ? __ldg(&lr[e]) : NEG;
        }
    }
    if (p.has_bias == 2) {
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) lv[j] += __ldg(&bias[p.b_off + e]);
        }
    }
    if (do_temp) {
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) lv[j] /= p.temp;
        }
    }
    if (p.kind == 0 && p.has_bias != 1 && p.norm == 1 && p.norm_eps == 0.f) {
        bool has_nan = false;
        uint32_t keys[MAX_PER_LANE];
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) {
                if (isnan(lv[j])) { has_nan = true; keys[j] = 0u; }
                else keys[j] = cc_f32_ord(lv[j]);
            } else {
                keys[j] = 0u;
            }
        }
        if (cc_any32(has_nan)) {
            if (lane < p.K) {
                ids[(size_t)p.i_off + (size_t)s * p.i_row + lane] = -1;
                w[(size_t)p.w_off + (size_t)s * p.w_row + lane] = 0.f;
            }
            return;
        }
        int my_id = -1;
        float my_val = 0.f, m0 = 0.f;
        for (int k = 0; k < p.K; k++) {
            uint32_t bv = 0u;
            int be = 0x7fffffff;
            #pragma unroll
            for (int j = 0; j < MAX_PER_LANE; j++) {
                const uint32_t kj = keys[j];
                const int e = e_of(j);
                if (kj > bv || (kj == bv && kj > 0u && e < be)) { bv = kj; be = e; }
            }
            const uint32_t m_ord = cc_wmax_u32(bv);
            if (m_ord == 0u) break;
            const int c = cc_wmin_i32(bv == m_ord ? be : 0x7fffffff);
            if (c == 0x7fffffff) break;
            const int owner = use_f4 ? ((c >> 2) & 31) : (c & 31);
            float local_v = 0.f;
            if (lane == owner) {
                #pragma unroll
                for (int j = 0; j < MAX_PER_LANE; j++) {
                    if (e_of(j) == c) { local_v = lv[j]; keys[j] = 0u; }
                }
            }
            const float win_v = cc_shfl(local_v, owner);
            if (k == 0) m0 = win_v;
            if (lane == k) { my_id = c; my_val = win_v; }
        }
        if (isinf(m0)) {
            if (lane < p.K) {
                ids[(size_t)p.i_off + (size_t)s * p.i_row + lane] = -1;
                w[(size_t)p.w_off + (size_t)s * p.w_row + lane] = 0.f;
            }
            return;
        }
        const float ev = (lane < p.K && my_id >= 0) ? expf(my_val - m0) : 0.f;
        float sum = 0.f;
        for (int k = 0; k < p.K; k++) sum += cc_shfl(ev, k);
        if (lane < p.K) {
            const float x = (sum > 0.f) ? (ev / sum) : ev;
            ids[(size_t)p.i_off + (size_t)s * p.i_row + lane] = my_id;
            w[(size_t)p.w_off + (size_t)s * p.w_row + lane] = x * p.scale;
        }
        return;
    }
    float sc[MAX_PER_LANE];
    if (p.kind == 0) {
        float m = NEG;
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) m = fmaxf(m, lv[j]);
        }
        const float mx = cc_wmax(m);
        float acc = 0.f;
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) { const float v = expf(lv[j] - mx); sc[j] = v; acc += v; }
            else sc[j] = 0.f;
        }
        const float sum = cc_wsum(acc);
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) sc[j] = sc[j] / sum;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const int e = e_of(j);
            if (e < p.E) {
                const float v = lv[j];
                sc[j] = p.kind == 1 ? 1.f / (1.f + expf(-v)) : sqrtf(v > 20.f ? v : logf(1.f + expf(v)));
            } else {
                sc[j] = 0.f;
            }
        }
    }
    uint32_t keys[MAX_PER_LANE];
    #pragma unroll
    for (int j = 0; j < MAX_PER_LANE; j++) {
        const int e = e_of(j);
        if (e < p.E) {
            float pk = sc[j];
            if (p.has_bias == 1) pk += __ldg(&bias[p.b_off + e]);
            keys[j] = (!isnan(pk) && pk > NEG) ? cc_f32_ord(pk) : 0u;
        } else {
            keys[j] = 0u;
        }
    }
    int my_id = -1;
    float my_w = 0.f, wsum = 0.f;
    for (int k = 0; k < p.K; k++) {
        uint32_t bv = 0u;
        int be = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < MAX_PER_LANE; j++) {
            const uint32_t kj = keys[j];
            const int e = e_of(j);
            if (kj > bv || (kj == bv && kj > 0u && e < be)) { bv = kj; be = e; }
        }
        const uint32_t m_ord = cc_wmax_u32(bv);
        if (m_ord == 0u) break;
        const int c = cc_wmin_i32(bv == m_ord ? be : 0x7fffffff);
        if (c == 0x7fffffff) break;
        const int owner = use_f4 ? ((c >> 2) & 31) : (c & 31);
        float local_sc = 0.f;
        if (lane == owner) {
            #pragma unroll
            for (int j = 0; j < MAX_PER_LANE; j++) {
                if (e_of(j) == c) { local_sc = sc[j]; keys[j] = 0u; }
            }
        }
        const float wk = cc_shfl(local_sc, owner);
        wsum += wk;
        if (lane == k) { my_id = c; my_w = wk; }
    }
    if (lane < p.K) {
        const float div = wsum + p.norm_eps;
        const bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.f;
        const float x = norm ? my_w / div : my_w;
        ids[(size_t)p.i_off + (size_t)s * p.i_row + lane] = my_id;
        w[(size_t)p.w_off + (size_t)s * p.w_row + lane] = x * p.scale;
    }
}
__global__ static void __launch_bounds__(256) cc_route_256_k(const float *__restrict__ l, const float *__restrict__ bias,
                                                             int *__restrict__ ids, float *__restrict__ w, CcRoute p) {
    COLI_PDL_WAIT();
    const float NEG = -3.402823466e38f;
    __shared__ float rv[16];
    __shared__ float win_sc;
    __shared__ int keepi[16];
    int s = blockIdx.x;
    if (s >= p.S) return;
    int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    float v0 = l[p.l_off + s * p.l_row + tid];
    if (p.has_bias == 2) v0 += bias[p.b_off + tid];
    float lv = v0 / p.temp;
    float sc;
    if (p.kind == 0) {
        float m = cc_wmax(lv);
        if (lane == 0) rv[sg] = m;
        __syncthreads();
        float mx = NEG;
        #pragma unroll
        for (int g = 0; g < 8; g++) mx = fmaxf(mx, rv[g]);
        float v = expf(lv - mx);
        float acc = cc_wsum(v);
        if (lane == 0) rv[8 + sg] = acc;
        __syncthreads();
        float sum = 0.f;
        #pragma unroll
        for (int g = 0; g < 8; g++) sum += rv[8 + g];
        sc = v / sum;
    } else {
        sc = 1.f / (1.f + expf(-lv));
    }
    float pkv = p.has_bias == 1 ? sc + bias[p.b_off + tid] : sc;
    float pk = isnan(pkv) ? NEG : pkv;
    int my_id = -1;
    float my_w = 0.f, wsum = 0.f;
    for (int k = 0; k < p.K; k++) {
        float wm = cc_wmax(pk);
        int we = cc_wmin(pk == wm && wm > NEG ? tid : 0x7fffffff);
        int h = (k & 1) * 8;
        if (lane == 0) { rv[h + sg] = wm; keepi[h + sg] = we; }
        __syncthreads();
        float b = NEG; int c = -1;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            float u = rv[h + g]; int ie = keepi[h + g];
            if (u > NEG && ie != 0x7fffffff && (u > b || (u == b && ie < c))) { b = u; c = ie; }
        }
        float wk;
        if (p.has_bias == 1) {
            if (c == tid) win_sc = sc;
            __syncthreads();
            wk = c >= 0 ? win_sc : 0.f;
        } else {
            wk = c >= 0 ? b : 0.f;
        }
        wsum += wk;
        if (tid == k) { my_id = c; my_w = wk; }
        if (c == tid) pk = NEG;
    }
    if (tid < p.K) {
        float div = wsum + p.norm_eps;
        bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.f;
        float x = norm ? my_w / div : my_w;
        ids[p.i_off + s * p.i_row + tid] = my_id;
        w[p.w_off + s * p.w_row + tid] = x * p.scale;
    }
}
/* cc_route_256_k's picks with one warp a row: lane l holds the 256 threads' values l, 32 + l, .. 224 + l (g = 0..7, the
 * block's warp g at lane l), so each warp's max and sum are the same butterflies over the same lanes, taken in warp
 * order as the block's shared memory took them, and a pick is the largest value above NEG with the lowest expert on
 * a tie, as there: the same ids and weights, bit for bit, without a barrier (8 picks: 16 of them) */
/* route_dup's form: one block, warp s row s's picks, into ids2 and w2 too; the S rows of nx floats of x into xd (the
 * host's) by every thread of the block, then, every row in, the word v at flag (cc_signal_k's fences). The rows' copy
 * by its row's warp alone (64 loads a lane, a row of 2048) was most of a decode step's 7.6-9.0 us route on an RTX PRO
 * 4000, the device's experts waiting behind it */
__global__ static void __launch_bounds__(256) cc_route_256w_k(const float *__restrict__ l, const float *__restrict__ bias,
                                                             int *__restrict__ ids, float *__restrict__ w, CcRoute p,
                                                             int *__restrict__ ids2 = nullptr, float *__restrict__ w2 = nullptr,
                                                             const float *__restrict__ x = nullptr, float *xd = nullptr, int nx = 0,
                                                             volatile unsigned *flag = nullptr, unsigned v = 0) {
    COLI_PDL_WAIT();
    cr_route_256w(l, bias, ids, w, p, ids2, w2, x, xd, nx, flag, v, (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5));
}
__global__ static void __launch_bounds__(256) cc_route_k(const float *__restrict__ l, const float *__restrict__ bias,
                                                         int *__restrict__ ids, float *__restrict__ w, CcRoute p) {
    COLI_PDL_WAIT();
    const float NEG = -3.402823466e38f;
    __shared__ float sc[1024], pk[1024], rv[256], gv[64], wv[32];
    __shared__ int keepg[64], chosen[32], keepi[256];
    int s = blockIdx.x;
    if (s >= p.S) return;
    int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, nsg = 8;
    int lb = p.l_off + s * p.l_row;
    auto logit = [&](int e) { float v = l[lb + e]; if (p.has_bias == 2) v += bias[p.b_off + e]; return v / p.temp; };
    if (p.kind == 0) {
        float m = NEG;
        for (int e = tid; e < p.E; e += 256) m = fmaxf(m, logit(e));
        m = cc_wmax(m);
        if (lane == 0) rv[sg] = m;
        __syncthreads();
        float mx = NEG;
        for (int g = 0; g < nsg; g++) mx = fmaxf(mx, rv[g]);
        __syncthreads();
        float acc = 0.f;
        for (int e = tid; e < p.E; e += 256) { float v = expf(logit(e) - mx); sc[e] = v; acc += v; }
        acc = cc_wsum(acc);
        if (lane == 0) rv[sg] = acc;
        __syncthreads();
        float sum = 0.f;
        for (int g = 0; g < nsg; g++) sum += rv[g];
        __syncthreads();
        for (int e = tid; e < p.E; e += 256) sc[e] = sc[e] / sum;
    } else {
        for (int e = tid; e < p.E; e += 256) {
            float v = logit(e);
            sc[e] = p.kind == 1 ? 1.f / (1.f + expf(-v)) : sqrtf(v > 20.f ? v : logf(1.f + expf(v)));
        }
    }
    __syncthreads();
    for (int e = tid; e < p.E; e += 256) {
        float v = sc[e];
        if (p.has_bias == 1) v += bias[p.b_off + e];
        pk[e] = isnan(v) ? NEG : v;
    }
    __syncthreads();
    if (p.n_group > 1) {
        int per = p.E / p.n_group;
        if (tid < p.n_group) {
            float b1 = NEG, b2 = NEG;
            for (int e = tid * per; e < tid * per + per; e++) { float v = pk[e]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
            gv[tid] = b1 + b2; keepg[tid] = 0;
        }
        __syncthreads();
        if (tid == 0)
            for (int k = 0; k < p.topk_group; k++) {
                int bg = -1; float bv = NEG;
                for (int g = 0; g < p.n_group; g++) if (keepg[g] == 0 && gv[g] > bv) { bv = gv[g]; bg = g; }
                if (bg < 0) break;
                keepg[bg] = 1;
            }
        __syncthreads();
        for (int e = tid; e < p.E; e += 256) if (keepg[min(max(e / per, 0), p.n_group - 1)] == 0) pk[e] = NEG;
        __syncthreads();
    }
    if (p.n_group < 0) {   /* the picks given (CcRoute.n_group -1): a hash-routed layer's, ints in bias at b_off + s*K */
        if (tid < p.K) {
            const int g = reinterpret_cast<const int *>(bias)[p.b_off + s * p.K + tid];
            chosen[tid] = g >= 0 && g < p.E ? g : -1;
        }
    } else {
    float mine[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { int e = tid + 256 * j; mine[j] = e < p.E ? pk[e] : NEG; }
    for (int k = 0; k < p.K; k++) {
        float bv = NEG; int be = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int e = tid + 256 * j;
            if (mine[j] > bv || (mine[j] == bv && mine[j] > NEG && e < be)) { bv = mine[j]; be = e; }
        }
        float m = cc_wmax(bv);
        int me = cc_wmin(bv == m && m > NEG ? be : 0x7fffffff);
        int h = (k & 1) * 128;
        if (lane == 0) { rv[h + sg] = m; keepi[h + sg] = me; }
        __syncthreads();
        float b = NEG; int c = -1;
        for (int g = 0; g < nsg; g++) {
            float u = rv[h + g]; int ie = keepi[h + g];
            if (u > NEG && ie != 0x7fffffff && (u > b || (u == b && ie < c))) { b = u; c = ie; }
        }
        if (tid == 0) chosen[k] = c;
        #pragma unroll
        for (int j = 0; j < 4; j++) if (c == tid + 256 * j) mine[j] = NEG;
    }
    }
    __syncthreads();
    int b = tid < 32 ? chosen[tid] : -1;
    if (tid < 32) wv[tid] = tid < p.K && b >= 0 ? sc[b] : 0.f;
    __syncthreads();
    float sum = 0.f;
    for (int k = 0; k < p.K; k++) sum += wv[k];
    float div = sum + p.norm_eps;
    bool norm = (p.norm == 1 || (p.norm == 2 && p.K > 1)) && div > 0.f;
    if (tid < p.K) {
        float x = wv[tid];
        if (norm) x = x / div;
        ids[p.i_off + s * p.i_row + tid] = b;
        w[p.w_off + s * p.w_row + tid] = x * p.scale;
    }
}
/* the hybrid steps' flags: the device's word in host memory once the stream gets here
 * (a system-wide fence first: the step's rows the host reads are there before it), and
 * the stream held until the host's word reaches v, for ns nanoseconds of the device's clock at
 * most (CUDA's %globaltimer): past them the device stops waiting, writes v into the word after
 * it and goes on, and the host finds the frame lost (qwen36_cuda_chain.h) rather than the card
 * spinning on a word that never comes (#2696: a card at 100%, the answer stopped, the server up).
 * HIP waits as before. */
__global__ static void cc_signal_k(volatile unsigned *f, unsigned v) { __threadfence_system(); *f = v; __threadfence_system(); }
__global__ static void cc_wait_k(volatile unsigned *f, unsigned v, unsigned long long ns) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (unsigned k = 1; *f < v; k++) {
        if (k & 1023u) continue;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > ns) { f[1] = v; break; }
    }
#else
    (void)ns;
    while (*f < v) { }
#endif
    __threadfence_system();
}
/* cc_wait_k for a step whose host may have no slots (cc_wait_host_if): the step's nk routes
 * looked up in the table; none the host's (an entry without g), hy's first hn floats to zero
 * (the host's rows as its step without slots wrote them) and no wait; else thread 0 waits */
__global__ static void __launch_bounds__(256) cc_wait_if_k(volatile unsigned *f, unsigned v, unsigned long long ns,
        const CcExpert *__restrict__ tab, const int *__restrict__ ids, int nk, int E, float *hy, int hn) {
    __shared__ int host;
    if (threadIdx.x == 0) host = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const int e = ids[j];
        if (e >= 0 && e < E && !tab[e].g) host = 1;
    }
    __syncthreads();
    if (!host) {
        for (int k = threadIdx.x; k < hn; k += blockDim.x) hy[k] = 0.f;
        __threadfence_system();
        return;
    }
    if (threadIdx.x) return;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (unsigned k = 1; *f < v; k++) {
        if (k & 1023u) continue;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > ns) { f[1] = v; break; }
    }
#else
    (void)ns;
    while (*f < v) { }
#endif
    __threadfence_system();
}
/* one block of 256, two passes: the argmax of n logits (lowest index on a tie) into word 0
 * of out and its softmax probability (terms within 20 of the maximum) into word 1; a block a
 * row, the row's n logits and two words past the block before's (cc_pick_rows) */
__global__ static void __launch_bounds__(256) cc_pick_k(const float *__restrict__ lg, void *__restrict__ out, int n) {
    COLI_PDL_WAIT();
    lg += (size_t)blockIdx.x * n; out = (char *)out + (size_t)blockIdx.x * 8;
    __shared__ float rv[8];
    __shared__ int ri[8];
    int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    int be = tid < n ? tid : 0x7fffffff;
    float bv = tid < n ? lg[tid] : -__int_as_float(0x7f800000);
    for (int i = tid + 256; i < n; i += 256) {
        float v = lg[i];
        if (v > bv) { bv = v; be = i; }
    }
    float m = cc_wmax(bv);
    int me = cc_wmin(bv == m ? be : 0x7fffffff);
    if (lane == 0) { rv[sg] = m; ri[sg] = me; }
    __syncthreads();
    float mx = rv[0]; int best = ri[0];
    for (int g = 1; g < 8; g++)
        if (rv[g] > mx || (rv[g] == mx && ri[g] < best)) { mx = rv[g]; best = ri[g]; }
    float z = 0.f;
    for (int i = tid; i < n; i += 256) {
        float d = lg[i] - mx;
        if (d > -20.f) z += expf(d);
    }
    z = cc_wsum(z);
    __syncthreads();
    if (lane == 0) rv[sg] = z;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int g = 0; g < 8; g++) tot += rv[g];
        ((int *)out)[0] = best == 0x7fffffff ? 0 : best;
        ((float *)out)[1] = tot > 0.f ? 1.f / tot : 0.f;
    }
}
__global__ static void __launch_bounds__(256) cc_pick_max_k(const float *__restrict__ lg, float *__restrict__ pmax,
                                                            int *__restrict__ pidx, int n, int P) {
    COLI_PDL_WAIT();
    const int r = (int)blockIdx.y, p = (int)blockIdx.x;
    const float *row = lg + (size_t)r * n;
    const int chunk = (((n + P - 1) / P) + 3) & ~3;
    const int i0 = p * chunk, i1 = i0 + chunk < n ? i0 + chunk : n;
    __shared__ float rv[8];
    __shared__ int ri[8];
    const int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    float bv = -__int_as_float(0x7f800000);
    int be = 0x7fffffff;
    if (i0 < i1) {
        if (((uintptr_t)(row + i0) & 15) == 0) {
            const int v_end = i1 & ~3;
            for (int i = i0 + tid * 4; i + 3 < v_end; i += 256 * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(row + i);
                if (v.x > bv) { bv = v.x; be = i; }
                if (v.y > bv) { bv = v.y; be = i + 1; }
                if (v.z > bv) { bv = v.z; be = i + 2; }
                if (v.w > bv) { bv = v.w; be = i + 3; }
            }
            for (int i = v_end + tid; i < i1; i += 256) {
                const float v = row[i];
                if (v > bv) { bv = v; be = i; }
            }
        } else {
            for (int i = i0 + tid; i < i1; i += 256) {
                const float v = row[i];
                if (v > bv) { bv = v; be = i; }
            }
        }
    }
    const float m = cc_wmax(bv);
    const int me = cc_wmin(bv == m ? be : 0x7fffffff);
    if (lane == 0) { rv[sg] = m; ri[sg] = me; }
    __syncthreads();
    if (tid == 0) {
        float mx = rv[0]; int best = ri[0];
        for (int g = 1; g < 8; g++)
            if (rv[g] > mx || (rv[g] == mx && ri[g] < best)) { mx = rv[g]; best = ri[g]; }
        pmax[(size_t)r * P + p] = mx;
        pidx[(size_t)r * P + p] = best;
    }
}
__global__ static void __launch_bounds__(256) cc_pick_sum_k(const float *__restrict__ lg, const float *__restrict__ pmax,
                                                            const int *__restrict__ pidx, float *__restrict__ psum,
                                                            void *__restrict__ out, int n, int P) {
    COLI_PDL_WAIT();
    const int r = (int)blockIdx.y, p = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    __shared__ float smx, rv[8];
    if (tid < 32) {
        const float v0 = tid < P ? pmax[(size_t)r * P + tid] : -__int_as_float(0x7f800000);
        const int i0_ = tid < P ? pidx[(size_t)r * P + tid] : 0x7fffffff;
        const float v1 = tid + 32 < P ? pmax[(size_t)r * P + tid + 32] : -__int_as_float(0x7f800000);
        const int i1_ = tid + 32 < P ? pidx[(size_t)r * P + tid + 32] : 0x7fffffff;
        float bv = v0; int be = i0_;
        if (v1 > bv || (v1 == bv && i1_ < be)) { bv = v1; be = i1_; }
        const float mx = cc_wmax(bv);
        const int best = cc_wmin(bv == mx ? be : 0x7fffffff);
        if (tid == 0) {
            smx = mx;
            if (p == 0) ((int *)((char *)out + (size_t)r * 8))[0] = best == 0x7fffffff ? 0 : best;
        }
    }
    __syncthreads();
    const float mx = smx;
    const float *row = lg + (size_t)r * n;
    const int chunk = (((n + P - 1) / P) + 3) & ~3;
    const int i0 = p * chunk, i1 = i0 + chunk < n ? i0 + chunk : n;
    float z = 0.f;
    if (i0 < i1) {
        if (((uintptr_t)(row + i0) & 15) == 0) {
            const int v_end = i1 & ~3;
            for (int i = i0 + tid * 4; i + 3 < v_end; i += 256 * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(row + i);
                if (v.x - mx > -20.f) z += expf(v.x - mx);
                if (v.y - mx > -20.f) z += expf(v.y - mx);
                if (v.z - mx > -20.f) z += expf(v.z - mx);
                if (v.w - mx > -20.f) z += expf(v.w - mx);
            }
            for (int i = v_end + tid; i < i1; i += 256) {
                const float d = row[i] - mx;
                if (d > -20.f) z += expf(d);
            }
        } else {
            for (int i = i0 + tid; i < i1; i += 256) {
                const float d = row[i] - mx;
                if (d > -20.f) z += expf(d);
            }
        }
    }
    z = cc_wsum(z);
    if (lane == 0) rv[sg] = z;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int g = 0; g < 8; g++) tot += rv[g];
        psum[(size_t)r * P + p] = tot;
    }
}
__global__ static void __launch_bounds__(64) cc_pick_fin_k(const float *__restrict__ psum, void *__restrict__ out, int P) {
    COLI_PDL_WAIT();
    const int r = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    __shared__ float rv[2];
    float z = cc_wsum(tid < P ? psum[(size_t)r * P + tid] : 0.f);
    if (lane == 0) rv[sg] = z;
    __syncthreads();
    if (tid == 0) {
        const float tot = rv[0] + rv[1];
        ((float *)((char *)out + (size_t)r * 8))[1] = tot > 0.f ? 1.f / tot : 0.f;
    }
}
/* backend_cuda.cu's gx4_idx: every 8 float4s padded by 1 so the 8 warps' 4-way shared loads
 * land in distinct banks. cc_matmul_rows_i8_k has gemv_i8_rows<1, 1>'s layout for a row list
 * ids[0..n), but sums 16 products before adding them: its bits can differ (drafts only). */
__device__ static inline int cc_gx4(int k) { return k + (k >> 3); }
template <int PAD>
__global__ static void __launch_bounds__(256) cc_matmul_rows_i8_k(float *__restrict__ y, const float *__restrict__ x,
        const int8_t *__restrict__ w, const float *__restrict__ sc, const int *__restrict__ ids, int I, int O, int n) {
    COLI_PDL_WAIT();
    extern __shared__ float4 sx[];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, I4 = I >> 2, I16 = I >> 4;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int i = tid; i < I4; i += 256) sx[PAD ? cc_gx4(i) : i] = x4[i];
    __syncthreads();
    int j = (int)blockIdx.x * 8 + warp;
    if (j >= n) return;
    int o = ids[j];
    if (o < 0 || o >= O) { if (lane == 0) y[j] = -__int_as_float(0x7f800000); return; }
    const int4 *wr = reinterpret_cast<const int4 *>(w + (size_t)o * I);
    float acc = 0.f;
    for (int i = lane; i < I16; i += 32) {
        int4 v = wr[i];
        const int8_t *q = reinterpret_cast<const int8_t *>(&v);
        int k = i * 4;
        float4 x0 = sx[PAD ? cc_gx4(k) : k], x1 = sx[PAD ? cc_gx4(k + 1) : k + 1];
        float4 x2 = sx[PAD ? cc_gx4(k + 2) : k + 2], x3 = sx[PAD ? cc_gx4(k + 3) : k + 3];
        acc += (float)q[0] * x0.x + (float)q[1] * x0.y + (float)q[2] * x0.z + (float)q[3] * x0.w
             + (float)q[4] * x1.x + (float)q[5] * x1.y + (float)q[6] * x1.z + (float)q[7] * x1.w
             + (float)q[8] * x2.x + (float)q[9] * x2.y + (float)q[10] * x2.z + (float)q[11] * x2.w
             + (float)q[12] * x3.x + (float)q[13] * x3.y + (float)q[14] * x3.z + (float)q[15] * x3.w;
    }
    acc = cc_wsum(acc);
    if (lane == 0) y[j] = acc * sc[o];
}
__global__ static void __launch_bounds__(256) cc_matmul_rows_k(float *__restrict__ y, const float *__restrict__ x,
        const void *__restrict__ w, const float *__restrict__ sc, const int *__restrict__ ids, int fmt, int I, int O, int n) {
    COLI_PDL_WAIT();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, j = (int)blockIdx.x * 8 + warp;
    if (j >= n) return;
    int o = ids[j];
    if (o < 0 || o >= O) { if (lane == 0) y[j] = -__int_as_float(0x7f800000); return; }
    float acc = 0.f;
    if (fmt == 1) {
        const int8_t *wr = (const int8_t *)w + (size_t)o * I;
        for (int i = lane; i < I; i += 32) acc += x[i] * (float)wr[i];
        acc = cc_wsum(acc);
        if (lane == 0) y[j] = acc * sc[o];
    } else {
        const float *wr = (const float *)w + (size_t)o * I;
        for (int i = lane; i < I; i += 32) acc += x[i] * wr[i];
        acc = cc_wsum(acc);
        if (lane == 0) y[j] = acc;
    }
}

/* ---- contexts ------------------------------------------------------------------- */
static int cc_select_qwen36_profile(int enable);
static int cc_init(int device) {
    CcCtx *c = ctx_of(device);
    if (c && c->up) {
        g_cur = (int)(c - g_cc);
        if (c->device_profile) (void)cc_select_qwen36_profile(0);
        return !c->lost;
    }
    if (!c) {
        if (g_ncc >= COLI_CUDA_MAX_DEVICES) return 0;
        c = &g_cc[g_ncc];
        std::memset(c, 0, sizeof *c);
        c->device = device;
    }
    if (cudaSetDevice(device) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (!cc_ok(nullptr, cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking), "stream")) return 0;
    if (!cc_ok(nullptr, cudaEventCreateWithFlags(&c->ev, cudaEventDisableTiming), "event")) { cudaStreamDestroy(c->stream); return 0; }
    c->ev_ok = 1; c->up = 1; c->lost = 0; c->in_frame = 0; c->ev_pending = 0;
    /* D6c & D6e: allocate once outside any capture */
    if (cudaMalloc(&c->pick_tmp, 16384) == cudaSuccess) c->pick_tmp_bytes = 16384;
    else { c->pick_tmp = nullptr; c->pick_tmp_bytes = 0; (void)cudaGetLastError(); }
    if (!c->side_made) {   /* cc_side_begin's stream and events (it makes them itself where these failed) */
        cudaStream_t s = nullptr;
        cudaEvent_t f = nullptr, j = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&j, cudaEventDisableTiming) == cudaSuccess) {
            c->side_st = s; c->side_f = f; c->side_j = j; c->side_made = 1; c->side_on = c->side_pend = 0;
        } else {
            if (j) cudaEventDestroy(j);
            if (f) cudaEventDestroy(f);
            if (s) cudaStreamDestroy(s);
            (void)cudaGetLastError();
        }
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)   /* the flash attention's tensor cores (CUDA only) */
    if (cudaDeviceGetAttribute(&c->major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&c->minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        c->major = c->minor = 0; (void)cudaGetLastError();
    }
    if (cudaDeviceGetAttribute(&c->sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        c->sm_count = 0; (void)cudaGetLastError();
    }
#else
    c->major = c->minor = 0; c->sm_count = 0;
#endif
    if (c == &g_cc[g_ncc]) g_ncc++;
    g_cur = (int)(c - g_cc);
    return 1;
}
static int cc_probe_qwen36_profile_(void) {
    CcCtx *c = cur();
    if (!c || !c->up || c->lost) return Q36_GPU_NONE;
    int profile = Q36_GPU_NONE;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, c->device) == cudaSuccess)
        profile = q36_cuda_device_profile(c->major, c->minor, prop.name, prop.totalGlobalMem);
    else (void)cudaGetLastError();
#endif
    return profile;
}
static int cc_select_qwen36_profile(int enable) {
    if (!enable) {
        CcCtx *c = cur();
        if (c && c->up && c->device_profile) {
            /* Recovery can have marked the chain lost before disabling the device profile. */
            if (!c->lost) (void)live();
            (void)coli_cuda_enable_qwen36(c->device, 0);
            c->device_profile = Q36_GPU_NONE;
            c->kernel_mask = 0;
            c->qx_warmed = 0;
        }
        return Q36_GPU_NONE;
    }
    CcCtx *c = live();
    if (!c) return Q36_GPU_NONE;
    int profile = cc_probe_qwen36_profile_();
    if (c->device_profile != profile)
        c->device_profile = coli_cuda_enable_qwen36(c->device, profile != Q36_GPU_NONE)
            ? profile : Q36_GPU_NONE;
    if (c->device_profile) {
        c->kernel_mask = q36_default_features(c->device_profile);
        coli_cuda_set_qwen36_mask(c->device, c->kernel_mask);
    }
    return c->device_profile;
}
static void cc_set_kernel_mask_(unsigned mask) {
    CcCtx *c = live();
    if (!c || !c->device_profile || c->kernel_mask == mask) return;
    const bool change_l2 = ((c->kernel_mask ^ mask) & Q36_PROMPT_CACHE) != 0;
    c->kernel_mask = mask;
    coli_cuda_set_qwen36_mask(c->device, mask);
    const char *gran = getenv("COLI_CUDA_L2_GRAN");
    if (change_l2 && !(gran && *gran))
        coli_cuda_set_l2_fetch(c->device, (mask & Q36_PROMPT_CACHE) != 0);
}
static int cc_copy_stream(CcCtx *c);
static int cc_ready(void) { CcCtx *c = cur(); return c && c->up && !c->lost; }
static int cc_lost_(void) { CcCtx *c = cur(); return !c || !c->up || c->lost; }
static void cc_shutdown(void) {
    for (int i = 0; i < g_ncc; i++) {
        CcCtx *c = &g_cc[i];
        if (!c->up) continue;
        if (cudaSetDevice(c->device) == cudaSuccess) {
            if (!c->lost) {
                g_cur = i;   /* a pending norm uses its device's readback dependencies */
                cc_flush_norm(c);
                cudaStreamSynchronize(c->stream);
            }
            if (c->ev_ok) cudaEventDestroy(c->ev);
            if (c->mark_made) { cudaEventDestroy(c->mark_ev[0]); cudaEventDestroy(c->mark_ev[1]); c->mark_made = 0; }
            if (c->side_made) {
                if (c->side_on) c->stream = c->side_main;
                if (!c->lost) cudaStreamSynchronize(c->side_st);
                cudaEventDestroy(c->side_f); cudaEventDestroy(c->side_j); cudaStreamDestroy(c->side_st);
                c->side_made = c->side_on = c->side_pend = 0;
            }
            cudaStreamDestroy(c->stream);
            if (c->cs_ok) {
                if (!c->lost) cudaStreamSynchronize(c->cs);
                for (int s = 0; s < 2; s++) { cudaEventDestroy(c->ev_fetched[s]); cudaEventDestroy(c->ev_free[s]); }
                if (c->ev_down) {
                    cudaEventDestroy(c->ev_down);
                    cudaEventDestroy(c->ev_down_done);
                }
                cudaStreamDestroy(c->cs);
            }
            if (c->up_made) { for (int i = 0; i < CC_UP_MARKS; i++) cudaEventDestroy(c->up_ev[i]); cudaEventDestroy(c->up_after); }
            c->up_made = 0; c->up_seq = 0;
            if (c->adec) cudaFree(c->adec);
            if (c->dn_scr) cudaFree(c->dn_scr);
            if (c->pick_scr) cudaFree(c->pick_scr);
            if (c->sdec) cudaFree(c->sdec);
            if (c->pick_tmp) cudaFree(c->pick_tmp);
            if (c->dn_tmp) cudaFree(c->dn_tmp);
            if (c->rr_count) cudaFree(c->rr_count);
            cc_adec_reap(c);
        }
        if (c->device_profile) (void)coli_cuda_enable_qwen36(c->device, 0);
        c->pend_norm = 0; c->device_profile = c->qx_warmed = 0;
        c->adec = nullptr; c->adec_bytes = 0;
        c->dn_scr = nullptr; c->dn_scr_bytes = 0;
        c->pick_scr = nullptr; c->pick_scr_bytes = 0;
        c->sdec = nullptr; c->sdec_bytes = 0;
        c->pick_tmp = nullptr; c->pick_tmp_bytes = 0;
        c->adec = nullptr; c->adec_bytes = 0; c->adec_gen = 0;
        c->dn_tmp = nullptr; c->dn_tmp_bytes = 0; c->dn_tmp_gen = 0;
        c->rr_count = nullptr;
        (void)cudaGetLastError();
        c->ev_down = c->ev_down_done = nullptr;
        c->down_seq = c->down_joined = 0;
        c->up = 0; c->ev_ok = 0; c->cs_ok = 0;
    }
    g_ncc = 0; g_cur = -1;
}
static int cc_device(int d) {
    int was = g_cur >= 0 ? g_cc[g_cur].device : -1;
    CcCtx *c = ctx_of(d);
    if (c) g_cur = (int)(c - g_cc);
    return was;
}
static int cc_device_now(void) { return g_cur >= 0 ? g_cc[g_cur].device : -1; }

/* ---- buffers ---------------------------------------------------------------------- */
static CcBuf *cc_buf(size_t bytes, int kind) {
    CcCtx *c = live();
    if (!c || kind < 0 || kind > 2) return nullptr;
    if (!bytes) bytes = 4;
    CcBuf *b = (CcBuf *)std::calloc(1, sizeof *b);
    if (!b) return nullptr;
    b->kind = kind; b->dev = c->device; b->bytes = bytes;
    if (kind == CC_DEV) {
        /* zeroed on the chain's stream: a cudaMemset runs on the legacy default stream, which
         * a non-blocking stream does not wait for, and landed after a first write now and then */
        if (cudaMalloc((void **)&b->d, bytes) != cudaSuccess || cudaMemsetAsync(b->d, 0, bytes, c->stream) != cudaSuccess) {
            (void)cudaGetLastError();
            if (b->d) cudaFree(b->d);
            std::free(b);
            return nullptr;
        }
        g_st.dev_bytes += bytes;
        if (cc_uses_feature(c, Q36_ACTIVATION_CACHE) && !c->qx_warmed && bytes >= (32u << 20)) {
            c->qx_warmed = 1;
            int8_t *xq = nullptr;
            float *xs = nullptr;
            (void)coli_cuda_qx_prepare(c->device, (const float *)b->d, 4096, 2048, &xq, &xs);
            (void)coli_cuda_qx_prepare(c->device, (const float *)b->d, 4096, 4096, &xq, &xs);
            coli_cuda_qx_invalidate(c->device, nullptr, 0);
        }
    } else {
        unsigned flags = cudaHostAllocMapped | (kind == CC_UP ? cudaHostAllocWriteCombined : 0u);
        void *dp = nullptr;
        if (cudaHostAlloc(&b->h, bytes, flags) != cudaSuccess || cudaHostGetDevicePointer(&dp, b->h, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            if (b->h) cudaFreeHost(b->h);
            std::free(b);
            return nullptr;
        }
        b->d = (float *)dp;
        std::memset(b->h, 0, bytes);
    }
    return b;
}
struct CcBdCacheEntry { const CcBuf *b; const float *x; int S, I; unsigned long long wgen; cudaStream_t st; };
static thread_local CcBdCacheEntry t_cc_bd_cache[2] = {};
static thread_local int t_cc_bd_lru = 0;
static inline void cc_bd_cache_clear(void) {
    t_cc_bd_cache[0] = {}; t_cc_bd_cache[1] = {}; t_cc_bd_lru = 0;
}
static inline int cc_bd_cache_hit(const CcBuf *b, const float *xp, int S, int I, cudaStream_t st) {
    if (!b || b->kind != CC_DEV || !xp) return 0;
    for (int k = 0; k < 2; k++) {
        if (t_cc_bd_cache[k].b == b && t_cc_bd_cache[k].x == xp && t_cc_bd_cache[k].S == S &&
            t_cc_bd_cache[k].I == I && t_cc_bd_cache[k].st == st && t_cc_bd_cache[k].wgen == b->wgen) {
            t_cc_bd_lru = 1 - k;
            return 1;
        }
    }
    return 0;
}
static inline void cc_bd_cache_put(const CcBuf *b, const float *xp, int S, int I, cudaStream_t st) {
    if (!b || b->kind != CC_DEV || !xp) return;
    int slot = -1;
    for (int k = 0; k < 2; k++) if (t_cc_bd_cache[k].x == xp && t_cc_bd_cache[k].st == st) { slot = k; break; }
    if (slot < 0) slot = !t_cc_bd_cache[0].b ? 0 : !t_cc_bd_cache[1].b ? 1 : t_cc_bd_lru;
    t_cc_bd_cache[slot] = {b, xp, S, I, b->wgen, st};
    t_cc_bd_lru = 1 - slot;
}
static inline void cc_bd_cache_kill_buf(const CcBuf *b) {
    if (!b) return;
    for (int k = 0; k < 2; k++) if (t_cc_bd_cache[k].b == b) t_cc_bd_cache[k] = {};
}
static void cc_free(CcBuf *b) {
    if (!b) return;
    cc_bd_cache_kill_buf(b);
    CcCtx *c = ctx_of(b->dev);
    if (c && c->up && cudaSetDevice(c->device) == cudaSuccess) {
        if (c->device_profile && !c->lost && c->pend_norm) {
            int saved = g_cur;
            g_cur = (int)(c - g_cc);
            cc_flush_norm(c);
            g_cur = saved;
        }
        coli_cuda_qx_invalidate(b->dev, nullptr, 0);
        if (!c->lost) cudaStreamSynchronize(c->stream);   /* the frames that may read it */
        if (!c->lost && c->cs_ok) cudaStreamSynchronize(c->cs);   /* and the copies that may write it */
        if (b->view) {}   /* the caller's memory: nothing to free */
        else if (b->kind == CC_DEV) { cudaFree(b->d); g_st.dev_bytes -= b->bytes; }
        else cudaFreeHost(b->h);
    }
    (void)cudaGetLastError();
    std::free(b);
}
/* a device buffer over memory the caller owns on the chain's device (a carved part of the expert tier's arena): zeroed
 * on the chain's stream, never freed by cc_free */
static CcBuf *cc_buf_view(void *dev, size_t bytes) {
    CcCtx *c = live();
    if (!c || !dev || !bytes || ((uintptr_t)dev & 255)) return nullptr;
    CcBuf *b = (CcBuf *)std::calloc(1, sizeof *b);
    if (!b) return nullptr;
    b->kind = CC_DEV; b->dev = c->device; b->bytes = bytes; b->d = (float *)dev; b->view = 1;
    if (cudaMemsetAsync(b->d, 0, bytes, c->stream) != cudaSuccess) { (void)cudaGetLastError(); std::free(b); return nullptr; }
    return b;
}
static int cc_reserve(CcBuf **b, size_t bytes, int kind) {
    if (*b && (*b)->bytes >= bytes && (*b)->kind == kind) return 1;
    CcBuf *n = cc_buf(bytes, kind);
    if (!n) return 0;
    cc_free(*b);
    *b = n;
    return 1;
}
static void *cc_ptr(const CcBuf *b) { return b ? b->h : nullptr; }
static size_t cc_bytes(const CcBuf *b) { return b ? b->bytes : 0; }

/* ---- frames ----------------------------------------------------------------------- */
static int cc_begin(void) {
    CcCtx *c = live();
    if (!c) return 0;
    coli_cuda_qx_invalidate(c->device, nullptr, 0);
    cc_bd_cache_clear();
    c->in_frame = 1;
    g_st.frames++;
    return 1;
}
static int cc_side_join(void);
static int cc_submit(int wait) {
    CcCtx *c = live();
    if (!c) return 0;
    if (!cc_side_join()) return 0;   /* a frame ends with its side branch in */
    c->in_frame = 0;
    if (!cc_ok(c, cudaEventRecord(c->ev, c->stream), "frame event")) return 0;
    c->ev_pending = 1;
    if (!wait) return 1;
    double t0 = cc_now_ms();
    int ok = cc_ok(c, cudaEventSynchronize(c->ev), "frame wait");
    g_st.waits++; g_st.wait_ms += cc_now_ms() - t0;
    c->ev_pending = 0;
    if (ok) cc_adec_reap(c);
    return ok;
}
/* mark k after the frames submitted so far (wait 0), or the host's wait for its last record (wait 1): a caller keeps one
 * frame in flight, submitting frame n + 1 before it waits for frame n's mark */
static int cc_mark(int k, int wait) {
    CcCtx *c = live();
    if (!c || (unsigned)k > 1) return 0;
    if (!c->mark_made) {
        if (cudaEventCreateWithFlags(&c->mark_ev[0], cudaEventDisableTiming) != cudaSuccess) return cc_ok(c, cudaErrorMemoryAllocation, "mark event");
        if (cudaEventCreateWithFlags(&c->mark_ev[1], cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaEventDestroy(c->mark_ev[0]);
            return cc_ok(c, cudaErrorMemoryAllocation, "mark event");
        }
        c->mark_made = 1;
    }
    if (!wait) return cc_ok(c, cudaEventRecord(c->mark_ev[k], c->stream), "mark");
    double t0 = cc_now_ms();
    int ok = cc_ok(c, cudaEventSynchronize(c->mark_ev[k]), "mark wait");
    g_st.waits++; g_st.wait_ms += cc_now_ms() - t0;
    return ok;
}
/* ---- a side branch: ops that read what the frames' stream wrote before side_begin and write buffers nothing on it
 * touches until side_join, run beside its ops (a decode step's shared expert beside its router and routed experts).
 * The same kernels: the same bits. side_begin 0: not taken (the ops stay on the frames' stream). */
static int cc_side_join(void);
static int cc_side_begin(void) {
    CcCtx *c = live();
    if (!c || c->side_on || c->side_pend) return 0;
    if (!c->side_made) {
        if (cudaStreamCreateWithFlags(&c->side_st, cudaStreamNonBlocking) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        if (cudaEventCreateWithFlags(&c->side_f, cudaEventDisableTiming) != cudaSuccess) { (void)cudaGetLastError(); cudaStreamDestroy(c->side_st); return 0; }
        if (cudaEventCreateWithFlags(&c->side_j, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError(); cudaEventDestroy(c->side_f); cudaStreamDestroy(c->side_st); return 0;
        }
        c->side_made = 1;
    }
    cc_flush_norm(c);   /* a deferred norm goes on the frames' stream, before the fork */
    if (!cc_ok(c, cudaEventRecord(c->side_f, c->stream), "side fork") || !cc_ok(c, cudaStreamWaitEvent(c->side_st, c->side_f, 0), "side wait")) return 0;
    c->side_main = c->stream; c->stream = c->side_st; c->side_on = 1;
    return 1;
}
static int cc_side_end(void) {
    CcCtx *c = cur();
    if (!c || !c->side_on) return 1;
    cc_flush_norm(c);
    const int ok = cc_ok(c, cudaEventRecord(c->side_j, c->side_st), "side end");
    c->stream = c->side_main; c->side_on = 0; c->side_pend = ok;
    return ok;
}
static int cc_side_join(void) {
    CcCtx *c = cur();
    if (!c) return 0;
    if (c->side_on && !cc_side_end()) return 0;
    if (!c->side_pend) return 1;
    c->side_pend = 0;
    return cc_ok(c, cudaStreamWaitEvent(c->stream, c->side_j, 0), "side join");
}
static int cc_finish(void) {
    CcCtx *c = live();
    if (!c) return 0;
    if (!cc_side_join()) return 0;
    double t0 = cc_now_ms();
    int ok = cc_ok(c, cudaStreamSynchronize(c->stream), "finish");
    if (ok && c->cs_ok) ok = cc_ok(c, cudaStreamSynchronize(c->cs), "finish copies");
    g_st.waits++; g_st.wait_ms += cc_now_ms() - t0;
    c->ev_pending = 0;
    if (ok) cc_adec_reap(c);
    return ok;
}

/* ---- transfers ------------------------------------------------------------------ */
/* A copy of up to CC_COPY_K_MAX bytes by a kernel, mapped host memory on either side or none:
 * cudaMemcpyAsync takes a copy engine, and a frame's small copies waited there behind the
 * megabytes of the experts the chain promotes (cc_host_up) on another stream (Qwen3.8 on an RTX
 * PRO 4000: a draft's first kernel up to 12.5 ms late). The same floats; COLI_CUDA_COPY_K=0 keeps
 * the engine. Regions of a copy the same way (cc_regions_k), up to CC_REG_K a launch. */
#define CC_COPY_K_MAX ((size_t)1 << 20)
__global__ static void cc_copy_k(float *__restrict__ d, const float *__restrict__ s, long long n) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, st = (long long)gridDim.x * blockDim.x;
    if ((((uintptr_t)d | (uintptr_t)s) & 15) == 0) {
        long long n4 = n / 4;
        for (long long k = i; k < n4; k += st) reinterpret_cast<float4 *>(d)[k] = reinterpret_cast<const float4 *>(s)[k];
        for (long long k = n4 * 4 + i; k < n; k += st) d[k] = s[k];
    } else
        for (long long k = i; k < n; k += st) d[k] = s[k];
}
#define CC_REG_K 128
typedef struct { unsigned n, d[CC_REG_K], s[CC_REG_K], len[CC_REG_K]; } CcRegK;   /* offsets and counts in floats */
__global__ static void cc_regions_k(float *__restrict__ d, const float *__restrict__ s, CcRegK r) {
    COLI_PDL_WAIT();
    const unsigned i = blockIdx.x;
    if (i >= r.n) return;
    for (unsigned j = threadIdx.x; j < r.len[i]; j += blockDim.x) d[r.d[i] + j] = s[r.s[i] + j];
}
static int cc_copy_k_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_COPY_K"); on = !(e && *e == '0'); }
    return on;
}
static int cc_readback_events(CcCtx *c) {
    if (c->ev_down) return 1;
    cudaEvent_t start, done;
    cudaError_t err = cudaEventCreateWithFlags(&start, cudaEventDisableTiming);
    if (err != cudaSuccess) return cc_ok(c, err, "copy down start event");
    err = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        (void)cudaEventDestroy(start);
        return cc_ok(c, err, "copy down completion event");
    }
    c->ev_down = start;
    c->ev_down_done = done;
    return 1;
}
static int cc_async_down_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ASYNC_DOWN"); on = !(e && *e == '0'); }
    return on;
}
static int cc_copy(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !dst || !src) return 0;
    if (!n) return 1;
    if ((doff + n) * 4 > dst->bytes || (soff + n) * 4 > src->bytes) return 0;
    /* mapped host memory is addressed by its device pointer on both sides */
    g_st.ops++;
    if (dst->kind != CC_DEV) g_st.bytes_down += n * 4;
    if (src->kind != CC_DEV) g_st.bytes_up += n * 4;
    const bool ordered_copies = cc_uses_feature(c, Q36_ASYNC_COPIES);
    dst->wgen++;
    coli_cuda_qx_invalidate(c->device, dst->d + doff, n);
    if (c->device_profile) {
        if (ordered_copies && dst->kind == CC_DOWN && src->kind == CC_DEV && n >= 262144 && cc_async_down_on()) {
            if (!cc_copy_stream(c) || !cc_readback_events(c) ||
                !cc_ok(c, cudaEventRecord(c->ev_down, c->stream), "copy down event") ||
                !cc_ok(c, cudaStreamWaitEvent(c->cs, c->ev_down, 0), "copy down wait") ||
                !cc_ok(c, cudaMemcpyAsync(dst->d + doff, src->d + soff, n * 4, cudaMemcpyDefault, c->cs), "copy down") ||
                !cc_ok(c, cudaEventRecord(c->ev_down_done, c->cs), "copy down completion")) return 0;
            src->down_seq = dst->down_seq = ++c->down_seq;
            return 1;
        }
    }
    cc_down_access(dst);
    (void)fp(src);
    if (c->lost) return 0;
    if (!ordered_copies && n * 4 <= CC_COPY_K_MAX && cc_copy_k_on()) {
        size_t blocks = (n / 4 + 255) / 256;
        if (blocks < 1) blocks = 1;
        if (blocks > 256) blocks = 256;
        coli_launch(cc_copy_k, dim3((unsigned)blocks), 256, 0, c->stream, dst->d + doff, src->d + soff, (long long)n);
        return launched(c, "copy (kernel)");
    }
    return cc_ok(c, cudaMemcpyAsync(dst->d + doff, src->d + soff, n * 4, cudaMemcpyDefault, c->stream), "copy");
}
static int cc_zero(CcBuf *dst, size_t off, size_t n) {
    CcCtx *c = live();
    if (!c || !dst) return 0;
    if (!n) return 1;
    if ((off + n) * 4 > dst->bytes) return 0;
    g_st.ops++;
    dst->wgen++;
    coli_cuda_qx_invalidate(c->device, dst->d + off, n);
    return cc_ok(c, cudaMemsetAsync(dst->d + off, 0, n * 4, c->stream), "zero");
}
/* Regions on a grid (vk_chain.c's cp2_grid): region i = (q, h) = (i / per, i % per) copies len
 * floats from src[s0 + q*sq + h*sh ..] to dst[d0 + q*dq + h*dh ..]. A step's K and V rows into
 * the head-major cache are such a grid, a region per row and head: unlike vkCmdCopyBuffer, the
 * fallback below issues a cudaMemcpyAsync per region (41366 calls and 521 ms of host time on a
 * 1024-token prompt, 40 calls a decode token on Qwen3.6-35B), so any grid of two or more regions
 * takes one kernel launch. */
struct CcGrid { long long d0, s0, dh, sh, dq, sq; int len, per, n; };
__global__ static void cc_copy_grid_k(float *__restrict__ d, const float *__restrict__ s, CcGrid g) {
    COLI_PDL_WAIT();
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)g.n * g.len) return;
    long long i = gid / g.len, j = gid - i * g.len, q = i / g.per, h = i - q * g.per;
    d[g.d0 + q * g.dq + h * g.dh + j] = s[g.s0 + q * g.sq + h * g.sh + j];
}
static int cc_grid_of(const CcRegion *r, int n, CcGrid *g) {
    if (n < 2 || !r[0].n || r[0].n > 0x7fffffff) return 0;
    long long L = (long long)r[0].n, d0 = (long long)r[0].dst, s0 = (long long)r[0].src;
    long long dh = (long long)r[1].dst - d0, sh = (long long)r[1].src - s0;
    int per = 1;
    while (per < n && (long long)r[per].dst - (long long)r[per - 1].dst == dh && (long long)r[per].src - (long long)r[per - 1].src == sh) per++;
    if (n % per) return 0;
    long long Q = n / per, dq = Q > 1 ? (long long)r[per].dst - d0 : 0, sq = Q > 1 ? (long long)r[per].src - s0 : 0;
    for (int i = 0; i < n; i++) {
        long long q = i / per, h = i % per;
        if ((long long)r[i].n != L || (long long)r[i].dst != d0 + q * dq + h * dh || (long long)r[i].src != s0 + q * sq + h * sh) return 0;
    }
    *g = CcGrid{d0, s0, dh, sh, dq, sq, (int)L, per, n};
    return 1;
}
/* How many of the regions from r[0] make one grid, in whole rows of it. A list that is not one
 * grid is often a few: the rows a step writes into a ring break where the ring wraps (on Flint
 * each sliding layer's prompt step wrote 2 x 1538 regions a cudaMemcpyAsync each, 862400 calls
 * and about 15 s of host time in a 16K prompt on an RTX PRO 4000), and each side is a grid. */
static int cc_grid_run(const CcRegion *r, int n) {
    if (n < 2) return n;
    long long L = (long long)r[0].n, d0 = (long long)r[0].dst, s0 = (long long)r[0].src;
    long long dh = (long long)r[1].dst - d0, sh = (long long)r[1].src - s0;
    int per = 1;
    while (per < n && (long long)r[per].n == L && (long long)r[per].dst - (long long)r[per - 1].dst == dh &&
           (long long)r[per].src - (long long)r[per - 1].src == sh) per++;
    if (per == n) return n;
    long long dq = (long long)r[per].dst - d0, sq = (long long)r[per].src - s0;
    int Q = 1;
    for (; (Q + 1) * per <= n; Q++) {
        int ok = 1;
        for (int h = 0; h < per && ok; h++) {
            const CcRegion *x = &r[Q * per + h];
            ok = (long long)x->n == L && (long long)x->dst == d0 + Q * dq + h * dh && (long long)x->src == s0 + Q * sq + h * sh;
        }
        if (!ok) break;
    }
    return Q * per;
}
static int cc_copy_regions(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    CcCtx *c = live();
    if (!c || !dst || !src || (n > 0 && !r)) return 0;
    for (int i = 0; i < n; i++)
        if ((r[i].dst + r[i].n) * 4 > dst->bytes || (r[i].src + r[i].n) * 4 > src->bytes) return 0;
    if (n > 0) { dst->wgen++; coli_cuda_qx_invalidate(c->device, dst->d, dst->bytes / sizeof(float)); }
    if (n == 1) return cc_copy(dst, r[0].dst, src, r[0].src, r[0].n);
    int small = !cc_uses_feature(c, Q36_ASYNC_COPIES) && n > 0 && cc_copy_k_on();
    for (int i = 0; i < n && small; i++) small = r[i].n * 4 <= CC_COPY_K_MAX && r[i].dst + r[i].n < (1ull << 32) && r[i].src + r[i].n < (1ull << 32);
    if (small && !(n >= 2 && dst != src && cc_grid_run(r, n) == n)) {   /* scattered regions: a block each, by kernel */
        for (int i = 0; i < n; i += CC_REG_K) {
            CcRegK k; k.n = (unsigned)(n - i < CC_REG_K ? n - i : CC_REG_K);
            for (unsigned j = 0; j < k.n; j++) { k.d[j] = (unsigned)r[i + j].dst; k.s[j] = (unsigned)r[i + j].src; k.len[j] = (unsigned)r[i + j].n; }
            coli_launch(cc_regions_k, dim3(k.n), 128, 0, c->stream, dst->d, src->d, k);
            if (!launched(c, "copy regions (kernel)")) return 0;
        }
        g_st.ops++;
        return 1;
    }
    CcGrid g;
    const int grids = dst != src && dst->d && src->d;
    for (int i = 0; i < n; ) {
        int k = grids ? cc_grid_run(r + i, n - i) : 1;
        if (k >= 2 && cc_grid_of(r + i, k, &g)) {   /* one kernel for each grid */
            long long tot = (long long)g.n * g.len;
            coli_launch(cc_copy_grid_k, grid1((size_t)tot, 256), 256, 0, c->stream, dst->d, src->d, g);
            if (!launched(c, "copy regions (grid)")) return 0;
            i += k;
            continue;
        }
        if (r[i].n && !cc_ok(c, cudaMemcpyAsync(dst->d + r[i].dst, src->d + r[i].src, r[i].n * 4, cudaMemcpyDefault, c->stream),
                             "copy regions"))
            return 0;
        i++;
    }
    g_st.ops++;
    return 1;
}
/* A DEV buffer takes the bytes through the stream (a pageable source is staged before
 * the call returns, so the caller may reuse it). A host-mapped buffer is written in
 * place: the caller orders that against the frames that read it, as with cc_ptr. */
static int cc_write(CcBuf *dst, size_t off, const void *src, size_t bytes) {
    CcCtx *c = live();
    if (!c || !dst || !src) return 0;
    if (!bytes) return 1;
    if (off * 4 + bytes > dst->bytes) return 0;
    dst->wgen++;
    coli_cuda_qx_invalidate(c->device, dst->d + off, (bytes + 3) / 4);
    g_st.bytes_up += bytes; g_st.ops++;
    if (dst->kind != CC_DEV) { std::memcpy((char *)dst->h + off * 4, src, bytes); return 1; }
    return cc_ok(c, cudaMemcpyAsync(dst->d + off, src, bytes, cudaMemcpyHostToDevice, c->stream), "write");
}
/* cc_write_rep's copies on the device: row r's first len floats into its places 1..reps-1 */
__global__ static void cc_rep_k(float *__restrict__ d, long long rows, long long pitch, long long len, int reps) {
    COLI_PDL_WAIT();
    const long long per = (long long)(reps - 1) * len, gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * per) return;
    const long long r = gid / per, k = gid - r * per, p = 1 + k / len, j = k - (p - 1) * len;
    d[r * pitch + p * len + j] = d[r * pitch + j];
}
/* `rows` rows of the host's src into a DEV buffer, each row's first len floats reps times over: the first through the
 * copy engine (one 2D copy), the others on the device. The same values as cc_write of the rows whole when the host's
 * row holds its first len floats reps times (a prompt's hyper-connection streams start as the embedding in each) */
static int cc_write_rep(CcBuf *dst, size_t off, size_t pitch, const float *src, size_t src_pitch, size_t len, int rows, int reps) {
    CcCtx *c = live();
    if (!c || !dst || !src || rows < 0 || reps < 1 || len < 1 || pitch < len * (size_t)reps || src_pitch < len) return 0;
    if (dst->kind != CC_DEV) return -1;
    if (!rows) return 1;
    if ((off + (size_t)(rows - 1) * pitch + len * (size_t)reps) * 4 > dst->bytes) return 0;
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, dst->d + off, (size_t)rows * pitch);
    g_st.bytes_up += (size_t)rows * len * 4; g_st.ops++;
    if (!cc_ok(c, cudaMemcpy2DAsync(dst->d + off, pitch * 4, src, src_pitch * 4, len * 4, (size_t)rows, cudaMemcpyHostToDevice, c->stream),
               "write rows"))
        return 0;
    if (reps == 1) return 1;
    const long long tot = (long long)rows * (long long)(reps - 1) * (long long)len;
    coli_launch(cc_rep_k, grid1((size_t)tot, 256), 256, 0, c->stream, dst->d + off, (long long)rows, (long long)pitch, (long long)len, reps);
    return launched(c, "write rows (copies)");
}
static int cc_read(CcBuf *src, size_t off, void *dst, size_t bytes) {
    CcCtx *c = live();
    if (!c || !src || !dst) return 0;
    if (!bytes) return 1;
    if (off * 4 + bytes > src->bytes) return 0;
    if (!cc_finish()) return 0;
    g_st.bytes_down += bytes;
    if (src->kind != CC_DEV) { std::memcpy(dst, (const char *)src->h + off * 4, bytes); return 1; }
    return cc_ok(c, cudaMemcpy(dst, src->d + off, bytes, cudaMemcpyDeviceToHost), "read");
}

/* ---- ops --------------------------------------------------------------------------- */
static int cc_matmul(ColiCudaTensor *t, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !x || !y || S < 1) return 0;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device) return 0;
    const size_t x_floats = x->bytes / sizeof(float), y_floats = y->bytes / sizeof(float);
    if (xo > x_floats || (size_t)S * I > x_floats - xo ||
        yo > y_floats || (size_t)S * O > y_floats - yo) return 0;
    cc_down_access(y);
    (void)fp(x);
    if (c->lost) return 0;
    g_st.matmuls++; g_st.ops++;
    if (c->device_profile && fmt < 100) {
        int ok;
        if (c->device_profile == Q36_GPU_PRO4000 || c->device_profile == Q36_GPU_PRO6000) {
            ok = coli_cuda_qwen36_gemm_async(t, y->d + yo, x->d + xo, S, (void *)c->stream);
        } else {
            const uint64_t seq = c->in_frame && x->kind == CC_DEV && x != y ? t_cc_seq : 0;
            ok = coli_cuda_qwen36_gemm_seq_async(t, y->d + yo, x->d + xo, S, (void *)c->stream, seq);
        }
        y->wgen++;
        cc_bd_cache_kill_buf(y);
        if (!ok) { c->lost = 1; return 0; }
        return 1;
    }
    /* the input of the last matmul, with no call to the chain between (q, k and v; gate and up): its
     * quantization stays (norm_half's output too: its f16 copy is the GEMM's) */
    auto &last = g_mm_last;
    const float *xp = x->d + xo;
    const int hit = ((fmt >= 100) ? cc_bd_cache_hit(x, xp, S, I, c->stream) : 0) ||
                    (last.x == xp && last.S == S && last.I == I && last.st == c->stream && last.seq + 1 == t_cc_seq);
    coli_cuda_bd_x_same(hit ? 1 : 2);
    const int ok = coli_cuda_tensor_gemm_async(t, y->d + yo, xp, S, (void *)c->stream);
    coli_cuda_bd_x_same(0);
    last = {xp, S, I, t_cc_seq, c->stream};
    y->wgen++;
    cc_bd_cache_kill_buf(y);
    if (!ok) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; cc_bd_cache_clear(); last.x = nullptr; return 0; }   /* in a capture: graph_end says broke */
    if (fmt >= 100 && x != y) cc_bd_cache_put(x, xp, S, I, c->stream);
    return 1;
}
/* cc_norm's warp form with y's f16 copy written beside it into the scratch the backend's next f16 GEMM of y reads
 * (coli_cuda_hcm_x_publish): y's S rows of I floats whole from y's start, the next chain call a matmul of them. The same
 * y, and the copy hcm_half_k would have made: the same bits, a pass over y fewer. -1 not taken (cc_norm then) */
extern "C" void *coli_cuda_hcm_x_publish(void *stream, const float *x, int S, int I);
extern "C" int coli_cuda_norm_q_async(const float *x, const float *w, float *y, const CcNorm *p, void *stream);
/* cc_norm (cc_norm_k's bits) with y's quantization for the GEMV after it in the same launch (a decode step's
 * hyper-connection read: the down and inject multi launch reads it, no bdx_quant_k); -1 not taken (cc_norm then) */
/* norm_rope: cc_norm then cc_rope of y (pr's segments the norm's, x of the rope y), then with f16 ew's CC_EW_F16 of each
 * segment's values, one launch with the same bits; -1 not taken (the caller's calls) */
static int cc_norm_rope(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p, CcBuf *cs, const CcRope *pr, int f16) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !x || !y || !p || !pr || !cs || c->device_profile) return -1;
    static int on = -1;   /* COLI_CUDA_NORM_ROPE=0: the norm, the rope and the rounding apart */
    if (on < 0) { const char *e = getenv("COLI_CUDA_NORM_ROPE"); on = !(e && *e == '0'); }
    if (!on || p->nseg < 1 || p->D < 1 || p->D > 8 * 256 || p->per_row < 1 || (!(p->flags & CC_NORM_NOW) && !w) ||
        pr->nseg != p->nseg || pr->per_row != p->per_row || pr->x_off != p->y_off || pr->x_row != p->y_row ||
        pr->x_seg != p->y_seg || pr->half_ < 0 || 2 * pr->half_ > p->D) return -1;
    if ((size_t)(p->y_off + (size_t)(p->nseg / p->per_row - 1) * p->y_row + (size_t)(p->per_row - 1) * p->y_seg + p->D) * 4 > y->bytes)
        return -1;
    if (f16) coli_launch(cc_norm_rope_k<true>, grid1((size_t)p->nseg, 1), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p, fp(cs), *pr);
    else coli_launch(cc_norm_rope_k<false>, grid1((size_t)p->nseg, 1), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p, fp(cs), *pr);
    return launched(c, "norm and rope");
}
extern "C" int coli_cuda_apply_norm_q_async(float *hy, const float *a, const float *b, const float *cb, const float *e, const CcEw *pe,
                                            const float *w, float *y, const CcNorm *p, void *stream);
/* apply_norm_q: cc_ew(y, a, b, cb, e, pe) (CC_EW_HC_APPLY, CC_EW_COMBINE_HC_APPLY) then norm_q of y's streams into yn, one
 * launch with the same bits (a decode step's apply and the norm after it: the hyper-connection sites) */
static int cc_apply_norm_q(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !y || !a || !yn || !p || !pe || c->device_profile || p->nseg < 1 || p->nseg >= 64 || p->D > 8 * 256) return -1;
    static int on = -1;   /* COLI_CUDA_APPLY_NORM=0 (or COLI_CUDA_NORM_Q=0): the apply, then the norm */
    if (on < 0) {
        const char *e1 = getenv("COLI_CUDA_APPLY_NORM"), *e2 = getenv("COLI_CUDA_NORM_Q");
        on = !(e1 && *e1 == '0') && !(e2 && *e2 == '0');
    }
    if (!on || p->per_row < 1 || p->nseg % p->per_row || (size_t)(p->nseg / p->per_row) * p->y_row * 4 > yn->bytes ||
        (size_t)pe->y_off * 4 + (size_t)pe->n * 4 > y->bytes) return -1;
    float *yy = fpw(yn);
    if (!coli_cuda_apply_norm_q_async(fpw(y), fp(a), fp(b), fp(cb), fp(e), pe, fp(w), yy, p, (void *)c->stream)) {
        (void)cudaGetLastError();
        return -1;
    }
    if (!launched(c, "apply, norm and quantization")) return 0;
    g_mm_last = {yy, p->nseg / p->per_row, p->y_row, t_cc_seq, c->stream};   /* the next multi launch of yn reads its codes */
    return 1;
}
static int cc_norm_q(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !x || !y || !p || c->device_profile || p->nseg < 1 || p->nseg >= 64 || p->D > 8 * 256) return -1;
    static int on = -1;   /* COLI_CUDA_NORM_Q=0: the norm, then the GEMV's own quantization */
    if (on < 0) { const char *e = getenv("COLI_CUDA_NORM_Q"); on = !(e && *e == '0'); }
    if (!on || p->per_row < 1 || p->nseg % p->per_row || (size_t)(p->nseg / p->per_row) * p->y_row * 4 > y->bytes) return -1;
    float *yy = fpw(y);
    if (!coli_cuda_norm_q_async(fp(x), fp(w), yy, p, (void *)c->stream)) { (void)cudaGetLastError(); return -1; }
    if (!launched(c, "norm and quantization")) return 0;
    g_mm_last = {yy, p->nseg / p->per_row, p->y_row, t_cc_seq, c->stream};   /* the next multi launch of y reads its codes */
    return 1;
}
static int cc_norm_half(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !x || !y || !w || !p || p->nseg < 64 || p->D < 1 || p->D > 8 * 256 || p->per_row < 1 || c->device_profile || p->eps < 0.f) return -1;
    static int wk = -1;
    if (wk < 0) { const char *e = getenv("COLI_CUDA_NORM_WARP"); wk = !(e && *e == '0'); }
    static int on = -1;   /* COLI_CUDA_NORM_HALF=0: the norm, then the GEMM's own f16 copy */
    if (on < 0) { const char *e = getenv("COLI_CUDA_NORM_HALF"); on = !(e && *e == '0'); }
    if (!wk || !on || p->nseg % p->per_row || p->y_off || p->y_seg != p->D || p->y_row != p->per_row * p->D) return -1;
    const int S = p->nseg / p->per_row, I = p->y_row;
    if ((size_t)S * I * 4 > y->bytes || I % 4) return -1;
    float *yy = fpw(y);
    __half *yh = (__half *)coli_cuda_hcm_x_publish((void *)c->stream, yy, S, I);
    if (!yh) return -1;
    coli_launch(cc_norm_wk, grid1((size_t)p->nseg, 8), 256, 0, c->stream, fp(x), fp(w), yy, *p, yh);
    if (!launched(c, "norm and f16 copy")) return 0;
    g_mm_last = {yy, S, I, t_cc_seq, c->stream};   /* the next matmul of y: its f16 copy is here */
    return 1;
}
static int cc_addnorm(CcBuf *x, CcBuf *t, CcBuf *w, CcBuf *y, const CcAddNorm *p) {
    CcCtx *c = live();
    if (!c || !x || !t || !w || !y || !p || p->rows < 1 || p->D < 1) return 0;
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ADDNORM"); on = !(e && *e == '0'); }
    if (!on || p->D > 256 * 32) return -1;
    if ((size_t)(p->x_off + (size_t)p->rows * p->D) * 4 > x->bytes || (size_t)(p->t_off + (size_t)p->rows * p->D) * 4 > t->bytes ||
        (size_t)(p->y_off + (size_t)p->rows * p->D) * 4 > y->bytes) return 0;
    const int nv = (p->D + 255) / 256;
    const bool pre = (p->flags & 1) != 0;
    #define CC_AN_E(NV_, PRE_) do { \
        if (p->D == (NV_) * 256) coli_launch(cc_addnorm_k<NV_, PRE_, true>,  dim3((unsigned)p->rows), 256, 0, c->stream, fpw(x), fp(t), fp(w), fpw(y), *p); \
        else                     coli_launch(cc_addnorm_k<NV_, PRE_, false>, dim3((unsigned)p->rows), 256, 0, c->stream, fpw(x), fp(t), fp(w), fpw(y), *p); \
    } while (0)
    #define CC_AN(NV_) do { if (pre) CC_AN_E(NV_, true); else CC_AN_E(NV_, false); } while (0)
    if (nv <= 8)       CC_AN(8);
    else if (nv <= 12) CC_AN(12);
    else if (nv <= 16) CC_AN(16);
    else if (nv <= 20) CC_AN(20);
    else if (nv <= 24) CC_AN(24);
    else               CC_AN(32);
    #undef CC_AN
    #undef CC_AN_E
    return launched(c, "addnorm");
}
static int cc_matmul_multi(ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S,
                           const CcEw *const *ew) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !w || !x || !y || !yo || n < 1 || n > 6 || S < 1 || S > 8) return c ? -1 : 0;
    float *yd[6];
    int ep[6] = {0}; float fc[6] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    bool any = false;
    int fmt0 = -1, I0 = 0;
    for (int k = 0; k < n; k++) {
        int fmt, I, O;
        if (!w[k] || !y[k] || !coli_cuda_tensor_shape(w[k], &fmt, &I, &O) || coli_cuda_tensor_device(w[k]) != c->device) return 0;
        if (fmt < 100 || (k && (fmt != fmt0 || I != I0))) return -1;
        fmt0 = fmt; I0 = I;
        if ((size_t)(xo + (size_t)S * I) * 4 > x->bytes || (size_t)(yo[k] + (size_t)S * O) * 4 > y[k]->bytes) return 0;
        /* the op after it, in place over exactly its outputs: HC_LOW or HC_INJ in the epilogue (bd_gemv_i8_mk's ep) */
        const CcEw *e = ew ? ew[k] : nullptr;
        if (e) {
            if (e->n != S * O || (size_t)e->y_off != yo[k] || (size_t)e->a_off != yo[k] || (e->op != CC_EW_HC_LOW && e->op != CC_EW_HC_INJ))
                return -1;
            ep[k] = e->op == CC_EW_HC_LOW ? 1 : 2; fc[k] = e->fc; any = true;
        }
        cc_down_access(y[k]);
        yd[k] = y[k]->d + yo[k];
    }
    if (n < 2 && !any) return -1;
    (void)fp(x);
    if (c->lost) return 0;
    /* right after norm_q of x: its quantization in the stream's scratch is x's (bd_xq_quant keeps it); else none kept */
    const float *xp = x->d + xo;
    coli_cuda_bd_x_same(g_mm_last.x == xp && g_mm_last.S == S && g_mm_last.I == I0 && g_mm_last.st == c->stream && g_mm_last.seq + 1 == t_cc_seq);
    const int mr = coli_cuda_tensor_multi_async(w, n, yd, xp, S, (void *)c->stream, ep, fc);
    coli_cuda_bd_x_same(0);
    g_mm_last.x = nullptr;
    if (!mr) return -1;   /* the ops one by one */
    g_st.matmuls += (unsigned long long)n; g_st.ops++;
    return 1;
}
static int cc_matmul_glu(ColiCudaTensor *wg, ColiCudaTensor *wu, CcBuf *x, CcBuf *y, int S) {
    CcCtx *c = live();
    if (!c || !wg || !wu || !x || !y || S < 1) return 0;
    int fmt, I, O, fu, Iu, Ou;
    if (!coli_cuda_tensor_shape(wg, &fmt, &I, &O) || !coli_cuda_tensor_shape(wu, &fu, &Iu, &Ou) ||
        coli_cuda_tensor_device(wg) != c->device || coli_cuda_tensor_device(wu) != c->device) return 0;
    if (fu != fmt || Iu != I || Ou != O) return -1;
    if ((size_t)S * I * 4 > x->bytes || (size_t)S * O * 4 > y->bytes) return 0;
    const int hit = (fmt >= 100) ? cc_bd_cache_hit(x, x->d, S, I, c->stream) : 0;
    coli_cuda_bd_x_same(hit ? 1 : 2);
    const int ok = coli_cuda_tensor_glu_async(wg, wu, y->d, x->d, S, (void *)c->stream);
    coli_cuda_bd_x_same(0);
    if (!ok) return -1;   /* the two matmuls then */
    y->wgen++;
    cc_bd_cache_kill_buf(y);
    if (fmt >= 100 && x != y) cc_bd_cache_put(x, x->d, S, I, c->stream);
    g_st.matmuls += 2; g_st.ops++;
    return 1;
}
static int cc_swiglu_impl(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S, bool pair_codes) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !tg || !tu || !x || !y || S < 1) return 0;
    int fmtg, Ig, Og, fmtu, Iu, Ou;
    if (!coli_cuda_tensor_shape(tg, &fmtg, &Ig, &Og) || !coli_cuda_tensor_shape(tu, &fmtu, &Iu, &Ou) ||
        coli_cuda_tensor_device(tg) != c->device || coli_cuda_tensor_device(tu) != c->device ||
        Ig != Iu || Og != Ou) return 0;
    if (fmtg != fmtu) return -1;
    const size_t x_floats = x->bytes / sizeof(float), y_floats = y->bytes / sizeof(float);
    if (xo > x_floats || (size_t)S * Ig > x_floats - xo ||
        yo > y_floats || (size_t)S * Og > y_floats - yo) return 0;
    if (!c->device_profile || !coli_cuda_swiglu_formats_supported(tg, tu)) return -1;
    {
        const char *mode = getenv("COLI_CUDA_FUSED_SWIGLU");
        if (q36_has_request_rules(c->device_profile) && !(mode ? *mode != '0' : cc_uses_feature(c, Q36_SHARED_SWIGLU)))
            return -1;
    }
    cc_down_access(y);
    (void)fp(x);
    if (c->lost) return 0;
    const int rc = pair_codes && c->device_profile == Q36_GPU_PRO6000 && cc_uses_feature(c, Q36_SHARED_SWIGLU)
        ? coli_cuda_tensor_swiglu_weights_async(tg, tu, y->d + yo, x->d + xo, S, (void *)c->stream, 1)
        : coli_cuda_tensor_swiglu_async(tg, tu, y->d + yo, x->d + xo, S, (void *)c->stream);
    if (rc < 0) return -1;   /* No fused output was enqueued. */
    y->wgen++;
    cc_bd_cache_kill_buf(y);
    g_st.matmuls += 2; g_st.ops++;
    if (!rc) { c->lost = 1; return 0; }
    return 1;
}
static int cc_matmul_swiglu(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S) {
    return cc_swiglu_impl(tg, tu, x, xo, y, yo, S, false);
}
static int cc_swiglu_pair_codes(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, CcBuf *y, int S) {
    return cc_swiglu_impl(tg, tu, x, 0, y, 0, S, true);
}
namespace {
static int cc_flush_norm(CcCtx *c) {
    if (!c || !c->pend_norm) return 1;
    int pm = c->pend_norm;
    c->pend_norm = 0;
    const CcNorm &np = c->pend_np;
    if (np.w_mod == 0 && pm >= 2 && (np.nseg & 31) == 0)
        cc_norm_256_k<0, 4><<<grid1((size_t)np.nseg, 32), 256, 0, c->stream>>>(
            fp(c->pend_nx), fp(c->pend_nw), fpw(c->pend_nx), np);
    else
        cc_norm_256_k<0, 1><<<grid1((size_t)np.nseg, 8), 256, 0, c->stream>>>(
            fp(c->pend_nx), fp(c->pend_nw), fpw(c->pend_nx), np);
    return cc_ok(c, cudaGetLastError(), "norm");
}
}
static int cc_norm(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !x || !y || !p || p->nseg < 1 || p->D < 1 || p->per_row < 1) return 0;
    if (!(p->flags & CC_NORM_NOW) && !w) return 0;
    const char *mode = c->device_profile ? getenv("COLI_CUDA_NORM_PLAIN") : nullptr;
    if (!c->device_profile || (mode ? !strcmp(mode, "1") : !cc_uses_feature(c, Q36_FUSED_NORM))) {
        CcNorm ordinary = *p;
        if (c->device_profile && ordinary.eps < 0.f) ordinary.eps = -ordinary.eps;
        if (ordinary.D == 256 && ordinary.nseg > 0 && !(ordinary.flags & ~3)) {
            coli_launch(cc_norm_256_exact_k, grid1((size_t)ordinary.nseg, 1), 32, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
            return launched(c, "norm");
        }
        static int wk = -1;   /* COLI_CUDA_NORM_WARP=0: a block a segment (cc_norm_k) */
        if (wk < 0) { const char *e = getenv("COLI_CUDA_NORM_WARP"); wk = !(e && *e == '0'); }
        if (wk && p->D <= 8 * 256 && p->nseg >= 64) {   /* a prompt's many segments; a decode step's few keep 256 threads each */
            coli_launch(cc_norm_wk, grid1((size_t)p->nseg, 8), 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary, (__half *)nullptr);
            return launched(c, "norm");
        }
        const unsigned g = grid1((size_t)p->nseg, 1);
        if (ordinary.D <= 8 * 256)       coli_launch(cc_norm_k<8>,  g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        else if (ordinary.D <= 12 * 256) coli_launch(cc_norm_k<12>, g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        else if (ordinary.D <= 16 * 256) coli_launch(cc_norm_k<16>, g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        else if (ordinary.D <= 20 * 256) coli_launch(cc_norm_k<20>, g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        else if (ordinary.D <= 24 * 256) coli_launch(cc_norm_k<24>, g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        else                             coli_launch(cc_norm_k<0>,  g, 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
        return launched(c, "norm");
    }
    const bool req_skip_y = p->eps < 0.f;
    CcNorm pn = *p;
    if (req_skip_y) pn.eps = -pn.eps;
    static int norm256_on = -1, skip_y_on = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (norm256_on < 0 || bench) { const char *e = getenv("COLI_CUDA_NORM256_FAST"); norm256_on = e && *e ? atoi(e) : 1; }
    if (skip_y_on < 0 || bench) { const char *e = getenv("COLI_CUDA_NORM_SKIP_Y"); skip_y_on = !(e && *e == '0'); }
    if ((pn.flags & 16) && pn.D == 256 && norm256_on >= 1 && x == y &&
        pn.x_off == pn.y_off && pn.x_row == pn.y_row && pn.x_seg == pn.y_seg) {
        pn.flags &= ~16;
        c->pend_norm = norm256_on; c->pend_nx = x; c->pend_nw = w; c->pend_np = pn;
        g_st.ops++;
        return 1;
    }
    pn.flags &= ~16;
    float *yy = fpw(y);
    const bool skip_y = req_skip_y && skip_y_on && getenv("COLI_CUDA_DENSE_BM") == nullptr;
    int8_t *xq = nullptr; float *xs = nullptr;
    if (!cc_pack_float_norm(c) && pn.D == 2048 && pn.per_row == 1 && !(pn.flags & 8) &&
        ((pn.x_off | pn.x_row | pn.w_off) & 3) == 0 &&
        pn.y_off == 0 && pn.y_row == pn.D && pn.y_seg == pn.D)
        coli_cuda_qx_prepare(c->device, yy, pn.nseg, pn.D, &xq, &xs, 0, (int)skip_y);
    if (xq) {
        if (skip_y)
            cc_norm_pack_k<2><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(fp(x), fp(w), yy, pn, xq, xs);
        else
            cc_norm_pack_k<1><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(fp(x), fp(w), yy, pn, xq, xs);
    } else if (pn.D == 256 && norm256_on >= 1) {
        if (pn.w_mod == 0 && (pn.nseg & 31) == 0 && norm256_on >= 2)
            cc_norm_256_k<0, 4><<<grid1((size_t)pn.nseg, 32), 256, 0, c->stream>>>(fp(x), fp(w), yy, pn);
        else
            cc_norm_256_k<0, 1><<<grid1((size_t)pn.nseg, 8), 256, 0, c->stream>>>(fp(x), fp(w), yy, pn);
    } else {
        cc_norm_pack_k<0><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(fp(x), fp(w), yy, pn);
    }
    return launched(c, "norm");
}
static int cc_rope(CcBuf *x, CcBuf *cs, const CcRope *p) {
    CcCtx *c = live(CC_FUSE_ROPE);
    if (!c || !x || !cs || !p || p->nseg < 1 || p->half_ < 1 || p->per_row < 1) return 0;
    if (c->pend_norm && c->pend_nx == x && p->half_ == 32 &&
        p->nseg == c->pend_np.nseg && p->per_row == c->pend_np.per_row &&
        p->x_off == c->pend_np.y_off && p->x_row == c->pend_np.y_row && p->x_seg == c->pend_np.y_seg) {
        int pm = c->pend_norm;
        c->pend_norm = 0;
        const CcNorm &np = c->pend_np;
        if (np.w_mod == 0 && pm >= 2 && (np.nseg & 31) == 0 && (np.per_row & 3) == 0)
            cc_norm_256_k<1, 4><<<grid1((size_t)np.nseg, 32), 256, 0, c->stream>>>(
                fp(x), fp(c->pend_nw), fpw(x), np, fp(cs), p->cs_off, p->cs_row);
        else
            cc_norm_256_k<1, 1><<<grid1((size_t)np.nseg, 8), 256, 0, c->stream>>>(
                fp(x), fp(c->pend_nw), fpw(x), np, fp(cs), p->cs_off, p->cs_row);
        return launched(c, "rope");
    }
    if (!cc_flush_norm(c)) return 0;
    coli_launch(cc_rope_k, grid1((size_t)p->nseg * p->half_, 64), 64, 0, c->stream, fpw(x), fp(cs), *p);
    return launched(c, "rope");
}
static int cc_rope_f16(CcBuf *x, CcBuf *v, CcBuf *cs, const CcRope *p, int seg) {
    CcCtx *c = live(CC_FUSE_ROPE);
    if (!c || !x || !v || !cs || !p || p->nseg < 1 || p->half_ < 1 || p->per_row < 1 || seg < 2 * p->half_) return 0;
    if (c->pend_norm && c->pend_nx == x && p->half_ == 32 && seg == 256 &&
        p->nseg == c->pend_np.nseg && p->per_row == c->pend_np.per_row &&
        p->x_off == c->pend_np.y_off && p->x_row == c->pend_np.y_row && p->x_seg == c->pend_np.y_seg) {
        int pm = c->pend_norm;
        c->pend_norm = 0;
        const CcNorm &np = c->pend_np;
        if (np.w_mod == 0 && pm >= 2 && (np.nseg & 31) == 0)
            cc_norm_256_k<2, 4><<<grid1((size_t)np.nseg, 32), 256, 0, c->stream>>>(
                fp(x), fp(c->pend_nw), fpw(x), np, fp(cs), p->cs_off, p->cs_row, fpw(v));
        else
            cc_norm_256_k<2, 1><<<grid1((size_t)np.nseg, 8), 256, 0, c->stream>>>(
                fp(x), fp(c->pend_nw), fpw(x), np, fp(cs), p->cs_off, p->cs_row, fpw(v));
        return launched(c, "rope_f16");
    }
    if (!cc_flush_norm(c)) return 0;
    coli_launch(cc_rope_f16_k, grid1((size_t)p->nseg * seg, 128), 128, 0, c->stream, fpw(x), fpw(v), fp(cs), *p, seg);
    return launched(c, "rope_f16");
}
/* A decode's attention split over its positions (cc_attn: up to 4 rows, no selection
 * list, from CC_ATTN_DEC_MIN positions; chain_attn_dec.comp's way): cc_attn_k gives a
 * (head, row) one block that walks every position in turn, a decode step's few rows
 * leaving the card all but idle. Mode 0: a block a (head, block of L positions, row):
 * the block's scores (a warp a position, its lanes over the head dim), their max m, sum l
 * of exp(score - m) and acc[d] = sum exp(score - m) V[t][d] into the scratch; mode 1: a
 * block a (head, row): the blocks joined, acc / l, the gate. COLI_CUDA_ATTN_DEC=0 never. */
#define CC_ATTN_DEC_MIN 128
/* the positions a block of cc_attn_dec_k takes for a row of n positions over H heads, as a
 * decode step of that row alone chooses it: 32 when H <= 16 (KVH <= 4 for decg) && n <= 2048,
 * else 64, doubled to 256 at most while there would be more than 1024 blocks */
__host__ __device__ static inline int cc_attn_dec_len(int n, int H) {
    int L = (H <= 16 && n <= 2048) ? 32 : 64, nb = (n + L - 1) / L;
    while (L < 256 && H * nb > 1024) { L *= 2; nb = (n + L - 1) / L; }
    return L;
}
/* the most blocks cc_attn_dec_len gives a row of up to nmax positions over hc heads: L jumps at
 * n = 2048 (for hc <= 16) and where hc * blocks passes 1024, so check each run's maximum and nmax */
static int cc_attn_s_blocks(int nmax, int hc) {
    const int F = hc > 0 ? 1024 / hc : 1;
    const int cand[5] = {nmax, 2048, 32 * F, 64 * F, 128 * F};
    int best = 1;
    for (int i = 0; i < 5; i++) {
        const int n = cand[i];
        if (n < 1 || n > nmax) continue;
        const int L = cc_attn_dec_len(n, hc), m = (n + L - 1) / L;
        if (m > best) best = m;
    }
    return best;
}
#define CC_ATTN_DEC_ROWS 12   /* a decode step's or a verify's rows (every engine's verify, up to 11 drafts) */
template <typename KT>
static __device__ __forceinline__ void cc_attn_dec_dev(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, float *__restrict__ xs,
        CcAttn p, int mode, int nb, int win, const float *__restrict__ snk, int sink_off, int ring, int hc,
        const int *__restrict__ sel) {
    __shared__ float qs[256];
    __shared__ float sc[256];
    __shared__ int pt[256];
    __shared__ float red[8];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, h = blockIdx.x, hd = p.hd, stride = hd + 4;
    if (hc < 1) hc = p.H;
    if (mode == 0) {
        int b = blockIdx.y, s = blockIdx.z, kvh = h / (p.H / p.KVH);
        int n = p.pos_base + s + 1, lb = 0;
        bool list = false;
        if (sel && p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; int c = sel[lb]; if (c >= 0) { n = c; list = true; } }
        int first = !list && win > 0 && n > win ? n - win : 0;   /* a window: its last win positions */
        int L = cc_attn_dec_len(n - first, hc), t0 = first + b * L, cnt = min(L, n - t0);
        if (cnt <= 0) return;   /* past the row's positions: mode 1 never reads b >= nbr */
        size_t xo = ((size_t)(s * p.H + h) * nb + b) * stride;
        int qb = p.q_off + s * p.q_row + h * p.q_seg;
        for (int d = tid; d < hd; d += 256) qs[d] = q[qb + d];
        __syncthreads();
        int kbase = kvh * p.cap;
        const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)hd;
        for (int j = tid; j < cnt; j += 256) { int t = list ? sel[lb + 1 + t0 + j] : t0 + j; pt[j] = ring ? t % ring : t; }
        __syncthreads();
        for (int j = wp; j < cnt; j += 8) {
            size_t kb = (size_t)p.k_off + (size_t)(kbase + pt[j]) * hd;
            float a = 0.f;
            for (int d = lane; d < hd; d += 32) a += qs[d] * cc_kvf_s(kc, kb + d, sc_off, hd);
            for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
            if (lane == 0) sc[j] = a * p.scale;
        }
        __syncthreads();
        float mx = -3.0e38f;
        for (int j = tid; j < cnt; j += 256) mx = fmaxf(mx, sc[j]);
        for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, cc_shfl_xor(mx, m));
        if (lane == 0) red[wp] = mx;
        __syncthreads();
        float M = red[0];
        for (int g = 1; g < 8; g++) M = fmaxf(M, red[g]);
        __syncthreads();
        float e = 0.f;
        for (int j = tid; j < cnt; j += 256) { float w = expf(sc[j] - M); sc[j] = w; e += w; }
        for (int m = 16; m > 0; m >>= 1) e += cc_shfl_xor(e, m);
        if (lane == 0) red[wp] = e;
        __syncthreads();
        float l = 0.f;
        for (int g = 0; g < 8; g++) l += red[g];
        for (int d = tid; d < hd; d += 256) {
            float acc = 0.f;
            for (int j = 0; j < cnt; j++) acc += sc[j] * cc_kvf_s(vc, p.v_off + (size_t)(kbase + pt[j]) * hd + d, sc_off, hd);
            xs[xo + 4 + d] = acc;
        }
        if (tid == 0) { xs[xo] = M; xs[xo + 1] = l; }
        return;
    }
    /* the row's blocks joined: their max M (in any order: the same bits) with the sink's
     * logit; each block's weight w = exp(m_b - M) once and l_b * w, 128 blocks at a time in
     * sc (not a weight a value, each thread's loads one after the other); the sums over the
     * blocks in block order, l's by thread 0 from sc, the values' loads four at a time, so the
     * bits are a weight a value's (chain_attn_dec.comp's mode 1). hd <= 256 (qs) */
    int s = blockIdx.y, n = p.pos_base + s + 1;
    bool list = false;
    if (sel && p.sel_row > 0) { int c = sel[p.sel_off + s * p.sel_row]; if (c >= 0) { n = c; list = true; } }
    int first = !list && win > 0 && n > win ? n - win : 0;
    int L = cc_attn_dec_len(n - first, hc), nbr = (n - first + L - 1) / L;
    size_t xo = (size_t)(s * p.H + h) * nb * stride;
    float mm = -3.0e38f;
    for (int b = tid; b < nbr; b += 256) mm = fmaxf(mm, xs[xo + (size_t)b * stride]);
    for (int m = 16; m > 0; m >>= 1) mm = fmaxf(mm, cc_shfl_xor(mm, m));
    if (lane == 0) red[wp] = mm;
    __syncthreads();
    float M = snk ? snk[sink_off + h] : -3.0e38f;   /* the sink joins the max and the sum, with no value */
    for (int g = 0; g < 8; g++) M = fmaxf(M, red[g]);
    float Lt = snk ? expf(snk[sink_off + h] - M) : 0.f, v = 0.f;
    for (int b0 = 0; b0 < nbr; b0 += 128) {
        int nc = min(128, nbr - b0);
        __syncthreads();   /* red, then the last chunk's weights, read */
        if (tid < nc) { size_t xb = xo + (size_t)(b0 + tid) * stride; float w = expf(xs[xb] - M); sc[tid] = w; sc[128 + tid] = xs[xb + 1] * w; }
        __syncthreads();
        if (tid == 0) for (int b = 0; b < nc; b++) Lt += sc[128 + b];
        if (tid < hd) {
            const float *xv = xs + xo + (size_t)b0 * stride + 4 + tid;
            int b = 0;
            for (; b + 4 <= nc; b += 4) {
                float x0 = xv[(size_t)b * stride], x1 = xv[(size_t)(b + 1) * stride], x2 = xv[(size_t)(b + 2) * stride], x3 = xv[(size_t)(b + 3) * stride];
                v += x0 * sc[b]; v += x1 * sc[b + 1]; v += x2 * sc[b + 2]; v += x3 * sc[b + 3];
            }
            for (; b < nc; b++) v += xv[(size_t)b * stride] * sc[b];
        }
    }
    if (tid == 0) red[0] = Lt;
    __syncthreads();
    Lt = red[0];
    float inv = Lt > 0.f ? 1.f / Lt : 0.f;
    int ob = p.o_off + s * p.o_row + h * hd, gb = p.g_off + s * p.g_row + h * p.g_seg;
    if (tid < hd) {
        v *= inv;
        if (p.has_gate) v *= 1.f / (1.f + expf(-gt[gb + tid]));
        o[ob + tid] = v;
    }
}
template <typename KT = float>
__global__ static void __launch_bounds__(256) cc_attn_dec_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, float *__restrict__ xs,
        CcAttn p, int mode, int nb, int win = 0, const float *__restrict__ snk = nullptr, int sink_off = 0, int ring = 0,
        int hc = 0,
        const int *__restrict__ sel = nullptr) {
    COLI_PDL_WAIT();
    cc_attn_dec_dev<KT>(q, kc, vc, o, gt, xs, p, mode, nb, win, snk, sink_off, ring, hc, sel);
}
/* cc_attn_dec_k's mode 0 for the G query heads of a KV head at once: a block a (KV head, block
 * of positions, row), each K and V row read once for the G heads instead of once a head, four
 * floats a load (chain_attn_dec.comp's mode 2). Qwen3.6's eight heads a KV head after an 18K
 * prompt read 74 MB of rows a layer eight times. The scores a thread or two a position; V a float4
 * column a thread, the positions over 256 / (hd / 4) groups of threads, their sums added group by group.
 * The blocks' rule counts four blocks a KV head (hc); the join is cc_attn_dec_k's mode 1 with
 * that rule. Dynamic shared memory: the heads' q rows and scores, G * (hd + 256) floats. */
/* STG (float16 V, a selection list's launch, COLI_CUDA_ATTN_DEC_STAGE): a block of at most CC_DECG_STG positions starts
 * copying their V rows into shared memory (cp.async, after G * (hd + 256) floats) before its scores, and its sums read
 * them there: the same bits, V's loads behind the scores' instead of four at a time after them. K and V both staged
 * (80 KiB, a block a multiprocessor) ran no faster */
#define CC_DECG_STG 64
__device__ __forceinline__ void cc_cp16(void *dst, const void *src) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}
__device__ __forceinline__ void cc_cp_commit(void) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cc_cp_wait_all(void) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}
/* a V float4 of cc_attn_decg_dev: from the staged rows (STG, float16) or the cache (cc_kv4_s: float, float16 or INT8) */
template <bool STG, typename KT>
__device__ __forceinline__ float4 cc_decg_v4(bool stg, const KT *vsm, size_t si, const KT *vc, size_t i, size_t sc_off, int hd) {
    if constexpr (STG) { if (stg) return cc_kv4(vsm, si); }
    return cc_kv4_s(vc, i, sc_off, hd);
}
template <int G, int TPP, typename KT, bool STG = false>
static __device__ __forceinline__ void cc_attn_decg_dev(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ xs, CcAttn p, int nb, int win, int ring, int hc, int tpp,
        int rows, const int *__restrict__ sel = nullptr) {
    extern __shared__ float4 cc_decg_sm[];
    __shared__ float red[G * 8];
    __shared__ int pt[256];
    __shared__ float red_e[G * 8];
    const int hd = p.hd, stride = hd + 4, NV = hd / 4, NG = 256 / NV;
    float4 *qv = cc_decg_sm;                       /* G * NV: the heads' q rows, then the groups' V sums */
    float *sc = (float *)(cc_decg_sm + G * NV);    /* G * 256 */
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, kvh = blockIdx.x, b = blockIdx.y, s = blockIdx.z;
    if (rows) { s = blockIdx.x; kvh = blockIdx.y; b = blockIdx.z; }   /* grid (S, KVH, nb): cc_decg_launch */
    int n = p.pos_base + s + 1, lb = 0;
    bool list = false;
    if (sel && p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; int c = sel[lb]; if (c >= 0) { n = c; list = true; } }
    int first = !list && win > 0 && n > win ? n - win : 0;
    int L = cc_attn_dec_len(n - first, hc), t0 = first + b * L, cnt = min(L, n - t0);
    if (cnt <= 0) return;   /* past the row's positions: mode 1 never reads b >= nbr */
    size_t xo0 = ((size_t)(s * p.H + kvh * G) * nb + b) * stride, xg = (size_t)nb * stride;   /* head kvh * G + g at xo0 + g * xg */
    int qb = p.q_off + s * p.q_row + kvh * G * p.q_seg;
    for (int i = tid; i < G * NV; i += 256) {
        int g = i / NV, c = i - g * NV;
        const float *x = q + qb + g * p.q_seg + 4 * c;
        qv[i] = make_float4(x[0], x[1], x[2], x[3]);
    }
    for (int j = tid; j < cnt; j += 256) {
        int t = list ? sel[lb + 1 + t0 + j] : t0 + j;
        pt[j] = ring ? t % ring : t;
    }
    __syncthreads();
    int kbase = kvh * p.cap;
    const bool stg = STG && cnt <= CC_DECG_STG;   /* block-uniform */
    KT *vsm = reinterpret_cast<KT *>(cc_decg_sm + G * NV + G * 64);
    if (stg) {   /* the block's V rows, 16 bytes a copy, in flight while the scores run */
        const int per = hd * (int)sizeof(KT) / 16, tot = cnt * per;
        for (int i = tid; i < tot; i += 256) {
            const int j = i / per, u = i - j * per;
            cc_cp16(reinterpret_cast<char *>(vsm + (size_t)j * hd) + 16 * u, reinterpret_cast<const char *>(vc + p.v_off + (size_t)(kbase + pt[j]) * hd) + 16 * u);
        }
        cc_cp_commit();
    }
    /* the scores. tpp 0: a K row over a warp's lanes, two float4s a lane, the heads' sums by
     * shuffles; tpp 1, 2 or 4: that many threads a position (adjacent lanes, a float4 each in
     * turn along the K row) against the G q rows, their sums joined across the tpp lanes, the max
     * on the way (chain_attn_dec.comp's mode 2), the loop's trips the block's so every lane meets
     * the shuffle. cc_decg_tpp chooses */
    float M[G], e[G];
#pragma unroll
    for (int g = 0; g < G; g++) M[g] = -3.0e38f;
    if constexpr (TPP > 0) {
        (void)tpp;
        const int part = tid & (TPP - 1);
        for (int j0 = 0; j0 < cnt; j0 += 256 / TPP) {
            int j = j0 + (tid / TPP);
            float a[G];
#pragma unroll
            for (int g = 0; g < G; g++) a[g] = 0.f;
            if (j < cnt) {
                size_t kr = p.k_off + (size_t)(kbase + pt[j]) * hd;
                const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)hd;
#pragma unroll 4
                for (int c = part; c < NV; c += TPP) {
                    float4 kk = cc_kv4_s(kc, kr + 4 * c, sc_off, hd);
#pragma unroll
                    for (int g = 0; g < G; g++) {
                        float4 x = qv[g * NV + c];
                        a[g] += x.x * kk.x + x.y * kk.y + x.z * kk.z + x.w * kk.w;
                    }
                }
            }
#pragma unroll
            for (int m = 1; m < TPP; m <<= 1)
#pragma unroll
                for (int g = 0; g < G; g++) a[g] += cc_shfl_xor(a[g], m);
            if (j < cnt)
#pragma unroll
                for (int g = 0; g < G; g++) {
                    float x = a[g] * p.scale;
                    if (part == 0) sc[g * 256 + j] = x;
                    M[g] = fmaxf(M[g], x);
                }
        }
    } else if (tpp == 0) {
        for (int j = wp; j < cnt; j += 8) {
            size_t kr = p.k_off + (size_t)(kbase + pt[j]) * hd;
            const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)hd;
            float4 kk[2];
#pragma unroll
            for (int i = 0; i < 2; i++) { int c = lane + 32 * i; kk[i] = c < NV ? cc_kv4_s(kc, kr + 4 * c, sc_off, hd) : make_float4(0.f, 0.f, 0.f, 0.f); }
            float a[G];
#pragma unroll
            for (int g = 0; g < G; g++) a[g] = 0.f;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int c = lane + 32 * i;
                if (c < NV)
#pragma unroll
                    for (int g = 0; g < G; g++) {
                        float4 x = qv[g * NV + c];
                        a[g] += x.x * kk[i].x + x.y * kk[i].y + x.z * kk[i].z + x.w * kk[i].w;
                    }
            }
#pragma unroll
            for (int g = 0; g < G; g++) {
                float x = a[g];
                for (int m = 16; m > 0; m >>= 1) x += cc_shfl_xor(x, m);
                if (lane == 0) sc[g * 256 + j] = x * p.scale;
            }
        }
        __syncthreads();
        for (int j = tid; j < cnt; j += 256)
#pragma unroll
            for (int g = 0; g < G; g++) M[g] = fmaxf(M[g], sc[g * 256 + j]);
    } else {
        int part = tid % tpp;
        for (int j0 = 0; j0 < cnt; j0 += 256 / tpp) {
            int j = j0 + tid / tpp;
            float a[G];
#pragma unroll
            for (int g = 0; g < G; g++) a[g] = 0.f;
            if (j < cnt) {
                size_t kr = p.k_off + (size_t)(kbase + pt[j]) * hd;
                const size_t sc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)hd;
#pragma unroll 4
                for (int c = part; c < NV; c += tpp) {
                    float4 kk = cc_kv4_s(kc, kr + 4 * c, sc_off, hd);
#pragma unroll
                    for (int g = 0; g < G; g++) {
                        float4 x = qv[g * NV + c];
                        a[g] += x.x * kk.x + x.y * kk.y + x.z * kk.z + x.w * kk.w;
                    }
                }
            }
            for (int m = 1; m < tpp; m <<= 1)
#pragma unroll
                for (int g = 0; g < G; g++) a[g] += cc_shfl_xor(a[g], m);
            if (j < cnt)
#pragma unroll
                for (int g = 0; g < G; g++) {
                    float x = a[g] * p.scale;
                    if (part == 0) sc[g * 256 + j] = x;
                    M[g] = fmaxf(M[g], x);
                }
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
        float x = M[g];
        for (int m = 16; m > 0; m >>= 1) x = fmaxf(x, cc_shfl_xor(x, m));
        if (lane == 0) red[g * 8 + wp] = x;
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) { M[g] = red[g * 8]; for (int k = 1; k < 8; k++) M[g] = fmaxf(M[g], red[g * 8 + k]); }
    /* red_e is distinct from red, so no barrier is needed before writing red_e; for cnt <= 64,
     * split G across 4 groups of 64 threads (2 warps each) for 4x parallel expf with 0-ULP order */
    const bool fast_exp = (cnt <= 64);
    if (fast_exp) {
        const int gp = tid >> 6, j = tid & 63, half_w = (tid >> 5) & 1;
#pragma unroll
        for (int g = 0; g < G; g++) {
            if ((g & 3) == gp) {
                float w = 0.f;
                if (j < cnt) {
                    w = expf(sc[g * 256 + j] - M[g]);
                    sc[g * 256 + j] = w;
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) w += cc_shfl_xor(w, m);
                if (lane == 0) red_e[g * 8 + half_w] = w;
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < G; g++) e[g] = 0.f;
        for (int j = tid; j < cnt; j += 256)
#pragma unroll
            for (int g = 0; g < G; g++) { float w = expf(sc[g * 256 + j] - M[g]); sc[g * 256 + j] = w; e[g] += w; }
#pragma unroll
        for (int g = 0; g < G; g++) {
            float x = e[g];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) x += cc_shfl_xor(x, m);
            if (lane == 0) red_e[g * 8 + wp] = x;
        }
    }
    if (stg) cc_cp_wait_all();   /* this thread's V copies, then the barrier below makes every thread's visible */
    __syncthreads();
    int c = tid % NV, grp = tid / NV;
    float4 acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    /* four positions' loads in flight, then their sums in position order (the bits of one at a time) */
    const size_t vsc_off = (size_t)p.KVH * (size_t)p.cap * (size_t)hd;
    int j = grp;
    for (; j + 3 * NG < cnt; j += 4 * NG) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) { v[u] = cc_decg_v4<STG>(stg, vsm, (size_t)(j + u * NG) * hd + 4 * c, vc, p.v_off + (size_t)(kbase + pt[j + u * NG]) * hd + 4 * c, vsc_off, hd); }
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                float w = sc[g * 256 + j + u * NG];
                acc[g].x += w * v[u].x; acc[g].y += w * v[u].y; acc[g].z += w * v[u].z; acc[g].w += w * v[u].w;
            }
    }
    for (; j < cnt; j += NG) {
        float4 v = cc_decg_v4<STG>(stg, vsm, (size_t)j * hd + 4 * c, vc, p.v_off + (size_t)(kbase + pt[j]) * hd + 4 * c, vsc_off, hd);
#pragma unroll
        for (int g = 0; g < G; g++) {
            float w = sc[g * 256 + j];
            acc[g].x += w * v.x; acc[g].y += w * v.y; acc[g].z += w * v.z; acc[g].w += w * v.w;
        }
    }
    for (int k = NG - 1; k >= 1; k--) {   /* the groups' sums into group 0's, the last group first */
        if (grp == k)
#pragma unroll
            for (int g = 0; g < G; g++) {
                float4 x = qv[g * NV + c];
                qv[g * NV + c] = k == NG - 1 ? acc[g] : make_float4(x.x + acc[g].x, x.y + acc[g].y, x.z + acc[g].z, x.w + acc[g].w);
            }
        __syncthreads();
    }
    if (grp == 0)
#pragma unroll
        for (int g = 0; g < G; g++) {
            float4 v = acc[g];
            if (NG > 1) { float4 x = qv[g * NV + c]; v = make_float4(v.x + x.x, v.y + x.y, v.z + x.z, v.w + x.w); }
            *reinterpret_cast<float4 *>(xs + xo0 + g * xg + 4 + 4 * c) = v;
        }
    if (tid < G) {
        float l = 0.f;
        if (fast_exp) l = red_e[tid * 8] + red_e[tid * 8 + 1];
        else { for (int k = 0; k < 8; k++) l += red_e[tid * 8 + k]; }
#pragma unroll
        for (int g = 0; g < G; g++) if (g == tid) { xs[xo0 + g * xg] = M[g]; xs[xo0 + g * xg + 1] = l; }   /* M[] by a constant index */
    }
    COLI_PDL_LAUNCH_DEPENDENTS();
}
template <int G, int TPP, typename KT = float, bool STG = false>
__global__ static void __launch_bounds__(256) cc_attn_decg_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ xs, CcAttn p, int nb, int win, int ring, int hc, int tpp,
        int rows, const int *__restrict__ sel = nullptr) {
    COLI_PDL_WAIT();
    cc_attn_decg_dev<G, TPP, KT, STG>(q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel);
}
/* the query heads a KV head cc_attn_decg_k takes (0: none, cc_attn_dec_k a head a block);
 * COLI_CUDA_ATTN_DEC_GQA=0 never */
static int cc_decg_heads(int G, int hd) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_GQA"); on = !(e && *e == '0'); }
    return on && hd >= 4 && hd <= 256 && hd % 4 == 0 && (G == 2 || G == 4 || G == 6 || G == 8 || G == 12 || G == 16) ? G : 0;
}
/* cc_attn_decg_k's scores: four threads a position by default, COLI_CUDA_ATTN_DEC_TPP (0, 1, 2 or 4) sets it. */
static int cc_decg_tpp(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_TPP"); v = e && (*e == '0' || *e == '1' || *e == '2' || *e == '4') ? *e - '0' : 4; }
    return v;
}
/* cc_attn_decg_k's staged form (STG) for a launch: float16 rows at 16-byte offsets and a selection list whose blocks are
 * CC_DECG_STG positions or fewer (cc_attn_dec_len of the list's capacity); COLI_CUDA_ATTN_DEC_STAGE=0 never */
template <typename KT>
static int cc_decg_stage(const CcAttn &p, int hc, const int *sel, size_t sm, size_t *sm_out) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_STAGE"); on = !(e && *e == '0'); }
    if (!on || sizeof(KT) != 2 || !sel || p.sel_row < 2 || p.k_off % 8 || p.v_off % 8 || p.hd % 8 || p.hd > 256 ||
        cc_attn_dec_len(p.sel_row, hc) > CC_DECG_STG) return 0;
    *sm_out = sm + (size_t)CC_DECG_STG * p.hd * sizeof(KT);
    return *sm_out <= 99 * 1024;
}
template <typename KT>
static void cc_decg_launch(CcCtx *c, int G, const float *q, const KT *kc, const KT *vc, float *xs, const CcAttn &p, int nb,
                           int win, int ring, int hc, const int *sel = nullptr, int max_L = 256) {
    (void)max_L;
    /* COLI_CUDA_ATTN_DEC_ROWS=1 by default when p.S > 1 (0 disables): a verify's rows of one block
     * of positions launched next to each other, grid (S, KVH, nb), so the rows after the first find
     * its K and V in L2 instead of each row streaming the whole cache from DRAM. */
    int rows = 0;
    if (p.S > 1) { const char *e = getenv("COLI_CUDA_ATTN_DEC_ROWS"); rows = !(e && *e == '0'); }
    dim3 g = rows ? dim3((unsigned)p.S, (unsigned)p.KVH, (unsigned)nb) : dim3((unsigned)p.KVH, (unsigned)nb, (unsigned)p.S);
    size_t sm = (size_t)G * (p.hd + 256) * sizeof(float), sms = 0;
    int tpp = cc_decg_tpp();
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if constexpr (sizeof(KT) == 2) {   /* STG: float16 rows only (cc_decg_stage) */
    if (win == 0 && ring == 0 && c->major >= 8 && cc_decg_stage<KT>(p, hc, sel, sm, &sms)) {
        /* the opt-in to sms bytes, once a size: a device that refuses it keeps the rows in place. tpp at run time (TPP -1) */
#define CC_DGS(G_) do { static size_t set_b; static int bad; \
            if (!bad && set_b < sms) { \
                if (cudaFuncSetAttribute(cc_attn_decg_k<G_, -1, KT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sms) == cudaSuccess) set_b = sms; \
                else { (void)cudaGetLastError(); bad = 1; } } \
            if (!bad) { coli_launch(cc_attn_decg_k<G_, -1, KT, true>, g, 256, sms, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); return; } } while (0)
        switch (G) {
        case 2: CC_DGS(2); break;
        case 4: CC_DGS(4); break;
        case 6: CC_DGS(6); break;
        case 8: CC_DGS(8); break;
        case 12: CC_DGS(12); break;
        default: CC_DGS(16); break;
        }
#undef CC_DGS
    }
    }
#endif
    #define CC_DECG_G(TPP_) do { \
        switch (G) { \
        case 2:  coli_launch(cc_attn_decg_k<2,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        case 4:  coli_launch(cc_attn_decg_k<4,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        case 6:  coli_launch(cc_attn_decg_k<6,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        case 8:  coli_launch(cc_attn_decg_k<8,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        case 12: coli_launch(cc_attn_decg_k<12, TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        default: coli_launch(cc_attn_decg_k<16, TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, rows, sel); break; \
        } \
    } while (0)
    if (tpp == 4)      CC_DECG_G(4);
    else if (tpp == 2) CC_DECG_G(2);
    else               CC_DECG_G(-1);
    #undef CC_DECG_G
}
template <typename KT>
static int cc_attn_t(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !q || !kc || !vc || !o || !p || p->S < 1 || p->H < 1 || p->KVH < 1 || p->H % p->KVH || p->hd < 1 || p->hd > 256) return 0;
    if (p->has_gate && !gate) return 0;
    if (p->sel_row > 0 && !sel) return 0;
    /* a prompt chunk's plain causal attention on the tensor cores (cc_attn_fk), from
     * COLI_CUDA_CHAIN_FLASH rows (16; 0 = never): sm_70 and later, head dim 64, 128 or 256,
     * the query heads of a kv head dividing 16, no selection list */
    static int fl = -1;
    if (fl < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH"); fl = e && *e ? atoi(e) : 16; if (fl < 0) fl = 0; }
    const auto read_decode_setting = [] {
        const char *e = getenv("COLI_CUDA_ATTN_DEC");
        return e && *e == '2' ? 2 : !(e && *e == '0');
    };
    static int plain_dec = -1, profiled_dec = -1;
    int &dec = c->device_profile ? profiled_dec : plain_dec;
    if (c->device_profile && (dec < 0 || (cc_uses_feature(c, Q36_LONG_ATTN) &&
        (getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")))))
        dec = read_decode_setting();
    const bool long_turn = cc_uses_feature(c, Q36_LONG_ATTN) && p->sel_row <= 0 && p->pos_base >= 2048;
    int G = p->H / p->KVH;
    bool ordered_long = false;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const bool ordered_profile = c->device_profile == Q36_GPU_L4 ||
                                 c->device_profile == Q36_GPU_4090 ||
                                 c->device_profile == Q36_GPU_5090 ||
                                 c->device_profile == Q36_GPU_PRO6000;
    ordered_long = ordered_profile && dec && long_turn && p->S > CC_ATTN_DEC_ROWS && p->S <= 64 && p->H == 16 &&
                   p->KVH == 2 && p->hd == 256 && c->major >= 8 && !getenv("COLI_CUDA_F2_MODE");
    /* This FP16 continuation uses the profile's one-pass Flash path with default settings. */
    const bool flash_profile = c->device_profile == Q36_GPU_5090 ||
                               c->device_profile == Q36_GPU_PRO6000 ||
                               c->device_profile == Q36_GPU_4090;
    const bool use_one_pass = flash_profile && sizeof(KT) == 2 && ordered_long && p->pos_base == 8880 && p->S == 35 &&
        !getenv("COLI_CUDA_PR13_FLASH_DEV") && !getenv("COLI_CUDA_ATTN_LONG_PLAIN") &&
        !getenv("COLI_CUDA_ATTN_DEC") && !getenv("COLI_CUDA_ATTN_DEC_GQA") && !getenv("COLI_CUDA_ATTN_DEC_TPP") &&
        !getenv("COLI_CUDA_CHAIN_FLASH") && !getenv("COLI_CUDA_CHAIN_FLASH2");
    const bool skip_ordered = use_one_pass && (c->device_profile == Q36_GPU_5090 || c->device_profile == Q36_GPU_PRO6000);
    if (ordered_long && !skip_ordered && fl > 0 && p->S >= fl && cc_attn_f2_fits(c, p, G)) {
        if (c->device_profile == Q36_GPU_4090 && use_one_pass && cc_uses_feature(c, Q36_FLASH_ATTN) &&
            p->has_gate && q == gate && cc_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0))
            return launched(c, "attn (tensor cores, one pass)");
        const int rc = cc_attn_long_f2<KT>(c, q, kc, vc, o, gate, p, G);
        if (rc) return rc > 0;
    }
#endif
    const int max_dec_rows = long_turn && !ordered_long ? 64 : CC_ATTN_DEC_ROWS;
    const bool dec_long = dec && long_turn && !ordered_long && p->S <= max_dec_rows;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const bool use_two_warps = c->device_profile == Q36_GPU_PRO6000 && skip_ordered;
    if (fl > 0 && p->S >= fl && !dec_long && p->sel_row <= 0 &&
        cc_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0, nullptr, use_two_warps))
        return launched(c, "attn (tensor cores, one pass)");
    if (fl > 0 && p->S >= fl && !dec_long && c->major >= 7 && p->sel_row <= 0 && 16 % G == 0 && (p->hd == 64 || p->hd == 128 || p->hd == 192 || p->hd == 256)) {   /* 192: MiMo-V2.6's heads */
        dim3 fg((unsigned)((p->S + 16 / G - 1) / (16 / G)), (unsigned)p->KVH);
        if (p->hd == 64) coli_launch(cc_attn_fk<64, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, nullptr, 0, 0);
        else if (p->hd == 128) coli_launch(cc_attn_fk<128, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, nullptr, 0, 0);
        else if (p->hd == 192) coli_launch(cc_attn_fk<192, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, nullptr, 0, 0);
        else if (((((size_t)p->k_off | (size_t)p->v_off) * sizeof(KT)) | (size_t)kc->d | (size_t)vc->d) % 16 == 0)   /* 16-byte loads */
            coli_launch(cc_attn_fk<256, KT, true>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, nullptr, 0, 0);
        else coli_launch(cc_attn_fk<256, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, nullptr, 0, 0);
        return launched(c, "attn (tensor cores)");
    }
#endif
    (void)fl;
    /* a decode's or a verify's rows over many positions: split over them (COLI_CUDA_ATTN_DEC=2: also
     * where a prompt chunk does not take cc_attn_fk, so tests and benches reach it on pre-Turing cards) */
    if (dec < 0) dec = read_decode_setting();
    int last = p->pos_base + p->S;
    /* only where a prompt chunk takes cc_attn_fk (f16 on the tensor cores): elsewhere a row's
     * bits do not depend on how a forward is cut into steps, and a prefix resumed answers as
     * the prompt recomputed does */
    int fk = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    /* or cc_attn_f2 (Qwen3.8-27B's six query heads a kv head: its decode read every position a
     * block a head, cc_attn_k) */
    fk = fl > 0 && ((c->major >= 7 && 16 % G == 0 && (p->hd == 64 || p->hd == 128 || p->hd == 256)) || cc_attn_f2_fits(c, p, G));
#endif
    /* a selection list's rows too (Qwen3.8's QSA: 24 heads of a verify's rows, cc_attn_k's block
     * a (head, row) walking up to its budget's positions, 104-144 us a layer on an RTX PRO 4000);
     * their bits then are not those the same rows get in a prompt chunk (cc_attn_gk, cc_attn_k's).
     * COLI_CUDA_ATTN_DEC_SEL=0 keeps cc_attn_k for them (read each call) */
    const int *sp = (const int *)fp(sel);
    int lists = 0;
    if (p->sel_row > 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_SEL"); lists = !(e && *e == '0') && sp; }
    if (dec && (p->sel_row <= 0 ? fk || dec == 2 : lists) && p->S <= max_dec_rows && last >= CC_ATTN_DEC_MIN) {
        /* each row as a decode step of it alone: its own blocks of positions (cc_attn_dec_len),
         * and the rows whose positions are fewer than CC_ATTN_DEC_MIN through cc_attn_k */
        int k = CC_ATTN_DEC_MIN - (p->pos_base + 1);
        if (k > 0) {
            CcAttn a = *p; a.S = k;
            coli_launch(cc_attn_k<KT>, dim3((unsigned)p->H, (unsigned)k), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, a, 0, nullptr, 0, 0);
            if (!launched(c, "attn")) return 0;
            CcAttn b = *p; b.S -= k; b.pos_base += k; b.q_off += k * p->q_row; b.o_off += k * p->o_row; b.g_off += k * p->g_row;
            if (b.sel_row > 0) b.sel_off += k * p->sel_row;
            return cc_attn_t<KT>(q, kc, vc, o, gate, sel, &b);
        }
        /* a KV head's query heads a block where cc_attn_decg_k takes them (offsets of whole float4s):
         * its rule counts four blocks a KV head; now also enabled for QSA selection lists (12x fewer K/V loads!). */
        int gq = p->k_off % 4 == 0 && p->v_off % 4 == 0 ? cc_decg_heads(G, p->hd) : 0, hc = gq ? 4 * p->KVH : p->H, nb = 1, max_L = 32;
        for (int r = 0; r < p->S; r++) {
            int n = p->pos_base + r + 1, L = cc_attn_dec_len(n, hc), m = (n + L - 1) / L;
            if (L > max_L) max_L = L;
            if (p->sel_row > 0) {   /* a list's length is the device's: the most blocks any length up to the row's can take
                                     * (a row without a list, -1, its causal positions: m above) */
                int nl = n < p->sel_row - 1 ? n : p->sel_row - 1;
                int ml = cc_attn_s_blocks(nl, hc);
                if (ml > m) m = ml;
                if (nl > 0 && cc_attn_dec_len(nl, hc) > max_L) max_L = cc_attn_dec_len(nl, hc);
            }
            if (m > nb) nb = m;
        }
        size_t need = (size_t)p->S * p->H * nb * (p->hd + 4) * sizeof(float);
        if (need > c->adec_bytes) {   /* rare: the context past what it was; the frames before done first */
            if (c->capturing) { c->cap_broke = 1; return 0; }
            if (c->adec) {   /* retired, not freed: the frames before may still read it, and a sync here can deadlock a hybrid layer */
                if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "attn scratch")) return 0; cc_adec_reap(c); }
                c->adec_old[c->adec_n_old++] = c->adec;
            }
            c->adec = nullptr; c->adec_bytes = 0; c->adec_gen++;
            size_t want = need + need / 2;
            if (cudaMalloc((void **)&c->adec, want) == cudaSuccess) c->adec_bytes = want;
            else { c->adec = nullptr; (void)cudaGetLastError(); }
        }
        if (c->adec) {
            if (gq) cc_decg_launch(c, gq, fp(q), kvp<KT>(kc), kvp<KT>(vc), c->adec, *p, nb, 0, 0, hc, lists ? sp : nullptr, max_L);
            else coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)nb, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 0, nb, 0, nullptr, 0, 0, 0, lists ? sp : nullptr);
            coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 1, nb, 0, nullptr, 0, 0, hc, lists ? sp : nullptr);
            return launched(c, "attn (positions in blocks)");
        }
    }
    /* a prompt chunk's rows with a selection list on the tensor cores (cc_attn_f2 with sel, head dim
     * 256), from COLI_CUDA_CHAIN_FLASH rows: the lists' positions ascending, as cc_qsa writes them.
     * cc_attn_gk took 15.9 ms of a 2048-row chunk of Qwen3.8's on an RTX PRO 4000 (CUDA cores, f32).
     * COLI_CUDA_ATTN_SEL_TC=0 keeps cc_attn_gk below. Not bit-identical to it (f16 operands, one pass) */
    int stc = 1;   /* read each call, as COLI_CUDA_ATTN_DEC_SEL */
    { const char *e = getenv("COLI_CUDA_ATTN_SEL_TC"); stc = !(e && *e == '0'); }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (stc && fl > 0 && p->S >= fl && p->sel_row > 0 && p->hd == 256 && cc_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0, sp))
        return launched(c, "attn (tensor cores, a selection list)");
#endif
    /* a prompt chunk's rows with a selection list: a block per (kv head, row), cc_attn_gk, from
     * COLI_CUDA_ATTN_GROUPED rows (32; 0 = never) */
    static int gr = -1;
    if (gr < 0) { const char *e = getenv("COLI_CUDA_ATTN_GROUPED"); gr = e && *e ? atoi(e) : 32; if (gr < 0) gr = 0; }
    if (gr > 0 && p->sel_row > 0 && p->S >= gr && p->hd <= 256) {
        dim3 gg((unsigned)p->KVH, (unsigned)p->S);
#define CC_ATTN_G(GG) case GG: coli_launch(cc_attn_gk<GG, KT>, gg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p); \
                      return launched(c, "attn (a kv head's query heads a block)");
        switch (G) { CC_ATTN_G(2) CC_ATTN_G(4) CC_ATTN_G(6) CC_ATTN_G(8) CC_ATTN_G(12) CC_ATTN_G(16) default: break; }
#undef CC_ATTN_G
    }
    dim3 grid((unsigned)p->H, (unsigned)p->S);
    coli_launch(cc_attn_k<KT>, grid, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, 0, nullptr, 0, 0);
    return launched(c, "attn");
}
static int cc_attn(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    return cc_attn_t<float>(q, kc, vc, o, gate, sel, p);
}
static int cc_dnconv_tiled(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !in || !w || !ring || !out || !p || p->S < 1 || p->CD < 1 || p->CK < 2 || p->CK > 9) return 0;
    if (p->snap_row >= 0 && !snap) return 0;
    static int fast = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (fast < 0 || bench) { const char *e = getenv("COLI_CUDA_DNCONV_FAST"); fast = e && *e ? atoi(e) : 1; }
    if (fast == 1 && p->CK == 4 && p->order == 0 && p->snap_row < 0 && p->S > 64) {
        if ((p->CD & 3) == 0 && ((p->in_off | p->in_row | p->out_off | p->out_row | p->w_off | p->ring_off) & 3) == 0) {
            dim3 g(grid1((size_t)(p->CD / 4), 128), grid1((size_t)p->S, 32));
            cc_dnconv_f4_k<32><<<g, 128, 0, c->stream>>>(fp(in), fp(w), fpw(ring), fpw(out), *p);
        } else {
            dim3 g(grid1((size_t)p->CD, 128), grid1((size_t)p->S, 64));
            cc_dnconv_tiled_k<<<g, 128, 0, c->stream>>>(fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p, 1);
        }
    } else {
        cc_dnconv_tiled_k<<<grid1((size_t)p->CD, 64), 64, 0, c->stream>>>(fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p, fast != 0);
    }
    return launched(c, "dnconv");
}
static int cc_dnrec_prepared(CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !cv || !ab || !z || !st || !prm || !y || !p || p->S < 1 || p->VH < 1 || p->KH < 1 || p->VH % p->KH ||
        p->VD < 1 || p->VD > 128) return 0;
    if (p->snap_row >= 0 && !snap) return 0;
    const float *a = fp(cv), *b = fp(ab), *zz = fp(z), *pr = fp(prm);
    if (p->y_off != 0) cc_down_access(y);
    float *s = fpw(st), *yy = p->y_off == 0 ? fpw(y) : (float *)fp(y), *sn = fpw(snap);
    if (p->y_off != 0) (void)fpw(y);
    if (p->snap_row < 0)
        cc_dnrec_prepared_k<128, 1, false><<<(unsigned)p->VH, 128, 0, c->stream>>>(a, b, zz, s, pr, yy, sn, *p);
    else
        cc_dnrec_prepared_k<128, 1, true><<<(unsigned)p->VH, 128, 0, c->stream>>>(a, b, zz, s, pr, yy, sn, *p);
    return launched(c, "dnrec");
}
static int cc_dnconv(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !in || !w || !ring || !out || !p || p->S < 1 || p->CD < 1 || p->CK < 2 || p->CK > 9) return 0;
    if ((p->snap_row >= 0 || p->snap_n > 0) && !snap) return 0;
    if (p->snap_n > 0 && (p->snap_row >= 0 || p->snap_n > p->S || p->snap_off % 2 || ((size_t)p->snap_off + 2 * (size_t)p->snap_n) * 4 > snap->bytes)) return 0;
    if (p->snap_n > 0 && c->down_seq != c->down_joined && !cc_join_down(c)) return 0;
    if (cc_uses_feature(c, Q36_DNCONV) && p->order != 2 && p->snap_n == 0)
        return cc_dnconv_tiled(in, w, ring, out, snap, p);
    if (!c->device_profile && p->CK == 4 && p->order != 2) {   /* a profile without Q36_DNCONV keeps the kernels below */
        if (p->S <= 16 && p->snap_n == 0) {
            const unsigned g = grid1((size_t)p->CD, 64);
            if (p->order == 0) coli_launch(cc_dnconv_ck4_k<false, 0>, g, 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p);
            else               coli_launch(cc_dnconv_ck4_k<false, 1>, g, 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p);
            return launched(c, "dnconv");
        }
        if (p->S > 16 && p->S <= 65535 * 32 && p->snap_n == 0 && c->major >= 8 && in != out &&
            ((p->CD | p->in_off | p->in_row | p->out_off | p->out_row | p->w_off) & 3) == 0 &&
            (((uintptr_t)in->d | (uintptr_t)out->d | (uintptr_t)w->d) & 15) == 0) {
            dim3 g(grid1((size_t)(p->CD / 4), 128), grid1((size_t)p->S, 32));
            if (p->snap_row >= 0) {
                if (p->order == 0) coli_launch(cc_dnconv_f4_k<32, 0, true>, g, 128, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), *p, fpw(snap));
                else               coli_launch(cc_dnconv_f4_k<32, 1, true>, g, 128, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), *p, fpw(snap));
            } else {
                if (p->order == 0) coli_launch(cc_dnconv_f4_k<32, 0, false>, g, 128, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), *p, (float *)nullptr);
                else               coli_launch(cc_dnconv_f4_k<32, 1, false>, g, 128, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), *p, (float *)nullptr);
            }
            return launched(c, "dnconv");
        }
    }
    if (p->S > 1 && p->S < 65536 && p->snap_n == 0) {   /* a prompt's rows apart, then the ring past them */
        dim3 g((unsigned)((p->CD + 127) / 128), (unsigned)p->S);
        coli_launch(cc_dnconv_rows_k, g, 128, 0, c->stream, fp(in), fp(w), fp(ring), fpw(out), *p);
        coli_launch(cc_dnconv_ring_k, grid1((size_t)p->CD, 128), 128, 0, c->stream, fp(in), fpw(ring), fpw(snap), *p);
        return launched(c, "dnconv");
    }
    if (p->snap_n > 0) coli_launch(cc_dnconv_k<true>, grid1((size_t)p->CD, 64), 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p);
    else coli_launch(cc_dnconv_k<false>, grid1((size_t)p->CD, 64), 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p);
    return launched(c, "dnconv");
}
static int cc_dnrec(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !cv || !ab || !z || !st || !prm || !y || !p || p->S < 1 || p->VH < 1 || p->KH < 1 || p->VH % p->KH ||
        p->VD < 1 || p->VD > 128) return 0;
    if ((p->snap_row >= 0 || p->snap_n > 0) && !snap) return 0;
    if (p->snap_n > 0 && (p->snap_row >= 0 || p->snap_n > p->S || p->snap_off % 2 || ((size_t)p->snap_off + 2 * (size_t)p->snap_n) * 4 > snap->bytes)) return 0;
    if (p->snap_n > 0 && c->down_seq != c->down_joined && !cc_join_down(c)) return 0;
    const bool prepare_recurrence = cc_uses_feature(c, Q36_DNREC) && p->snap_n == 0 && KD == 128 && p->VD == 128;
    if (prepare_recurrence && p->S < CC_DNREC_ROWS)
        return cc_dnrec_prepared(cv, ab, z, st, prm, y, snap, p);
    const float *a = fp(cv), *b = fp(ab), *zz = fp(z), *pr = fp(prm);
    float *s = fpw(st), *yy = fpw(y), *sn = fpw(snap);
    if (p->snap_n > 0) goto one;   /* a verify's rows with their copies: one block a head, the rows in order */
    static int rows_on = -1;
    if (rows_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_ROWS"); rows_on = !(e && *e == '0'); }
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))   /* HIP keeps cc_dnrec_rows_k */
    static int split_on = -1;
    if (split_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_SPLIT"); split_on = !(e && *e == '0'); }
    /* COLI_CUDA_DNREC_SPLIT=0: cc_dnrec_rows_k. COLI_CUDA_DNREC_CFG=PC (tests): P threads over C columns */
    static int cfg_env = -2;
    if (cfg_env == -2) { const char *e = getenv("COLI_CUDA_DNREC_CFG"); cfg_env = e ? atoi(e) : -1; }
    if (rows_on && split_on && p->S >= CC_DNREC_ROWS && (KD == 64 || KD == 128) && p->VD % 4 == 0 &&
        p->cv_row % 4 == 0 && p->cv_off % 4 == 0 && p->Ktot % 4 == 0) {
        const int cfg = cfg_env >= 0 ? cfg_env : (c->sm_count >= 120 ? 81 : (c->sm_count >= 64 ? 82 : 84));
        const int R_use = cfg_env >= 0 ? 16 : (c->sm_count >= 64 ? 8 : 16);
        const int P = cfg / 10, C = cfg % 10, cb = 128 / (P ? P : 1) * C;   /* a block's columns */
        const size_t nq = (size_t)p->S * 2 * p->KH * KD, nbd = (size_t)p->S * p->VH * 2;
        float *qk = cc_dn_tmp_get(c, (nq + nbd) * sizeof(float));
        if (!qk) goto rows;
        {
            const int nvb = (p->S * 2 * p->KH + 3) / 4, nbb = (p->S * p->VH + 127) / 128;
            /* The tiled recurrence prepares the same q/k and beta/decay arrays in a different grid.
             * Keep the standard split-column dot products and sequential state updates. */
            if (prepare_recurrence) cc_dnrec_prep_k<<<grid1((size_t)p->S * 2 * p->KH, 8), 256, 0, c->stream>>>(a, b, pr, qk, *p);
            else coli_launch(cc_dnprep_k, (unsigned)(nvb + nbb), 128, 0, c->stream, a, b, pr, qk, qk + nq, KD, nvb, *p);
            dim3 g((unsigned)p->VH, (unsigned)((p->VD + cb - 1) / cb));
            #define CC_DS(R_, P_, C_) do { if (KD == 64) coli_launch(cc_dnrec_split_k<64, R_, P_, C_>, g, 128, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p); \
                                            else coli_launch(cc_dnrec_split_k<128, R_, P_, C_>, g, 128, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p); } while (0)
            if (R_use == 8) {
                if (cfg == 81) CC_DS(8, 8, 1);
                else CC_DS(8, 8, 2);
            } else {
                switch (cfg) {
                case 81: CC_DS(16, 8, 1); break;   case 82: CC_DS(16, 8, 2); break;   case 84: CC_DS(16, 8, 4); break;
                case 162: CC_DS(16, 16, 2); break; case 41: CC_DS(16, 4, 1); break;
                case 42: CC_DS(16, 4, 2); break;   default: CC_DS(16, 8, 4); break;
                }
            }
            #undef CC_DS
        }
        if (!launched(c, "dnrec split")) return 0;
        if (prepare_recurrence) cc_dnrec_norm_k<1><<<grid1((size_t)p->S * p->VH, 8), 256, 0, c->stream>>>(zz, pr, yy, *p);
        else coli_launch(cc_dnnorm_k, (unsigned)((p->S * p->VH + 3) / 4), 128, 0, c->stream, zz, pr, yy, *p);
        return launched(c, "dnrec norm");
    }
rows:
#endif
    if (rows_on && p->S >= CC_DNREC_ROWS) {   /* a prompt chunk's rows, a block at a time */
        switch (KD) {
        case 4:   coli_launch(cc_dnrec_rows_k<4, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 8:   coli_launch(cc_dnrec_rows_k<8, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 16:  coli_launch(cc_dnrec_rows_k<16, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 32:  coli_launch(cc_dnrec_rows_k<32, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 64:  coli_launch(cc_dnrec_rows_k<64, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 128: coli_launch(cc_dnrec_rows_k<128, 16>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        case 256: coli_launch(cc_dnrec_rows_k<256, 8>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); return launched(c, "dnrec rows");
        default: return 0;
        }
    }
one:
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
    {   /* COLI_CUDA_DNREC_SMEM=0: disable smem (default smem on sm_80+ KD 128/256; =2 opt-in vsplit) */
        static int sm_env = -2, sm_test = -1;
        if (sm_test < 0) sm_test = getenv("COLI_CUDA_CHAIN_TEST") != nullptr || getenv("COLI_CUDA_CHAIN_BENCH") != nullptr;
        if (sm_env == -2 || sm_test) {
            const char *e = getenv("COLI_CUDA_DNREC_SMEM");
            sm_env = (e && *e) ? atoi(e) : -1;
        }
        if (sm_env != 0 && (KD == 128 || KD == 256)) {
            if (sm_env == 2 && c->major >= 8 && yy != a && yy != zz && yy != b && yy != pr &&
                (p->S == 1 || p->y_row >= p->VH * p->VD)) {
                const dim3 vg((unsigned)p->VH, (unsigned)((p->VD + 31) / 32));
                const unsigned ng = (unsigned)(p->S * p->VH);
                if (KD == 128) cc_dnrec_vsplit_launch<128>(vg, ng, c->stream, a, b, zz, s, pr, yy, sn, *p);
                else           cc_dnrec_vsplit_launch<256>(vg, ng, c->stream, a, b, zz, s, pr, yy, sn, *p);
                return launched(c, "dnrec vsplit");
            }
            if ((sm_env == 1 || (sm_env < 0 && c->major >= 8)) &&
                (KD == 128 ? cc_dnrec_sm_launch<128>((unsigned)p->VH, c->stream, a, b, zz, s, pr, yy, sn, *p)
                           : cc_dnrec_sm_launch<256>((unsigned)p->VH, c->stream, a, b, zz, s, pr, yy, sn, *p)))
                return launched(c, "dnrec sm");
        }
    }
#endif
#define CC_DR(KD_) do { if (p->snap_n > 0) coli_launch(cc_dnrec_k<KD_, true>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); \
                        else coli_launch(cc_dnrec_k<KD_, false>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p); } while (0)
    switch (KD) {
    case 4:   CC_DR(4); break;
    case 8:   CC_DR(8); break;
    case 16:  CC_DR(16); break;
    case 32:  CC_DR(32); break;
    case 64:  CC_DR(64); break;
    case 128: CC_DR(128); break;
    case 256: CC_DR(256); break;
    default: return 0;
    }
#undef CC_DR
    return launched(c, "dnrec");
}
/* CC_EW_HC_APPLY four elements a thread (D a multiple of 4, the offsets of whole float4s): the four of a stream's
 * segment share its a, b's four are contiguous, the same y += a * b each (the same contraction, the same bits) */
__global__ static void cc_hcapply4_k(float *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b, CcEw p) {
    COLI_PDL_WAIT();
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= p.n) return;
    const int W = p.C * p.D;
    const int r = (int)(i / W), rem = (int)(i - (long long)r * W), k = rem / p.D, d = rem - k * p.D;
    const float av = a[p.a_off + r * p.C + k];
    float4 yv = *reinterpret_cast<float4 *>(y + p.y_off + i);
    const float4 bv = *reinterpret_cast<const float4 *>(b + p.b_off + r * p.D + d);
    yv.x += av * bv.x; yv.y += av * bv.y; yv.z += av * bv.z; yv.w += av * bv.w;
    *reinterpret_cast<float4 *>(y + p.y_off + i) = yv;
}
/* CC_EW_COMBINE_HC_APPLY four elements a thread (cc_hcapply4_k's layout): each element cc_ew_k's op 14, the same
 * expressions (the same contractions, the same bits), the row's gate once */
__global__ static void cc_combapply4_k(float *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b,
                                       const float *__restrict__ c, const float *__restrict__ e, CcEw p) {
    COLI_PDL_WAIT();
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= p.n) return;
    const int W = p.C * p.D;
    const int r = (int)(i / W), rem = (int)(i - (long long)r * W), k = rem / p.D, d = rem - k * p.D;
    float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
    if (p.flags & 1) t = *reinterpret_cast<const float4 *>(b + p.b_off + r * p.D + d);
    if (p.flags & 2) {
        const float g = (p.flags & 4) ? cc_sig(e[p.e_off + r * p.e_row]) : 1.f;
        const float4 cv = *reinterpret_cast<const float4 *>(c + p.c_off + r * p.D + d);
        t.x = t.x + g * cv.x; t.y = t.y + g * cv.y; t.z = t.z + g * cv.z; t.w = t.w + g * cv.w;
    }
    const float av = a[p.a_off + r * p.C + k];
    float4 yv = *reinterpret_cast<float4 *>(y + p.y_off + i);
    yv.x += av * t.x; yv.y += av * t.y; yv.z += av * t.z; yv.w += av * t.w;
    *reinterpret_cast<float4 *>(y + p.y_off + i) = yv;
}
static int cc_ew(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !y || !p || p->n < 1) return 0;
    switch (p->op) {
    case CC_EW_ADD: case CC_EW_SWIGLU: if (!a || !b) return 0; break;
    case CC_EW_COMBINE: if (!(p->flags & 8) && !a) return 0; if ((p->flags & 1) && !b) return 0;
                        if ((p->flags & 2) && !cb) return 0; if ((p->flags & 4) && !e) return 0; if (p->D < 1) return 0; break;
    case CC_EW_HC_LOW: case CC_EW_HC_INJ: case CC_EW_SCALE: case CC_EW_F16: if (!a) return 0; break;
    case CC_EW_HC_MIX: case CC_EW_HC_APPLY: if (!a || !b || p->D < 1 || p->C < 1) return 0; break;
    case CC_EW_GATE_ADD: if (!a || !b || !e || p->D < 1) return 0; break;
    /* Muse Spark's attention gate and residual gate: the kernel has had them since the
     * chain took Muse (cc_muse), but this switch refused them, so its every forward fell
     * back to the host's step (tests/test_cuda_ew_ops_source.py) */
    case CC_EW_SIGMUL: if (!a || !b) return 0; break;
    case CC_EW_RESGATE: if (!a || !b || !cb || !e || p->D < 1) return 0; break;
    case CC_EW_HEADGATE: if (!a || !b || p->D < 1) return 0; break;   /* LFM3's gate a head (cc_lfm3) */
    case CC_EW_LOOPGATE: if (!a || !b || !cb || !e) return 0; break;  /* Inkling-2-Mini's loop gate */
    case CC_EW_RELU2: if (!a) return 0; break;                        /* Ergo's MLPs */
    case CC_EW_COMBINE_HC_APPLY:
        if (!a || p->D < 1 || p->C < 1) return 0;
        if ((p->flags & 1) && !b) return 0;
        if ((p->flags & 2) && !cb) return 0;
        if ((p->flags & 4) && !e) return 0;
        break;
    default: return 0;
    }
    static int vec = -1;   /* COLI_CUDA_EW_VEC=0: HC_APPLY an element a thread too */
    if (vec < 0) { const char *ev = getenv("COLI_CUDA_EW_VEC"); vec = !(ev && *ev == '0'); }
    if (vec && p->op == CC_EW_HC_APPLY && p->n % 4 == 0 && p->D % 4 == 0 && p->y_off % 4 == 0 && p->b_off % 4 == 0 &&
        !((uintptr_t)y->d & 15) && !((uintptr_t)b->d & 15)) {
        coli_launch(cc_hcapply4_k, grid1((size_t)p->n / 4, 256), 256, 0, c->stream, fpw(y), fp(a), fp(b), *p);
        return launched(c, "hc apply");
    }
    if (vec && p->op == CC_EW_COMBINE_HC_APPLY && p->n % 4 == 0 && p->D % 4 == 0 && p->y_off % 4 == 0 && !((uintptr_t)y->d & 15) &&
        (!(p->flags & 1) || (p->b_off % 4 == 0 && !((uintptr_t)b->d & 15))) && (!(p->flags & 2) || (p->c_off % 4 == 0 && !((uintptr_t)cb->d & 15)))) {
        coli_launch(cc_combapply4_k, grid1((size_t)p->n / 4, 256), 256, 0, c->stream, fpw(y), fp(a), fp(b), fp(cb), fp(e), *p);
        return launched(c, "combine and hc apply");
    }
    coli_launch(cc_ew_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fpw(y), fp(a), fp(b), fp(cb), fp(e), *p);
    return launched(c, "ew");
}
static int cc_ew_norm(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, CcBuf *yn, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !y || !a || !yn || !pe || !p || p->nseg < 1 || p->D < 1) return 0;
    const bool hc = pe->op == CC_EW_HC_APPLY || pe->op == CC_EW_COMBINE_HC_APPLY;
    /* the norm reads y's rows as ew wrote them: a segment a row (or C hyper-streams per row), no prescale */
    if (hc) {
        if (pe->C < 1 || p->per_row != pe->C || p->x_off != pe->y_off || p->x_row != pe->C * p->D ||
            p->x_seg != p->D || pe->D != p->D || pe->n != p->nseg * p->D || (p->flags & CC_NORM_PRESCALE)) return 0;
    } else {
        if (p->per_row != 1 || p->x_off != pe->y_off || p->x_row != p->D || pe->D != p->D ||
            pe->n != p->nseg * p->D || (p->flags & CC_NORM_PRESCALE)) return 0;
    }
    if (!(p->flags & CC_NORM_NOW) && !w) return 0;
    switch (pe->op) {
    case CC_EW_ADD: if (!b || ((pe->flags & 4) && (!e || !w || p->D > 2048))) return 0; break;
    case CC_EW_COMBINE: if ((pe->flags & 1) && !b) return 0; if ((pe->flags & 2) && !cb) return 0;
                        if ((pe->flags & 4) && !e) return 0; break;
    case CC_EW_HC_APPLY: if (!b) return 0; break;
    case CC_EW_COMBINE_HC_APPLY: if ((pe->flags & 1) && !b) return 0; if ((pe->flags & 2) && !cb) return 0;
                                 if ((pe->flags & 4) && !e) return 0; break;
    default: return 0;
    }
    const bool req_skip_yn = p->eps < 0.f;
    CcNorm pn = *p;
    if (req_skip_yn) pn.eps = -pn.eps;
    static int skip_yn_on = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (skip_yn_on < 0 || bench) { const char *e = getenv("COLI_CUDA_NORM_SKIP_Y"); skip_yn_on = !(e && *e == '0'); }
    float *yy = fpw(y), *yyn = fpw(yn), *ee = (pe->op == CC_EW_ADD && (pe->flags & 4)) ? fpw(e) : (float *)fp(e);
    const bool skip_yn = req_skip_yn && skip_yn_on && getenv("COLI_CUDA_DENSE_BM") == nullptr;
    int8_t *xq = nullptr; float *xs = nullptr;
    if (!cc_pack_float_norm(c) && pn.D == 2048 && pn.per_row == 1 && !(pn.flags & 8) &&
        ((pe->a_off | pe->b_off | pe->c_off | pe->y_off | pn.w_off) & 3) == 0 &&
        pn.y_off == 0 && pn.y_row == pn.D && pn.y_seg == pn.D)
        coli_cuda_qx_prepare(c->device, yyn, pn.nseg, pn.D, &xq, &xs, 0, (int)skip_yn);
    if (xq) {
        if (skip_yn)
            cc_ew_norm_k<2><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(yy, fp(a), fp(b), fp(cb), ee, *pe, fp(w), yyn, pn, xq, xs);
        else
            cc_ew_norm_k<1><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(yy, fp(a), fp(b), fp(cb), ee, *pe, fp(w), yyn, pn, xq, xs);
    } else {
        cc_ew_norm_k<0><<<grid1((size_t)pn.nseg, 1), 256, 0, c->stream>>>(yy, fp(a), fp(b), fp(cb), ee, *pe, fp(w), yyn, pn);
    }
    return launched(c, "ew_norm");
}
static int cc_qsa(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, const CcQsa *p) {
    CcCtx *c = live();
    if (!c || !src || !pk || !p || p->ID < 1 || p->ID > 256 || p->R < 1) return 0;
    if (p->mode == 0) {
        if (!w || !cs || p->nb < 1 || 2 * p->half_ > p->ID) return 0;
        coli_launch(cc_qsa_k, (unsigned)p->nb, 128, 0, c->stream, fp(src), fp(w), fpw(pk), fp(cs), nullptr, nullptr, *p);
    } else if (p->mode == 1) {
        if (!sc || !sel || p->S < 1 || p->IQ < 1 || p->nbmax < 1 || p->sel_row < 1) return 0;
        const int mb = (p->pos_base + p->S) / p->R;   /* the last row's blocks, the most */
        int st = 1;   /* COLI_CUDA_QSA_TILES=0: a thread a (row, block) for every chunk (read each call) */
        { const char *e = getenv("COLI_CUDA_QSA_TILES"); st = !(e && *e == '0'); }
        /* the pooled keys the tiles read past the last row's blocks are the buffer's (nbmax of them) */
        static int fast = -1;   /* COLI_CUDA_QSA_FAST (on): a decode step's scores in staged tiles, the selections on 256 threads */
        if (fast < 0) { const char *e = getenv("COLI_CUDA_QSA_FAST"); fast = !(e && *e == '0'); }
        const size_t sd = ((size_t)32 * (p->ID + 1) + (size_t)p->IQ * p->ID) * 4;
        if (st && p->S >= 32 && mb > 0 && (size_t)((mb + CC_QST - 1) / CC_QST * CC_QST) * p->ID * 4 <= pk->bytes - (size_t)p->pk_off * 4)
            coli_launch(cc_qsa_score_t, dim3((unsigned)((mb + CC_QST - 1) / CC_QST), (unsigned)((p->S + CC_QST - 1) / CC_QST)), 256, 0, c->stream,
                        fp(src), fp(pk), fpw(sc), *p);
        else if (fast && p->IQ <= CC_QSA_IQ_MAX && sd <= 48 * 1024)
            coli_launch(cc_qsa_score_d, dim3((unsigned)(((mb > 0 ? mb : 1) + 31) / 32), (unsigned)p->S), 128, sd, c->stream, fp(src), fp(pk), fpw(sc), *p);
        else if (p->ID <= 256 && (p->ID & 3) == 0 && (p->q_off & 3) == 0 && (p->q_row & 3) == 0 && (p->pk_off & 3) == 0)
            coli_launch(cc_qsa_score_v4_k, dim3((unsigned)(((mb > 0 ? mb : 1) + 15) / 16), (unsigned)p->S), 128, 0, c->stream, fp(src), fp(pk), fpw(sc), *p);
        else
            coli_launch(cc_qsa_score_k, dim3((unsigned)(((mb > 0 ? mb : 1) + 127) / 128), (unsigned)p->S), 128, 0, c->stream, fp(src), fp(pk), fpw(sc), *p);
        if (fast && mb <= 8192) {   /* the scores in shared memory up to 8192 blocks (32 KiB) */
            const int cap = mb > 0 ? mb : 1;
            coli_launch(cc_qsa_sel_k, (unsigned)p->S, 256, (size_t)cap * 4, c->stream, (const float *)fp(sc), (int *)sel->d, *p, cap);
        }
        else if (fast) coli_launch(cc_qsa_sel_w_k, (unsigned)p->S, 256, 0, c->stream, (const float *)fp(sc), (int *)sel->d, *p);   /* past them: warp ballots */
        else coli_launch(cc_qsa_k, (unsigned)p->S, 128, 0, c->stream, fp(src), nullptr, fpw(pk), nullptr, fpw(sc), (int *)sel->d, *p);
    } else return 0;
    return launched(c, "qsa");
}
static int cc_ple(CcBuf *keys, CcBuf *hyp, CcBuf *val, CcBuf *prm, CcBuf *gated, CcBuf *normv, CcBuf *conv, CcBuf *ring, const CcPle *p) {
    CcCtx *c = live();
    if (!c || !hyp || !gated || !normv || !p || p->S < 1 || p->C < 1 || p->H < 1) return 0;
    if (p->mode == 0) {
        if (!keys || !val || !prm) return 0;
        coli_launch(cc_ple_k, (unsigned)(p->S * p->C), 256, 0, c->stream, fp(keys), fpw(hyp), fp(val), fp(prm), fpw(gated), fpw(normv), nullptr, nullptr, *p);
    } else if (p->mode == 1) {
        if (!conv || !ring || p->CK < 2 || (p->CK - 1) * p->NG > 32) return 0;
        coli_launch(cc_ple_k, grid1((size_t)p->C * p->H, 256), 256, 0, c->stream, nullptr, fpw(hyp), nullptr, nullptr, fpw(gated), fpw(normv), fp(conv), fpw(ring), *p);
    } else return 0;
    return launched(c, "ple");
}
static int cc_route(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, const CcRoute *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !l || !ids || !w || !p || p->S < 1 || p->E < 1 || p->E > CC_ROUTE_EMAX || p->K < 1 || p->K > CC_ROUTE_KMAX ||
        p->K > p->E || p->kind < 0 || p->kind > 2 || p->has_bias < 0 || p->has_bias > 2 || (p->has_bias && !bias) || !(p->temp > 0.f) ||
        (p->n_group > 1 && (p->n_group > 64 || p->E % p->n_group || p->topk_group < 1 || p->topk_group > p->n_group))) return 0;
    if (p->n_group < 0 && (p->n_group != -1 || p->has_bias || !bias || p->b_off < 0 ||
                           (size_t)(p->b_off + p->S * p->K) * 4 > bias->bytes)) return 0;   /* the picks given */
    if ((size_t)(p->l_off + (p->S - 1) * p->l_row + p->E) * 4 > l->bytes || (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4 > w->bytes) return 0;
    if (p->E == 256 && p->K <= 32 && (p->kind == 0 || p->kind == 1) && p->n_group >= 0 && p->n_group <= 1) {
        const char *e = getenv("COLI_CUDA_ROUTE_FAST");
        const bool fast = e ? *e != '0' : (!c->device_profile || (c->kernel_mask & Q36_EXPERT_ROUTE) != 0);
        if (fast) {
            /* COLI_CUDA_ROUTE_WARP (on): a warp a row, the same picks and weights (cc_route_256w_k) */
            static int warp = -1;
            if (warp < 0) { const char *ew = getenv("COLI_CUDA_ROUTE_WARP"); warp = !(ew && *ew == '0'); }
            if (warp) coli_launch(cc_route_256w_k, (unsigned)p->S, 32, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p,
                                  (int *)nullptr, (float *)nullptr, (const float *)nullptr, (float *)nullptr, 0, (volatile unsigned *)nullptr, 0u);
            else coli_launch(cc_route_256_k, (unsigned)p->S, 256, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
            return launched(c, "route");
        }
    }
    if (p->n_group <= 1 && p->E <= 512) {
        const char *e = getenv("COLI_CUDA_ROUTE_FAST");
        if (e ? *e != '0' : !c->device_profile || (c->kernel_mask & Q36_EXPERT_ROUTE)) {   /* a profile: its mask, as above */
            const int wpb = p->S < 8 ? p->S : 8;
            const unsigned g = (unsigned)((p->S + 7) / 8), b = (unsigned)(wpb * 32);
            if (p->E <= 64)       coli_launch(cc_route_warp_k<2>,  g, b, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
            else if (p->E <= 128) coli_launch(cc_route_warp_k<4>,  g, b, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
            else if (p->E <= 256) coli_launch(cc_route_warp_k<8>,  g, b, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
            else                  coli_launch(cc_route_warp_k<16>, g, b, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
            return launched(c, "route");
        }
    }
    coli_launch(cc_route_k, (unsigned)p->S, 256, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p);
    return launched(c, "route");
}
/* cc_route's picks into ids and w and, at the same offsets, into ids2 and w2 (a decode step's routes for the host's
 * books: the copies after a route, in the route's own kernel); with xd the S rows of nx floats of x into it and then,
 * with flag, the word v at its word (a copy and a cc_signal after the route, in the same kernel); -1 not taken */
static int cc_flush_on(int dev);
static int cc_route_dup(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *x, CcBuf *xd, int nx,
                        CcBuf *flag, size_t word, unsigned v, const CcRoute *p) {
    CcCtx *c = live(flag ? CC_ORDERED : CC_OVERLAP_DOWN);   /* a word joins the readbacks before it, as cc_signal */
    if (!c || !l || !ids || !w || !ids2 || !w2 || !p || p->S < 1 || p->S > 8 || p->E != 256 || p->K < 1 || p->K > 32 ||
        (p->kind != 0 && p->kind != 1) || p->n_group > 1 || p->has_bias < 0 || p->has_bias > 2 || (p->has_bias && !bias) || !(p->temp > 0.f))
        return -1;
    if ((xd && (!x || nx < 1 || (size_t)p->S * nx * 4 > x->bytes || (size_t)p->S * nx * 4 > xd->bytes)) ||
        (flag && (flag->kind != CC_DOWN || (word + 1) * 4 > flag->bytes))) return -1;
    const char *e = getenv("COLI_CUDA_ROUTE_FAST");
    if (!(e ? *e != '0' : (!c->device_profile || (c->kernel_mask & Q36_EXPERT_ROUTE) != 0))) return -1;
    static int warp = -1;
    if (warp < 0) { const char *ew = getenv("COLI_CUDA_ROUTE_WARP"); warp = !(ew && *ew == '0'); }
    if (!warp) return -1;
    const size_t ni = (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4, nw = (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4;
    if ((size_t)(p->l_off + (p->S - 1) * p->l_row + p->E) * 4 > l->bytes || ni > ids->bytes || ni > ids2->bytes || nw > w->bytes || nw > w2->bytes) return -1;
    cc_down_access(ids2); cc_down_access(w2);   /* as cc_copy's destination */
    if (xd) { cc_down_access(xd); (void)fp(x); }
    g_st.bytes_down += (size_t)p->S * p->K * 8 + (xd ? (size_t)p->S * nx * 4 : 0);
    static int wide = -1;   /* COLI_CUDA_ROUTE_COPY_WIDE=0: the rows' copy by each row's warp (a block of S warps) */
    if (wide < 0) { const char *ew = getenv("COLI_CUDA_ROUTE_COPY_WIDE"); wide = !(ew && *ew == '0'); }
    coli_launch(cc_route_256w_k, 1u, xd && wide ? 256u : 32u * (unsigned)p->S, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p, (int *)ids2->d, w2->d,
                xd ? (const float *)x->d : (const float *)nullptr, xd ? xd->d : (float *)nullptr, xd ? nx : 0,
                flag ? (volatile unsigned *)flag->d + word : (volatile unsigned *)nullptr, v);
    if (!launched(c, "route")) return 0;
    if (flag && cc_flush_on(c->device)) {   /* cc_signal's: the frame's work on its way to the card */
        const cudaError_t r = cudaStreamQuery(c->stream);
        if (r == cudaErrorNotReady) (void)cudaGetLastError();
        else if (!cc_ok(c, r, "signal flush")) return 0;
    }
    return 1;
}
/* cc_matmul of the router t then cc_route_dup, one launch (the backend's router_route_k: f32_gemv_k's sums, the routes by
 * the block that finishes last; xq: x's rows quantized on the way for the routed experts, cc_moe_xq's). Where cc_matmul
 * would launch f32_gemv_k (an f32 matrix, no device profile) and cc_route_dup takes the routes; -1 not taken. A decode
 * step's router on an RTX PRO 4000 ran in ~7 us and its route waited for it in a launch of its own.
 * COLI_CUDA_ROUTER_ROUTE=0: the two calls */
extern "C" int coli_cuda_router_route_async(const ColiCudaTensor *t, const float *x, float *l, const float *bias, int *ids, float *w,
                                            const CcRoute *p, int *ids2, float *w2, float *xd, int nx, volatile unsigned *flag, unsigned v,
                                            void *gxq, unsigned *count, void *stream);
static int cc_router_route(ColiCudaTensor *t, CcBuf *x, CcBuf *l, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *xd, int nx,
                           CcBuf *flag, size_t word, unsigned v, CcBuf *xq, const CcRoute *p) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ROUTER_ROUTE"); on = !(e && *e == '0'); }
    if (!on) return -1;
    CcCtx *c = live(flag ? CC_ORDERED : CC_OVERLAP_DOWN);
    if (!c || !t || !x || !l || !ids || !w || !p || (!ids2) != (!w2) || p->S < 1 || p->S > 8 || p->E != 256 || p->K < 1 || p->K > 32 ||
        (p->kind != 0 && p->kind != 1) || p->n_group > 1 || p->has_bias != 0 || !(p->temp > 0.f) || c->device_profile) return -1;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device || fmt != 0 || O != p->E || I < 1024) return -1;
    if ((size_t)p->S * I * 4 > x->bytes || (xd && (nx != I || (size_t)p->S * nx * 4 > xd->bytes)) ||
        (flag && (flag->kind != CC_DOWN || (word + 1) * 4 > flag->bytes)) ||
        (xq && (I % 128 || (size_t)p->S * cc_xq_row_bytes(I) > xq->bytes))) return -1;
    const char *e = getenv("COLI_CUDA_ROUTE_FAST");   /* cc_route_dup's gates */
    if (!(e ? *e != '0' : (!c->device_profile || (c->kernel_mask & Q36_EXPERT_ROUTE) != 0))) return -1;
    static int warp = -1;
    if (warp < 0) { const char *ew = getenv("COLI_CUDA_ROUTE_WARP"); warp = !(ew && *ew == '0'); }
    if (!warp) return -1;
    const size_t ni = (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4, nw = (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4;
    if ((size_t)(p->l_off + (p->S - 1) * p->l_row + p->E) * 4 > l->bytes || ni > ids->bytes || nw > w->bytes ||
        (ids2 && (ni > ids2->bytes || nw > w2->bytes))) return -1;
    if (!c->rr_count) {   /* its word, zeroed in the stream's order; never during a capture */
        if (c->capturing) return -1;
        void *cw = nullptr;
        if (cudaMalloc(&cw, 256) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
        if (!cc_ok(c, cudaMemsetAsync(cw, 0, 256, c->stream), "router count")) { cudaFree(cw); return 0; }
        c->rr_count = (unsigned *)cw;
    }
    cc_down_access(l);   /* as cc_matmul's output and cc_route_dup's destinations */
    if (ids2) { cc_down_access(ids2); cc_down_access(w2); }
    if (xd) cc_down_access(xd);
    (void)fp(x);
    g_st.matmuls++; g_st.ops++;
    g_st.bytes_down += ids2 ? (size_t)p->S * p->K * 8 : 0;
    g_st.bytes_down += xd ? (size_t)p->S * nx * 4 : 0;
    g_mm_last.x = nullptr;   /* no quantization of x kept for a matmul after it */
    const int r = coli_cuda_router_route_async(t, x->d, fpw(l), nullptr, (int *)fpw(ids), fpw(w), p, ids2 ? (int *)ids2->d : nullptr,
                                               ids2 ? w2->d : nullptr, xd ? xd->d : nullptr, xd ? nx : 0,
                                               flag ? (volatile unsigned *)flag->d + word : (volatile unsigned *)nullptr, v,
                                               xq ? (void *)fpw(xq) : nullptr, c->rr_count, (void *)c->stream);
    if (r < 0) return -1;
    if (!r) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; return 0; }
    if (!launched(c, "router and routes")) return 0;
    if (flag && cc_flush_on(c->device)) {   /* cc_signal's: the frame's work on its way to the card */
        const cudaError_t q = cudaStreamQuery(c->stream);
        if (q == cudaErrorNotReady) (void)cudaGetLastError();
        else if (!cc_ok(c, q, "signal flush")) return 0;
    }
    return 1;
}
extern "C" int coli_cuda_moe_xq_async(int device, const CcExpert *tab, const float *x, const void *gxq, const int *ids, const float *w,
                                      float *hid, float *y, const float *hy, const CcMoe *p, void *stream);
static int cc_moe_x(CcBuf *tab, CcBuf *x, CcBuf *xq, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p);
static int cc_moe(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    return cc_moe_x(tab, x, nullptr, ids, w, hid, y, hy, p);
}
/* cc_moe with x's rows quantized already (xq: cc_router_route's, x's rows packed from its start), which a decode step's
 * GGUF experts read instead of quantizing x again: the same bits; xq too small or another layout: cc_moe */
static int cc_moe_xq(CcBuf *tab, CcBuf *x, CcBuf *xq, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    if (xq && p && (p->D % 128 || p->x_off || p->x_row != p->D || (size_t)p->S * cc_xq_row_bytes(p->D) > xq->bytes)) xq = nullptr;
    return cc_moe_x(tab, x, xq, ids, w, hid, y, hy, p);
}
static int cc_moe_x(CcBuf *tab, CcBuf *x, CcBuf *xq, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    CcCtx *c = cur();
    if (!c || !tab || !ids || !hid || !p || p->parts < 1 || p->parts > 3 || p->S < 1 || p->K < 1) return 0;
    if ((p->parts & 1) && !x) return 0;
    if ((p->parts & 2) && (!w || !y || (p->h_off >= 0 && !hy))) return 0;
    const int LS = p->lay_S > 0 ? p->lay_S : p->S;
    if (p->lay_S < 0 || p->lay_s0 < 0 || p->lay_s0 > LS - p->S || ((p->parts & 1) && (LS != p->S || p->lay_s0))) return 0;
    /* CC_INK2_MOE's (the scales' pairs inside the table's buffer; a prompt chunk's rows a GGUF's experts,
     * CC_INK2_MOE_ROWS, or int4, CC_INK2_MOE_ROWS_I4): refused here, not a lost device */
    if (p->act < 0 || p->act > 2 || p->esc_off < 0 || ((p->act || p->esc_off) && LS > CC_MOE_FRAME_ROWS && p->fmt < 100 && p->fmt != 4) ||
        (p->act == 1 && !(p->act_a > 0.f && p->act_b > 0.f)) || (p->act == 2 && !(p->act_a > 0.f)) ||
        (p->esc_off && (p->esc_off % 8 || p->E < 1 || (size_t)p->esc_off + (size_t)(p->t_off + p->E) * 8 > tab->bytes))) return 0;
    if (LS > CC_MOE_FRAME_ROWS && p->E < 1) return 0;
    const bool tiled_experts = cc_uses_feature(c, Q36_EXPERT_MATMUL) && p->fmt == 4 && p->gs == 64 && !p->act && !p->esc_off;
    const size_t hid_floats = hid->bytes / sizeof(float);
    if (tiled_experts) {
        if (p->D % 32 || p->I % 32 || p->act || !cc_moe_tiled_hid_fits(LS, p, hid_floats)) return 0;
        if (p->planar && (!cc_moe_tiled_layout(LS, p, x ? x->d : nullptr) ||
                          !coli_cuda_planar_rows(c->device, p->D, p->I))) return 0;
    } else if (hid_floats < cc_moe_hid_floats(LS, p->K, p->D, p->I, p->E)) return 0;
    if (!live(c, CC_OVERLAP_DOWN)) return 0;   /* a pending norm can launch here */
    g_st.ops++;
    if (tiled_experts) {
        if (!coli_cuda_qwen36_moe_async(c->device, (const CcExpert *)fp(tab), fp(x), (const int *)fp(ids), fp(w), fpw(hid),
                                       fpw(y), fp(hy), p, (void *)c->stream, hid_floats)) {
            if (c->capturing) c->cap_broke = 1; else c->lost = 1; return 0;
        }
        return 1;
    }
    if (p->fmt >= 100 && (p->parts & 1) && x && p->x_row == p->D) {
        const float *xp = fp(x) + p->x_off;
        const int hit = cc_bd_cache_hit(x, xp, p->S, p->D, c->stream);
        coli_cuda_bd_x_same(hit ? 1 : 2);
    } else {
        coli_cuda_bd_x_same(2);
    }
    const int mok = xq && (p->parts & 1)
        ? coli_cuda_moe_xq_async(c->device, (const CcExpert *)fp(tab), fp(x), (const void *)fp(xq), (const int *)fp(ids), fp(w),
                                 fpw(hid), fpw(y), fp(hy), p, (void *)c->stream)
        : coli_cuda_moe_async(c->device, (const CcExpert *)fp(tab), fp(x), (const int *)fp(ids), fp(w), fpw(hid), fpw(y), fp(hy), p,
                              (void *)c->stream);
    coli_cuda_bd_x_same(0);
    if (mok && p->fmt >= 100 && (p->parts & 1) && x && p->x_row == p->D && x != y && x != hid)
        cc_bd_cache_put(x, fp(x) + p->x_off, p->S, p->D, c->stream);
    if (!mok) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; cc_bd_cache_clear(); return 0; }
    return 1;
}
/* a hyper-connection read's up projection and mix (coli_cuda_tensor_gemm_hcmix_async): -1 not taken */
static int cc_matmul_hcmix(ColiCudaTensor *t, CcBuf *x, size_t x_off, CcBuf *hn, CcBuf *y, int n, int H, int C, float fc) {
    CcCtx *c = live();
    if (!c || !t || !x || !hn || !y || n < 1 || H < 1 || C < 1) return -1;
    int fmt = 0, I = 0, O = 0;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device || O != C * H ||
        (x_off + (size_t)n * I) * 4 > x->bytes || (size_t)n * O * 4 > hn->bytes || (size_t)n * H * 4 > y->bytes) return -1;
    const int r = coli_cuda_tensor_gemm_hcmix_async(t, fpw(y), fp(x) + x_off, fp(hn), n, H, C, fc, (void *)c->stream);
    if (r > 0) { g_st.ops++; g_st.matmuls++; return 1; }
    if (r == 0) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; }
    return r;
}
/* moe's parts 3 with down and the sums by slices of cols outputs (coli_cuda_moe_cols_async): -1 not
 * taken, the device as it was */
static int cc_moe_cols(CcBuf *tab, CcBuf *x, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, const CcMoe *p, int cols) {
    CcCtx *c = live();
    if (!c || !tab || !x || !ids || !w || !hid || !y || !p || p->parts != 3 || p->S < 1 || p->K < 1 || p->lay_S || p->lay_s0 ||
        p->h_off >= 0 || cols < 128 || cols % 128) return -1;
    if (cc_moe_hid_floats(p->S, p->K, cols < p->D ? cols : p->D, p->I, p->E) * 4 > hid->bytes ||
        (size_t)(p->x_off + (size_t)(p->S - 1) * p->x_row + p->D) * 4 > x->bytes ||
        (size_t)(p->y_off + (size_t)(p->S - 1) * p->y_row + p->D) * 4 > y->bytes) return -1;
    const int r = coli_cuda_moe_cols_async(c->device, (const CcExpert *)fp(tab), fp(x), (const int *)fp(ids), fp(w), fpw(hid), fpw(y), p,
                                           cols, (void *)c->stream);
    if (r > 0) { g_st.ops++; return 1; }
    if (r == 0) c->lost = 1;
    return r;
}
/* COLI_CUDA_FLUSH: whether the frame recorded up to a signal goes to the device at once. On
 * Windows' WDDM driver model, and in WSL2 (which drives the card through it), CUDA holds launches
 * back and sends them in batches. The host's spin on a signal's word then waited for a kernel
 * still in the batch, nothing on the device to run it; at 60 s the host gave up and synchronised,
 * which sent the batch, and the device spun on the wait for the host's rows that came next, at
 * 100% with the answer stopped (#2696). A stream query sends the batch. 1 always, 0 never; by
 * default Windows without the TCC driver and a Linux with /dev/dxg (WSL2), nowhere else. */
static int cc_flush_on(int dev) {
    static int on = -1;
    if (on >= 0) return on;
    const char *e = getenv("COLI_CUDA_FLUSH");
    if (e && *e) on = atoi(e) != 0;
    else {
#ifdef _WIN32
        int tcc = 0;
        on = cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev) != cudaSuccess || !tcc;
#else
        (void)dev;
        on = access("/dev/dxg", F_OK) == 0;
#endif
    }
    if (on) fprintf(stderr, "[chain] a signal for the host goes to the device at once (%s; COLI_CUDA_FLUSH=0 leaves it to the "
                            "driver's batches)\n", e && *e ? "COLI_CUDA_FLUSH" : "a driver that batches launches");
    return on;
}
static int cc_signal(CcBuf *flag, size_t word, unsigned v) {
    CcCtx *c = live();
    if (!c || !flag || flag->kind != CC_DOWN || (word + 1) * 4 > flag->bytes) return 0;
    cc_signal_k<<<1, 1, 0, c->stream>>>((volatile unsigned *)flag->d + word, v);
    if (!launched(c, "signal")) return 0;
    if (cc_flush_on(c->device)) {
        const cudaError_t r = cudaStreamQuery(c->stream);
        if (r == cudaErrorNotReady) (void)cudaGetLastError();   /* the frame still runs: no error to keep */
        else if (!cc_ok(c, r, "signal flush")) return 0;
    }
    return 1;
}
/* COLI_CUDA_HOST_WAIT_S: how long the device waits for the host's word (30 s; the word after it
 * says the device stopped waiting) */
static int cc_wait_host(CcBuf *flag, size_t word, unsigned v) {
    CcCtx *c = live();
    if (!c || !flag || flag->kind != CC_UP || (word + 2) * 4 > flag->bytes) return 0;
    static unsigned long long ns;
    if (!ns) {
        const char *e = getenv("COLI_CUDA_HOST_WAIT_S");
        const double s = e && *e && atof(e) > 0 ? atof(e) : 30.0;
        ns = (unsigned long long)(s * 1e9);
    }
    cc_wait_k<<<1, 1, 0, c->stream>>>((volatile unsigned *)flag->d + word, v, ns);
    return launched(c, "wait host");
}
static int cc_wait_host_if(CcBuf *flag, size_t word, unsigned v, CcBuf *tab, size_t t_off, CcBuf *ids, size_t i_off,
                           int nk, int E, CcBuf *hy, size_t hn) {
    CcCtx *c = live();
    if (!c || !flag || flag->kind != CC_UP || (word + 2) * 4 > flag->bytes || !tab || !ids || !hy || nk < 0 || E < 1 ||
        (t_off + (size_t)E) * sizeof(CcExpert) > tab->bytes || (i_off + (size_t)nk) * 4 > ids->bytes || hn * 4 > hy->bytes ||
        hn > 0x7fffffffu) return 0;
    static unsigned long long ns;
    if (!ns) {
        const char *e = getenv("COLI_CUDA_HOST_WAIT_S");
        const double s = e && *e && atof(e) > 0 ? atof(e) : 30.0;
        ns = (unsigned long long)(s * 1e9);
    }
    cc_wait_if_k<<<1, 256, 0, c->stream>>>((volatile unsigned *)flag->d + word, v, ns, (const CcExpert *)tab->d + t_off,
                                           (const int *)ids->d + i_off, nk, E, (float *)hy->d, (int)hn);
    return launched(c, "wait host if");
}
/* cc_wait_if_k and the backend's moe_sum_k in one kernel (a decode step's sum, no scales outside the matrices): the
 * step's routes looked up as the wait looks them up; one the host's, thread 0 of each block waits for its word and
 * the sum starts from the host's rows (hy), else from 0 (what the wait wrote there), then the device's slots in order:
 * the same sums, without the wait's launch and its zeros written over the bus */
__global__ static void __launch_bounds__(256) cc_moe_sum_wait_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids,
        const float *__restrict__ w, const float *__restrict__ hid, const float *__restrict__ hy, float *__restrict__ y, CcMoe p,
        volatile unsigned *f, unsigned v, unsigned long long ns) {
    COLI_PDL_WAIT();
    __shared__ int host;
    if (threadIdx.x == 0) host = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < p.S * p.K; j += blockDim.x) {   /* cc_wait_host_if's nk routes: the rows' slots at i_off */
        const int e = ids[p.i_off + (j / p.K) * p.i_row + j % p.K];
        if (e >= 0 && e < p.E && !tab[p.t_off + e].g) host = 1;
    }
    __syncthreads();
    if (host) {
        if (threadIdx.x == 0) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
            unsigned long long t0, t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            for (unsigned k = 1; *f < v; k++) {
                if (k & 1023u) continue;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                if (t - t0 > ns) { f[1] = v; break; }
            }
#else
            (void)ns;
            while (*f < v) { }
#endif
            __threadfence_system();
        }
        __syncthreads();
    }
    const int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const size_t dn = (size_t)p.S * p.K * p.I;
    float acc = host ? hy[p.h_off + (size_t)s * p.D + d] : 0.f;
    for (int k0 = 0; k0 < p.K; k0 += 8) {   /* moe_sum_k's: eight slots a pass, the sum in the slots' order */
        int e[8];
        bool on[8];
        float wk[8], hk[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) e[j] = k0 + j < p.K ? ids[p.i_off + s * p.i_row + k0 + j] : -1;
        #pragma unroll
        for (int j = 0; j < 8; j++) on[j] = e[j] >= 0 && tab[p.t_off + e[j]].g;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            wk[j] = on[j] ? w[p.w_off + s * p.w_row + k0 + j] : 0.f;
            hk[j] = on[j] ? hid[dn + (size_t)(s * p.K + k0 + j) * p.D + d] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) if (on[j]) acc += wk[j] * hk[j];
    }
    y[p.y_off + (size_t)s * p.y_row + d] = acc;
}
/* cc_wait_host_if(flag, word, v, tab, p->t_off, ids, p->i_off, S K, E, hy, S D) then cc_moe's parts 2 (hy at h_off 0) in one
 * kernel: a decode step's rows (S up to 8, routes S K contiguous at i_off, no scales outside the matrices, hid as this
 * call's parts 1 left it); -1 not taken (the caller's two calls) */
static int cc_moe_sum_wait(CcBuf *tab, CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *y, CcBuf *hy, CcBuf *flag, size_t word, unsigned v,
                           const CcMoe *p) {
    CcCtx *c = live();
    if (!c || c->device_profile || !tab || !ids || !w || !hid || !y || !hy || !flag || !p || flag->kind != CC_UP || (word + 2) * 4 > flag->bytes)
        return -1;
    if (p->act || p->parts != 2 || p->S < 1 || p->S > 8 || p->K < 1 || p->K > 32 || p->i_row != p->K || p->h_off != 0 || p->esc_off > 0 ||
        (p->lay_S > 0 && p->lay_S != p->S) || p->lay_s0 || p->E < 1 || p->D < 1) return -1;
    if ((size_t)(p->t_off + p->E) * sizeof(CcExpert) > tab->bytes || (size_t)(p->i_off + p->S * p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4 > w->bytes || (size_t)p->S * p->D * 4 > hy->bytes ||
        ((size_t)p->S * p->K * p->I + (size_t)p->S * p->K * p->D) * 4 > hid->bytes ||
        (size_t)(p->y_off + (p->S - 1) * p->y_row + p->D) * 4 > y->bytes) return -1;
    static unsigned long long ns;
    if (!ns) {
        const char *e = getenv("COLI_CUDA_HOST_WAIT_S");
        const double sec = e && *e && atof(e) > 0 ? atof(e) : 30.0;
        ns = (unsigned long long)(sec * 1e9);
    }
    const dim3 g((unsigned)((p->D + 255) / 256), (unsigned)p->S);
    coli_launch(cc_moe_sum_wait_k, g, 256, 0, c->stream, (const CcExpert *)tab->d, (const int *)fp(ids), fp(w), fp(hid), fp(hy), fpw(y), *p,
                (volatile unsigned *)flag->d + word, v, ns);
    return launched(c, "moe sum and wait") ? 1 : 0;
}
/* kv_store's launch: a block an item, its len floats from s to d; mode 1 and 3 each value rounded to float16 first
 * (cc_f16_round, CC_EW_F16's), 2 and 3 stored as float16 (cc_copy_grid_h_k's __float2half_rn), 0 and 1 as floats */
#define CC_KVS_MAX 64
struct CcKvsItem { unsigned long long d, s; int len, mode; };
struct CcKvsList { CcKvsItem it[CC_KVS_MAX]; };
__global__ static void __launch_bounds__(256) cc_kv_store_k(CcKvsList L) {
    COLI_PDL_WAIT();
    const CcKvsItem t = L.it[blockIdx.x];
    const float *src = reinterpret_cast<const float *>(t.s);
    for (int j = threadIdx.x; j < t.len; j += 256) {
        float x = src[j];
        if (t.mode & 1) x = cc_f16_round(x);
        if (t.mode & 2) reinterpret_cast<__half *>(t.d)[j] = __float2half_rn(x);
        else reinterpret_cast<float *>(t.d)[j] = x;
    }
}
/* kv_store: q38cc_attention's rows after their rope (v's rounding, the caches' regions, the host's copies of k and v, the
 * index keys' regions), one launch where six were; v rounded in place too, and each reader of v rounds what it reads
 * (the rounding of a rounded value is itself), so the items need no order. COLI_CUDA_KV_STORE=0: the six calls */
static int cc_kv_store(CcBuf *k, CcBuf *v, CcBuf *kc, CcBuf *vc, int half, const CcRegion *rg, int nr, CcBuf *kvd, size_t ko, size_t vo,
                       size_t nkv, CcBuf *ip, const CcRegion *ri, int ni, int r16) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_KV_STORE"); on = !(e && *e == '0'); }
    if (!on) return -1;
    CcCtx *c = live();   /* cc_copy_regions' ordering: the readbacks before it joined */
    if (!c || c->device_profile || !k || !v || !kc || !vc || !kvd || !ip || !k->d || !v->d || !kc->d || !vc->d || !kvd->d || !ip->d ||
        nr < 0 || ni < 0 || (nr && !rg) || (ni && !ri) || kc == k || vc == v || 2 * nr + 3 + ni > CC_KVS_MAX || nkv > 0x7fffffff)
        return -1;
    const size_t eb = half ? 2 : 4;
    for (int i = 0; i < nr; i++)
        if ((rg[i].dst + rg[i].n) * eb > kc->bytes || (rg[i].dst + rg[i].n) * eb > vc->bytes || (rg[i].src + rg[i].n) * 4 > k->bytes ||
            (rg[i].src + rg[i].n) * 4 > v->bytes || rg[i].n > 0x7fffffff) return -1;
    for (int i = 0; i < ni; i++)
        if ((ri[i].dst + ri[i].n) * 4 > kvd->bytes || (ri[i].src + ri[i].n) * 4 > ip->bytes || ri[i].n > 0x7fffffff) return -1;
    if ((ko + nkv) * 4 > kvd->bytes || (vo + nkv) * 4 > kvd->bytes || nkv * 4 > k->bytes || nkv * 4 > v->bytes) return -1;
    CcKvsList L;
    int n = 0;
    auto add = [&](const void *d, const void *s_, size_t len, int mode) {
        if (len) L.it[n++] = {(unsigned long long)(uintptr_t)d, (unsigned long long)(uintptr_t)s_, (int)len, mode};
    };
    char *kcd = reinterpret_cast<char *>(fpw(kc)), *vcd = reinterpret_cast<char *>(fpw(vc));
    float *kd = fpw(kvd), *vd = fpw(v);
    const float *ks = fp(k), *is = fp(ip);
    cc_down_access(kvd);
    for (int i = 0; i < nr; i++) add(kcd + rg[i].dst * eb, ks + rg[i].src, rg[i].n, half ? 2 : 0);
    for (int i = 0; i < nr; i++) add(vcd + rg[i].dst * eb, vd + rg[i].src, rg[i].n, (half ? 2 : 0) | (r16 ? 1 : 0));
    add(kd + ko, ks, nkv, 0);
    add(kd + vo, vd, nkv, r16 ? 1 : 0);
    for (int i = 0; i < ni; i++) add(kd + ri[i].dst, is + ri[i].src, ri[i].n, 0);
    if (r16) add(vd, vd, nkv, 1);
    if (!n) return 1;
    if (kvd->kind != CC_DEV) g_st.bytes_down += (2 * nkv + (size_t)ni * (ni ? ri[0].n : 0)) * 4;
    coli_launch(cc_kv_store_k, (unsigned)n, 256, 0, c->stream, L);
    return launched(c, "attention rows stored") ? 1 : 0;
}
static int cc_moe_stage_op(CcBuf *b, size_t slot_bytes, int slots) {
    CcCtx *c = live();
    if (!c || (b && (b->kind != CC_DEV || slots < 1 || CC_MOE_STAGE_MAP + (size_t)slots * slot_bytes > b->bytes))) return 0;
    return coli_cuda_moe_stage(c->device, b ? (void *)b->d : nullptr, b ? slot_bytes : 0, b ? slots : 0);
}
static void cc_stats(CcStats *st) { if (st) *st = g_st; }

/* ---- staging: copies from page-locked host memory beside the frame ---------------- */
static int cc_copy_stream(CcCtx *c) {
    if (c->cs_ok) return 1;
    if (!cc_ok(c, cudaStreamCreateWithFlags(&c->cs, cudaStreamNonBlocking), "copy stream")) return 0;
    cudaEvent_t *ev[4] = {&c->ev_fetched[0], &c->ev_fetched[1], &c->ev_free[0], &c->ev_free[1]};
    for (int s = 0; s < 4; s++) {
        if (cudaEventCreateWithFlags(ev[s], cudaEventDisableTiming) == cudaSuccess) continue;
        while (s--) (void)cudaEventDestroy(*ev[s]);
        (void)cudaStreamDestroy(c->cs); return cc_ok(c, cudaErrorMemoryAllocation, "copy event");
    }
    c->cs_ok = 1;
    return 1;
}
static int cc_fetch_at(CcBuf *dst, const CcFetch *r, int n, int bank) {
    CcCtx *c = live();
    if (!c || !dst || dst->kind != CC_DEV || n < 0 || (n && !r) || (unsigned)bank > 1) return 0;
    for (int i = 0; i < n; i++) if (!r[i].src || r[i].dst > dst->bytes || r[i].bytes > dst->bytes - r[i].dst) return 0;
    if (n > 0) { dst->wgen++; coli_cuda_qx_invalidate(c->device, dst->d, dst->bytes / sizeof(float)); }
    if (!cc_copy_stream(c)) return 0;
    /* an event never recorded is no wait: the first fetch starts at once */
    if (!cc_ok(c, cudaStreamWaitEvent(c->cs, c->ev_free[bank], 0), "fetch's reader")) return 0;
    for (int i = 0; i < n; i++) {
        if (!r[i].bytes) continue;
        if (!cc_ok(c, cudaMemcpyAsync((char *)dst->d + r[i].dst, r[i].src, r[i].bytes, cudaMemcpyHostToDevice, c->cs), "fetch")) return 0;
        g_st.bytes_up += r[i].bytes;
    }
    g_st.ops++;
    return cc_ok(c, cudaEventRecord(c->ev_fetched[bank], c->cs), "fetch event");
}
static int cc_fetch_wait_at(int bank) {
    CcCtx *c = live();
    if (!c || !c->cs_ok || (unsigned)bank > 1) return 0;
    g_st.ops++;
    return cc_ok(c, cudaStreamWaitEvent(c->stream, c->ev_fetched[bank], 0), "fetch wait");
}
static int cc_fetch_done_at(int bank) {
    CcCtx *c = live();
    if (!c || !c->cs_ok || (unsigned)bank > 1) return 0;
    return cc_ok(c, cudaEventRecord(c->ev_free[bank], c->stream), "fetch done");
}
static int cc_fetch(CcBuf *dst, const CcFetch *r, int n) { return cc_fetch_at(dst, r, n, 0); }
static int cc_fetch_wait(void) { return cc_fetch_wait_at(0); }
static int cc_fetch_done(void) { return cc_fetch_done_at(0); }
/* host_up's events: the frame's point a copy waits for, the ring of marks */
static int cc_up_events(CcCtx *c) {
    if (!c->up_made) {
        if (cudaEventCreateWithFlags(&c->up_after, cudaEventDisableTiming) != cudaSuccess) return cc_ok(c, cudaErrorMemoryAllocation, "host up event");
        for (int i = 0; i < CC_UP_MARKS; i++)
            if (cudaEventCreateWithFlags(&c->up_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                for (int j = 0; j < i; j++) (void)cudaEventDestroy(c->up_ev[j]);
                (void)cudaEventDestroy(c->up_after);
                return cc_ok(c, cudaErrorMemoryAllocation, "host up event");
            }
        c->up_made = 1;
    }
    return 1;
}
static int cc_host_up(void *dst, const void *src, size_t bytes, unsigned *ticket) {
    CcCtx *c = live();
    if (!c || !dst || !src || !ticket) return 0;
    if (!cc_copy_stream(c) || !cc_up_events(c)) return 0;
    unsigned t = ++c->up_seq;
    cudaEvent_t ev = c->up_ev[t % CC_UP_MARKS];
    if (t > CC_UP_MARKS && !cc_ok(c, cudaEventSynchronize(ev), "host up ring")) return 0;   /* the mark it reuses landed */
    if (!cc_ok(c, cudaEventRecord(c->up_after, c->stream), "host up after") ||
        !cc_ok(c, cudaStreamWaitEvent(c->cs, c->up_after, 0), "host up wait") ||
        !cc_ok(c, cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, c->cs), "host up") ||
        !cc_ok(c, cudaEventRecord(ev, c->cs), "host up mark")) return 0;
    g_st.bytes_up += bytes;
    *ticket = t;
    return 1;
}
/* host_up for n copies: one wait for the frame, one call for the copies (cudaMemcpyBatchAsync,
 * CUDA 12.8 on; COLI_CUDA_UP_BATCH=0 or an older runtime: one cudaMemcpyAsync a copy), one mark.
 * Qwen3.8-Flash-Next's promotions on an RTX PRO 4000, three copies an expert and 20-30 experts
 * after a verify, took 0.3 ms of runtime calls on the host between the verify and the next draft */
static int cc_up_batch_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_UP_BATCH"); on = !(e && *e == '0'); }
    return on;
}
static int cc_host_up_n(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket) {
    CcCtx *c = live();
    if (!c || !dst || !src || !bytes || n < 1 || !ticket) return 0;
    for (int i = 0; i < n; i++) if (!dst[i] || !src[i]) return 0;
    if (!cc_copy_stream(c) || !cc_up_events(c)) return 0;
    unsigned t = ++c->up_seq;
    cudaEvent_t ev = c->up_ev[t % CC_UP_MARKS];
    if (t > CC_UP_MARKS && !cc_ok(c, cudaEventSynchronize(ev), "host up ring")) return 0;   /* the mark it reuses landed */
    if (!cc_ok(c, cudaEventRecord(c->up_after, c->stream), "host up after") ||
        !cc_ok(c, cudaStreamWaitEvent(c->cs, c->up_after, 0), "host up wait")) return 0;
    int sent = 0;
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (n > 1 && cc_up_batch_on()) {
        cudaMemcpyAttributes at;
        memset(&at, 0, sizeof at);
        at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t ai = 0;
#if CUDART_VERSION >= 13000
        cudaError_t e = cudaMemcpyBatchAsync(dst, src, bytes, (size_t)n, &at, &ai, 1, c->cs);
#else
        size_t fail = 0;
        cudaError_t e = cudaMemcpyBatchAsync((void **)dst, (void **)src, (size_t *)bytes, (size_t)n, &at, &ai, 1, &fail, c->cs);
#endif
        if (e == cudaSuccess) sent = 1;
        else (void)cudaGetLastError();   /* one by one below (a copy the batch made is made again, the same bytes) */
    }
#endif
    for (int i = 0; i < n && !sent; i++)
        if (!cc_ok(c, cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, c->cs), "host up")) return 0;
    if (!cc_ok(c, cudaEventRecord(ev, c->cs), "host up mark")) return 0;
    for (int i = 0; i < n; i++) g_st.bytes_up += bytes[i];
    *ticket = t;
    return 1;
}
static int cc_host_up_done(unsigned ticket) {
    CcCtx *c = live();
    if (!c || !c->up_made || !ticket || ticket > c->up_seq) return 0;
    if (c->up_seq - ticket >= CC_UP_MARKS) return 1;   /* its mark reused: waited for then */
    cudaError_t e = cudaEventQuery(c->up_ev[ticket % CC_UP_MARKS]);
    if (e == cudaErrorNotReady) { (void)cudaGetLastError(); return 0; }
    return cc_ok(c, e, "host up done");
}
static const void *cc_dev_addr(const CcBuf *b) { return b ? (const void *)b->d : nullptr; }   /* a mapped UP/DOWN buffer's: where the device reads it */
/* cc_attn with a window and sinks (Flint), the same three forms cc_attn picks: a prompt chunk
 * on the tensor cores (cc_attn_fk), a decode's or a verify's rows split over their positions
 * (cc_attn_dec_k, only where a prompt takes cc_attn_fk, as in cc_attn), else cc_attn_k; each
 * row's positions the window's, the sink in each softmax's denominator. */
template <typename KT>
static int cc_attn_w2_t(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *w, int ring) {
    CcCtx *c = live();
    if (!w) return 0;
    const CcAttn *p = &w->a;
    if (!c || !q || !kc || !vc || !o || p->S < 1 || p->H < 1 || p->KVH < 1 || p->H % p->KVH || p->hd < 1 || p->hd > 256 ||
        p->sel_row > 0 || w->win < 0 || (w->sink && !snk) || (p->has_gate && !gate) || ring < 0 ||
        (ring && (ring != p->cap || w->win < 1 || ring < w->win + p->S - 1))) return 0;   /* a ring holds the step's rows and their windows */
    if (!w->win && !w->sink) return cc_attn_t<KT>(q, kc, vc, o, gate, nullptr, p);
    const float *sk = w->sink ? fp(snk) : nullptr;
    const int win = w->win, so = w->sink_off;
    static int fl = -1, dec = -1;
    if (fl < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH"); fl = e && *e ? atoi(e) : 16; if (fl < 0) fl = 0; }
    if (dec < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC"); dec = e && *e == '2' ? 2 : !(e && *e == '0'); }   /* 2: as in cc_attn */
    int G = p->H / p->KVH, fk = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    fk = fl > 0 && c->major >= 7 && 16 % G == 0 && (p->hd == 64 || p->hd == 128 || p->hd == 256);
    /* MiMo-V2.6's 192-wide heads: a prompt chunk's rows on cc_attn_fk too (a decode step's keep their kernels); its
     * 11K-token prompt on a GB10 spent 110 of 163 s of device time in cc_attn_k */
    const int fk192 = fl > 0 && c->major >= 7 && 16 % G == 0 && p->hd == 192;
    if (fl > 0 && p->S >= fl && cc_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, win, sk, so, ring))
        return launched(c, "attn (tensor cores, one pass, window, sinks)");
    if ((fk || fk192) && p->S >= fl) {
        dim3 fg((unsigned)((p->S + 16 / G - 1) / (16 / G)), (unsigned)p->KVH);
        if (p->hd == 64) coli_launch(cc_attn_fk<64, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
        else if (p->hd == 128) coli_launch(cc_attn_fk<128, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
        else if (p->hd == 192) coli_launch(cc_attn_fk<192, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
        else coli_launch(cc_attn_fk<256, KT>, fg, 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
        return launched(c, "attn (tensor cores, window, sinks)");
    }
#endif
    /* a row's positions: the window's at most */
    #define CC_WPOS(r) (win > 0 && p->pos_base + (r) + 1 > win ? win : p->pos_base + (r) + 1)
    if (dec && (fk || dec == 2) && p->S <= CC_ATTN_DEC_ROWS && CC_WPOS(p->S - 1) >= CC_ATTN_DEC_MIN) {
        int k = 0;   /* the rows with fewer than CC_ATTN_DEC_MIN positions: cc_attn_k, as in cc_attn */
        while (k < p->S && CC_WPOS(k) < CC_ATTN_DEC_MIN) k++;
        if (k > 0) {
            CcAttn a = *p; a.S = k;
            coli_launch(cc_attn_k<KT>, dim3((unsigned)p->H, (unsigned)k), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), nullptr, a,
                                                                                win, sk, so, ring);
            if (!launched(c, "attn (window, sinks)")) return 0;
            CcAttnW b = *w; b.a.S -= k; b.a.pos_base += k; b.a.q_off += k * p->q_row; b.a.o_off += k * p->o_row; b.a.g_off += k * p->g_row;
            return cc_attn_w2_t<KT>(q, kc, vc, o, gate, snk, &b, ring);
        }
        int gq = p->k_off % 4 == 0 && p->v_off % 4 == 0 ? cc_decg_heads(G, p->hd) : 0, hc = gq ? 4 * p->KVH : p->H, nb = 1;   /* as in cc_attn */
        for (int r = 0; r < p->S; r++) {
            int n = CC_WPOS(r), L = cc_attn_dec_len(n, hc), m = (n + L - 1) / L;
            if (m > nb) nb = m;
        }
        size_t need = (size_t)p->S * p->H * nb * (p->hd + 4) * sizeof(float);
        if (need > c->adec_bytes) {   /* the frames before done first, as in cc_attn */
            if (c->capturing) { c->cap_broke = 1; return 0; }
            if (c->adec) {   /* retired, not freed: the frames before may still read it, and a sync here can deadlock a hybrid layer */
                if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "attn scratch")) return 0; cc_adec_reap(c); }
                c->adec_old[c->adec_n_old++] = c->adec;
            }
            c->adec = nullptr; c->adec_bytes = 0; c->adec_gen++;
            size_t want = need + need / 2;
            if (cudaMalloc((void **)&c->adec, want) == cudaSuccess) c->adec_bytes = want;
            else { c->adec = nullptr; (void)cudaGetLastError(); }
        }
        if (c->adec) {
            if (gq) cc_decg_launch(c, gq, fp(q), kvp<KT>(kc), kvp<KT>(vc), c->adec, *p, nb, win, ring, hc);
            else coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)nb, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 0, nb, win, sk, so, ring, 0, nullptr);
            coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 1, nb, win, sk, so, ring, hc, nullptr);
            return launched(c, "attn (positions in blocks, window, sinks)");
        }
    }
    #undef CC_WPOS
    coli_launch(cc_attn_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), nullptr, *p,
                                                                         win, sk, so, ring);
    return launched(c, "attn (window, sinks)");
}
static int cc_attn_w2(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *w, int ring) {
    return cc_attn_w2_t<float>(q, kc, vc, o, gate, snk, w, ring);
}
/* vae (CcVae): chain_vae.comp line for line, a thread an output element */
__global__ static void cc_vae_k(const float *__restrict__ x, float *__restrict__ o, const int *__restrict__ tab, CcVae p) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    if (p.mode == 0) {
        const int C3 = 3 * p.C, C9 = 9 * p.C;
        const int px = (int)(i / C9), rem = (int)(i - (long long)px * C9);
        const int kx = rem / C3, r2 = rem - kx * C3, ky = r2 / p.C, c = r2 - ky * p.C;
        const int row = p.y0 + px / p.Wo, col = px - (px / p.Wo) * p.Wo;
        const int sy = row + ky - 1, sx = col + kx - 1;
        float v = 0.f;
        if (sy >= 0 && sy < p.Ho && sx >= 0 && sx < p.Wo) v = x[p.x_off + ((size_t)(sy >> p.up) * p.W + (sx >> p.up)) * p.C + c];
        o[p.o_off + i] = v;
    } else {
        const int px = (int)(i / p.Co), oc = (int)(i - (long long)px * p.Co);
        const int row = p.y0 + px / p.Wo, col = px - (px / p.Wo) * p.Wo;
        const int src = (row >> 1) * (p.Wo >> 1) + (col >> 1), s = (row & 1) * 2 + (col & 1);
        o[p.o_off + i] += x[p.x_off + (size_t)src * p.dupC + tab[oc * 4 + s]];
    }
}
static int cc_vae(CcBuf *x, CcBuf *o, CcBuf *tab, const CcVae *p) {
    CcCtx *c = live();
    if (!c || !x || !o || !p || p->n < 1 || p->C < 1 || p->Wo < 1 || (p->mode != 0 && p->mode != 1) || (p->mode == 1 && (!tab || p->Co < 1)))
        return 0;
    coli_launch(cc_vae_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fp(x), fpw(o), tab ? (const int *)tab->d : nullptr, *p);
    return launched(c, "vae taps");
}
/* attn_full: cc_attn_full_k where the device has the f16 mma (sm_75 and later, CUDA) and the rows and
 * offsets are float4-aligned, head dims 64 and 128; 0 not taken (the caller has the encoders' attention) */
static int cc_attn_full(CcBuf *qkv, CcBuf *o, const CcAttnFull *p) {
    CcCtx *c = live();
    if (!c || !qkv || !o || !p || p->S < 1 || p->T < 1 || p->H < 1 || p->H > 65535 || (p->hd != 64 && p->hd != 128)) return 0;
    if (((p->q_off | p->q_row | p->k_off | p->v_off | p->kv_row | p->o_off | p->o_row) & 3) != 0) return 0;
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    return 0;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c->device) != cudaSuccess || major < 8) {
        (void)cudaGetLastError(); return 0;
    }
    if ((size_t)(p->q_off + (size_t)(p->S - 1) * p->q_row + (size_t)p->H * p->hd) * 4 > qkv->bytes ||
        (size_t)(p->k_off + (size_t)(p->T - 1) * p->kv_row + (size_t)p->H * p->hd) * 4 > qkv->bytes ||
        (size_t)(p->v_off + (size_t)(p->T - 1) * p->kv_row + (size_t)p->H * p->hd) * 4 > qkv->bytes ||
        (size_t)(p->o_off + (size_t)(p->S - 1) * p->o_row + (size_t)p->H * p->hd) * 4 > o->bytes) return 0;
    constexpr int NW = 8, BC = 64;
    const dim3 g((unsigned)((p->S + 16 * NW - 1) / (16 * NW)), (unsigned)p->H);
    if (p->hd == 128) {
        const size_t sm = cc_fa_smem_bytes<128, NW, BC>();
        coli_launch(cc_attn_full_k<128, NW, BC>, g, 32 * NW, sm, c->stream, fp(qkv), fpw(o), *p);
    } else {
        const size_t sm = cc_fa_smem_bytes<64, NW, BC>();
        coli_launch(cc_attn_full_k<64, NW, BC>, g, 32 * NW, sm, c->stream, fp(qkv), fpw(o), *p);
    }
    return launched(c, "full attention");
#endif
}
static int cc_attn_w(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *w) {
    return cc_attn_w2(q, kc, vc, o, gate, snk, w, 0);
}

static int cc_muse(void) { return 1; }
static int cc_ergo(void) { return 1; }   /* ew's CC_EW_RELU2 */   /* the norm's PRESCALE, ew's SIGMUL and RESGATE */
static int cc_kv16(void) { return 1; }   /* ew's F16 */
static int cc_lfm3(void) { return 1; }   /* dnconv's order 2, ew's HEADGATE */
static int cc_pick_launch(CcCtx *c, const float *lg, void *out, int n, int rows) {
    if (n > 4096) {
        constexpr int P = 64;
        const size_t need = (size_t)rows * P * 3 * sizeof(float);
        if (need > c->pick_scr_bytes && !c->capturing && (!c->pick_scr || c->adec_n_old < 4)) {
            const size_t want = need < (size_t)16 * P * 3 * sizeof(float) ? (size_t)16 * P * 3 * sizeof(float) : need;
            float *np = nullptr;
            if (cudaMalloc((void **)&np, want) == cudaSuccess) {
                if (c->pick_scr) c->adec_old[c->adec_n_old++] = c->pick_scr;
                c->pick_scr = np;
                c->pick_scr_bytes = want;
            } else {
                (void)cudaGetLastError();
            }
        }
        if (c->pick_scr && need <= c->pick_scr_bytes) {
            float *pmax = c->pick_scr;
            int *pidx = (int *)(pmax + (size_t)rows * P);
            float *psum = (float *)(pidx + (size_t)rows * P);
            coli_launch(cc_pick_max_k, dim3((unsigned)P, (unsigned)rows), 256, 0, c->stream, lg, pmax, pidx, n, P);
            coli_launch(cc_pick_sum_k, dim3((unsigned)P, (unsigned)rows), 256, 0, c->stream, lg, pmax, pidx, psum, out, n, P);
            coli_launch(cc_pick_fin_k, dim3((unsigned)rows), 64, 0, c->stream, psum, out, P);
            return 1;
        }
    }
    coli_launch(cc_pick_k, (unsigned)rows, 256, 0, c->stream, lg, out, n);
    return 1;
}
static int cc_pick_rows_mb(CcBuf *logits, size_t off, CcBuf *out, int n, int rows);
static int cc_pick_mb_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_PICK_MB"); on = !(e && *e == '0'); }
    return on;
}
static int cc_pick(CcBuf *logits, CcBuf *out, int n) {
    if (n >= 32768 && cc_pick_mb_on()) return cc_pick_rows_mb(logits, 0, out, n, 1);
    CcCtx *c = live();
    if (!c || !logits || !out || n < 1 || (size_t)n * 4 > logits->bytes || out->bytes < 8) return 0;
    cc_pick_launch(c, fp(logits), fpw(out), n, 1);
    return launched(c, "pick");
}
static int cc_pick_rows(CcBuf *logits, size_t off, CcBuf *out, int n, int rows) {
    if (n >= 32768 && rows <= 16 && cc_pick_mb_on()) return cc_pick_rows_mb(logits, off, out, n, rows);
    CcCtx *c = live();
    if (!c || !logits || !out || n < 1 || rows < 1 || (off + (size_t)rows * n) * 4 > logits->bytes || out->bytes < (size_t)rows * 8) return 0;
    cc_pick_launch(c, fp(logits) + off, fpw(out), n, rows);
    return launched(c, "pick rows");
}
static int cc_matmul_rows(ColiCudaTensor *t, CcBuf *ids, CcBuf *x, CcBuf *y, int n) {
    CcCtx *c = live();
    if (!c || !t || !ids || !x || !y || n < 1) return 0;
    int fmt, I, O; const void *w = nullptr; const float *sc = nullptr;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device || (fmt != 0 && fmt != 1 && fmt < 100)) return 0;
    if ((size_t)I * 4 > x->bytes || (size_t)n * 4 > ids->bytes || (size_t)n * 4 > y->bytes) return 0;
    if (fmt >= 100) {   /* a GGUF's blocks: the whole GEMV's bits for each listed row (backend_cuda.cu) */
        g_st.matmuls++;
        if (!coli_cuda_tensor_gemv_rows_async(t, (const int *)ids->d, fpw(y), fp(x), n, (void *)c->stream)) return 0;
        return launched(c, "matmul_rows");
    }
    if (!coli_cuda_tensor_dev(t, &w, &sc, nullptr) || (fmt == 1 && !sc)) return 0;
    g_st.matmuls++;
    unsigned grid = grid1((size_t)n, 8);
    if (fmt == 1 && I % 16 == 0 && I <= 12288) {
        size_t smem = (size_t)(I / 4 + I / 32 + 1) * sizeof(float4);
        if (smem <= 48 * 1024)
            coli_launch(cc_matmul_rows_i8_k<1>, grid, 256, smem, c->stream, fpw(y), fp(x), (const int8_t *)w, sc, (const int *)ids->d, I, O, n);
        else
            coli_launch(cc_matmul_rows_i8_k<0>, grid, 256, (size_t)I * sizeof(float), c->stream, fpw(y), fp(x), (const int8_t *)w, sc, (const int *)ids->d, I, O, n);
    } else {
        coli_launch(cc_matmul_rows_k, grid, 256, 0, c->stream, fpw(y), fp(x), w, sc, (const int *)ids->d, fmt, I, O, n);
    }
    return launched(c, "matmul_rows");
}
/* copy_regions_h: float32 regions of src (offsets and lengths in floats) into a float16 cache
 * (in halves), each value rounded to the nearest float16: a step's K and V rows into the
 * mirrors of a float16 KV cache, whose values rope_f16 has already rounded */
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
__global__ static void cc_copy_grid_h_k(__half *__restrict__ d, const float *__restrict__ s, CcGrid g) {
    COLI_PDL_WAIT();
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)g.n * g.len) return;
    long long i = gid / g.len, j = gid - i * g.len, q = i / g.per, h = i - q * g.per;
    d[g.d0 + q * g.dq + h * g.dh + j] = __float2half_rn(s[g.s0 + q * g.sq + h * g.sh + j]);
}
static int cc_copy_regions_h(CcBuf *dst, CcBuf *src, const CcRegion *r, int n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !dst || !src || !dst->d || !src->d || dst == src || (n > 0 && !r)) return 0;
    for (int i = 0; i < n; i++)
        if ((r[i].dst + r[i].n) * 2 > dst->bytes || (r[i].src + r[i].n) * 4 > src->bytes) return 0;
    __half *d = reinterpret_cast<__half *>(fpw(dst));
    (void)fp(src);
    for (int i = 0; i < n; ) {
        int k = cc_grid_run(r + i, n - i);
        CcGrid g;
        if (!(k >= 2 && cc_grid_of(r + i, k, &g))) { k = 1; g = CcGrid{(long long)r[i].dst, (long long)r[i].src, 0, 0, 0, 0, (int)r[i].n, 1, 1}; }
        long long tot = (long long)g.n * g.len;
        if (tot > 0) {
            coli_launch(cc_copy_grid_h_k, grid1((size_t)tot, 256), 256, 0, c->stream, d, src->d, g);
            if (!launched(c, "copy regions (float16)")) return 0;
        }
        i += k;
    }
    g_st.ops++;
    return 1;
}
/* attn_h, attn_wh: attn and attn_wr over a float16 cache (its offsets in halves) */
static int cc_attn_h(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    return cc_attn_t<__half>(q, kc, vc, o, gate, sel, p);
}
static int cc_attn_wh(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *snk, const CcAttnW *w, int ring) {
    return cc_attn_w2_t<__half>(q, kc, vc, o, gate, snk, w, ring);
}
static int cc_kvh(void) { return 1; }
#else
static int cc_copy_regions_h(CcBuf *, CcBuf *, const CcRegion *, int) { return 0; }
static int cc_attn_h(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcAttn *) { return 0; }
static int cc_attn_wh(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcAttnW *, int) { return 0; }
static int cc_kvh(void) { return 0; }
#endif
/* ---- the decision engines' encoders: shaders/chain_enc.comp ------------------------
 * Its six modes as kernels, the shader's arithmetic but for two choices that keep a row
 * nearer the engines' own: the LayerNorm's mean and variance are summed in double, as
 * laya.c and gliner_decide.c sum them, and the GELU is erff's (the shader fits its own
 * erfc, GLSL having none). */
__device__ static inline float cc_enc_act(float x, int k) {
    if (k == 1) return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
    if (k == 2) return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    if (k == 3) return fmaxf(x, 0.0f);
    return x;
}
__device__ static inline double cc_enc_sum256(double v, double *red, int tid) {
    red[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    double s = red[0];
    __syncthreads();
    return s;
}
/* mode 0: a block a row, its values in registers before any write (y may be a or b) */
__global__ static void cc_enc_norm_k(float *a, const float *b, const float *prm, float *y, CcEncNorm p) {
    COLI_PDL_WAIT();
    __shared__ double red[256];
    int r = blockIdx.x, tid = threadIdx.x;
    if (r >= p.rows) return;
    const size_t ab = (size_t)p.a_off + (size_t)r * p.a_row, bb = (size_t)p.b_off + (size_t)r * p.b_row;
    float t[16];
    double s = 0.0;
    for (int k = 0; k < 16; k++) {
        int i = tid + 256 * k;
        t[k] = 0.0f;
        if (i < p.D) {
            float v = a[ab + i];
            if (p.flags & CC_ENC_ADD) v = v + b[bb + i];
            t[k] = v;
            s += v;
        }
    }
    double mean = cc_enc_sum256(s, red, tid) / p.D, q = 0.0;
    for (int k = 0; k < 16; k++) { int i = tid + 256 * k; if (i < p.D) { double c = (double)t[k] - mean; q += c * c; } }
    double var = cc_enc_sum256(q, red, tid) / p.D;
    float rstd = (float)(1.0 / sqrt(var + (double)p.eps));
    const size_t yb = (size_t)p.y_off + (size_t)r * p.y_row;
    for (int k = 0; k < 16; k++) {
        int i = tid + 256 * k;
        if (i >= p.D) continue;
        if (p.flags & CC_ENC_SUM) a[ab + i] = t[k];
        float o = (float)((double)t[k] - mean) * rstd * prm[p.w_off + i];
        if (p.bias_off >= 0) o = o + prm[p.bias_off + i];
        y[yb + i] = o;
    }
}
/* mode 1 */
__global__ static void cc_enc_bias_k(float *y, const float *prm, CcEncBias p) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= p.n) return;
    int r = (int)(i / p.O), o = (int)(i - (long long)r * p.O);
    size_t at = (size_t)p.y_off + (size_t)r * p.y_row + o;
    float v = y[at];
    if (p.b_off >= 0) v = v + prm[p.b_off + o];
    y[at] = cc_enc_act(v, p.act);
}
/* mode 2 */
__global__ static void cc_enc_geglu_k(const float *a, const float *prm, float *y, CcEncGeglu p) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= p.n) return;
    int r = (int)(i / p.I), j = (int)(i - (long long)r * p.I);
    size_t ab = (size_t)p.a_off + (size_t)r * p.a_row;
    float u = a[ab + j], g = a[ab + p.I + j];
    if (p.b_off >= 0) { u = u + prm[p.b_off + j]; g = g + prm[p.b_off + p.I + j]; }
    y[(size_t)p.y_off + (size_t)r * p.y_row + j] = cc_enc_act(u, p.act) * g;
}
/* mode 3: a thread a (row, query or key, head, pair) */
__global__ static void cc_enc_rope_k(float *x, const float *tab, const int *pos, CcEncRope p) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= p.n) return;
    int half = p.hd / 2, per_row = 2 * p.H * half;
    int r = (int)(i / per_row), rem = (int)(i - (long long)r * per_row);
    int part = rem / (p.H * half), rem2 = rem - part * p.H * half, hh = rem2 / half, k = rem2 - hh * half;
    size_t vb = (size_t)p.x_off + (size_t)r * p.x_row + (size_t)part * p.part_off + (size_t)hh * p.hd;
    size_t ps = (size_t)pos[r] * half + k;
    float c = tab[p.cos_off + ps], sn = tab[p.sin_off + ps];
    float x0 = x[vb + k], x1 = x[vb + k + half];
    x[vb + k] = x0 * c - x1 * sn;
    x[vb + k + half] = x1 * c + x0 * sn;
}
/* mode 4 */
__global__ static void cc_enc_addrow_k(float *y, const float *tab, const int *idx, CcEncAddRow p) {
    COLI_PDL_WAIT();
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= p.n) return;
    int r = (int)(i / p.D), d = (int)(i - (long long)r * p.D);
    y[(size_t)p.y_off + (size_t)r * p.y_row + d] += tab[(size_t)p.t_off + (size_t)idx[r] * p.D + d];
}
/* mode 5: a block a (head, 16 rows), the union of their ranges in tiles of 32 rows, the
 * softmax online (a running max and sum a row) */
#define CC_EBQ 16
#define CC_EBK 32
#define CC_EHD 128
__global__ static void __launch_bounds__(256) cc_enc_attn_k(const float *qkv, const float *c2p, const float *p2c, float *o,
                                                            const int *rng, const int *ridx, const int *pos, CcEncAttn p) {
    COLI_PDL_WAIT();
    __shared__ float qs[CC_EBQ * CC_EHD];
    __shared__ float kv[CC_EBK * (CC_EHD + 1)];
    __shared__ float sc[CC_EBQ * CC_EBK];
    __shared__ float mrow[CC_EBQ], lrow[CC_EBQ], crow[CC_EBQ];
    __shared__ int rlo[CC_EBQ], rhi[CC_EBQ], rpos[CC_EBQ];
    __shared__ int klo, khi;
    const int S = p.S, hd = p.hd, HDP = CC_EHD + 1, rel = p.flags & (CC_ENC_C2P | CC_ENC_P2C);
    int h = blockIdx.x, b0 = blockIdx.y * CC_EBQ, tid = threadIdx.x;
    int nrow = S - b0 < CC_EBQ ? S - b0 : CC_EBQ;
    for (int e = tid; e < nrow * hd; e += 256) {
        int i = e / hd, d = e - i * hd;
        qs[i * CC_EHD + d] = qkv[(size_t)p.q_off + (size_t)(b0 + i) * p.kv_row + (size_t)h * hd + d];
    }
    if (tid < CC_EBQ) {
        if (tid < nrow) {
            rlo[tid] = rng[2 * (b0 + tid)]; rhi[tid] = rng[2 * (b0 + tid) + 1];
            rpos[tid] = rel ? pos[b0 + tid] : 0;
        } else { rlo[tid] = 1; rhi[tid] = 0; rpos[tid] = 0; }
        mrow[tid] = -3.0e38f; lrow[tid] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int lo = 0x7fffffff, hi = -1;
        for (int i = 0; i < nrow; i++) if (rlo[i] <= rhi[i]) { lo = min(lo, rlo[i]); hi = max(hi, rhi[i]); }
        klo = lo; khi = hi;
    }
    __syncthreads();
    int pi = tid >> 4, pd = tid & 15;   /* the PV step: row pi, dims pd + 16k */
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.0f;
    for (int j0 = klo; j0 <= khi; j0 += CC_EBK) {
        int nk = khi - j0 + 1 < CC_EBK ? khi - j0 + 1 : CC_EBK;
        for (int e = tid; e < nk * hd; e += 256) {
            int jj = e / hd, d = e - jj * hd;
            kv[jj * HDP + d] = qkv[(size_t)p.k_off + (size_t)(j0 + jj) * p.kv_row + (size_t)h * hd + d];
        }
        __syncthreads();
        for (int u = 0; u < 2; u++) {
            int pr = tid + 256 * u, i = pr / CC_EBK, jj = pr - i * CC_EBK, j = j0 + jj;
            float sv = 0.0f;
            if (i < nrow && jj < nk && j >= rlo[i] && j <= rhi[i]) {
                float sum = 0.0f;
                for (int d = 0; d < hd; d++) sum += qs[i * CC_EHD + d] * kv[jj * HDP + d];
                if (rel) {
                    int rr = ridx[rpos[i] - pos[j] + p.rc] - p.r0;
                    if (p.flags & CC_ENC_C2P) sum += c2p[(size_t)p.c_off + ((size_t)h * S + b0 + i) * p.nr + rr];
                    if (p.flags & CC_ENC_P2C) sum += p2c[(size_t)p.p_off + ((size_t)h * S + j) * p.nr + rr];
                }
                sv = sum * p.scale;
            }
            sc[i * CC_EBK + jj] = sv;
        }
        __syncthreads();
        if (tid < CC_EBQ) {
            int i = tid;
            float m = mrow[i], mn = m;
            int jlo = rlo[i] - j0 > 0 ? rlo[i] - j0 : 0, jhi = rhi[i] - j0 < nk - 1 ? rhi[i] - j0 : nk - 1;
            for (int jj = jlo; jj <= jhi; jj++) mn = fmaxf(mn, sc[i * CC_EBK + jj]);
            float l = 0.0f;
            for (int jj = 0; jj < CC_EBK; jj++) {
                float e = jj >= jlo && jj <= jhi ? expf(sc[i * CC_EBK + jj] - mn) : 0.0f;
                sc[i * CC_EBK + jj] = e;
                l += e;
            }
            float cr = expf(m - mn);
            crow[i] = cr;
            lrow[i] = lrow[i] * cr + l;
            mrow[i] = mn;
        }
        __syncthreads();
        for (int e = tid; e < nk * hd; e += 256) {
            int jj = e / hd, d = e - jj * hd;
            kv[jj * HDP + d] = qkv[(size_t)p.v_off + (size_t)(j0 + jj) * p.kv_row + (size_t)h * hd + d];
        }
        __syncthreads();
        if (pi < nrow) {
            float cr = crow[pi];
            for (int k = 0; k < 8; k++) {
                int d = pd + 16 * k;
                if (d >= hd) break;
                float t = acc[k] * cr;
                for (int jj = 0; jj < nk; jj++) t += sc[pi * CC_EBK + jj] * kv[jj * HDP + d];
                acc[k] = t;
            }
        }
        __syncthreads();
    }
    if (pi < nrow) {
        float l = lrow[pi], inv = l > 0.0f ? 1.0f / l : 0.0f;
        for (int k = 0; k < 8; k++) {
            int d = pd + 16 * k;
            if (d >= hd) break;
            o[(size_t)p.o_off + (size_t)(b0 + pi) * p.o_row + (size_t)h * hd + d] = acc[k] * inv;
        }
    }
}
/* mode 6: a block 16 rows by 64 buckets of one head, the inputs 32 at a time */
#define CC_EBR 64
#define CC_EDC 32
__global__ static void __launch_bounds__(256) cc_enc_rel_k(const float *x, const float *pt, float *y, CcEncRel p) {
    COLI_PDL_WAIT();
    __shared__ float xs[CC_EBQ * (CC_EDC + 1)];
    __shared__ float ps[CC_EBR * (CC_EDC + 1)];
    int t0 = blockIdx.x * CC_EBR, i0 = blockIdx.y * CC_EBQ, h = blockIdx.z;
    int tid = threadIdx.x, tt = tid & 63, iq = tid >> 6;   /* bucket tt, rows 4iq .. 4iq+3 */
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d0 = 0; d0 < p.hd; d0 += CC_EDC) {
        int dn = p.hd - d0 < CC_EDC ? p.hd - d0 : CC_EDC;
        for (int e = tid; e < CC_EBQ * CC_EDC; e += 256) {
            int i = e / CC_EDC, d = e - i * CC_EDC;
            xs[i * (CC_EDC + 1) + d] = i0 + i < p.S && d < dn ? x[(size_t)p.x_off + (size_t)(i0 + i) * p.x_row + (size_t)h * p.hd + d0 + d] : 0.0f;
        }
        for (int e = tid; e < CC_EBR * CC_EDC; e += 256) {
            int t = e / CC_EDC, d = e - t * CC_EDC;
            ps[t * (CC_EDC + 1) + d] = t0 + t < p.nr && d < dn ? pt[(size_t)p.p_off + (size_t)(p.r0 + t0 + t) * p.p_row + (size_t)h * p.hd + d0 + d] : 0.0f;
        }
        __syncthreads();
        for (int d = 0; d < dn; d++) {
            float pv = ps[tt * (CC_EDC + 1) + d];
            for (int k = 0; k < 4; k++) acc[k] += xs[(4 * iq + k) * (CC_EDC + 1) + d] * pv;
        }
        __syncthreads();
    }
    if (t0 + tt < p.nr)
        for (int k = 0; k < 4; k++) {
            int i = i0 + 4 * iq + k;
            if (i < p.S) y[(size_t)p.y_off + ((size_t)h * p.S + i) * p.nr + t0 + tt] = acc[k];
        }
}
static int cc_enc_norm(CcBuf *a, CcBuf *b, CcBuf *prm, CcBuf *y, const CcEncNorm *p) {
    CcCtx *c = live();
    if (!c || !a || !prm || !y || !p || p->rows < 1 || p->D < 1 || p->D > 4096 || ((p->flags & CC_ENC_ADD) && !b)) return 0;
    coli_launch(cc_enc_norm_k, (unsigned)p->rows, 256, 0, c->stream, fpw(a), fp(b), fp(prm), fpw(y), *p);
    return launched(c, "encoder norm");
}
static int cc_enc_bias(CcBuf *y, CcBuf *prm, const CcEncBias *p) {
    CcCtx *c = live();
    if (!c || !y || !p || p->n < 1 || p->O < 1 || (p->b_off >= 0 && !prm)) return 0;
    coli_launch(cc_enc_bias_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fpw(y), fp(prm), *p);
    return launched(c, "encoder bias");
}
static int cc_enc_geglu(CcBuf *a, CcBuf *prm, CcBuf *y, const CcEncGeglu *p) {
    CcCtx *c = live();
    if (!c || !a || !y || !p || p->n < 1 || p->I < 1 || (p->b_off >= 0 && !prm)) return 0;
    coli_launch(cc_enc_geglu_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fp(a), fp(prm), fpw(y), *p);
    return launched(c, "encoder geglu");
}
static int cc_enc_rope(CcBuf *x, CcBuf *tab, CcBuf *pos, const CcEncRope *p) {
    CcCtx *c = live();
    if (!c || !x || !tab || !pos || !p || p->n < 1 || p->H < 1 || p->hd < 2) return 0;
    coli_launch(cc_enc_rope_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fpw(x), fp(tab), (const int *)pos->d, *p);
    return launched(c, "encoder rope");
}
static int cc_enc_addrow(CcBuf *y, CcBuf *tab, CcBuf *idx, const CcEncAddRow *p) {
    CcCtx *c = live();
    if (!c || !y || !tab || !idx || !p || p->n < 1 || p->D < 1) return 0;
    coli_launch(cc_enc_addrow_k, grid1((size_t)p->n, 256), 256, 0, c->stream, fpw(y), fp(tab), (const int *)idx->d, *p);
    return launched(c, "encoder add row");
}
static int cc_enc_attn(CcBuf *qkv, CcBuf *c2p, CcBuf *p2c, CcBuf *o, CcBuf *rng, CcBuf *ridx, CcBuf *pos, const CcEncAttn *p) {
    CcCtx *c = live();
    int rel = p ? p->flags & (CC_ENC_C2P | CC_ENC_P2C) : 0;
    if (!c || !qkv || !o || !rng || !p || p->S < 1 || p->H < 1 || p->hd < 1 || p->hd > CC_EHD || (p->S + CC_EBQ - 1) / CC_EBQ > 65535 ||
        (rel && (!ridx || !pos)) || ((p->flags & CC_ENC_C2P) && !c2p) || ((p->flags & CC_ENC_P2C) && !p2c)) return 0;
    dim3 g((unsigned)p->H, (unsigned)((p->S + CC_EBQ - 1) / CC_EBQ));
    coli_launch(cc_enc_attn_k, g, 256, 0, c->stream, fp(qkv), fp(c2p), fp(p2c), fpw(o), (const int *)rng->d,
                                           ridx ? (const int *)ridx->d : nullptr, pos ? (const int *)pos->d : nullptr, *p);
    return launched(c, "encoder attention");
}
static int cc_enc_rel(CcBuf *x, CcBuf *pt, CcBuf *y, const CcEncRel *p) {
    CcCtx *c = live();
    if (!c || !x || !pt || !y || !p || p->S < 1 || p->H < 1 || p->hd < 1 || p->nr < 1 || p->H > 65535 ||
        (p->S + CC_EBQ - 1) / CC_EBQ > 65535) return 0;
    dim3 g((unsigned)((p->nr + CC_EBR - 1) / CC_EBR), (unsigned)((p->S + CC_EBQ - 1) / CC_EBQ), (unsigned)p->H);
    coli_launch(cc_enc_rel_k, g, 256, 0, c->stream, fp(x), fp(pt), fpw(y), *p);
    return launched(c, "encoder relative products");
}
/* this file's kernels and the backend's loaded on the chain's device now: the runtime loads a
 * module at the first launch of one of its kernels (lazy loading), this one's at a prompt's first
 * norm (its code read from the binary then, 40 ms of a server's first long prompt on an RTX PRO
 * 4000), the backend's at the first tile (17 ms) */
static int cc_preload(void) {
    if (!live()) return 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    return 1;
#else
    cudaFuncAttributes fa;
    const int own = cudaFuncGetAttributes(&fa, (const void *)cc_norm_k<8>) == cudaSuccess;
    (void)cudaGetLastError();
    return own && coli_cuda_load_module();
#endif
}
#include "cuda_dsv4c.cuh"   /* DeepSeek V4.1's layer ops */
#include "cuda_glm53c.cuh"  /* GLM-5.3's layer ops */
#include "cuda_k3c.cuh"     /* Kimi K3's residual mix and activation */
/* COLI_CUDA_RELATTN_SPLIT=0: a decode step's Inkling-2 attention a block a (head, row) (cuda_inkc.cuh) */
static int cc_relattn_split(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_RELATTN_SPLIT"); on = !(e && *e == '0'); }
    return on;
}
/* COLI_CUDA_RELATTN_TILE: the rows from which a step's Inkling attention runs ccg_relattn_tile_k (9, past the split
 * decode's 8; 0 never); COLI_CUDA_RELATTN_TILE_DEC=1: the split decode a block a KV head and tile with its query heads
 * (ccg_relattn_split_k) instead of a block a (head, row, tile) (ccg_relattn_k). Read at each call (the tests). */
static int cc_relattn_tile_rows(void) {
    const char *e = getenv("COLI_CUDA_RELATTN_TILE");
    return e && *e ? atoi(e) : 9;
}
static int cc_relattn_tile_dec(void) {   /* off: on an RTX PRO 4000 the decode ran 48.7 -> 45.7 tok/s on it (one row, few blocks) */
    const char *e = getenv("COLI_CUDA_RELATTN_TILE_DEC");
    return e && *e == '1';
}
static int g_cc_rel16;       /* Inkling's rings in float16 (cuda_inkc.cuh, relattn_kv16) */
#include "cuda_inkc.cuh"    /* Inkling's and Inkling-2's ops */
#include "cuda_dflash.cuh"  /* DFlash2's drafter's convolution */
#include "cuda_hadamard.cuh"  /* prism.hadamard's activation rotation */
#include "cuda_hy4c.cuh"     /* Hy4-Flash's layer ops */
/* graphs: the ops between graph_begin and graph_end recorded on the stream, instantiated once and
 * replayed with one launch. HIP: no graphs, NULL entries. */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
static int cc_graph_begin(void) {
    CcCtx *c = live();
    if (!c || c->capturing) return 0;
    coli_cuda_qx_invalidate(c->device, nullptr, 0);
    cc_bd_cache_clear();
    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    c->capturing = 1; c->cap_broke = 0;
    return 1;
}
static void *cc_graph_end(int *broke) {
    *broke = 0;
    CcCtx *c = cur();
    if (!c || !c->up || !c->capturing) return nullptr;
    if (c->side_on || c->side_pend) (void)cc_side_join();   /* the capture ends with its side branch in */
    cc_bd_cache_clear();
    if (cudaSetDevice(c->device) != cudaSuccess) { c->capturing = 0; c->lost = 1; (void)cudaGetLastError(); return nullptr; }
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(c->stream, &g);
    c->capturing = 0;
    coli_cuda_qx_invalidate(c->device, nullptr, 0);
    cudaGraphExec_t x = nullptr;
    if (e == cudaSuccess && !c->cap_broke && g) e = cudaGraphInstantiate(&x, g, 0);
    if (g) cudaGraphDestroy(g);
    if (e == cudaSuccess && !c->cap_broke && x) return (void *)x;
    std::fprintf(stderr, "[CUDA] chain: graph capture: %s%s -- the ops run without a graph\n",
                 c->cap_broke ? "an op broke it" : cudaGetErrorString(e), c->lost ? " (a failure inside it)" : "");
    (void)cudaGetLastError();
    if (x) cudaGraphExecDestroy(x);
    *broke = !c->lost;
    c->cap_broke = 0;
    return nullptr;
}
static int cc_graph_launch(void *g) {
    CcCtx *c = live();
    if (!c || !g || c->capturing) return 0;
    coli_cuda_qx_invalidate(c->device, nullptr, 0);   /* a replay rewrites the buffers and the quantized-x scratch */
    cc_bd_cache_clear();
    return cc_ok(c, cudaGraphLaunch((cudaGraphExec_t)g, c->stream), "graph launch");
}
static void cc_graph_free(void *g) {
    if (!g) return;
    CcCtx *c = cur();
    if (c && c->up && cudaSetDevice(c->device) == cudaSuccess) {
        if (!c->lost) cudaStreamSynchronize(c->stream);
        cudaGraphExecDestroy((cudaGraphExec_t)g);
    }
    (void)cudaGetLastError();
}
static const void *cc_graph_scratch(void) {   /* g_cc directly: cur() would move t_cc_seq */
    const CcCtx *c = g_cur >= 0 ? &g_cc[g_cur] : nullptr;
    if (!c || !c->up) return nullptr;
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ull;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
    };
    mix((uint64_t)(uintptr_t)coli_cuda_bd_scratch_of((void *)c->stream));
    mix((uint64_t)(uintptr_t)c->adec);
    mix((uint64_t)c->adec_gen);
    mix((uint64_t)(uintptr_t)c->dn_tmp);
    mix((uint64_t)c->dn_tmp_gen);
    return (const void *)(uintptr_t)h;
}
#define CC_GRAPH_OPS cc_graph_begin, cc_graph_end, cc_graph_launch, cc_graph_free, cc_graph_scratch
#else
#define CC_GRAPH_OPS nullptr, nullptr, nullptr, nullptr, nullptr
#endif

/* ---- a decode step the device reads (cuda_chain.h's CcStep; Q38_CC_STEPGRAPH) ------------ */
static int cc_step_rec(const CcBuf *step, long long off) {
    return step && step->d && off >= 0 && (size_t)(off + CC_STEP_INTS) * 4 <= step->bytes;
}
__device__ static inline void cc_step_err(int *stp, unsigned bit) { atomicOr(reinterpret_cast<unsigned *>(stp + CC_STEP_ERR), bit); }
__global__ static void cc_step_load_k(int *__restrict__ d, const int *__restrict__ s, int n) {
    COLI_PDL_WAIT();
    for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
}
static int cc_step_load(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, int n) {
    CcCtx *c = live();
    if (!c || !dst || !src || dst == src || !dst->d || !src->d || n < 1 || (doff + (size_t)n) * 4 > dst->bytes ||
        (soff + (size_t)n) * 4 > src->bytes) return 0;
    if (src->kind != CC_DEV) g_st.bytes_up += (size_t)n * 4;
    coli_launch(cc_step_load_k, 1, 32, 0, c->stream, reinterpret_cast<int *>(dst->d) + doff, reinterpret_cast<const int *>(src->d) + soff, n);
    return launched(c, "step load");
}
template <bool HALF>
__global__ static void cc_kv_append_k(void *__restrict__ d1, const float *__restrict__ s1, void *__restrict__ d2,
                                      const float *__restrict__ s2, CcKvAppend p, int *__restrict__ stp) {
    COLI_PDL_WAIT();
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)p.S * p.heads * p.len) return;
    const int j = (int)(gid % p.len);
    const long long r = gid / p.len;
    const int h = (int)(r % p.heads), s = (int)(r / p.heads);
    int t = stp[CC_STEP_POS] + s;
    if (t < 0 || (p.ring <= 0 && t >= p.cap)) { if (j == 0) cc_step_err(stp, CC_STEP_ERR_KV); return; }
    if (p.ring > 0) t %= p.ring;
    const long long di = (long long)p.dst_off + (long long)h * p.dst_head + (long long)t * p.dst_pos + j;
    const long long si = (long long)p.src_off + (long long)s * p.src_row + (long long)h * p.src_head + j;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (HALF) {
        reinterpret_cast<__half *>(d1)[di] = __float2half_rn(s1[si]);
        if (d2) reinterpret_cast<__half *>(d2)[di] = __float2half_rn(s2[si]);
        return;
    }
#endif
    reinterpret_cast<float *>(d1)[di] = s1[si];
    if (d2) reinterpret_cast<float *>(d2)[di] = s2[si];
}
/* INT8 KV append (1 warp per (s, h)), writes int8_t[len] + trailing float scale at KVH*cap*len. */
__global__ static void __launch_bounds__(32) cc_kv_append_i8_k(
        void *__restrict__ d1, const float *__restrict__ s1,
        void *__restrict__ d2, const float *__restrict__ s2,
        CcKvAppend p, int *__restrict__ stp) {
    COLI_PDL_WAIT();
    const int idx = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int h = idx % p.heads, s = idx / p.heads;
    int t = stp ? stp[CC_STEP_POS] + s : p.dst_off + s;
    if (stp && (t < 0 || (p.ring <= 0 && t >= p.cap))) { if (lane == 0) cc_step_err(stp, CC_STEP_ERR_KV); return; }
    if (p.ring > 0) t %= p.ring;
    const size_t sc_off = (size_t)p.heads * (size_t)p.cap * (size_t)p.len;
    const size_t hp = (size_t)h * (size_t)p.cap + (size_t)t;
    const size_t di = hp * (size_t)p.len;
    const size_t si = (size_t)p.src_off + (size_t)s * (size_t)p.src_row + (size_t)h * (size_t)p.src_head;
    auto quant_one = [&](void *dst, const float *src) {
        float amax = 0.f;
        for (int j = lane; j < p.len; j += 32) amax = fmaxf(amax, fabsf(src[si + j]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = amax > 0.f ? amax / 127.0f : 0.f;
        const float inv = amax > 0.f ? 127.0f / amax : 0.f;
        int8_t *dq = reinterpret_cast<int8_t *>(dst) + di;
        for (int j = lane; j < p.len; j += 32) {
            int q = (int)__float2int_rn(src[si + j] * inv);
            dq[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
        if (lane == 0) reinterpret_cast<float *>(reinterpret_cast<int8_t *>(dst) + sc_off)[hp] = sc;
    };
    quant_one(d1, s1);
    if (d2 && s2) quant_one(d2, s2);
    COLI_PDL_LAUNCH_DEPENDENTS();
}
static int cc_kv_append_s(CcBuf *dst, CcBuf *src, CcBuf *dst2, CcBuf *src2, CcBuf *step, const CcKvAppend *p) {
    CcCtx *c = live();
    if (!c || !dst || !src || !p || !dst->d || !src->d || !cc_step_rec(step, p->step_off)) return 0;
    if (p->S < 1 || p->heads < 1 || p->len < 1 || p->cap < 1 || p->ring < 0 || (p->ring > 0 && p->ring != p->cap) || (p->half < 0 || p->half > 2) ||
        p->dst_off < 0 || p->dst_head < 0 || p->dst_pos < 0 || p->src_off < 0 || p->src_row < 0 || p->src_head < 0) return 0;
    if ((dst2 == nullptr) != (src2 == nullptr) || dst == src || (dst2 && (dst2 == src2 || dst2 == dst || !dst2->d || !src2->d))) return 0;
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    if (p->half) return 0;   /* no float16/int8 cache on HIP */
#endif
    int *stp = reinterpret_cast<int *>(step->d) + p->step_off;
    if (p->half == 2) {
        const size_t need = (size_t)p->heads * (size_t)p->cap * ((size_t)p->len + 4u);
        const long long sn = (long long)p->src_off + (long long)(p->S - 1) * p->src_row + (long long)(p->heads - 1) * p->src_head + p->len;
        if (need > dst->bytes || (size_t)sn * 4 > src->bytes || (dst2 && (need > dst2->bytes || (size_t)sn * 4 > src2->bytes))) return 0;
        coli_launch(cc_kv_append_i8_k, (unsigned)(p->S * p->heads), 32, 0, c->stream,
                    (void *)dst->d, fp(src), dst2 ? (void *)dst2->d : nullptr, fp(src2), *p, stp);
        return launched(c, "kv append i8 (step)");
    }
    const size_t es = p->half ? 2 : 4;
    const long long dn = (long long)p->dst_off + (long long)(p->heads - 1) * p->dst_head + (long long)(p->cap - 1) * p->dst_pos + p->len;
    const long long sn = (long long)p->src_off + (long long)(p->S - 1) * p->src_row + (long long)(p->heads - 1) * p->src_head + p->len;
    if ((size_t)dn * es > dst->bytes || (size_t)sn * 4 > src->bytes || (dst2 && ((size_t)dn * es > dst2->bytes || (size_t)sn * 4 > src2->bytes)))
        return 0;
    const size_t tot = (size_t)p->S * p->heads * p->len;
    if (p->half) coli_launch(cc_kv_append_k<true>, grid1(tot, 256), 256, 0, c->stream, (void *)dst->d, fp(src), dst2 ? (void *)dst2->d : nullptr, fp(src2), *p, stp);
    else coli_launch(cc_kv_append_k<false>, grid1(tot, 256), 256, 0, c->stream, (void *)dst->d, fp(src), dst2 ? (void *)dst2->d : nullptr, fp(src2), *p, stp);
    return launched(c, "kv append (step)");
}
__global__ static void __launch_bounds__(128) cc_qsa_pool_sk(const float *__restrict__ src, const float *__restrict__ w,
        float *__restrict__ pk, const float *__restrict__ cs, CcQsa p, int *__restrict__ stp, int lim) {
    COLI_PDL_WAIT();
    const int b0 = stp[CC_STEP_PK0];
    int end = (stp[CC_STEP_POS] + p.S) / p.R;
    if (blockIdx.x == 0 && threadIdx.x == 0 && (b0 < 0 || end - b0 > (int)gridDim.x || end > lim)) cc_step_err(stp, CC_STEP_ERR_PK);
    if (end > lim) end = lim;
    const int b = b0 + (int)blockIdx.x;
    if (b0 < 0 || b >= end) return;
    cc_qsa_pool_dev(src, w, pk, cs, p, b, b * 2 * p.half_);
}
__global__ static void __launch_bounds__(128) cc_qsa_score_sk(const float *__restrict__ src, const float *__restrict__ pk,
                                                              float *__restrict__ sc, CcQsa p, const int *__restrict__ stp, int lim) {
    COLI_PDL_WAIT();
    p.pos_base = stp[CC_STEP_POS];
    const int blocks = (p.pos_base + (int)blockIdx.y + 1) / p.R;
    if (blocks > lim || (int)(blockIdx.x * 128 + threadIdx.x) >= lim) return;
    cc_qsa_score_dev(src, pk, sc, p);
}
__global__ static void __launch_bounds__(128) cc_qsa_sel_sk(float *__restrict__ sc, int *__restrict__ sel, CcQsa p,
                                                            int *__restrict__ stp, int lim) {
    COLI_PDL_WAIT();
    p.pos_base = stp[CC_STEP_POS];
    const int s = blockIdx.x, blocks = (p.pos_base + s + 1) / p.R;
    if (p.pos_base < 0 || blocks > lim) {
        if (threadIdx.x == 0) { sel[s * p.sel_row] = 0; cc_step_err(stp, CC_STEP_ERR_QSA); }
        return;
    }
    cc_qsa_sel_dev(sc, sel, p);
}
static int cc_qsa_s(CcBuf *src, CcBuf *w, CcBuf *pk, CcBuf *cs, CcBuf *sc, CcBuf *sel, CcBuf *step, const CcQsa *p, int step_off) {
    CcCtx *c = live();
    if (!c || !src || !pk || !p || p->ID < 1 || p->ID > 256 || p->R < 1 || p->S < 1 || !cc_step_rec(step, step_off)) return 0;
    int *stp = reinterpret_cast<int *>(step->d) + step_off;
    const long long pkb = ((long long)(pk->bytes / 4) - p->pk_off) / p->ID;
    if (p->pk_off < 0 || pkb < 1) return 0;
    if (p->mode == 0) {
        if (!w || !cs || p->nb < 1 || p->half_ < 0 || 2 * p->half_ > p->ID || p->src_off < 0) return 0;
        long long lim = pkb, sb = ((long long)(src->bytes / 4) - p->src_off) / ((long long)p->R * p->ID);
        if (sb < lim) lim = sb;
        if (p->half_ > 0 && (long long)(cs->bytes / 4) / (2 * p->half_) < lim) lim = (long long)(cs->bytes / 4) / (2 * p->half_);
        if ((size_t)(p->w_off + p->ID) * 4 > w->bytes || lim < 1) return 0;
        coli_launch(cc_qsa_pool_sk, (unsigned)p->nb, 128, 0, c->stream, fp(src), fp(w), fpw(pk), fp(cs), *p, stp, (int)(lim < 0x7fffffff ? lim : 0x7fffffff));
    } else if (p->mode == 1) {
        if (!sc || !sel || p->IQ < 1 || p->nbmax < 1 || p->sel_row < 1 || p->q_off < 0) return 0;
        if ((size_t)p->S * 2 * p->nbmax * 4 > sc->bytes || (size_t)p->S * p->sel_row * 4 > sel->bytes ||
            (size_t)(p->q_off + (size_t)(p->S - 1) * p->q_row + (size_t)p->IQ * p->ID) * 4 > src->bytes) return 0;
        const int lim = (int)(pkb < p->nbmax ? pkb : p->nbmax);
        coli_launch(cc_qsa_score_sk, dim3((unsigned)((p->nbmax + 127) / 128), (unsigned)p->S), 128, 0, c->stream, fp(src), fp(pk), fpw(sc), *p, stp, lim);
        coli_launch(cc_qsa_sel_sk, (unsigned)p->S, 128, 0, c->stream, fpw(sc), (int *)sel->d, *p, stp, lim);
    } else return 0;
    return launched(c, "qsa (step)");
}
__device__ static inline bool cc_attn_s_out(const CcAttn &p, int s) { return p.pos_base < 0 || p.pos_base + s + 1 > p.cap; }
template <typename KT>
__global__ static void __launch_bounds__(128) cc_attn_sk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p,
        int *__restrict__ stp, int dec_min) {
    COLI_PDL_WAIT();
    p.pos_base = stp[CC_STEP_POS];
    if (cc_attn_s_out(p, (int)blockIdx.y)) {
        if (threadIdx.x == 0) cc_step_err(stp, CC_STEP_ERR_ATTN);
        for (int d = threadIdx.x; d < p.hd; d += 128) o[p.o_off + (int)blockIdx.y * p.o_row + (int)blockIdx.x * p.hd + d] = 0.f;
        return;
    }
    if (dec_min > 0 && p.pos_base + (int)blockIdx.y + 1 >= dec_min) return;
    cc_attn_dev<KT>(q, kc, vc, o, gt, sel, p, 0, nullptr, 0, 0);
}
template <typename KT>
__global__ static void __launch_bounds__(256) cc_attn_dec_sk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, float *__restrict__ xs, CcAttn p, int mode,
        int nb, int hc, const int *__restrict__ sel, int *__restrict__ stp, int nmax) {
    COLI_PDL_WAIT();
    p.pos_base = stp[CC_STEP_POS];
    const int s = mode == 0 ? (int)blockIdx.z : (int)blockIdx.y;
    int n = p.pos_base + s + 1;
    if (n < CC_ATTN_DEC_MIN || cc_attn_s_out(p, s)) return;
    if (sel && p.sel_row > 0) { const int cnt = sel[p.sel_off + s * p.sel_row]; if (cnt >= 0) n = cnt; }
    if (n > nmax) {
        if (mode == 1) {
            if (threadIdx.x == 0) cc_step_err(stp, CC_STEP_ERR_ATTN);
            if ((int)threadIdx.x < p.hd) o[p.o_off + s * p.o_row + (int)blockIdx.x * p.hd + threadIdx.x] = 0.f;
        }
        return;
    }
    cc_attn_dec_dev<KT>(q, kc, vc, o, gt, xs, p, mode, nb, 0, nullptr, 0, 0, hc, sel);
}
template <int G, int TPP, typename KT>
__global__ static void __launch_bounds__(256) cc_attn_decg_sk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ xs, CcAttn p, int nb, int hc, int tpp, int rows,
        const int *__restrict__ sel, const int *__restrict__ stp, int nmax) {
    COLI_PDL_WAIT();
    p.pos_base = stp[CC_STEP_POS];
    const int s = (int)(rows ? blockIdx.x : blockIdx.z);
    int n = p.pos_base + s + 1;
    if (n < CC_ATTN_DEC_MIN || cc_attn_s_out(p, s)) return;
    if (sel && p.sel_row > 0) { const int cnt = sel[p.sel_off + s * p.sel_row]; if (cnt >= 0) n = cnt; }
    if (n > nmax) return;
    cc_attn_decg_dev<G, TPP, KT>(q, kc, vc, xs, p, nb, 0, 0, hc, tpp, rows, sel);
}
static int cc_attn_s_plan(CcCtx *c, const CcAttnS *ps, int *split, int *gq, int *hc, int *nb, size_t *need) {
    const CcAttn *p = &ps->a;
    if (p->S < 1 || p->S > CC_ATTN_S_ROWS || p->S > CC_ATTN_DEC_ROWS || p->H < 1 || p->KVH < 1 || p->H % p->KVH || p->hd < 1 ||
        p->hd > 256 || ps->nmax < 1 || (ps->half < 0 || ps->half > 2)) return 0;
    static int fl = -1;
    if (fl < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH"); fl = e && *e ? atoi(e) : 16; if (fl < 0) fl = 0; }
    static int dec = -1;
    if (dec < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC"); dec = e && *e == '2' ? 2 : !(e && *e == '0'); }
    static int gr = -1;
    if (gr < 0) { const char *e = getenv("COLI_CUDA_ATTN_GROUPED"); gr = e && *e ? atoi(e) : 32; if (gr < 0) gr = 0; }
    if (fl > 0 && p->S >= fl) return 0;
    if (gr > 0 && p->sel_row > 0 && p->S >= gr) return 0;
    const int G = p->H / p->KVH;
    int fk = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    fk = fl > 0 && ((c->major >= 7 && 16 % G == 0 && (p->hd == 64 || p->hd == 128 || p->hd == 256)) || cc_attn_f2_fits(c, p, G));
#endif
    int lists = 0;
    if (p->sel_row > 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_SEL"); lists = !(e && *e == '0'); }
    *split = dec && (p->sel_row <= 0 ? fk || dec == 2 : lists);
    *gq = *split && p->k_off % 4 == 0 && p->v_off % 4 == 0 ? cc_decg_heads(G, p->hd) : 0;
    *hc = *gq ? 4 * p->KVH : p->H;
    *nb = *split ? cc_attn_s_blocks(ps->nmax, *hc) : 0;
    *need = *split ? (size_t)p->S * p->H * *nb * (p->hd + 4) * sizeof(float) : 0;
    return 1;
}
static int cc_sdec_grow(CcCtx *c, size_t need) {
    if (need <= c->sdec_bytes && c->sdec) return 1;
    if (c->capturing) { c->cap_broke = 1; std::fprintf(stderr, "[CUDA] chain: attn_s: the scratch would grow during a capture (attn_s_reserve first)\n"); return 0; }
    if (c->sdec) {
        if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "attn scratch")) return 0; cc_adec_reap(c); }
        c->adec_old[c->adec_n_old++] = c->sdec;
    }
    c->sdec = nullptr; c->sdec_bytes = 0;
    const size_t want = need + need / 2;
    if (cudaMalloc((void **)&c->sdec, want) == cudaSuccess) c->sdec_bytes = want;
    else { c->sdec = nullptr; (void)cudaGetLastError(); return 0; }
    return 2;
}
template <typename KT>
static void cc_decg_s_launch(CcCtx *c, int G, const float *q, const KT *kc, const KT *vc, float *xs, const CcAttn &p, int nb, int hc,
                             const int *sel, const int *stp, int nmax) {
    int rows = 0;
    if (p.S > 1) { const char *e = getenv("COLI_CUDA_ATTN_DEC_ROWS"); rows = !(e && *e == '0'); }
    dim3 g = rows ? dim3((unsigned)p.S, (unsigned)p.KVH, (unsigned)nb) : dim3((unsigned)p.KVH, (unsigned)nb, (unsigned)p.S);
    size_t sm = (size_t)G * (p.hd + 256) * sizeof(float);
    int tpp = cc_decg_tpp();
    #define CC_DECGS_G(TPP_) do { \
        switch (G) { \
        case 2:  coli_launch(cc_attn_decg_sk<2,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        case 4:  coli_launch(cc_attn_decg_sk<4,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        case 6:  coli_launch(cc_attn_decg_sk<6,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        case 8:  coli_launch(cc_attn_decg_sk<8,  TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        case 12: coli_launch(cc_attn_decg_sk<12, TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        default: coli_launch(cc_attn_decg_sk<16, TPP_, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, hc, tpp, rows, sel, stp, nmax); break; \
        } \
    } while (0)
    if (tpp == 4)      CC_DECGS_G(4);
    else if (tpp == 2) CC_DECGS_G(2);
    else               CC_DECGS_G(-1);
    #undef CC_DECGS_G
}
template <typename KT>
static int cc_attn_s_t(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, CcBuf *step, const CcAttnS *ps) {
    CcCtx *c = live();
    if (!c || !ps || !q || !kc || !vc || !o || !cc_step_rec(step, ps->step_off)) return 0;
    const CcAttn *p = &ps->a;
    if ((p->has_gate && !gate) || (p->sel_row > 0 && !sel)) return 0;
    int split, gq, hc, nb; size_t need;
    if (!cc_attn_s_plan(c, ps, &split, &gq, &hc, &nb, &need)) return 0;
    const int *sp = sel ? (const int *)sel->d : nullptr;
    int *stp = reinterpret_cast<int *>(step->d) + ps->step_off;
    if (!split) {
        coli_launch(cc_attn_sk<KT>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p,
                    stp, 0);
        return launched(c, "attn (step)");
    }
    if (!cc_sdec_grow(c, need)) return 0;
    coli_launch(cc_attn_sk<KT>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p,
                stp, CC_ATTN_DEC_MIN);
    if (!launched(c, "attn (step)")) return 0;
    const int *ls = p->sel_row > 0 ? sp : nullptr;
    if (gq) cc_decg_s_launch(c, gq, fp(q), kvp<KT>(kc), kvp<KT>(vc), c->sdec, *p, nb, hc, ls, (const int *)stp, ps->nmax);
    else coli_launch(cc_attn_dec_sk<KT>, dim3((unsigned)p->H, (unsigned)nb, (unsigned)p->S), 256, 0, c->stream,
                     fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->sdec, *p, 0, nb, p->H, ls, stp, ps->nmax);
    coli_launch(cc_attn_dec_sk<KT>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->sdec, *p, 1, nb, hc, ls, stp, ps->nmax);
    return launched(c, "attn (step, positions in blocks)");
}
static int cc_attn_s_i8(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, CcBuf *step, const CcAttnS *ps) {
    CcCtx *c = live();
    if (!c || !ps || !q || !kc || !vc || !o || !cc_step_rec(step, ps->step_off)) return 0;
    const CcAttn *p = &ps->a;
    if ((p->has_gate && !gate) || (p->sel_row > 0 && !sel)) return 0;
    int split, gq, hc, nb; size_t need;
    if (!cc_attn_s_plan(c, ps, &split, &gq, &hc, &nb, &need)) return 0;
    const int *sp = sel ? (const int *)sel->d : nullptr;
    int *stp = reinterpret_cast<int *>(step->d) + ps->step_off;
    if (!split) {
        coli_launch(cc_attn_sk<int8_t>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), sp, *p, stp, 0);
        return launched(c, "attn i8 (step)");
    }
    if (!cc_sdec_grow(c, need)) return 0;
    coli_launch(cc_attn_sk<int8_t>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), sp, *p, stp, CC_ATTN_DEC_MIN);
    if (!launched(c, "attn i8 (step)")) return 0;
    const int *ls = p->sel_row > 0 ? sp : nullptr;
    if (gq == 12 && p->hd == 256) {
        int rows = p->S > 1;
        dim3 g = rows ? dim3((unsigned)p->S, (unsigned)p->KVH, (unsigned)nb) : dim3((unsigned)p->KVH, (unsigned)nb, (unsigned)p->S);
        size_t sm = (size_t)12 * (p->hd + 256) * sizeof(float);
        coli_launch(cc_attn_decg_sk<12, 4, int8_t>, g, 256, sm, c->stream, fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), c->sdec, *p, nb, hc, 4, rows, ls, (const int *)stp, ps->nmax);
    } else {
        coli_launch(cc_attn_dec_sk<int8_t>, dim3((unsigned)p->H, (unsigned)nb, (unsigned)p->S), 256, 0, c->stream, fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), c->sdec, *p, 0, nb, p->H, ls, stp, ps->nmax);
        hc = p->H;
    }
    coli_launch(cc_attn_dec_sk<int8_t>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream, fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), c->sdec, *p, 1, nb, hc, ls, stp, ps->nmax);
    return launched(c, "attn i8 (step, blocks)");
}
static int cc_attn_s(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, CcBuf *step, const CcAttnS *p) {
    if (!p) return 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (p->half == 2) return cc_attn_s_i8(q, kc, vc, o, gate, sel, step, p);
    if (p->half) return cc_attn_s_t<__half>(q, kc, vc, o, gate, sel, step, p);
#else
    if (p->half) return 0;
#endif
    return cc_attn_s_t<float>(q, kc, vc, o, gate, sel, step, p);
}
static int cc_attn_s_reserve(const CcAttnS *p) {
    CcCtx *c = live();
    if (!c || !p) return 0;
    int split, gq, hc, nb; size_t need;
    if (!cc_attn_s_plan(c, p, &split, &gq, &hc, &nb, &need)) return 0;
    return split ? cc_sdec_grow(c, need) : 1;
}
#define CC_STEP_OPS cc_step_load, cc_kv_append_s, cc_qsa_s, cc_attn_s, cc_attn_s_reserve

/* ---- multi-block parallel argmax + softmax probability (COLI_CUDA_PICK_MB) --------------- */
#define CC_PICK_MB_P 64
#define CC_PICK_MB_MAX_ROWS 16
__global__ static void __launch_bounds__(256) cc_pick_mb_max_k(const float *__restrict__ lg, float *__restrict__ pmax,
        int *__restrict__ pidx, int n) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.y, b = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const float *lr = lg + (size_t)row * n;
    const int chunk = (n + CC_PICK_MB_P - 1) / CC_PICK_MB_P;
    const int lo = b * chunk, hi = min(lo + chunk, n);
    float bv = -__int_as_float(0x7f800000);
    int be = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        float v = lr[i];
        if (v > bv || (v == bv && i < be)) { bv = v; be = i; }
    }
    __shared__ float rv[8];
    __shared__ int ri[8];
    float m = cc_wmax(bv);
    int me = cc_wmin(bv == m ? be : 0x7fffffff);
    if (lane == 0) { rv[sg] = m; ri[sg] = me; }
    __syncthreads();
    if (tid == 0) {
        float mx = rv[0]; int best = ri[0];
        for (int g = 1; g < 8; g++)
            if (rv[g] > mx || (rv[g] == mx && ri[g] < best)) { mx = rv[g]; best = ri[g]; }
        pmax[row * CC_PICK_MB_P + b] = mx;
        pidx[row * CC_PICK_MB_P + b] = best;
    }
}
__global__ static void __launch_bounds__(64) cc_pick_mb_sel_k(const float *__restrict__ pmax, const int *__restrict__ pidx,
        void *__restrict__ out, float *__restrict__ rmax) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    float bv = pmax[row * CC_PICK_MB_P + tid];
    int be = pidx[row * CC_PICK_MB_P + tid];
    __shared__ float rv[2];
    __shared__ int ri[2];
    float m = cc_wmax(bv);
    int me = cc_wmin(bv == m ? be : 0x7fffffff);
    if (lane == 0) { rv[sg] = m; ri[sg] = me; }
    __syncthreads();
    if (tid == 0) {
        float mx = rv[0]; int best = ri[0];
        if (rv[1] > mx || (rv[1] == mx && ri[1] < best)) { mx = rv[1]; best = ri[1]; }
        ((int *)out)[row * 2] = best == 0x7fffffff ? 0 : best;
        rmax[row] = mx;
    }
}
__global__ static void __launch_bounds__(256) cc_pick_mb_sum_k(const float *__restrict__ lg, const float *__restrict__ rmax,
        float *__restrict__ pz, int n) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.y, b = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const float *lr = lg + (size_t)row * n;
    const float mx = rmax[row];
    const int chunk = (n + CC_PICK_MB_P - 1) / CC_PICK_MB_P;
    const int lo = b * chunk, hi = min(lo + chunk, n);
    float z = 0.f;
    for (int i = lo + tid; i < hi; i += 256) {
        float d = lr[i] - mx;
        if (d > -20.f) z += expf(d);
    }
    __shared__ float rv[8];
    z = cc_wsum(z);
    if (lane == 0) rv[sg] = z;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int g = 0; g < 8; g++) tot += rv[g];
        pz[row * CC_PICK_MB_P + b] = tot;
    }
}
__global__ static void __launch_bounds__(64) cc_pick_mb_fin_k(const float *__restrict__ pz, void *__restrict__ out) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    float tot = 0.f;
    const float *r = pz + row * CC_PICK_MB_P;
    for (int b = 0; b < CC_PICK_MB_P; b++) tot += r[b];
    ((float *)out)[row * 2 + 1] = tot > 0.f ? 1.f / tot : 0.f;
}
static int cc_pick_rows_mb(CcBuf *logits, size_t off, CcBuf *out, int n, int rows) {
    CcCtx *c = live();
    if (!c || !logits || !out || n < 1 || rows < 1 || (off + (size_t)rows * n) * 4 > logits->bytes || out->bytes < (size_t)rows * 8) return 0;
    if (!c->pick_tmp || rows > CC_PICK_MB_MAX_ROWS || n < 4096) {
        coli_launch(cc_pick_k, (unsigned)rows, 256, 0, c->stream, fp(logits) + off, fpw(out), n);
        return launched(c, "pick rows");
    }
    float *pmax = (float *)c->pick_tmp;
    int *pidx = (int *)(pmax + CC_PICK_MB_MAX_ROWS * CC_PICK_MB_P);
    float *pz = (float *)(pidx + CC_PICK_MB_MAX_ROWS * CC_PICK_MB_P);
    float *rmax = pz + CC_PICK_MB_MAX_ROWS * CC_PICK_MB_P;
    const float *lg = fp(logits) + off;
    void *op = (void *)fpw(out);
    coli_launch(cc_pick_mb_max_k, dim3(CC_PICK_MB_P, (unsigned)rows), 256, 0, c->stream, lg, pmax, pidx, n);
    coli_launch(cc_pick_mb_sel_k, dim3((unsigned)rows), 64, 0, c->stream, pmax, pidx, op, rmax);
    coli_launch(cc_pick_mb_sum_k, dim3(CC_PICK_MB_P, (unsigned)rows), 256, 0, c->stream, lg, rmax, pz, n);
    coli_launch(cc_pick_mb_fin_k, dim3((unsigned)rows), 64, 0, c->stream, pz, op);
    return launched(c, "pick rows mb");
}

/* ---- fused CC_EW_COMBINE + CC_EW_HC_APPLY (Q38_FUSE_COMBINE) ----------------------------- */
__global__ static void __launch_bounds__(256) cc_combine_apply_k(float *__restrict__ hcs, float *__restrict__ blk,
        const float *__restrict__ routed, const float *__restrict__ ds, const float *__restrict__ sgd,
        const float *__restrict__ inj, CcEw cb, CcEw ap) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= cb.n) return;
    const int D = cb.D, C = ap.C, W = C * D;
    const int r = (int)(i / D), d = (int)(i - (long long)r * D);
    float t = (cb.flags & 1) ? routed[cb.b_off + r * D + d] : 0.f;
    if (cb.flags & 2) {
        float g = (cb.flags & 4) ? cc_sig(sgd[cb.e_off + r * cb.e_row]) : 1.f;
        t = t + g * ds[cb.c_off + r * D + d];
    }
    if (blk) blk[cb.y_off + i] = t;
    const size_t hb = (size_t)ap.y_off + (size_t)r * W + d;
    const size_t ib = (size_t)ap.a_off + (size_t)r * C;
    for (int k = 0; k < C; k++) hcs[hb + (size_t)k * D] += inj[ib + k] * t;
}
static int cc_combine_apply(CcBuf *hcs, CcBuf *blk, CcBuf *routed, CcBuf *ds, CcBuf *sgd, CcBuf *inj, const CcEw *cb, const CcEw *ap) {
    CcCtx *c = live();
    if (!c || !hcs || !inj || !cb || !ap || cb->op != CC_EW_COMBINE || ap->op != CC_EW_HC_APPLY ||
        !(cb->flags & 8) || cb->D < 1 || ap->D != cb->D || ap->C < 1 || cb->n < 1 || ap->n != cb->n * ap->C) return -1;
    if (((cb->flags & 1) && !routed) || ((cb->flags & 2) && !ds) || ((cb->flags & 4) && !sgd)) return 0;
    coli_launch(cc_combine_apply_k, grid1((size_t)cb->n, 256), 256, 0, c->stream, fpw(hcs), blk ? fpw(blk) : nullptr,
                fp(routed), fp(ds), fp(sgd), fp(inj), *cb, *ap);
    return launched(c, "combine apply");
}

/* ---- fused hyper-connection read (Q38_FUSE_HCNORM) --------------------------------------- */
__global__ static void __launch_bounds__(256) cc_gr_di_k(const float *__restrict__ hn, const void *__restrict__ wd,
        const float *__restrict__ scd, int fmtd, const void *__restrict__ wi, const float *__restrict__ sci, int fmti,
        float *__restrict__ low, float *__restrict__ inj, int W, int R, int C, float fc) {
    COLI_PDL_WAIT();
    const int o = (int)blockIdx.x, s = (int)blockIdx.y, tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const float *x = hn + (size_t)s * W;
    const int is_inj = o >= R;
    const int row = is_inj ? (o - R) : o;
    const int fmt = is_inj ? fmti : fmtd;
    const void *wp = is_inj ? wi : wd;
    const float *scp = is_inj ? sci : scd;
    float sum = 0.f;
    if (fmt == 1) {
        const int8_t *wr = (const int8_t *)wp + (size_t)row * W;
        if ((W & 15) == 0 && (((uintptr_t)wr | (uintptr_t)x) & 15) == 0) {
            const int4 *w16 = (const int4 *)wr;
            const float4 *x4 = (const float4 *)x;
            for (int i = tid; i < (W >> 4); i += 256) {
                int4 v = w16[i];
                const int8_t *q = (const int8_t *)&v;
                float4 a0 = x4[i * 4], a1 = x4[i * 4 + 1], a2 = x4[i * 4 + 2], a3 = x4[i * 4 + 3];
                sum += (float)q[0] * a0.x + (float)q[1] * a0.y + (float)q[2] * a0.z + (float)q[3] * a0.w
                     + (float)q[4] * a1.x + (float)q[5] * a1.y + (float)q[6] * a1.z + (float)q[7] * a1.w
                     + (float)q[8] * a2.x + (float)q[9] * a2.y + (float)q[10] * a2.z + (float)q[11] * a2.w
                     + (float)q[12] * a3.x + (float)q[13] * a3.y + (float)q[14] * a3.z + (float)q[15] * a3.w;
            }
        } else {
            for (int i = tid; i < W; i += 256) sum += x[i] * (float)wr[i];
        }
    } else {
        const float *wr = (const float *)wp + (size_t)row * W;
        if ((W & 3) == 0 && (((uintptr_t)wr | (uintptr_t)x) & 15) == 0) {
            const float4 *w4 = (const float4 *)wr, *x4 = (const float4 *)x;
            for (int i = tid; i < (W >> 2); i += 256) {
                float4 a = x4[i], b = w4[i];
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i = tid; i < W; i += 256) sum += x[i] * wr[i];
        }
    }
    __shared__ float rv[8];
    sum = cc_wsum(sum);
    if (lane == 0) rv[sg] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int g = 0; g < 8; g++) tot += rv[g];
        if (fmt == 1) tot *= scp[row];
        float v = tot / fc;
        if (is_inj) inj[(size_t)s * C + row] = 2.f * cc_sig(v);
        else low[(size_t)s * R + row] = v * cc_sig(v);
    }
}
__global__ static void __launch_bounds__(256) cc_gr_upmix_k(const float *__restrict__ low, const float *__restrict__ hn,
        const void *__restrict__ wu, const float *__restrict__ scu, int fmtu, float *__restrict__ mixed,
        int H, int C, int R, float fc) {
    COLI_PDL_WAIT();
    __shared__ float ls[256];
    const int s = (int)blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    if (tid < R) ls[tid] = low[(size_t)s * R + tid];
    __syncthreads();
    const int d = (int)blockIdx.x * 8 + wp;
    if (d >= H) return;
    const int W = C * H;
    const float *hns = hn + (size_t)s * W;
    float acc = 0.f;
    for (int k = 0; k < C; k++) {
        const int row = k * H + d;
        float dot = 0.f;
        if (fmtu == 1) {
            const int8_t *wr = (const int8_t *)wu + (size_t)row * R;
            for (int r = lane; r < R; r += 32) dot += ls[r] * (float)wr[r];
            dot = cc_wsum(dot) * scu[row];
        } else {
            const float *wr = (const float *)wu + (size_t)row * R;
            for (int r = lane; r < R; r += 32) dot += ls[r] * wr[r];
            dot = cc_wsum(dot);
        }
        if (lane == 0) acc += cc_sig(dot) * hns[(size_t)k * H + d];
    }
    if (lane == 0) mixed[(size_t)s * H + d] = acc / fc;
}
static int cc_gr_read(ColiCudaTensor *down, ColiCudaTensor *up, ColiCudaTensor *inject, CcBuf *hcs, CcBuf *prm, CcBuf *hn,
                      CcBuf *low, CcBuf *mix, CcBuf *mixed, CcBuf *inj, const CcGrRead *p) {
    (void)mix;
    CcCtx *c = live();
    if (!c || !down || !up || !hcs || !prm || !hn || !low || !mixed || !p || p->n < 1 || p->n > 8 ||
        p->H < 1 || p->C < 1 || p->W != p->C * p->H || p->R < 1 || p->R > 256) return -1;
    const int has_inj = p->inject && inject && inj;
    int fmtd = 0, Id = 0, Od = 0, fmtu = 0, Iu = 0, Ou = 0, fmti = 0, Ii = 0, Oi = 0;
    if (!coli_cuda_tensor_shape(down, &fmtd, &Id, &Od) || !coli_cuda_tensor_shape(up, &fmtu, &Iu, &Ou) ||
        coli_cuda_tensor_device(down) != c->device || coli_cuda_tensor_device(up) != c->device ||
        (fmtd != 0 && fmtd != 1) || (fmtu != 0 && fmtu != 1) || Id != p->W || Od != p->R || Iu != p->R || Ou != p->W) return -1;
    const void *wd = nullptr, *wu = nullptr, *wi = nullptr;
    const float *scd = nullptr, *scu = nullptr, *sci = nullptr;
    if (!coli_cuda_tensor_dev(down, &wd, &scd, nullptr) || !coli_cuda_tensor_dev(up, &wu, &scu, nullptr)) return -1;
    if ((fmtd == 1 && !scd) || (fmtu == 1 && !scu)) return -1;
    if (has_inj) {
        if (!coli_cuda_tensor_shape(inject, &fmti, &Ii, &Oi) || coli_cuda_tensor_device(inject) != c->device ||
            (fmti != 0 && fmti != 1) || Ii != p->W || Oi != p->C || !coli_cuda_tensor_dev(inject, &wi, &sci, nullptr) ||
            (fmti == 1 && !sci)) return -1;
    }
    CcNorm np = {p->n * p->C, p->H, p->C, 0, p->W, p->H, 0, p->W, p->H, p->norm_off, p->C, CC_NORM_ADD1, p->eps, 1.f};
    coli_launch(cc_norm_k<0>, grid1((size_t)np.nseg, 1), 256, 0, c->stream, fp(hcs), fp(prm), fpw(hn), np);
    coli_launch(cc_gr_di_k, dim3((unsigned)(p->R + (has_inj ? p->C : 0)), (unsigned)p->n), 256, 0, c->stream,
                fp(hn), wd, scd, fmtd, wi, sci, fmti, fpw(low), has_inj ? fpw(inj) : nullptr, p->W, p->R, p->C, p->fc);
    coli_launch(cc_gr_upmix_k, dim3((unsigned)((p->H + 7) / 8), (unsigned)p->n), 256, 0, c->stream,
                fp(low), fp(hn), wu, scu, fmtu, fpw(mixed), p->H, p->C, p->R, p->fc);
    g_st.matmuls += has_inj ? 3 : 2;
    return launched(c, "gr_read");
}

/* ---- device-side doorbell wait_ge / flag_set (Q38_CC_DOORBELL_GRAPH) --------------------- */
__global__ static void cc_flag_set_k(volatile unsigned *f, const int *stp, int sw, unsigned add) {
    COLI_PDL_WAIT();
    __threadfence_system();
    *f = (unsigned)stp[sw] + add;
    __threadfence_system();
}
__global__ static void cc_wait_ge_k(volatile unsigned *f, const int *stp, int sw, unsigned add, unsigned long long ns) {
    COLI_PDL_WAIT();
    const unsigned v = (unsigned)stp[sw] + add;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (unsigned k = 1; *f < v; k++) {
        if (k & 1023u) continue;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > ns) { f[1] = v; break; }
    }
#else
    (void)ns;
    while (*f < v) { }
#endif
    __threadfence_system();
}
static int cc_wait_ge(CcBuf *flag, size_t word, CcBuf *step, size_t step_off, int sw, unsigned add) {
    CcCtx *c = live();
    if (!c || !flag || !flag->d || flag->kind != CC_UP || (word + 2) * 4 > flag->bytes ||
        !cc_step_rec(step, (long long)step_off) || sw < 0 || sw >= CC_STEP_INTS) return 0;
    static unsigned long long ns;
    if (!ns) {
        const char *e = getenv("COLI_CUDA_HOST_WAIT_S");
        const double s = e && *e && atof(e) > 0 ? atof(e) : 30.0;
        ns = (unsigned long long)(s * 1e9);
    }
    coli_launch(cc_wait_ge_k, 1, 1, 0, c->stream, (volatile unsigned *)flag->d + word,
                reinterpret_cast<const int *>(step->d) + step_off, sw, add, ns);
    return launched(c, "wait ge");
}
static int cc_flag_set(CcBuf *flag, size_t word, CcBuf *step, size_t step_off, int sw, unsigned add) {
    CcCtx *c = live();
    if (!c || !flag || !flag->d || flag->kind != CC_DOWN || (word + 1) * 4 > flag->bytes ||
        !cc_step_rec(step, (long long)step_off) || sw < 0 || sw >= CC_STEP_INTS) return 0;
    coli_launch(cc_flag_set_k, 1, 1, 0, c->stream, (volatile unsigned *)flag->d + word,
                reinterpret_cast<const int *>(step->d) + step_off, sw, add);
    return launched(c, "flag set");
}

/* sample_rows (Q36_GPU_SAMPLE): the nucleus candidates of each row, so a sampled step brings down a few
 * hundred (id, logit) pairs instead of the whole row. p = expf((v - mx) / temp) as serve_sample writes it
 * (no fast math in this build: the division is IEEE, expf within 2 ulp of the host's); the host recomputes
 * every candidate's p, sorts and draws. Scratch a row: psum[P] double, pbkt[P][256] double, pmax[P] float,
 * then mx, last, cnt, flags. */
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
struct CcSampScr { double *psum, *pbkt; float *pmax; float *mx; int *last, *cnt, *flags; };
__device__ static inline CcSampScr cc_samp_scr(void *scr, int row) {
    char *b = (char *)scr + (size_t)row * CC_SAMPLE_SCR;
    CcSampScr s;
    s.psum = (double *)b; s.pbkt = s.psum + CC_SAMPLE_P; s.pmax = (float *)(s.pbkt + CC_SAMPLE_P * 256);
    s.mx = s.pmax + CC_SAMPLE_P; s.last = (int *)(s.mx + 1); s.cnt = s.last + 1; s.flags = s.cnt + 1;
    return s;
}
__device__ static inline int cc_samp_bucket(float p) { return 255 - (int)((__float_as_uint(p) >> 23) & 255u); }
__global__ static void __launch_bounds__(256) cc_samp_max_k(const float *__restrict__ lg, int n, void *scr) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, row = (int)blockIdx.y, tid = threadIdx.x;
    const int chunk = (n + CC_SAMPLE_P - 1) / CC_SAMPLE_P, i0 = b * chunk, i1 = min(n, i0 + chunk);
    lg += (size_t)row * n;
    float m = -__int_as_float(0x7f800000);
    for (int i = i0 + tid; i < i1; i += 256) { float v = lg[i]; if (v > m) m = v; }
    __shared__ float rv[8];
    m = cc_wmax(m);
    if ((tid & 31) == 0) rv[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        float t = rv[0];
        for (int g = 1; g < 8; g++) if (rv[g] > t) t = rv[g];
        cc_samp_scr(scr, row).pmax[b] = t;
    }
}
__global__ static void __launch_bounds__(256) cc_samp_sum_k(const float *__restrict__ lg, int n, const float *prm, void *scr) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, row = (int)blockIdx.y, tid = threadIdx.x;
    const int chunk = (n + CC_SAMPLE_P - 1) / CC_SAMPLE_P, i0 = b * chunk, i1 = min(n, i0 + chunk);
    CcSampScr s = cc_samp_scr(scr, row);
    __shared__ double red[256], bk[256];
    __shared__ float smx;
    if (tid == 0) { float t = s.pmax[0]; for (int g = 1; g < CC_SAMPLE_P; g++) if (s.pmax[g] > t) t = s.pmax[g]; smx = t; }
    bk[tid] = 0.0;
    __syncthreads();
    const float mx = smx, temp = prm[0];
    lg += (size_t)row * n;
    double acc = 0.0;
    for (int i = i0 + tid; i < i1; i += 256) {
        float p = expf((lg[i] - mx) / temp);
        acc += p;
        atomicAdd(&bk[cc_samp_bucket(p)], (double)p);
    }
    red[tid] = acc;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) { if (tid < h) red[tid] += red[tid + h]; __syncthreads(); }
    if (tid == 0) s.psum[b] = red[0];
    s.pbkt[b * 256 + tid] = bk[tid];
}
__global__ static void __launch_bounds__(256) cc_samp_cut_k(const float *prm, void *scr, void *out, int out_row0, int cap) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.x, tid = threadIdx.x;
    CcSampScr s = cc_samp_scr(scr, row);
    __shared__ double tb[256];
    double t = 0.0;
    for (int b = 0; b < CC_SAMPLE_P; b++) t += s.pbkt[b * 256 + tid];
    tb[tid] = t;
    __syncthreads();
    if (tid != 0) return;
    double sum = 0.0;
    float mx = s.pmax[0];
    for (int b = 0; b < CC_SAMPLE_P; b++) { sum += s.psum[b]; if (s.pmax[b] > mx) mx = s.pmax[b]; }
    const double cut = (double)prm[1] * sum;
    int last = 0; double total = 0.0;
    while (last < 256) { total += tb[last]; if (total >= cut) break; last++; }
    last = last + 2 > 255 ? 255 : last + 2;   /* serve_sample's one more bucket, and one for the device's expf */
    const int bad = !isfinite(sum) || !(sum > 0.0) || !isfinite(mx);
    *s.mx = mx; *s.last = last; *s.cnt = 0; *s.flags = bad ? 2 : 0;
    CcSampleHdr *h = (CcSampleHdr *)((char *)out + (size_t)(out_row0 + row) * CC_SAMPLE_ROW(cap));
    h->mx = mx; h->n = 0; h->flags = bad ? 2 : 0; h->last = last; h->sum = sum; h->picked = 0; h->pad = 0;
}
__global__ static void __launch_bounds__(256) cc_samp_pick_k(const float *__restrict__ lg, int n, const float *prm, void *scr,
                                                              void *out, int out_row0, int cap) {
    COLI_PDL_WAIT();
    const int b = (int)blockIdx.x, row = (int)blockIdx.y, tid = threadIdx.x;
    const int chunk = (n + CC_SAMPLE_P - 1) / CC_SAMPLE_P, i0 = b * chunk, i1 = min(n, i0 + chunk);
    CcSampScr s = cc_samp_scr(scr, row);
    if (*s.flags) return;
    const float mx = *s.mx, temp = prm[0];
    const int last = *s.last;
    /* Direct logit lower bound for bucket <= last: p >= 2^((255 - last) - 127), so 99.9% of vocab skips expf(). */
    const float v_cut = (last < 254) ? (mx + temp * ((float)((255 - last) - 127) * 0.69314718f - 1e-3f)) : -__int_as_float(0x7f800000);
    CcSampleCand *cd = (CcSampleCand *)((char *)out + (size_t)(out_row0 + row) * CC_SAMPLE_ROW(cap) + sizeof(CcSampleHdr));
    lg += (size_t)row * n;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = lg[i];
        if (v < v_cut) continue;
        const float p = expf((v - mx) / temp);
        if (cc_samp_bucket(p) > last) continue;
        const int slot = atomicAdd(s.cnt, 1);
        if (slot < cap) { CcSampleCand c; c.id = i; c.lg = v; cd[slot] = c; }
    }
}
__global__ static void __launch_bounds__(256) cc_samp_fin_k(const float *prm, int has_u, void *scr, void *out, int out_row0, int rows, int cap) {
    COLI_PDL_WAIT();
    const int row = (int)blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    CcSampScr s = cc_samp_scr(scr, row);
    CcSampleHdr *h = (CcSampleHdr *)((char *)out + (size_t)(out_row0 + row) * CC_SAMPLE_ROW(cap));
    const int c = *s.cnt;
    const int flags = *s.flags | (c > cap ? 1 : 0);
    const int n = c < cap ? c : cap;
    if (tid == 0) {
        h->n = n;
        h->flags = flags;
        h->picked = 0;
    }
    /* In-kernel GPU nucleus sort + RNG draw when single-row u is provided and candidate count fits in shared memory (<= 512). */
    if (has_u && rows == 1 && prm[3] == 1.f && !flags && n > 0 && n <= 512) {
        __shared__ float sp[512];
        __shared__ int sid[512];
        const float mx = h->mx, temp = prm[0];
        const CcSampleCand *cd = (const CcSampleCand *)((const char *)h + sizeof(CcSampleHdr));
        int m = 1;
        while (m < n) m <<= 1;
        for (int i = tid; i < m; i += 256) {
            if (i < n) {
                sp[i] = expf((cd[i].lg - mx) / temp);
                sid[i] = cd[i].id;
            } else {
                sp[i] = -1.f;
                sid[i] = 0x7fffffff;
            }
        }
        __syncthreads();
        /* Bitonic sort: descending by sp, ascending by sid on ties (matches serve_nucleus_cand). */
        for (int k = 2; k <= m; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < m; i += 256) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        float pa = sp[i], pb = sp[ixj];
                        int ia = sid[i], ib = sid[ixj];
                        bool asc = ((i & k) == 0);
                        bool a_better = (pa > pb) || (pa == pb && ia < ib);
                        bool swap = asc ? !a_better : a_better;
                        if (swap) { sp[i] = pb; sp[ixj] = pa; sid[i] = ib; sid[ixj] = ia; }
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            const double cut = (double)prm[1] * h->sum;
            double kept = 0.0;
            int keep_n = 0;
            for (int i = 0; i < n; i++) {
                kept += (double)sp[i];
                keep_n = i + 1;
                if (kept >= cut) break;
            }
            const double r = (double)prm[2] * kept;
            double acc = 0.0;
            int pick = sid[0];
            for (int i = 0; i < keep_n; i++) {
                acc += (double)sp[i];
                if (acc >= r) { pick = sid[i]; break; }
            }
            h->picked = pick + 1;
        }
        __syncthreads();
    }
    if (tid == 0) __threadfence_system();
}
static int cc_sample_rows(CcBuf *logits, size_t off, CcBuf *prm, CcBuf *scr, CcBuf *out, int out_row0, int n, int rows, int cap) {
    CcCtx *c = live();
    if (!c || !logits || !prm || !scr || !out || !logits->d || !prm->d || !scr->d || !out->d || n < 1 || rows < 1 || rows > 1024 ||
        cap < 1 || out_row0 < 0 || (off + (size_t)rows * n) * 4 > logits->bytes || prm->bytes < 8 ||
        scr->bytes < (size_t)rows * CC_SAMPLE_SCR || (size_t)(out_row0 + rows) * CC_SAMPLE_ROW(cap) > out->bytes) return 0;
    const float *lg = fp(logits) + off, *pr = fp(prm);
    const int has_u = prm->bytes >= 16 ? 1 : 0;
    void *sc = (void *)fpw(scr), *op = (void *)fpw(out);
    coli_launch(cc_samp_max_k, dim3(CC_SAMPLE_P, (unsigned)rows), 256, 0, c->stream, lg, n, sc);
    coli_launch(cc_samp_sum_k, dim3(CC_SAMPLE_P, (unsigned)rows), 256, 0, c->stream, lg, n, pr, sc);
    coli_launch(cc_samp_cut_k, dim3((unsigned)rows), 256, 0, c->stream, pr, sc, op, out_row0, cap);
    coli_launch(cc_samp_pick_k, dim3(CC_SAMPLE_P, (unsigned)rows), 256, 0, c->stream, lg, n, pr, sc, op, out_row0, cap);
    coli_launch(cc_samp_fin_k, dim3((unsigned)rows), 256, 0, c->stream, pr, has_u, sc, op, out_row0, rows, cap);
    return launched(c, "sample rows");
}
#define CC_SAMPLE_OP cc_sample_rows
#else
#define CC_SAMPLE_OP nullptr   /* HIP: the host samples */
#endif

static int cc_kv_copy_i8(CcBuf *dst, CcBuf *src, CcBuf *dst2, CcBuf *src2, int pos_base, int S, int heads, int cap, int len) {
    CcCtx *c = live();
    if (!c || !dst || !src || !dst->d || !src->d || S < 1 || heads < 1 || len < 1 || pos_base < 0 || pos_base + S > cap) return 0;
    const size_t need = (size_t)heads * (size_t)cap * ((size_t)len + 4u);
    if (need > dst->bytes || (size_t)S * heads * len * 4u > src->bytes) return 0;
    if (dst2 && (!src2 || !dst2->d || !src2->d || need > dst2->bytes || (size_t)S * heads * len * 4u > src2->bytes)) return 0;
    CcKvAppend ka = { S, heads, len, 2, 0, cap, pos_base, cap * len, len, 0, heads * len, len, 0 };
    coli_launch(cc_kv_append_i8_k, (unsigned)(S * heads), 32, 0, c->stream,
                (void *)dst->d, fp(src), dst2 ? (void *)dst2->d : nullptr, src2 ? fp(src2) : nullptr, ka, (int *)nullptr);
    return launched(c, "kv copy i8");
}
static int cc_attn_i8(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p) {
    CcCtx *c = live();
    if (!c || !p || !q || !kc || !vc || !o || p->S < 1 || p->H < 1 || p->KVH < 1 || p->H % p->KVH) return 0;
    if ((p->has_gate && !gate) || (p->sel_row > 0 && !sel)) return 0;
    const int *sp = sel ? (const int *)sel->d : nullptr;
    const int G = p->H / p->KVH;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (p->S >= 16 && p->hd == 256 && c->major >= 8 &&
        ((p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) == 0) {
        if (64 % G == 0) {
            dim3 fg((unsigned)((p->S + 64 / G - 1) / (64 / G)), (unsigned)p->KVH);
            static int f2_i8_ok = 0;
            if (cc_f2_256<32, int8_t>(c, f2_i8_ok, fg, q, kc, vc, o, gate, p, G, 0, (const float *)nullptr, 0, 0, sp))
                return launched(c, "attn i8 flash");
        } else if (48 % G == 0) {
            static int w6 = -1;
            if (w6 < 0) { const char *e = getenv("COLI_CUDA_ATTN_F2_WARPS"); w6 = !(e && atoi(e) == 3); }
            if (w6 && 96 % G == 0) {
                dim3 f6((unsigned)((p->S + 96 / G - 1) / (96 / G)), (unsigned)p->KVH);
                static int f2_i8_b6 = 0;
                if (cc_f2_256<32, int8_t, 6>(c, f2_i8_b6, f6, q, kc, vc, o, gate, p, G, 0, (const float *)nullptr, 0, 0, sp))
                    return launched(c, "attn i8 flash (6w)");
            }
            dim3 f3((unsigned)((p->S + 48 / G - 1) / (48 / G)), (unsigned)p->KVH);
            static int f2_i8_b3 = 0, f2_i8_m3 = 0;
            if (cc_f2_256<32, int8_t, 3>(c, f2_i8_b3, f3, q, kc, vc, o, gate, p, G, 0, (const float *)nullptr, 0, 0, sp) ||
                cc_f2_256<16, int8_t, 3>(c, f2_i8_m3, f3, q, kc, vc, o, gate, p, G, 0, (const float *)nullptr, 0, 0, sp))
                return launched(c, "attn i8 flash (3w)");
        }
    }
    const int nt = p->pos_base + p->S;
    if (p->S <= CC_ATTN_DEC_ROWS && G == 12 && p->hd == 256 && nt >= CC_ATTN_DEC_MIN && p->k_off == 0 && p->v_off == 0) {
        int k = CC_ATTN_DEC_MIN - (p->pos_base + 1);
        if (k > 0) {
            CcAttn a = *p; a.S = k;
            coli_launch(cc_attn_k<int8_t>, dim3((unsigned)p->H, (unsigned)k), 128, 0, c->stream,
                        fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), sp, a, 0, (const float *)nullptr, 0, 0);
            if (!launched(c, "attn i8")) return 0;
            CcAttn b = *p; b.S -= k; b.pos_base += k; b.q_off += k * p->q_row; b.o_off += k * p->o_row; b.g_off += k * p->g_row;
            if (b.sel_row > 0) b.sel_off += k * p->sel_row;
            return cc_attn_i8(q, kc, vc, o, gate, sel, &b);
        }
        int hc = 4 * p->KVH, nb = 1;
        for (int r = 0; r < p->S; r++) {
            int n = p->pos_base + r + 1, L = cc_attn_dec_len(n, hc), m = (n + L - 1) / L;
            if (p->sel_row > 0) {
                int nl = n < p->sel_row - 1 ? n : p->sel_row - 1;
                int ml = cc_attn_s_blocks(nl, hc);
                if (ml > m) m = ml;
            }
            if (m > nb) nb = m;
        }
        size_t need = (size_t)p->S * p->H * nb * (p->hd + 4) * sizeof(float);
        if (cc_sdec_grow(c, need)) {
            int rows = p->S > 1;
            dim3 g = rows ? dim3((unsigned)p->S, (unsigned)p->KVH, (unsigned)nb) : dim3((unsigned)p->KVH, (unsigned)nb, (unsigned)p->S);
            size_t sm = (size_t)12 * (p->hd + 256) * sizeof(float);
            const int *ls = p->sel_row > 0 ? sp : nullptr;
            coli_launch(cc_attn_decg_k<12, 4, int8_t>, g, 256, sm, c->stream,
                        fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), c->sdec, *p, nb, 0, 0, hc, 4, rows, ls);
            coli_launch(cc_attn_dec_k<int8_t>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                        fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), c->sdec, *p, 1, nb, 0, (const float *)nullptr, 0, 0, hc, ls);
            return launched(c, "attn i8 decg");
        }
    }
#endif
    coli_launch(cc_attn_k<int8_t>, dim3((unsigned)p->H, (unsigned)p->S), 128, 0, c->stream,
                fp(q), kvp<int8_t>(kc), kvp<int8_t>(vc), fpw(o), fp(gate), sp, *p, 0, (const float *)nullptr, 0, 0);
    return launched(c, "attn i8");
}
__global__ static void __launch_bounds__(256) cc_logit_penalty_k(float *__restrict__ lg, int n, const void *__restrict__ pen_buf) {
    COLI_PDL_WAIT();
    const CcPenaltyHdr *h = (const CcPenaltyHdr *)pen_buf;
    const int cnt = h->count < CC_PENALTY_MAX ? h->count : CC_PENALTY_MAX;
    const float pp = h->pres_pen, rp = h->rep_pen;
    if (cnt <= 0 || (pp <= 0.f && rp <= 1.f)) return;
    const int *ids = (const int *)((const char *)pen_buf + sizeof(CcPenaltyHdr));
    float *row = lg + (size_t)blockIdx.x * (size_t)n;
    for (int i = (int)threadIdx.x; i < cnt; i += 256) {
        const int id = ids[i];
        if ((unsigned)id < (unsigned)n) {
            float v = row[id];
            if (rp > 1.f) v = v > 0.f ? v / rp : v * rp;
            if (pp > 0.f) v -= pp;
            row[id] = v;
        }
    }
    COLI_PDL_LAUNCH_DEPENDENTS();
}
static int cc_logit_penalty(CcBuf *logits, size_t off, CcBuf *pen, int n, int rows) {
    CcCtx *c = live();
    if (!c || !logits || !pen || !logits->d || !pen->d || n < 1 || rows < 1 || rows > 1024 ||
        (off + (size_t)rows * (size_t)n) * 4u > logits->bytes || pen->bytes < CC_PENALTY_BYTES) return 0;
    coli_launch(cc_logit_penalty_k, dim3((unsigned)rows), 256, 0, c->stream, fpw(logits) + off, n, (const void *)pen->d);
    return launched(c, "logit penalty");
}

static int cc_ink2_caps_(void) { return CC_INK2_MOE | CC_INK2_LOOPGATE | CC_INK2_MOE_ROWS | CC_INK2_MOE_ROWS_I4 | CC_MOE_CLAMP | CC_ROUTE_GIVEN; }
static const ColiCudaChainOps g_cc_ops = {
    sizeof(ColiCudaChainOps),
    cc_init, cc_ready, cc_lost_, cc_shutdown, cc_device, cc_device_now,
    cc_buf, cc_free, cc_reserve, cc_ptr, cc_bytes,
    cc_begin, cc_submit, cc_finish,
    cc_copy, cc_zero, cc_copy_regions, cc_write, cc_read,
    cc_matmul, cc_norm, cc_rope, cc_attn, cc_dnconv, cc_dnrec, cc_ew,
    cc_stats,
    cc_qsa, cc_ple,
    cc_route, cc_moe, cc_signal, cc_wait_host, coli_cuda_tensor_dev,
    cc_fetch, cc_fetch_wait, cc_fetch_done, cc_dev_addr,
    cc_moe_stage_op, cc_host_up, cc_host_up_done,
    cc_attn_w,
    cc_muse,
    cc_attn_w2,
    cc_kv16,
    cc_rope_f16,
    cc_pick,
    cc_matmul_rows,
    cc_kvh,
    cc_attn_h,
    cc_attn_wh,
    cc_copy_regions_h,
    cc_enc_norm, cc_enc_bias, cc_enc_geglu, cc_enc_rope, cc_enc_addrow, cc_enc_attn, cc_enc_rel,
    cc_lfm3,
    cc_matmul_glu,
    cc_addnorm,
    cc_pick_rows,
    cc_host_up_n,
    cc_preload,
    cc_moe_cols,
    cc_matmul_hcmix,
    cc_mhc, cc_ds_attn, cc_ds_rope, cc_ds_compress, cc_ds_score, cc_ds_cand, cc_ds_topk, cc_ds_engram,
    cc_kda_conv, cc_kda_rec,
    cc_mla_core, cc_mla_rope, cc_mla_lnorm, cc_mla_hgemv, cc_dsa_pool_keys, cc_dsa_pool_select, cc_dsa_select, cc_mla_hgemv_q8,
    cc_ares_mix, cc_situ,
    cc_dflash, cc_dfconv, cc_dftopk, cc_dftap,
    cc_wait_host_if,
    cc_sconv, cc_relattn, cc_ink2_mix, cc_ink2_clip, cc_ink2_dconv,
    cc_fetch_at, cc_fetch_wait_at, cc_fetch_done_at,
    cc_ink2_caps_,
    cc_ew_norm, cc_matmul_swiglu, cc_select_qwen36_profile, cc_set_kernel_mask_, cc_swiglu_pair_codes,
    cc_probe_qwen36_profile_,
    CC_GRAPH_OPS,
    cc_relattn_pb, cc_ink2_kv_put,
    cc_relattn_kv16_set,
    cc_sconv_rows, cc_ink2_dconv_rows, cc_relattn_rows, cc_ink2_kv_put_rows,
    cc_mla_lat16_set,
    cc_hadamard,
    cc_attn_full,
    cc_vae,
    cc_ds_round, cc_ds_swiglu,
    cc_hy4_hc, cc_hy4_engram, cc_hy4_rope, cc_hy4_kv, cc_hy4_put, cc_hy4_pool, cc_hy4_sel, cc_hy4_attn,
    cc_ergo,
    cc_mark,
    cc_matmul_multi,
    cc_buf_view,
    cc_side_begin, cc_side_end, cc_side_join,
    cc_route_dup,
    cc_moe_sum_wait,
    cc_norm_half,
    cc_norm_q,
    cc_write_rep,
    cc_apply_norm_q,
    cc_norm_rope,
    cc_kv_store,
    cc_router_route,
    cc_moe_xq,
    CC_STEP_OPS,
    cc_pick_rows_mb,
    cc_gr_read, cc_combine_apply,
    cc_wait_ge, cc_flag_set,
    CC_SAMPLE_OP,                                  /* sample_rows (Q36_GPU_SAMPLE) */
    cc_kv_copy_i8, cc_attn_i8,                     /* INT8 GPU KV cache (Q38_CC_KV8) */
    cc_logit_penalty,                              /* GPU-native presence & repeat penalty */
};
extern "C" const ColiCudaChainOps *coli_cuda_chain_ops(void) { return &g_cc_ops; }
