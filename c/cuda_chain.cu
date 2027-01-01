/* cuda_chain.cu -- the dense chain on a CUDA device: cuda_chain.h's table.
 *
 * Buffers, frames and the chain's kernels. Each kernel is the arithmetic of the
 * shader of the same name in shaders/chain_*.comp, ported line for line (the sums in
 * the same order, the same sentinels), so the two chains give the same bits for the
 * same bits in and tests/test_vk_chain.c's references hold here too. The matmul is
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
#include <thread>
#ifndef _WIN32
#include <unistd.h>   /* access: WSL2's /dev/dxg (cc_flush_on) */
#endif
#include "cuda_lt.cuh"   /* cuBLASLt at run time (CC_LT): the f16 GEMM of h16w / h16mm */
#ifdef CC_LT
#include <cuda_fp8.h>   /* ink2_f8mm's e4m3 conversions */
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
extern "C" int coli_cuda_tensor_multi_xs_async(ColiCudaTensor *const *t, int n, float *const *y_dev, const float *const *xs, void *stream);
extern "C" void *coli_cuda_pfg_x_publish(void *stream, const float *x, int S, int I, int *ld);
extern "C" int coli_cuda_tensor_pair_async(ColiCudaTensor *t0, ColiCudaTensor *t1, float *y0, float *y1, const float *x, int S, void *stream);
/* the caller's word for this thread's next matmul: x as it was at the stream's last one (its
 * quantization kept) */
extern "C" void coli_cuda_bd_x_same(int on);
extern "C" void *coli_cuda_pfg_x_extend(void *stream, const float *x, int S0, int S1, int I, int *ld);
extern "C" int coli_cuda_tensor_gemv_rows_async(ColiCudaTensor *t, const int *ids_dev, float *y_dev, const float *x_dev, int n, void *stream);
/* and the routed experts' kernels (cc_moe), on the same terms, and a resident tensor's device copy */
extern "C" int coli_cuda_tensor_dev(const ColiCudaTensor *t, const void **w, const float **sc, int *gs);
extern "C" int coli_cuda_load_module(void);
extern "C" int coli_cuda_tensor_gemm_pub_async(ColiCudaTensor *t, float *y_dev, const float *x_dev, int S, void *stream);
extern "C" int coli_cuda_tensor_gemm_h_async(ColiCudaTensor *t, float *y_dev, const void *xh_dev, int S, void *stream);
extern "C" int coli_cuda_tensor_gemm_q8t_async(ColiCudaTensor *t, float *y_dev, const void *xt_dev, int S, void *stream);
extern "C" const void *coli_cuda_tensor_few_q8(ColiCudaTensor *t);
extern "C" int coli_cuda_tensor_gemm_hcmix_r_async(ColiCudaTensor *t, float *mixed, const float *x, const void *R, int R_row, const float *r,
                                                   const float *w, float post, int add1, int S, int H, int C, float fc, void *stream, int rh);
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

#define CC_PEER_EV 4   /* a flag's words that peer_put and peer_wait take (an event each) */
struct CcBuf { int kind, dev; size_t bytes; float *d; void *h; unsigned long long down_seq; int view; int half;   /* view: memory the caller owns;
                                                                                                    * half: its values BF16 bits (buf_half) */
               cudaEvent_t pev[CC_PEER_EV]; int pev_dev[CC_PEER_EV]; };   /* peer_put's marks: the card each was made on */

namespace {
#define CC_UP_MARKS 1024   /* host_up's marks in flight (three a promoted expert) */
struct CcCtx {
    unsigned kernel_mask;
    int device, up, lost, in_frame, device_profile, qx_warmed;
    int capturing, cap_broke;   /* graph_begin..graph_end: the stream records; an error then breaks the capture */
    int major, minor;   /* the device's compute capability: cc_attn_fk's tensor cores from 7.0, cc_attn_f2's from 7.5 */
    int f2_big;  /* cc_attn_f2's head dim 256 (66 KiB of shared memory): 1 allowed, -1 refused, 0 not asked */
    int f2_big_h;   /* the same for its float16 cache's kernel */
    int tiled_f2_big[2];
    int f2_mid, f2_mid_h;   /* the same for head dim 256's blocks of 16 keys (49.5 KiB: a T4 gives 64) */
    int f2_b3[2], f2_m3[2], f2_b6[2];   /* the same for its three- and six-warp kernels (12 query heads a kv head), [float16 cache] */
    int f2_w8[2], f2_w8m[2];   /* the eight-warp kernels' (128 rows a block; keys in blocks of 32, of 16), [float16 cache] */
    int pk_ok[2]; size_t pk_bits;   /* cc_attn_f2_pk's shared memory (1 allowed, -1 refused), [float16 cache]; cc_sel_pack_k's bitmap bytes allowed */
    cudaStream_t stream;
    /* side_begin .. side_end: the ops in between on side_st (forked off the frames' stream at side_f), the frames'
     * stream back after them; side_join: the frames' stream waits for them (side_j) */
    cudaStream_t side_st, side_main; cudaEvent_t side_f, side_j; int side_made, side_on, side_pend;
    cudaEvent_t ev; int ev_ok, ev_pending;
    cudaEvent_t mark_ev[2]; int mark_made;   /* cc_mark's two marks on the frames' stream */
    /* staging (cc_fetch): the copy stream, and for each of its two banks the copies' event and the
     * buffer's last reader's */
    cudaStream_t cs; cudaEvent_t ev_fetched[2], ev_free[2]; int cs_ok;
    cudaStream_t ps; cudaEvent_t ps_ev[2]; int ps_ok, ps_open, ps_mark;   /* host_put's stream (no fetch's waits on the frame ahead
                                                                   * of its copies) and the marks that time them */
    cudaEvent_t ev_down, ev_down_done;
    cudaStream_t ds; int ds_ok;   /* copy_down's stream: a readback beside the next kernels, not behind the staging's copies */
    unsigned long long down_seq, down_joined;
    int pend_norm; CcBuf *pend_nx, *pend_nw; CcNorm pend_np;
    /* host_up: the copies' marks, a ring of CC_UP_MARKS events on the copy stream */
    cudaEvent_t up_ev[CC_UP_MARKS]; unsigned up_seq, up_made; cudaEvent_t up_after;
    float *adec; size_t adec_bytes;   /* cc_attn_dec_k's blocks */
    float *dn_scr; size_t dn_scr_bytes;   /* cc_dnrec_split_k persistent qk/bd scratch */
    int qsa_R;                            /* the last selection's block of positions (cc_qsa's mode 1), 0 before one */
    float *pick_scr; size_t pick_scr_bytes;   /* cc_pick_launch multi-block scratch */
    unsigned *rr_count;   /* cc_router_route's word: its blocks' count, 0 between launches */
    /* the scratch a resize retired: freed once a later frame has been waited for (a stream
     * sync here could wait on a cc_wait_host kernel whose host side comes after this frame) */
    float *adec_old[4]; int adec_n_old;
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
/* COLI_CC_TRACE=1, a debugging aid: after each call on a context (cc_ok, launched) the frames' stream writes the call's
 * number into a mapped word, and a watchdog thread names the call the stream stopped behind when it has not moved for
 * 5 s with calls after it, then queries every stream of the context (a driver that batches launches sends them) and says
 * whether that moved it. Off: one getenv */
static volatile unsigned *g_tr_w, *g_tr_wd;
static std::atomic<unsigned> g_tr_seq{0};
static const char *g_tr_name[1u << 16];
static CcCtx *g_tr_c;
__global__ static void cc_trace_k(volatile unsigned *w, unsigned s) { __threadfence_system(); *w = s; __threadfence_system(); }
static void cc_trace_dog() {
    unsigned last = ~0u; int still = 0, told = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const unsigned d = *g_tr_w, h = g_tr_seq.load();
        if (d != last || h == d) { last = d; still = 0; told = 0; continue; }
        if (++still < 10 || told) continue;
        told = 1;
        std::fprintf(stderr, "[trace] the stream stopped after call %u (%s); %u calls after it:", d, g_tr_name[d & 0xffff] ? g_tr_name[d & 0xffff] : "?", h - d);
        for (unsigned k = d + 1; k <= h && k <= d + 6; k++) std::fprintf(stderr, " [%u %s]", k, g_tr_name[k & 0xffff] ? g_tr_name[k & 0xffff] : "?");
        std::fprintf(stderr, "\n");
        CcCtx *c = g_tr_c;
        if (c) {
            (void)cudaSetDevice(c->device);
            (void)cudaStreamQuery(c->stream);
            if (c->cs_ok) (void)cudaStreamQuery(c->cs);
            if (c->ds_ok) (void)cudaStreamQuery(c->ds);
            if (c->side_made) (void)cudaStreamQuery(c->side_st);
            (void)cudaGetLastError();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        std::fprintf(stderr, "[trace] after querying the streams: call %u\n", *g_tr_w);
    }
}
static void cc_trace(CcCtx *c, const char *what) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CC_TRACE"); on = e && *e == '1'; }
    if (!on || !c || c->capturing || !c->up) return;
    if (!g_tr_w) {
        unsigned *h = nullptr;
        if (cudaHostAlloc((void **)&h, 4096, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { (void)cudaGetLastError(); on = 0; return; }
        std::memset(h, 0, 4096);
        void *d = nullptr;
        (void)cudaHostGetDevicePointer(&d, h, 0);
        g_tr_wd = (volatile unsigned *)d; g_tr_w = h; g_tr_c = c;
        std::thread(cc_trace_dog).detach();
    }
    const unsigned s = g_tr_seq.fetch_add(1) + 1;
    g_tr_name[s & 0xffff] = what;
    cc_trace_k<<<1, 1, 0, c->stream>>>(g_tr_wd, s);
    (void)cudaGetLastError();
}
int cc_ok(CcCtx *c, cudaError_t e, const char *what) {
    if (e == cudaSuccess) { cc_trace(c, what); return 1; }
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
/* a buffer of BF16 values (buf_half: a prompt's streams) reaches only the ops that read it as such (hpw); any other op that
 * asks for its floats stops the chain, once said */
int g_half_pass = 0;
static void cc_half_trip(const CcBuf *b) {
    static int said = 0;
    if (!said++) fprintf(stderr, "[chain] a buffer of BF16 values (%zu bytes) asked for as floats: the chain stops\n", b->bytes);
    if (g_cur >= 0) g_cc[g_cur].lost = 1;
}
const float *fp(const CcBuf *b) {
    if (b && b->half && !g_half_pass) cc_half_trip(b);
    if (b && b->kind == CC_DOWN) cc_down_access(b);
    return b ? b->d : nullptr;
}
float *fpw(CcBuf *b) {
    if (b && b->half && !g_half_pass) cc_half_trip(b);
    if (b && g_cur >= 0 && g_cc[g_cur].device_profile) {
        cc_down_access(b);
        coli_cuda_qx_invalidate(b->dev, b->d, b->bytes / sizeof(float));
    }
    return b ? b->d : nullptr;
}
}

static unsigned short *hpw(CcBuf *b) { g_half_pass = 1; float *p = fpw(b); g_half_pass = 0; return reinterpret_cast<unsigned short *>(p); }
static const unsigned short *hp(const CcBuf *b) { g_half_pass = 1; const float *p = fp(b); g_half_pass = 0; return reinterpret_cast<const unsigned short *>(p); }

/* ---- kernels: shaders/chain_*.comp, line for line --------------------------- */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define cc_shfl_xor(v, o) __shfl_xor((v), (o), 32)   /* 32-lane groups on a wave64 device too */
#else
#define cc_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)
#endif
/* red[0..255]'s binary tree sum: three shared-memory halvings to warp 0, then five shuffles
 * in the same pair order (off = 16, 8, 4, 2, 1), bit-identical to eight shared halvings */
__device__ __forceinline__ float cc_norm_reduce(float *red, float acc, int tid) {
    red[tid] = acc;
    __syncthreads();
    for (int off = 128; off >= 32; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid < 32) {
        float v = red[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += cc_shfl_xor(v, off);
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
    const bool pre = (p.flags & 8) != 0, wt = pre || !(p.flags & 2);
    /* up to 2048 a row: x and the weights in registers, loaded together before the sum (the
     * weights used to be read after it, a second trip to memory on the step's path); the same
     * values in the same order, so the same bits */
    const bool fit = p.D <= 8 * 256;
    float xv[8], wv8[8];
    if (fit) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = tid + 256 * k;
            xv[k] = i < p.D ? x[xb + i] : 0.f;
            wv8[k] = wt && i < p.D ? w[wb + i] : 0.f;
        }
        #pragma unroll
        for (int k = 0; k < 8; k++)
            if (tid + 256 * k < p.D) { float v = pre ? xv[k] * wv8[k] : xv[k]; acc += v * v; }
    } else
        for (int i = tid; i < p.D; i += 256) { float v = pre ? x[xb + i] * w[wb + i] : x[xb + i]; acc += v * v; }
    red[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float r = (p.flags & 4) ? 1.f / sqrtf(red[0] + p.eps) : 1.f / sqrtf(red[0] / (float)p.D + p.eps);
    if (fit) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = tid + 256 * k;
            if (i >= p.D) continue;
            float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wv8[k] : wv8[k]);
            y[yb + i] = xv[k] * (pre ? wv8[k] : wv) * r * p.post;
        }
    } else
        for (int i = tid; i < p.D; i += 256) {
            float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[wb + i] : w[wb + i]);
            y[yb + i] = x[xb + i] * (pre ? w[wb + i] : wv) * r * p.post;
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
/* cc_norm_rope_k with a warp a segment of D <= 256, eight a block (COLI_CUDA_NORM_ROPE_WARP, on): lane l holds the
 * block's threads l + 32 m (m < 8), each its one value's square, the tree's levels 128, 64 and 32 inside the lane and
 * 16 to 1 by shuffles in the same order, then the same products, the rope's pairs and the rounding: the same bits, without
 * a block of 256 threads and its eight barriers a head. Qwen4's decode step, its heads of 256: 8.9 us a launch on an RTX
 * PRO 4000 Blackwell (the reference engine's norm and rope 3.6 us) */
/* cc_wht256 of a warp's 256 values, value lane + 32 m in v[m]: the levels 1 to 16 across the lanes by shuffles, 32 to
 * 128 inside a lane, each value a + b or b - a as there, then times 1/16 (the same bits) */
__device__ static inline void cc_wht256_w(float v[8], int lane) {
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        #pragma unroll
        for (int m = 0; m < 8; m++) { const float b = cc_shfl_xor(v[m], h); v[m] = (lane & h) ? b - v[m] : v[m] + b; }
    }
    #pragma unroll
    for (int k = 1; k < 8; k <<= 1) {
        float o[8];
        #pragma unroll
        for (int m = 0; m < 8; m++) o[m] = (m & k) ? v[m ^ k] - v[m] : v[m] + v[m ^ k];
        #pragma unroll
        for (int m = 0; m < 8; m++) v[m] = o[m];
    }
    #pragma unroll
    for (int m = 0; m < 8; m++) v[m] *= 0.0625f;
}
/* ROT (D 256): each segment then rotated as kvq's mode 3 rotates a query head (cc_wht256: Sylvester order, the levels
 * 1 to 16 across the lanes by shuffles, 32 to 128 inside a lane, each value a + b or b - a as there, then times 1/16):
 * the same bits, a pass over q fewer (a 10675-token prompt on a Radeon 8060S 4.47 -> 4.40 s) */
template <bool F16, bool ROT = false>
__global__ static void __launch_bounds__(256) cc_norm_rope_w(const float *x, const float *__restrict__ w, float *y, CcNorm p,
                                                            const float *__restrict__ cs, CcRope rp) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, g = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
    if (g >= p.nseg) return;
    int row = g / p.per_row, j = g - row * p.per_row;
    int xb = p.x_off + row * p.x_row + j * p.x_seg;
    int yb = p.y_off + row * p.y_row + j * p.y_seg;
    int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    const bool pre = (p.flags & 8) != 0, wt = pre || !(p.flags & 2);
    float xv[8], wv8[8], part[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        const int i = lane + 32 * m;
        xv[m] = i < p.D ? x[xb + i] : 0.f;
        wv8[m] = wt && i < p.D ? w[wb + i] : 0.f;
        float acc = 0.f;
        if (i < p.D) { float v = pre ? xv[m] * wv8[m] : xv[m]; acc += v * v; }
        part[m] = acc;
    }
    #pragma unroll
    for (int m = 0; m < 4; m++) part[m] += part[m + 4];
    #pragma unroll
    for (int m = 0; m < 2; m++) part[m] += part[m + 2];
    part[0] += part[1];
    float t = part[0];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { const float u = __shfl_down_sync(0xffffffffu, t, off); if (lane < off) t += u; }
    const float sum = __shfl_sync(0xffffffffu, t, 0);
    float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        const int i = lane + 32 * m;
        if (i >= p.D) continue;
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wv8[m] : wv8[m]);
        y[yb + i] = xv[m] * (pre ? wv8[m] : wv) * r * p.post;
    }
    __syncwarp();   /* the segment written: its pairs read back as cc_rope_k reads them */
    const int rrow = g / rp.per_row, hh = g - rrow * rp.per_row, base = rp.x_off + rrow * rp.x_row + hh * rp.x_seg;
    for (int jj = lane; jj < rp.half_; jj += 32) {
        const int cb = rp.cs_off + rrow * rp.cs_row + 2 * jj;
        cc_rope_pair(y[base + jj], y[base + jj + rp.half_], cs[cb], cs[cb + 1], &y[base + jj], &y[base + jj + rp.half_]);
    }
    if (F16) {
        __syncwarp();
        for (int i = lane; i < p.D; i += 32) y[yb + i] = cc_f16_round(y[yb + i]);
    }
    if (ROT) {
        __syncwarp();
        float v[8];
        #pragma unroll
        for (int m = 0; m < 8; m++) v[m] = y[yb + lane + 32 * m];
        cc_wht256_w(v, lane);
        #pragma unroll
        for (int m = 0; m < 8; m++) y[yb + lane + 32 * m] = v[m];
    }
}
/* cc_norm_k for D <= 2048 with a warp a segment, eight segments a block: lane l holds cc_norm_k's threads
 * t = l + 32 m (m < 8), each partial summed over the same elements t + 256 k in the same order, then the same tree
 * (its levels 128, 64 and 32 inside a lane, 16 to 1 by shfl_down, each add red[t] + red[t + off]): the same r, the
 * same products, the same bits, without a block's eight barriers a segment (a prompt's hyper-connection norms:
 * 40,000 segments of 2048 a site) */
/* the backend's hcg_h: a float to the nearest half, within its range, a NaN staying one (hcm_half_k's rounding) */
__device__ __forceinline__ __half cc_h16(float f) { return __float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.f), 65504.f)); }
/* four values of a prompt's streams, floats or BF16 bits (buf_half: a float's top half rounded to nearest even as it is
 * stored, read back exactly; the arithmetic stays in floats) */
typedef unsigned short cc_bf16;
__device__ __forceinline__ unsigned cc_bf16_bits(float x) { const unsigned u = __float_as_uint(x); return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; }
__device__ __forceinline__ float4 cc_ld4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ float4 cc_ld4(const cc_bf16 *p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
__device__ __forceinline__ void cc_st4(float *p, float4 v) { *reinterpret_cast<float4 *>(p) = v; }
__device__ __forceinline__ void cc_st4(cc_bf16 *p, float4 v) {
    *reinterpret_cast<uint2 *>(p) = make_uint2(cc_bf16_bits(v.x) | (cc_bf16_bits(v.y) << 16), cc_bf16_bits(v.z) | (cc_bf16_bits(v.w) << 16));
}
/* n values between floats and BF16 bits (to_half: cc_bf16_bits' rounding; else exact), four a thread where both ends allow */
template<bool TO_HALF>
__global__ static void __launch_bounds__(256) cc_h16_copy_k(void *__restrict__ dst, const void *__restrict__ src, long long n) {
    COLI_PDL_WAIT();
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (4 * i >= n) return;
    if (4 * i + 4 <= n) {
        if (TO_HALF) cc_st4(reinterpret_cast<cc_bf16 *>(dst) + 4 * i, cc_ld4(reinterpret_cast<const float *>(src) + 4 * i));
        else cc_st4(reinterpret_cast<float *>(dst) + 4 * i, cc_ld4(reinterpret_cast<const cc_bf16 *>(src) + 4 * i));
        return;
    }
    for (long long k = 4 * i; k < n; k++) {
        if (TO_HALF) reinterpret_cast<cc_bf16 *>(dst)[k] = (cc_bf16)cc_bf16_bits(reinterpret_cast<const float *>(src)[k]);
        else reinterpret_cast<float *>(dst)[k] = __uint_as_float((unsigned)reinterpret_cast<const cc_bf16 *>(src)[k] << 16);
    }
}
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
    const bool rout = (p.flags & CC_NORM_R) != 0;   /* norm_r: the factor alone, the outputs in f16 */
    if (rout && lane == 0) y[g] = r;
    #pragma unroll
    for (int m = 0; m < 8; m++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = lane + 32 * m + 256 * k;
            if (i >= p.D) continue;
            const float wk = wt ? w[wb + i] : 0.f;
            float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wk : wk);
            const float o = xv[m][k] * (pre ? wk : wv) * r * p.post;
            if (!rout) y[yb + i] = o;
            if (yh) yh[yb + i] = cc_h16(o);
        }
    }
}
/* norm_r for segments past 2048 (a hyper-connection's streams of 2560), as a hyper-connection read's norm with row
 * factors does it: a block a segment, a thread its elements tid + 256 k (k < KN) in registers, their squares' sum, the
 * block's tree, the factor at y[g] and each output in f16 (cc_norm_wk's expressions) */
template<int KN>
__global__ static void __launch_bounds__(256) cc_norm_rb_k(const float *__restrict__ x, const float *__restrict__ w,
                                                           float *__restrict__ y, CcNorm p, __half *__restrict__ yh) {
    COLI_PDL_WAIT();
    __shared__ float red[8];
    const int g = (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int row = g / p.per_row, j = g - row * p.per_row;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
    const int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    float xv[KN], acc = 0.f;
    #pragma unroll
    for (int k = 0; k < KN; k++) {
        const int i = tid + 256 * k;
        xv[k] = i < p.D ? x[xb + i] : 0.f;
        acc += xv[k] * xv[k];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[wid] = acc;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += red[q];
    const float r = (p.flags & 4) ? 1.f / sqrtf(tot + p.eps) : 1.f / sqrtf(tot / (float)p.D + p.eps);
    if (tid == 0) y[g] = r;
    #pragma unroll
    for (int k = 0; k < KN; k++) {
        const int i = tid + 256 * k;
        if (i >= p.D) continue;
        const float wk = (p.flags & 2) ? 0.f : w[wb + i];
        const float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + wk : wk);
        yh[yb + i] = cc_h16(xv[k] * wv * r * p.post);
    }
}
/* cc_addnorm: a block a row, a thread elements tid + 256 k as cc_norm_k's loops take them and its
 * tree, so each sum, scale and product is cc_norm_k's and the add cc_ew_k's (the products and the
 * add spelled out: an fma would round once where the kernels apart round twice). NV: D <= 256 NV */
template<int NV>
__global__ static void cc_addnorm_k(float *__restrict__ x, const float *__restrict__ t, const float *__restrict__ w,
                                    float *__restrict__ y, CcAddNorm p) {
    COLI_PDL_WAIT();
    __shared__ float red[256];
    const int row = blockIdx.x, tid = threadIdx.x, D = p.D;
    float *xr = x + p.x_off + (size_t)row * D, *yr = y + p.y_off + (size_t)row * D;
    const float *tr = t + p.t_off + (size_t)row * D;
    /* every load first: t, x and both weights in one round trip to memory, not four in a row
     * (a decode step's 2048 values a block: the trips were most of the kernel's time) */
    float v[NV], xv[NV], wp[NV], wn[NV];
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        const int i = tid + 256 * k;
        v[k] = i < D ? tr[i] : 0.f;
        xv[k] = i < D ? xr[i] : 0.f;
        wp[k] = (p.flags & 1) && i < D ? w[p.wp_off + i] : 0.f;
        wn[k] = i < D ? w[p.w_off + i] : 0.f;
    }
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        const int i = tid + 256 * k;
        if ((p.flags & 1) && i < D) acc += v[k] * v[k];
    }
    if (p.flags & 1) {
        red[tid] = acc;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        const float r = 1.f / sqrtf(red[0] / (float)D + p.eps);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            const int i = tid + 256 * k;
            if (i < D) v[k] = __fmul_rn(__fmul_rn(__fmul_rn(v[k], 1.f + wp[k]), r), 1.f);
        }
    }
    acc = 0.f;
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        const int i = tid + 256 * k;
        if (i < D) { v[k] = __fadd_rn(xv[k], v[k]); xr[i] = v[k]; acc += v[k] * v[k]; }
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float r = 1.f / sqrtf(red[0] / (float)D + p.eps);
    #pragma unroll
    for (int k = 0; k < NV; k++) {
        const int i = tid + 256 * k;
        if (i < D) yr[i] = __fmul_rn(__fmul_rn(__fmul_rn(v[k], 1.f + wn[k]), r), 1.f);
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
#if !defined(COLI_HIP_NO_KVH)
__device__ __forceinline__ float cc_kvf(const __half *p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float4 cc_kv4(const __half *p, size_t i) {
    uint2 u = *reinterpret_cast<const uint2 *>(p + i);
    float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
#endif
template <typename KT> static const KT *kvp(CcBuf *b) { return reinterpret_cast<const KT *>(fp(b)); }
/* one block of 128 per (head, row); K and V rows read once per tile of 128 positions;
 * hd <= 256: two dims per thread */
/* win > 0: a sliding window, the row's last win positions; snk: a sink logit per head at
 * snk[sink_off + h], in the denominator only (CcAttnW); ring > 0: the cache a ring of that
 * many rows, position t in row t % ring (a sliding layer's, cc_attn_wr) */
template <typename KT = float>
__global__ static void __launch_bounds__(128) cc_attn_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p,
        int win = 0, const float *__restrict__ snk = nullptr, int sink_off = 0, int ring = 0) {
    COLI_PDL_WAIT();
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
    int first = win > 0 && !list && n > win ? n - win : 0;
    for (int t0 = first; t0 < n; t0 += 128) {
        int i = t0 + tid;
        float sv = -3.0e38f;
        if (i < n) {
            int t = list ? sel[lb + 1 + i] : i;
            if (ring) t %= ring;
            pt[tid] = t;
            int kb = p.k_off + (kbase + t) * p.hd;
            float a = 0.f;
            for (int d = 0; d < p.hd; d++) a += qs[d] * cc_kvf(kc, kb + d);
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
            int vb = p.v_off + (kbase + pt[j]) * p.hd;
            float w = pe[j];
            if (d0 < p.hd) acc0 += w * cc_kvf(vc, vb + d0);
            if (d1 < p.hd) acc1 += w * cc_kvf(vc, vb + d1);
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
    for (int k = 0; k < 2; k++) {
        int d = tid + 128 * k;
        if (d >= p.hd) break;
        float v = (k == 0 ? acc0 : acc1) * inv;
        if (p.has_gate) v *= 1.f / (1.f + expf(-gt[gb + d]));
        o[ob + d] = v;
    }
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
/* K and V rows padded by 8 halves (ldmatrix without bank conflicts); a staged Q (QREG false) unpadded, its 16-byte
 * chunks XOR-swizzled by the row instead (cc_f2_qat): the same conflict-free reads in 2 KiB less at head dim 256 and 8
 * warps, which is what lets the 32-key block fit a card whose opt-in limit is 99 KiB with the selection arrays' static
 * kilobyte beside it (sm_120: 101376 bytes, the padded Q's 101376 alone; the launch was refused and the 16-key block ran) */
template<int HD, int NW, int BC, bool QREG>
static constexpr size_t cc_f2_smem_bytes() { return ((size_t)2 * BC * (HD + 8) + (QREG ? 0 : (size_t)16 * NW * HD)) * 2; }
/* element (r, c) of an unpadded staged Q of head dim HD: chunk c / 8 swizzled by r % 8 */
template<int HD>
__device__ __forceinline__ int cc_f2_qat(int r, int c) { return r * HD + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7)); }
enum CcF2Pass { CC_F2_DIRECT, CC_F2_WRITE_QK, CC_F2_READ_QK };
template<int HD, int NW, int BC, bool QREG, typename KT = float, CcF2Pass pass = CC_F2_DIRECT>
__global__ static void __launch_bounds__(32 * NW) cc_attn_f2(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ,
        int win, const float *__restrict__ snk, int sink_off, int ring, const int *__restrict__ sel_) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int LD = HD + 8, BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    static_assert(!QREG || BR <= 2 * BC, "Q is staged where K and V go");
    extern __shared__ __align__(16) unsigned char cc_f2_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_f2_sm), *sV = pass == CC_F2_READ_QK ? sK : sK + BC * LD;
    __half *sQ = QREG || pass == CC_F2_READ_QK ? sK : sV + BC * LD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int TPB = BR / GQ, g = blockIdx.y, t0 = blockIdx.x * TPB, S = p.S, pb = p.pos_base, nt = pb + S;
    const int tlast = min(t0 + TPB, S) - 1;
    if constexpr (pass != CC_F2_READ_QK) for (int e = tid; e < BR * HD / 4; e += NT) {   /* Q, scaled, row r = (token t0 + r / GQ, head g * GQ + r % GQ) */
        int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        float4 v = tk < S ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)tk * p.q_row + (size_t)h * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + (QREG ? r * LD + d : cc_f2_qat<HD>(r, d)), v, p.scale);   /* 4 halves inside one chunk: d % 8 is 0 or 4 */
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
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (key < nt && (!sel || ((any >> kl) & 1u))) {
                size_t at = (size_t)(g * p.cap + (ring ? key % ring : key)) * HD + d;
                if constexpr (pass != CC_F2_READ_QK) kv = cc_kv4(kc, p.k_off + at);
                if constexpr (pass != CC_F2_WRITE_QK) vv = cc_kv4(vc, p.v_off + at);
            }
            if constexpr (pass != CC_F2_READ_QK) cc_f2_put(sK + kl * LD + d, kv, 1.f);
            if constexpr (pass != CC_F2_WRITE_QK) cc_f2_put(sV + kl * LD + d, vv, 1.f);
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
                #pragma unroll
                for (int ks = 0; ks < KS; ks++) {
                    uint32_t a[4];
                    if (QREG) { a[0] = qa[ks][0]; a[1] = qa[ks][1]; a[2] = qa[ks][2]; a[3] = qa[ks][3]; }
                    else cc_f2_ldm(a, sQ + cc_f2_qat<HD>(warp * 16 + ar, ks * 16 + ac));
                    #pragma unroll
                    for (int j = 0; j < NKT; j += 2) {
                        uint32_t b[4];
                        cc_f2_ldm(b, sK + (j * 8 + br) * LD + ks * 16 + bc);
                        cc_f2_mma(sc[j], a, b[0], b[1]);
                        cc_f2_mma(sc[j + 1], a, b[2], b[3]);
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
            #pragma unroll
            for (int dt = 0; dt < NDT; dt++) { oa[dt][0] *= c0; oa[dt][1] *= c0; oa[dt][2] *= c1; oa[dt][3] *= c1; }
            uint32_t pa[BC / 16][4];
            #pragma unroll
            for (int j = 0; j < NKT; j++) {
                float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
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
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
/* A prompt chunk's rows with a selection list (QSA) at head dim 256 on gfx11's matrix cores (v_wmma_f32_16x16x16_f16,
 * wave32), the layout of a native int8-KV prompt attention: a block per (kv head, row), its G query heads (up to 16) the
 * rows of one 16-row tile, the row's own list walked 32 positions a chunk (lane = position); wave w owns dimensions
 * 64 w .. 64 w + 63 for q.k and p.v. A chunk: each wave's q.k partials over its dimensions into shared memory, the
 * four summed in a fixed order, an online softmax per row (eight threads a row), then p.v over each wave's
 * dimensions with V's slice staged transposed (a dimension's 32 positions a row). gfx11's fragments: A lane l holds
 * row l % 16's 16 k (lanes 16-31 repeat 0-15), B lane l column l % 16's 16 k, C lane l column l % 16 of rows
 * 2 i + l / 16. Q scaled, then f16; K, V and p f16; f32 sums: cc_attn_gk's values, the sums in another order.
 * Grid: x = kv heads, y = rows; 128 threads. */
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define CC_W11_BODY 1
#else
#define CC_W11_BODY 0
#endif
typedef _Float16 cc_w11_h16 __attribute__((ext_vector_type(16)));
typedef float cc_w11_f8 __attribute__((ext_vector_type(8)));
template<typename KT>
__device__ __forceinline__ cc_w11_h16 cc_w11_kv16(const KT *__restrict__ a, size_t i) {
    cc_w11_h16 h;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const float4 v = cc_kv4(a, i + 4 * j);
        h[4 * j] = (_Float16)v.x; h[4 * j + 1] = (_Float16)v.y; h[4 * j + 2] = (_Float16)v.z; h[4 * j + 3] = (_Float16)v.w;
    }
    return h;
}
template<typename KT>
__global__ static void __launch_bounds__(128) cc_attn_w11(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int G) {
    COLI_PDL_WAIT();
#if CC_W11_BODY
    constexpr int HD = 256, WCH = 32, LDV = WCH + 8;
    __shared__ float part[4][16][WCH + 1];
    __shared__ float sp[16][WCH + 1];
    __shared__ __align__(32) _Float16 vt[4][64][LDV];
    __shared__ float mrow[16], lsum[16], alpha[16];
    __shared__ int valid[WCH];
    const int kvh = blockIdx.x, s = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5, col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64, kbase = kvh * p.cap;
    int n = p.pos_base + s + 1, lb = 0;
    bool list = false;
    if (p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; const int c = sel[lb]; if (c >= 0) { n = c; list = true; } }
    cc_w11_h16 qa[4];
    #pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        if (col < G) {
            const float *src = q + p.q_off + (size_t)s * p.q_row + (size_t)(kvh * G + col) * p.q_seg + dim0 + kk * 16;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = *reinterpret_cast<const float4 *>(src + 4 * j);
                qa[kk][4 * j] = (_Float16)(v.x * p.scale); qa[kk][4 * j + 1] = (_Float16)(v.y * p.scale);
                qa[kk][4 * j + 2] = (_Float16)(v.z * p.scale); qa[kk][4 * j + 3] = (_Float16)(v.w * p.scale);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; i++) qa[kk][i] = (_Float16)0.f;
        }
    }
    if (t < 16) { mrow[t] = -3.0e38f; lsum[t] = 0.f; alpha[t] = 1.f; }
    for (int e = t; e < 16 * (WCH + 1); e += 128) (&sp[0][0])[e] = 0.f;   /* rows G .. 15 stay 0 */
    cc_w11_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[j] = cc_w11_f8{0, 0, 0, 0, 0, 0, 0, 0};
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += WCH) {
        const int cell = c0 + lane, pos = cell < n ? (list ? sel[lb + 1 + cell] : cell) : -1;
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {   /* q.k over this wave's 64 dimensions, two tiles of 16 positions */
            const int rr = __shfl(pos, nt * 16 + col, 32);
            cc_w11_f8 sc = cc_w11_f8{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                cc_w11_h16 b;
                if (rr >= 0) b = cc_w11_kv16(kc, (size_t)p.k_off + (size_t)(kbase + rr) * HD + dim0 + kk * 16);
                else {
                    #pragma unroll
                    for (int i = 0; i < 16; i++) b[i] = (_Float16)0.f;
                }
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], b, sc);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) part[warp][2 * i + half][nt * 16 + col] = sc[i];
        }
        {   /* this wave's V slice of the lane's position, transposed */
            const size_t vb = (size_t)p.v_off + (size_t)(kbase + (pos >= 0 ? pos : 0)) * HD + dim0;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                const float4 v = pos >= 0 ? cc_kv4(vc, vb + 4 * j) : make_float4(0.f, 0.f, 0.f, 0.f);
                vt[warp][4 * j][lane] = (_Float16)v.x; vt[warp][4 * j + 1][lane] = (_Float16)v.y;
                vt[warp][4 * j + 2][lane] = (_Float16)v.z; vt[warp][4 * j + 3][lane] = (_Float16)v.w;
            }
            if (warp == 0) valid[lane] = pos >= 0;
        }
        __syncthreads();
        if (t < G * 8) {   /* the online softmax: row t / 8, four positions a thread (the eight threads of a row in one wave) */
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -3.0e38f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c = sub * 4 + j;
                x[j] = valid[c] ? ((part[0][r][c] + part[1][r][c]) + part[2][r][c]) + part[3][r][c] : -3.0e38f;
                mx = fmaxf(mx, x[j]);
            }
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            const float mo = mrow[r], mn = fmaxf(mo, mx), a = __expf(mo - mn);
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pv = x[j] > -1e38f ? __expf(x[j] - mn) : 0.f;
                sp[r][sub * 4 + j] = pv; sum += pv;
            }
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) sum += __shfl_xor(sum, off, 32);
            if (sub == 0) { mrow[r] = mn; lsum[r] = lsum[r] * a + sum; alpha[r] = a; }
        }
        __syncthreads();
        cc_w11_h16 pa[2];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++)
            #pragma unroll
            for (int i = 0; i < 16; i++) pa[kk][i] = (_Float16)sp[col][kk * 16 + i];
        float al[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) al[i] = alpha[2 * i + half];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[j][i] *= al[i];
            #pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const uint4 *u = reinterpret_cast<const uint4 *>(&vt[warp][j * 16 + col][kk * 16]);
                struct { uint4 x, y; } tv{u[0], u[1]};
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[kk], __builtin_bit_cast(cc_w11_h16, tv), acc[j]);
            }
        }
        __syncthreads();   /* part, sp and vt are rewritten next chunk */
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = 2 * i + half;
        if (r >= G) continue;
        const float li = lsum[r], inv = li > 0.f ? 1.f / li : 0.f;
        const int h = kvh * G + r;
        float *orow = o + p.o_off + (size_t)s * p.o_row + (size_t)h * HD + dim0;
        const float *grow = gt + p.g_off + (size_t)s * p.g_row + (size_t)h * p.g_seg + dim0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = j * 16 + col;
            float v = acc[j][i] * inv;
            if (p.has_gate) v *= 1.f / (1.f + __expf(-grow[d]));
            orow[d] = v;
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)sel; (void)p; (void)G;
#endif
}
/* cc_attn_w11 for four rows a block: the four rows' G query heads (G a multiple of 4, up to 16) the 4 G rows of RB = G / 4
 * 16-row tiles, the keys walked 16 at a time (four blocks of four positions) over the union of the four rows' lists: a
 * key read once for four rows. Each row still applies its own list: a block's four bits say which rows' lists hold it
 * (the lists are whole blocks of a multiple of four positions, then the positions up to the row's own), and a row's keys
 * end at its own position. Eight waves: 2 RB of them the q.k of a row tile over half the dimensions each, then four
 * threads a row the online softmax, then every wave p.v over 32 of the 256 dimensions; the next tile's K and V read
 * into registers while this one's run. The union's blocks in shared memory, a nibble each (up to CC_W4_NB blocks).
 * Grid: x = kv heads, y = groups of four rows; 256 threads. */
/* the key loop's barriers wait for shared memory only: its loads of the next tile's K and V stay in flight (a
 * __syncthreads waits for them too, and the prefetch hid nothing); a 10675-token prompt on a Radeon 8060S 4.51 -> 4.48 s */
#define CC_W4_SYNC() do { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); } while (0)
#define CC_W4_NB 16384
__device__ __forceinline__ cc_w11_h16 cc_w4_frag(const _Float16 *p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p), b = *reinterpret_cast<const uint4 *>(p + 8);
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(cc_w11_h16, t);
}
/* ROT: a 4-bit cache's output, rotated back and gated as kvq's mode 4 (p.has_gate 2, the gate's sigmoid with expf):
 * each row written as it is, then a wave a row reads it back (cc_wht256_w), gates and writes it (the same bits): a
 * 10675-token prompt on a Radeon 8060S 4.42 -> 4.34 s */
/* the union's words in dynamic shared memory, as many as the chunk's last row needs (the launch's), not CC_W4_NB / 8,
 * and eight waves a SIMD (192 registers, none spilled; 202 were seven): four blocks to a work-group processor where
 * three fit. A 10675-token prompt on a Radeon 8060S 4.26 -> 4.24 s */
#ifndef COLI_CUDA_ATTN_W4_LB
#define COLI_CUDA_ATTN_W4_LB 8
#endif
template<typename KT, int RB, bool ROT = false>
__global__ static void __launch_bounds__(256, COLI_CUDA_ATTN_W4_LB) cc_attn_w4(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int G) {
    COLI_PDL_WAIT();
#if CC_W11_BODY
    constexpr int HD = 256, KS = HD + 8, VS = 16 + 8, NR = RB * 16;
    extern __shared__ unsigned memw[];
    __shared__ __align__(16) _Float16 k_lds[16 * KS];
    __shared__ __align__(16) _Float16 v_lds[HD * VS];
    __shared__ float s_lds[2][RB][16][17];
    __shared__ __align__(16) _Float16 p_lds[NR * VS];
    __shared__ float row_scale[NR], row_sum[NR];
    const int kvh = blockIdx.x, s0 = blockIdx.y * 4, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, sub = lane & 15, half = lane >> 4;
    const int live_n = p.S - s0 < 4 ? p.S - s0 : 4;
    const int qmax = p.pos_base + s0 + live_n - 1, nb = qmax / 4 + 1, nw = (nb + 7) / 8;
    const size_t kbase = (size_t)kvh * p.cap;
    for (int w = tid; w < nw; w += 256) memw[w] = 0u;
    __syncthreads();
    for (int r = 0; r < live_n; r++) {
        const int s = s0 + r, qp = p.pos_base + s;
        int c = -1, lb = 0;
        if (p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; c = sel[lb]; }
        if (c >= 0) {
            for (int i = tid; i < c; i += 256) { const int b = sel[lb + 1 + i] >> 2; atomicOr(&memw[b >> 3], 1u << ((b & 7) * 4 + r)); }
        } else {
            for (int b = tid; b <= qp / 4; b += 256) atomicOr(&memw[b >> 3], 1u << ((b & 7) * 4 + r));
        }
    }
    __syncthreads();
    const auto next_nz = [&](int b) {
        while (b < nb) {
            const int w = b >> 3;
            const unsigned bits = memw[w] >> ((b & 7) * 4);
            if (bits) return b + (int)(__builtin_ctz(bits) >> 2);
            b = (w + 1) << 3;
        }
        return nb;
    };
    struct Tile { int blk[4]; unsigned mem; int count; };
    /* a tile's block j (j a thread's own, not a constant) by selects: an index into blk put the tiles in scratch
     * memory, stored and read back each tile; a 10675-token prompt on a Radeon 8060S 4.31 -> 4.26 s */
    const auto pick = [](const Tile &t, int j) {
#if !defined(COLI_CUDA_ATTN_W4_PICK) || COLI_CUDA_ATTN_W4_PICK
        return j == 0 ? t.blk[0] : j == 1 ? t.blk[1] : j == 2 ? t.blk[2] : t.blk[3];
#else
        return t.blk[j];
#endif
    };
    const auto gather = [&](int b, Tile &t) {
        t.count = 0; t.mem = 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            b = next_nz(b);
            if (b < nb) { t.blk[j] = b; t.mem |= ((memw[b >> 3] >> ((b & 7) * 4)) & 15u) << (4 * j); t.count++; b++; }
            else t.blk[j] = -1;
        }
        return b;
    };
    /* K: thread tid key tid / 16, dimensions 16 (tid % 16) ..; V: key tid % 16, dimensions 16 (tid / 16) .. */
    const int kkey = tid >> 4, kd = (tid & 15) * 16, vkey = tid & 15, vd = (tid >> 4) * 16;
    cc_w11_h16 kr, vr;
    const auto load_k = [&](const Tile &t) {
        const int kb = pick(t, kkey >> 2);
        if (kb >= 0) kr = cc_w11_kv16(kc, (size_t)p.k_off + (kbase + (size_t)(kb * 4 + (kkey & 3))) * HD + kd);
        else {
            #pragma unroll
            for (int i = 0; i < 16; i++) kr[i] = (_Float16)0.f;
        }
    };
    const auto load_v = [&](const Tile &t) {
        const int vb = pick(t, vkey >> 2);
        if (vb >= 0) vr = cc_w11_kv16(vc, (size_t)p.v_off + (kbase + (size_t)(vb * 4 + (vkey & 3))) * HD + vd);
        else {
            #pragma unroll
            for (int i = 0; i < 16; i++) vr[i] = (_Float16)0.f;
        }
    };
    const auto stage_k = [&]() {
        uint4 *d = reinterpret_cast<uint4 *>(&k_lds[kkey * KS + kd]);
        struct { uint4 x, y; } u = __builtin_bit_cast(decltype(u), kr);
        d[0] = u.x; d[1] = u.y;
    };
    const auto stage_v = [&]() {
#if !defined(COLI_CUDA_ATTN_W4_VPAIR) || COLI_CUDA_ATTN_W4_VPAIR
        /* V transposed a key pair a word: lanes 2j and 2j + 1 hold keys 2j and 2j + 1 of the same dims; each takes its
         * partner's word (DPP swap), the even lane stores the pair's even dim, the odd lane the odd one: 8 stores of
         * 4 bytes, not 16 of 2 (the same values): a 10675-token prompt on a Radeon 8060S 4.33 -> 4.30 s */
        const bool odd = (vkey & 1) != 0;
        const struct { unsigned w[8]; } vw = __builtin_bit_cast(decltype(vw), vr);
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            const unsigned own = vw.w[w], partner = (unsigned)__builtin_amdgcn_mov_dpp((int)own, 0xB1, 0xF, 0xF, false);
            const unsigned pair = odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u) : __builtin_amdgcn_perm(partner, own, 0x05040100u);
            *reinterpret_cast<unsigned *>(&v_lds[(vd + 2 * w + (odd ? 1 : 0)) * VS + (vkey & ~1)]) = pair;
        }
#else
        #pragma unroll
        for (int i = 0; i < 16; i++) v_lds[(vd + i) * VS + vkey] = vr[i];
#endif
    };
    /* q fragments: waves 0 .. 2 RB - 1, row tile wave % RB, dimensions 128 (wave / RB) .. */
    const int s_rb = wave % RB, s_kh = wave / RB;
    cc_w11_h16 qf[8];
    if (wave < 2 * RB) {
        const int idx = s_rb * 16 + sub, qi = idx / G, h = idx % G, s = s0 + qi;
        const bool lv = qi < live_n;
        const float *src = q + p.q_off + (size_t)(lv ? s : s0) * p.q_row + (size_t)(kvh * G + h) * p.q_seg + s_kh * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = lv ? *reinterpret_cast<const float4 *>(src + ks * 16 + 4 * j) : make_float4(0.f, 0.f, 0.f, 0.f);
                qf[ks][4 * j] = (_Float16)(v.x * p.scale); qf[ks][4 * j + 1] = (_Float16)(v.y * p.scale);
                qf[ks][4 * j + 2] = (_Float16)(v.z * p.scale); qf[ks][4 * j + 3] = (_Float16)(v.w * p.scale);
            }
        }
    }
    cc_w11_f8 acc[RB][2];
    #pragma unroll
    for (int rb = 0; rb < RB; rb++) { acc[rb][0] = cc_w11_f8{0, 0, 0, 0, 0, 0, 0, 0}; acc[rb][1] = acc[rb][0]; }
    float run_max = -3.0e38f, run_sum = 0.f;
    const int rg = tid >> 2, seg = tid & 3;
    /* S = Q K^T of the tile in k_lds, each half of the dimensions its own slot */
    const auto scores = [&]() {
        if (wave < 2 * RB) {
            cc_w11_f8 sc = cc_w11_f8{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[ks], cc_w4_frag(&k_lds[sub * KS + s_kh * 128 + ks * 16]), sc);
            #pragma unroll
            for (int i = 0; i < 8; i++) s_lds[s_kh][s_rb][2 * i + half][sub] = sc[i];
        }
    };
    /* the online softmax of tile t's scores: four threads a row, P into p_lds, the rescale into row_scale */
    const auto softmax = [&](const Tile &t) {
        if (rg < NR) {
            const int rb = rg >> 4, row = rg & 15, qi = rg / G;
            const bool lv = qi < live_n;
            const int qp = p.pos_base + s0 + qi, blk = pick(t, seg);
            const bool sel_ok = lv && blk >= 0 && ((t.mem >> (4 * seg + qi)) & 1u);
            float x[4], mx = -3.0e38f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                const int key = seg * 4 + m;
                x[m] = sel_ok && blk * 4 + m <= qp ? s_lds[0][rb][row][key] + s_lds[1][rb][row][key] : -3.0e38f;
                mx = fmaxf(mx, x[m]);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 1, 32)); mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
            const float mn = fmaxf(run_max, mx), a = __expf(run_max - mn);
            float sum = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                const float pv = x[m] > -1e38f ? __expf(x[m] - mn) : 0.f;
                p_lds[rg * VS + seg * 4 + m] = (_Float16)pv; sum += pv;
            }
            sum += __shfl_xor(sum, 1, 32); sum += __shfl_xor(sum, 2, 32);
            run_max = mn; run_sum = run_sum * a + sum;
            if (seg == 0) row_scale[rg] = a;
        }
    };
    /* O = O * rescale + P V of the tile in p_lds and v_lds */
    const auto accumulate = [&]() {
        #pragma unroll
        for (int rb = 0; rb < RB; rb++) {
            float al[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) al[i] = row_scale[rb * 16 + 2 * i + half];
            const cc_w11_h16 pf = cc_w4_frag(&p_lds[(rb * 16 + sub) * VS]);
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                #pragma unroll
                for (int i = 0; i < 8; i++) acc[rb][t][i] *= al[i];
                acc[rb][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, cc_w4_frag(&v_lds[((wave + 8 * t) * 16 + sub) * VS]), acc[rb][t]);
            }
        }
    };
#if !defined(COLI_CUDA_ATTN_W4_PIPE) || COLI_CUDA_ATTN_W4_PIPE
    /* the key sweep in two phases a tile, two barriers, not four: phase A the score waves' S of tile j + 1 while every
     * wave adds tile j's P V, phase B tile j + 1's softmax while K of tile j + 2 and V of j + 1 are staged (their
     * registers read a step earlier). Each row's S, P, rescale and sums as the sequential sweep's: a 10675-token prompt
     * on a Radeon 8060S 4.26 -> 4.24 s. COLI_CUDA_ATTN_W4_PIPE=0 at build: four barriers a tile */
    Tile cur, nxt, kt;
    int cursor = gather(0, cur);
    if (cur.count) { load_k(cur); load_v(cur); }
    stage_k(); stage_v();
    cursor = gather(cursor, nxt);
    if (nxt.count) { load_k(nxt); load_v(nxt); }
    CC_W4_SYNC();
    if (cur.count) scores();
    CC_W4_SYNC();
    if (cur.count) softmax(cur);
    stage_k();   /* K of tile 1; V of tile 1 waits in vr for v_lds to be done with tile 0 */
    cursor = gather(cursor, kt);
    if (kt.count) load_k(kt);
    CC_W4_SYNC();
    while (cur.count) {
        if (nxt.count) scores();
        accumulate();
        /* the p.v products before the barrier, not sunk behind the softmax */
        #pragma unroll
        for (int rb = 0; rb < RB; rb++) { asm volatile("" : "+v"(acc[rb][0])); asm volatile("" : "+v"(acc[rb][1])); }
        CC_W4_SYNC();
        if (nxt.count) softmax(nxt);
        stage_v(); stage_k();
        cur = nxt; nxt = kt;
        cursor = gather(cursor, kt);
        if (kt.count) load_k(kt);
        if (nxt.count) load_v(nxt);
        CC_W4_SYNC();
    }
#else
    Tile cur, nxt;
    int cursor = gather(0, cur);
    if (cur.count) { load_k(cur); load_v(cur); }
    while (cur.count) {
        CC_W4_SYNC();   /* the last tile's p.v is done with k_lds, v_lds and p_lds */
        stage_k(); stage_v();
        cursor = gather(cursor, nxt);
        if (nxt.count) { load_k(nxt); load_v(nxt); }
        CC_W4_SYNC();
        scores();
        CC_W4_SYNC();
        softmax(cur);
        CC_W4_SYNC();
        accumulate();
        cur = nxt;
    }
#endif
    if (rg < NR && seg == 0) row_sum[rg] = run_sum;
    __syncthreads();
    #pragma unroll
    for (int rb = 0; rb < RB; rb++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int row = rb * 16 + 2 * i + half, qi = row / G, hh = row % G;
            if (qi >= live_n) continue;
            const int s = s0 + qi, h = kvh * G + hh;
            const float li = row_sum[row], inv = li > 0.f ? 1.f / li : 0.f;
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                const int d = (wave + 8 * t) * 16 + sub;
                float v = acc[rb][t][i] * inv;
                if (!ROT && p.has_gate) v *= 1.f / (1.f + __expf(-gt[p.g_off + (size_t)s * p.g_row + (size_t)h * p.g_seg + d]));
                o[p.o_off + (size_t)s * p.o_row + (size_t)h * HD + d] = v;
            }
        }
    }
    if (ROT) {
        __syncthreads();   /* the block's rows written: read back across its waves */
        for (int row = wave; row < NR; row += 8) {
            const int qi = row / G, hh = row % G;
            if (qi >= live_n) continue;
            const int s = s0 + qi, h = kvh * G + hh;
            float *r = o + p.o_off + (size_t)s * p.o_row + (size_t)h * HD;
            const float *g = gt + p.g_off + (size_t)s * p.g_row + (size_t)h * p.g_seg;
            float v[8];
            #pragma unroll
            for (int m = 0; m < 8; m++) v[m] = r[lane + 32 * m];
            cc_wht256_w(v, lane);
            #pragma unroll
            for (int m = 0; m < 8; m++) r[lane + 32 * m] = v[m] * (1.f / (1.f + expf(-g[lane + 32 * m])));
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)sel; (void)p; (void)G;
#endif
}
/* the device's gfx11 matrix cores (cached), COLI_CUDA_ATTN_W11=0: never */
static int cc_w11_able(CcCtx *c) {
    static signed char known[64];
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ATTN_W11"); on = !(e && *e == '0'); }
    if (!on || c->device < 0 || c->device >= 64) return 0;
    if (!known[c->device]) {
        cudaDeviceProp pr;
        int ok = cudaGetDeviceProperties(&pr, c->device) == cudaSuccess;
        const char *a = ok ? pr.gcnArchName : "";
        ok = ok && (!strncmp(a, "gfx1100", 7) || !strncmp(a, "gfx1101", 7) || !strncmp(a, "gfx1102", 7) || !strncmp(a, "gfx1103", 7) ||
                    !strncmp(a, "gfx1150", 7) || !strncmp(a, "gfx1151", 7));
        (void)cudaGetLastError();
        known[c->device] = ok ? 1 : -1;
    }
    return known[c->device] > 0;
}
#endif
/* A prompt chunk's rows with a selection list, a block per (row, kv head): the kv head's GQ query heads (up to 16)
 * one m16 tile, the row's own list walked CC_SG_CH positions at a time (their K and V rows gathered, float16), the
 * scores and p.v on the tensor cores, an online softmax over the chunks. Only the positions the row selects are read:
 * cc_attn_f2 with sel takes a block of rows over the union of their lists (a 32-key tile wherever any of its rows
 * selects one of the tile's 4-key blocks), 7.4 s of an 88K prompt of Qwen3.8's on an RTX PRO 4000. The same
 * operands (q scaled, then float16; K, V float16; p float16; f32 sums), another order of the sums.
 * Grid: x = rows (S), y = kv heads; 128 threads. */
#define CC_SG_CH 32
/* KB, VB 0: kc and vc float16 (or float) copies of KT; 4, 8 or 16: a kvq cache's codes (CcKvq: rows h cap + t of
 * 256 values, rotated, then their float16 scales a block of 32), each row decoded as cc_kvq_at does it, read straight
 * from the cache (an 88K prompt's selections read ~4 TB of float16 rows, 4-bit codes a quarter of it) */
template<int KB, int VB, typename KT>
__global__ static void __launch_bounds__(128) cc_attn_sg(const float *__restrict__ q, const void *__restrict__ kc_,
        const void *__restrict__ vc_, float *__restrict__ o, const float *__restrict__ gt, const int *__restrict__ sel, CcAttn p, int GQ) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int HD = 256, LD = HD + 8, CH = CC_SG_CH;
    __shared__ __align__(16) __half sQ[16 * LD];
    __shared__ __align__(16) __half sK[CH * LD];
    __shared__ __align__(16) __half sV[CH * LD];
    __shared__ float sS[16][CH + 1];
    __shared__ float sAl[16], sL[16], sM[16];
    __shared__ int sRow[CH];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int qi = blockIdx.x, g = blockIdx.y, qpos = p.pos_base + qi;
    const int *lst = sel + p.sel_off + (size_t)qi * p.sel_row;
    const int cnt = lst[0], n = cnt < 0 ? qpos + 1 : cnt;
    for (int e = t; e < 16 * HD / 4; e += 128) {   /* q, scaled; rows GQ.. zero */
        const int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4;
        float4 v = r < GQ ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)qi * p.q_row + (size_t)(g * GQ + r) * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + r * LD + d, v, p.scale);
    }
    if (t < 16) { sM[t] = -1e30f; sL[t] = 0.f; }
    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        __syncthreads();   /* the chunk before is done with sK, sV, sS */
        if (t < CH) {
            int pos = -1;
            if (t < nh) { pos = cnt < 0 ? c0 + t : lst[1 + c0 + t]; if (pos < 0 || pos > qpos) pos = -1; }
            sRow[t] = pos;
        }
        __syncthreads();
        if constexpr (KB == 0) {
            const KT *kc = reinterpret_cast<const KT *>(kc_), *vc = reinterpret_cast<const KT *>(vc_);
            for (int e = t; e < 2 * CH * (HD / 4); e += 128) {   /* K and V rows, float16, zero where none */
                const int kv = e / (CH * (HD / 4)), rem = e - kv * (CH * (HD / 4)), c = rem / (HD / 4), d = (rem - c * (HD / 4)) * 4;
                const int pos = sRow[c];
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
                if (pos >= 0) x = cc_kv4(kv ? vc : kc, (kv ? p.v_off : p.k_off) + (size_t)(g * p.cap + pos) * HD + d);
                cc_f2_put((kv ? sV : sK) + c * LD + d, x, 1.f);
            }
        } else {
            for (int e = t; e < 2 * CH * (HD / 32); e += 128) {   /* a (K or V, cell, block of 32) an item */
                const int kv = e / (CH * (HD / 32)), rem = e - kv * (CH * (HD / 32)), c = rem / (HD / 32), b = rem - c * (HD / 32);
                const int pos = sRow[c], bits = kv ? VB : KB;
                const unsigned char *base = reinterpret_cast<const unsigned char *>(kv ? vc_ : kc_);
                uint32_t h[16];
                #pragma unroll
                for (int j = 0; j < 16; j++) h[j] = 0u;
                if (pos >= 0) {
                    const size_t row = (size_t)g * p.cap + pos;
                    if (bits == 16) {
                        const uint4 *src = reinterpret_cast<const uint4 *>(base + (row * HD + b * 32) * 2);
                        #pragma unroll
                        for (int j = 0; j < 4; j++) { const uint4 u = src[j]; h[4 * j] = u.x; h[4 * j + 1] = u.y; h[4 * j + 2] = u.z; h[4 * j + 3] = u.w; }
                    } else {
                        const size_t sc_at = ((size_t)p.KVH * p.cap * 32 * bits + 255) / 256 * 256;
                        const float dd = __half2float(reinterpret_cast<const __half *>(base + sc_at)[row * 8 + b]);
                        float v[32];
                        if (bits == 8) {
                            const uint4 *src = reinterpret_cast<const uint4 *>(base + row * HD + b * 32);
                            const uint4 u0 = src[0], u1 = src[1];
                            const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                            #pragma unroll
                            for (int j = 0; j < 32; j++) v[j] = (float)(signed char)((w[j >> 2] >> (8 * (j & 3))) & 255u) * dd;
                        } else {
                            const uint4 u = *reinterpret_cast<const uint4 *>(base + row * (HD / 2) + b * 16);
                            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                            #pragma unroll
                            for (int j = 0; j < 16; j++) {
                                const uint32_t by = (w[j >> 2] >> (8 * (j & 3))) & 255u;
                                v[j] = (float)((int)(by & 15u) - 8) * dd; v[j + 16] = (float)((int)(by >> 4) - 8) * dd;
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 16; j++) h[j] = cc_f2_pack(v[2 * j], v[2 * j + 1]);
                    }
                }
                uint4 *dst = reinterpret_cast<uint4 *>((kv ? sV : sK) + c * LD + b * 32);
                #pragma unroll
                for (int j = 0; j < 4; j++) dst[j] = make_uint4(h[4 * j], h[4 * j + 1], h[4 * j + 2], h[4 * j + 3]);
            }
        }
        __syncthreads();
        {   /* scores: warp w the cells 8w .. 8w + 7 over the 256 dims */
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < HD / 16; ks++) {
                const int k0 = ks * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(sQ + gid * LD + k0 + 2 * tig);
                a[1] = *reinterpret_cast<const uint32_t *>(sQ + (gid + 8) * LD + k0 + 2 * tig);
                a[2] = *reinterpret_cast<const uint32_t *>(sQ + gid * LD + k0 + 2 * tig + 8);
                a[3] = *reinterpret_cast<const uint32_t *>(sQ + (gid + 8) * LD + k0 + 2 * tig + 8);
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(sK + (cb + gid) * LD + k0 + 2 * tig);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(sK + (cb + gid) * LD + k0 + 2 * tig + 8);
                cc_f2_mma(sc, a, b0, b1);
            }
            const int c = cb + 2 * tig;
            const bool v0 = sRow[c] >= 0, v1 = sRow[c + 1] >= 0;
            sS[gid][c] = v0 ? sc[0] : -1e30f; sS[gid][c + 1] = v1 ? sc[1] : -1e30f;
            sS[gid + 8][c] = v0 ? sc[2] : -1e30f; sS[gid + 8][c + 1] = v1 ? sc[3] : -1e30f;
        }
        __syncthreads();
        {   /* online softmax: row t / 8, 4 cells a thread */
            const int r = t >> 3, sub = t & 7;
            float x[CH / 8], mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < CH / 8; j++) { x[j] = sS[r][sub * (CH / 8) + j]; mx = fmaxf(mx, x[j]); }
            #pragma unroll
            for (int of = 1; of < 8; of <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, of));
            const float mo = sM[r], mn = fmaxf(mo, mx);
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < CH / 8; j++) {
                const float e = x[j] > -1e29f ? __expf(x[j] - mn) : 0.f;
                sS[r][sub * (CH / 8) + j] = e; sum += e;
            }
            #pragma unroll
            for (int of = 1; of < 8; of <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, of);
            __syncwarp();
            if (sub == 0) { const float al = __expf(mo - mn); sAl[r] = al; sL[r] = sL[r] * al + sum; sM[r] = mn; }
        }
        __syncthreads();
        {   /* p.v: warp w the dims 64w .. 64w + 63 (8 tiles of 8) */
            const float a0 = sAl[gid], a1 = sAl[gid + 8];
            #pragma unroll
            for (int j = 0; j < 8; j++) { acc[j][0] *= a0; acc[j][1] *= a0; acc[j][2] *= a1; acc[j][3] *= a1; }
            #pragma unroll
            for (int kk = 0; kk < CH / 16; kk++) {
                uint32_t a[4];
                const int k0 = kk * 16 + 2 * tig;
                a[0] = cc_f2_pack(sS[gid][k0], sS[gid][k0 + 1]);
                a[1] = cc_f2_pack(sS[gid + 8][k0], sS[gid + 8][k0 + 1]);
                a[2] = cc_f2_pack(sS[gid][k0 + 8], sS[gid][k0 + 9]);
                a[3] = cc_f2_pack(sS[gid + 8][k0 + 8], sS[gid + 8][k0 + 9]);
                #pragma unroll
                for (int dt = 0; dt < 8; dt += 2) {
                    uint32_t b[4];
                    cc_f2_ldmt(b, sV + (kk * 16 + vr) * LD + warp * 64 + dt * 8 + vcol);
                    cc_f2_mma(acc[dt], a, b[0], b[1]);
                    cc_f2_mma(acc[dt + 1], a, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
        const int r = gid + hf * 8;
        if (r >= GQ) continue;
        const float l = sL[r], inv = l > 0.f ? 1.f / l : 0.f;
        const int h = g * GQ + r;
        float *orow = o + p.o_off + (size_t)qi * p.o_row + (size_t)h * HD;
        const float *grow = gt + p.g_off + (size_t)qi * p.g_row + (size_t)h * p.g_seg;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            const int d = warp * 64 + dt * 8 + tig * 2;
            float v0 = acc[dt][hf * 2] * inv, v1 = acc[dt][hf * 2 + 1] * inv;
            if (p.has_gate) { v0 *= 1.f / (1.f + __expf(-grow[d])); v1 *= 1.f / (1.f + __expf(-grow[d + 1])); }
            orow[d] = v0; orow[d + 1] = v1;
        }
    }
#endif
}
/* QSA's selection lists packed for cc_attn_f2_pk. A prompt row selects about 2,050 positions (Qwen4: 512 blocks of 4 and
 * the newest), spread over the whole context in runs of 4; cc_attn_f2 walks the aligned key blocks any of its block's 16
 * tokens selects, and on Qwen4's lists at 32k positions that was 19-25 thousand keys a row for 2,050 that count (8-11 %).
 * cc_sel_pack_k writes each block's union of the positions its tokens select, ascending (upos), and for each a word of the
 * tokens that select it (umask, bit j: token t0 + j): 9,701 positions a 16-token block there. A row without a list (-1:
 * fewer positions than its budget) selects every position up to its own. ucnt[block] = the union's count, -1 where it
 * does not fit ucap (cc_attn_f2_pk then walks the aligned blocks). Grid x = the blocks of TPB tokens; dynamic shared
 * memory: a bit a position of the context's nt. */
__global__ static void __launch_bounds__(256) cc_sel_pack_k(const int *__restrict__ sel, CcAttn p, int TPB, int ucap,
                                                            int *__restrict__ upos, unsigned *__restrict__ umask, int *__restrict__ ucnt) {
    COLI_PDL_WAIT();
    extern __shared__ unsigned cc_sp_bits[];
    __shared__ int pre[257];
    const int tid = threadIdx.x, grp = blockIdx.x, t0 = grp * TPB, S = p.S, pb = p.pos_base;
    const int tlast = min(t0 + TPB, S) - 1, W = (pb + tlast) / 32 + 1, per = (W + 255) / 256;
    const size_t base = (size_t)grp * ucap;
    for (int w = tid; w < W; w += 256) cc_sp_bits[w] = 0u;
    __syncthreads();
    for (int j = 0; j < TPB && t0 + j < S; j++) {
        const int *row = sel + p.sel_off + (size_t)(t0 + j) * p.sel_row, n = row[0], pos = pb + t0 + j;
        if (n < 0) {   /* every position up to the token's own: whole words, then the last one's bits */
            for (int w = tid; w < pos / 32; w += 256) cc_sp_bits[w] = 0xffffffffu;
            if (tid == 0) atomicOr(&cc_sp_bits[pos / 32], (pos % 32 == 31) ? 0xffffffffu : ((2u << (pos % 32)) - 1u));
        } else
            for (int e = tid; e < n; e += 256) { const int ps = row[1 + e]; atomicOr(&cc_sp_bits[ps >> 5], 1u << (ps & 31)); }
        __syncthreads();
    }
    int cnt = 0;   /* each thread's run of `per` words, their bits counted, then the runs' starts */
    for (int w = tid * per; w < min(W, (tid + 1) * per); w++) cnt += __popc(cc_sp_bits[w]);
    pre[tid + 1] = cnt;
    if (tid == 0) pre[0] = 0;
    __syncthreads();
    if (tid == 0) for (int i = 1; i <= 256; i++) pre[i] += pre[i - 1];
    __syncthreads();
    const int U = pre[256];
    if (U > ucap) { if (tid == 0) ucnt[grp] = -1; return; }
    {   int r = pre[tid];   /* the union in order, its masks cleared */
        for (int w = tid * per; w < min(W, (tid + 1) * per); w++)
            for (unsigned b = cc_sp_bits[w]; b; b &= b - 1) { upos[base + r] = w * 32 + __ffs(b) - 1; umask[base + r] = 0u; r++; }
    }
    __syncthreads();
    auto rank = [&](int ps) {   /* the union's index of a position it holds */
        const int w = ps >> 5, run = w / per;
        int r = pre[run];
        for (int x = run * per; x < w; x++) r += __popc(cc_sp_bits[x]);
        return r + __popc(cc_sp_bits[w] & ((1u << (ps & 31)) - 1u));
    };
    for (int j = 0; j < TPB && t0 + j < S; j++) {
        const int *row = sel + p.sel_off + (size_t)(t0 + j) * p.sel_row, n = row[0], pos = pb + t0 + j;
        if (n < 0) { const int last = rank(pos); for (int r = tid; r <= last; r += 256) atomicOr(&umask[base + r], 1u << j); }
        else for (int e = tid; e < n; e += 256) atomicOr(&umask[base + rank(row[1 + e])], 1u << j);
    }
    if (tid == 0) ucnt[grp] = U;
}
/* cc_attn_f2's arithmetic over a block's packed union (cc_sel_pack_k) instead of the aligned key blocks: BC of the union's
 * positions a tile, gathered, each row's scores masked by its token's bit; the keys in the same ascending order, the tiles
 * cut elsewhere, so not bit-identical to cc_attn_f2 (the online softmax rescales at other keys: 1e-6 on Qwen4's lists). A
 * block whose union did not fit (ucnt -1) walks the aligned blocks with each token's list searched. Head dim 256, no window,
 * sink or ring (QSA's prompt rows); TPB = 16 NW / GQ tokens, at most 32. Grid as cc_attn_f2's. */
template<int NW, int BC, typename KT>
__global__ static void __launch_bounds__(32 * NW) cc_attn_f2_pk(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ, const int *__restrict__ sel,
        const int *__restrict__ upos, const unsigned *__restrict__ umask, const int *__restrict__ ucnt, int ucap) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int HD = 256, LD = HD + 8, BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    extern __shared__ __align__(16) unsigned char cc_pk_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_pk_sm), *sV = sK + BC * LD, *sQ = sV + BC * LD;
    __shared__ int spos[BC];
    __shared__ unsigned smsk[BC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int TPB = BR / GQ, g = blockIdx.y, grp = blockIdx.x, t0 = grp * TPB, S = p.S, pb = p.pos_base;
    const int tlast = min(t0 + TPB, S) - 1;
    for (int e = tid; e < BR * HD / 4; e += NT) {
        int r = e / (HD / 4), d = (e - r * (HD / 4)) * 4, tk = t0 + r / GQ, h = g * GQ + r % GQ;
        float4 v = tk < S ? *reinterpret_cast<const float4 *>(q + p.q_off + (size_t)tk * p.q_row + (size_t)h * p.q_seg + d)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        cc_f2_put(sQ + cc_f2_qat<HD>(r, d), v, p.scale);
    }
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8, ac = (lane >> 4) * 8;
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int j0 = min(r0 / GQ, TPB - 1), j1 = min(r1 / GQ, TPB - 1);
    const int wt0 = (warp * 16) / GQ, wt1 = min((warp * 16 + 15) / GQ, TPB - 1);
    const unsigned wbits = (wt1 >= 31 ? 0xffffffffu : ((2u << wt1) - 1u)) & ~((1u << wt0) - 1u);   /* the warp's tokens */
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    const int U = ucnt[grp];
    const size_t base = (size_t)grp * ucap;
    const int ntiles = U >= 0 ? (U + BC - 1) / BC : (pb + tlast) / BC + 1;
    for (int it = 0; it < ntiles; it++) {
        __syncthreads();   /* the tile before is done with sK, sV, spos and smsk */
        if (U >= 0) {
            for (int kl = tid; kl < BC; kl += NT) {
                const int i = it * BC + kl;
                spos[kl] = i < U ? upos[base + i] : -1; smsk[kl] = i < U ? umask[base + i] : 0u;
            }
        } else {   /* the aligned block it, each token's list searched (or its every position up to its own) */
            for (int kl = tid; kl < BC; kl += NT) { spos[kl] = it * BC + kl; smsk[kl] = 0u; }
            __syncthreads();
            for (int e = tid; e < BC * TPB; e += NT) {
                const int kl = e % BC, j = e / BC, key = it * BC + kl, t = t0 + j;
                if (t >= S) continue;
                const int *row = sel + p.sel_off + (size_t)t * p.sel_row, n = row[0];
                bool in = false;
                if (n < 0) in = key <= pb + t;
                else { int lo = 0, hi = n - 1; while (lo <= hi) { const int mid = (lo + hi) >> 1, v = row[1 + mid]; if (v == key) { in = true; break; } if (v < key) lo = mid + 1; else hi = mid - 1; } }
                if (in) atomicOr(&smsk[kl], 1u << j);
            }
        }
        __syncthreads();
        for (int e = tid; e < BC * HD / 4; e += NT) {   /* the tile's keys gathered, zero where none */
            const int kl = e / (HD / 4), d = (e - kl * (HD / 4)) * 4, key = spos[kl];
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (key >= 0 && smsk[kl]) {
                const size_t at = (size_t)(g * p.cap + key) * HD + d;
                kv = cc_kv4(kc, p.k_off + at); vv = cc_kv4(vc, p.v_off + at);
            }
            cc_f2_put(sK + kl * LD + d, kv, 1.f);
            cc_f2_put(sV + kl * LD + d, vv, 1.f);
        }
        __syncthreads();
        unsigned any = 0u;
        #pragma unroll
        for (int kl = 0; kl < BC; kl++) any |= smsk[kl];
        if (!(any & wbits)) continue;
        __align__(16) float sc[NKT][4];
        #pragma unroll
        for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            uint32_t a[4];
            cc_f2_ldm(a, sQ + cc_f2_qat<HD>(warp * 16 + ar, ks * 16 + ac));
            #pragma unroll
            for (int j = 0; j < NKT; j += 2) {
                uint32_t b[4];
                cc_f2_ldm(b, sK + (j * 8 + br) * LD + ks * 16 + bc);
                cc_f2_mma(sc[j], a, b[0], b[1]);
                cc_f2_mma(sc[j + 1], a, b[2], b[3]);
            }
        }
        float x0 = -1e30f, x1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < NKT; j++)
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const unsigned mk = smsk[j * 8 + tig * 2 + u];
                if (!((mk >> j0) & 1u)) sc[j][u] = -1e30f;
                if (!((mk >> j1) & 1u)) sc[j][2 + u] = -1e30f;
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
            float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
            float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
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
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)p; (void)GQ; (void)sel; (void)upos; (void)umask; (void)ucnt; (void)ucap;
#endif
}
template<int NW, int BC>
static constexpr size_t cc_pk_smem_bytes() { return ((size_t)2 * BC * (256 + 8) + (size_t)16 * NW * 256) * 2; }
#if CC_F2_BODY
/* 16 bytes global -> shared, asynchronously; src_bytes 0 writes zeros (cp.async's zero fill). cp.async is sm_80's:
 * below it (sm_75, CC_F2_BODY's floor) the copy is made at once, so the groups' commit and wait have nothing to do. */
__device__ __forceinline__ void cc_pkp_cp16(void *dst, const void *src, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(src_bytes));
#else
    *reinterpret_cast<uint4 *>(dst) = src_bytes ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cc_pkp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template<int N> __device__ __forceinline__ void cc_pkp_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
#endif
/* cc_attn_f2_pk on a float16 cache, the same tiles, keys and arithmetic (the same bits): each warp's Q fragments in its
 * registers, read once from q (the same float16 roundings as the staged Q's), and the tiles' keys and values copied as
 * they are (cp.async) into two buffers, the next tile's in flight while this one's products run. The block's shared memory
 * is the two buffers alone (33 KiB at 16-key tiles, against 49.5 with the staged Q). COLI_CUDA_ATTN_SEL_PIPE=0: cc_attn_f2_pk */
template<int NW, int BC>
__global__ static void __launch_bounds__(32 * NW) cc_attn_f2_pkp(const float *__restrict__ q, const __half *__restrict__ kc,
        const __half *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ, const int *__restrict__ sel,
        const int *__restrict__ upos, const unsigned *__restrict__ umask, const int *__restrict__ ucnt, int ucap) {
    COLI_PDL_WAIT();
#if CC_F2_BODY
    constexpr int HD = 256, LD = HD + 8, BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    extern __shared__ __align__(16) unsigned char cc_pkp_sm[];
    __half *const buf = reinterpret_cast<__half *>(cc_pkp_sm);   /* [2][K, V][BC][LD] */
    __shared__ int spos[2][BC];
    __shared__ unsigned smsk[2][BC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int TPB = BR / GQ, g = blockIdx.y, grp = blockIdx.x, t0 = grp * TPB, S = p.S, pb = p.pos_base;
    const int tlast = min(t0 + TPB, S) - 1;
    const int br = (lane & 7) + ((lane >> 4) << 3), bc = ((lane >> 3) & 1) * 8;
    const int vr = (lane & 7) + (((lane >> 3) & 1) << 3), vcol = (lane >> 4) << 3;
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int j0 = min(r0 / GQ, TPB - 1), j1 = min(r1 / GQ, TPB - 1);
    const int wt0 = (warp * 16) / GQ, wt1 = min((warp * 16 + 15) / GQ, TPB - 1);
    const unsigned wbits = (wt1 >= 31 ? 0xffffffffu : ((2u << wt1) - 1u)) & ~((1u << wt0) - 1u);
    uint32_t qa[KS][4];   /* the A fragments of rows r0, r1: a0 (r0, c), a1 (r1, c), a2 (r0, c + 8), a3 (r1, c + 8), c = 16 ks + 2 tig */
    {
        const int tk0 = t0 + r0 / GQ, h0 = g * GQ + r0 % GQ, tk1 = t0 + r1 / GQ, h1 = g * GQ + r1 % GQ;
        const float *q0 = q + p.q_off + (size_t)tk0 * p.q_row + (size_t)h0 * p.q_seg, *q1 = q + p.q_off + (size_t)tk1 * p.q_row + (size_t)h1 * p.q_seg;
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            const int c = ks * 16 + tig * 2;
            const float2 z = make_float2(0.f, 0.f);
            const float2 x00 = tk0 < S ? *reinterpret_cast<const float2 *>(q0 + c) : z, x02 = tk0 < S ? *reinterpret_cast<const float2 *>(q0 + c + 8) : z;
            const float2 x10 = tk1 < S ? *reinterpret_cast<const float2 *>(q1 + c) : z, x12 = tk1 < S ? *reinterpret_cast<const float2 *>(q1 + c + 8) : z;
            qa[ks][0] = cc_f2_pack(x00.x * p.scale, x00.y * p.scale); qa[ks][1] = cc_f2_pack(x10.x * p.scale, x10.y * p.scale);
            qa[ks][2] = cc_f2_pack(x02.x * p.scale, x02.y * p.scale); qa[ks][3] = cc_f2_pack(x12.x * p.scale, x12.y * p.scale);
        }
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float oa[NDT][4];
    #pragma unroll
    for (int dt = 0; dt < NDT; dt++) oa[dt][0] = oa[dt][1] = oa[dt][2] = oa[dt][3] = 0.f;
    const int U = ucnt[grp];
    const size_t base = (size_t)grp * ucap;
    const int ntiles = U >= 0 ? (U + BC - 1) / BC : (pb + tlast) / BC + 1;
    /* tile it's positions and token masks into slot b (all threads take part: the fallback's search uses a barrier) */
    auto meta = [&](int it, int b) {
        if (U >= 0) {
            for (int kl = tid; kl < BC; kl += NT) {
                const int i = it * BC + kl;
                spos[b][kl] = i < U ? upos[base + i] : -1; smsk[b][kl] = i < U ? umask[base + i] : 0u;
            }
        } else {
            for (int kl = tid; kl < BC; kl += NT) { spos[b][kl] = it * BC + kl; smsk[b][kl] = 0u; }
            __syncthreads();
            for (int e = tid; e < BC * TPB; e += NT) {
                const int kl = e % BC, j = e / BC, key = it * BC + kl, t = t0 + j;
                if (t >= S) continue;
                const int *row = sel + p.sel_off + (size_t)t * p.sel_row, n = row[0];
                bool in = false;
                if (n < 0) in = key <= pb + t;
                else { int lo = 0, hi = n - 1; while (lo <= hi) { const int mid = (lo + hi) >> 1, v = row[1 + mid]; if (v == key) { in = true; break; } if (v < key) lo = mid + 1; else hi = mid - 1; } }
                if (in) atomicOr(&smsk[b][kl], 1u << j);
            }
        }
    };
    /* tile in slot b: its keys' and values' rows copied as they are, zeros where none (cc_attn_f2_pk's zeros) */
    auto fetch = [&](int b) {
        __half *sK = buf + (size_t)b * 2 * BC * LD, *sV = sK + BC * LD;
        for (int e = tid; e < BC * (HD / 8); e += NT) {
            const int kl = e / (HD / 8), d = (e - kl * (HD / 8)) * 8, key = spos[b][kl];
            const bool on = key >= 0 && smsk[b][kl];
            const size_t at = on ? (size_t)(g * p.cap + key) * HD + d : 0;
            cc_pkp_cp16(sK + kl * LD + d, kc + p.k_off + at, on ? 16 : 0);
            cc_pkp_cp16(sV + kl * LD + d, vc + p.v_off + at, on ? 16 : 0);
        }
        cc_pkp_commit();
    };
    if (ntiles > 0) { meta(0, 0); __syncthreads(); fetch(0); }
    for (int it = 0; it < ntiles; it++) {
        const int b = it & 1;
        if (it + 1 < ntiles) {   /* the next tile's metadata, then its copies in flight */
            meta(it + 1, b ^ 1); __syncthreads(); fetch(b ^ 1);
            cc_pkp_wait<1>();
        } else cc_pkp_wait<0>();
        __syncthreads();   /* tile it's rows in place for every thread */
        const __half *sK = buf + (size_t)b * 2 * BC * LD, *sV = sK + BC * LD;
        unsigned any = 0u;
        #pragma unroll
        for (int kl = 0; kl < BC; kl++) any |= smsk[b][kl];
        if (any & wbits) {
            __align__(16) float sc[NKT][4];
            #pragma unroll
            for (int j = 0; j < NKT; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < KS; ks++)
                #pragma unroll
                for (int j = 0; j < NKT; j += 2) {
                    uint32_t bb[4];
                    cc_f2_ldm(bb, sK + (j * 8 + br) * LD + ks * 16 + bc);
                    cc_f2_mma(sc[j], qa[ks], bb[0], bb[1]);
                    cc_f2_mma(sc[j + 1], qa[ks], bb[2], bb[3]);
                }
            float x0 = -1e30f, x1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < NKT; j++)
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const unsigned mk = smsk[b][j * 8 + tig * 2 + u];
                    if (!((mk >> j0) & 1u)) sc[j][u] = -1e30f;
                    if (!((mk >> j1) & 1u)) sc[j][2 + u] = -1e30f;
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
                float p0 = sc[j][0] > -1e29f ? __expf(sc[j][0] - m0) : 0.f, p1 = sc[j][1] > -1e29f ? __expf(sc[j][1] - m0) : 0.f;
                float p2 = sc[j][2] > -1e29f ? __expf(sc[j][2] - m1) : 0.f, p3 = sc[j][3] > -1e29f ? __expf(sc[j][3] - m1) : 0.f;
                l0 += p0 + p1; l1 += p2 + p3;
                pa[j >> 1][(j & 1) * 2] = cc_f2_pack(p0, p1);
                pa[j >> 1][(j & 1) * 2 + 1] = cc_f2_pack(p2, p3);
            }
            #pragma unroll
            for (int kk = 0; kk < BC / 16; kk++)
                #pragma unroll
                for (int dt = 0; dt < NDT; dt += 2) {
                    uint32_t bb[4];
                    cc_f2_ldmt(bb, sV + (kk * 16 + vr) * LD + dt * 8 + vcol);
                    cc_f2_mma(oa[dt], pa[kk], bb[0], bb[1]);
                    cc_f2_mma(oa[dt + 1], pa[kk], bb[2], bb[3]);
                }
        }
        __syncthreads();   /* slot b is the tile after next's */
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
#else
    (void)q; (void)kc; (void)vc; (void)o; (void)gt; (void)p; (void)GQ; (void)sel; (void)upos; (void)umask; (void)ucnt; (void)ucap;
#endif
}
template<int BC>
static constexpr size_t cc_pkp_smem_bytes() { return (size_t)2 * 2 * BC * (256 + 8) * 2; }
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
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)   /* the opt-in limit's attribute is CUDA's */
/* cc_attn_f2 at head dim 256 with blocks of BC keys (1: launched); ok says whether the card gives
 * its shared memory, asked once: 1 allowed, -1 refused, 0 not asked */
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
                ring, sel);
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
            const dim3 kg(fg.x, fg.y, tiles);
            coli_launch(cc_attn_f2<256, nw, bc, true, KT, CC_F2_WRITE_QK>, kg, 32 * nw,
                        cc_f2_smem_bytes<256, nw, bc, true>(), c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc),
                        scores, fp(gate), *p, G, 0, (const float *)nullptr, 0, 0, (const int *)nullptr);
            int ok = launched(c, "attn long QK tiles");
            if (ok) {
                coli_launch(cc_attn_f2<256, nw, bc, false, KT, CC_F2_READ_QK>, fg, 32 * nw,
                            (size_t)bc * ld * sizeof(__half), c->stream, (const float *)scores, kvp<KT>(kc),
                            kvp<KT>(vc), fpw(o), fp(gate), *p, G, 0, (const float *)nullptr, 0, 0, (const int *)nullptr);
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
    return ((size_t)(SV_SEP ? 2 : 1) * BC * HD + (QREG ? 0 : (size_t)16 * NW * HD)) * 2;
}
template<int HD>
__device__ __forceinline__ int cc_f2_swz(int r, int c) { return r * HD + (c ^ ((r & 7) << 3)); }
template<int HD, int NW, int BC, bool QREG, typename KT = float, bool SV_SEP = true, bool CP_ASYNC = true>
__global__ static void __launch_bounds__(32 * NW) cc_tiled_attn_f2(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, CcAttn p, int GQ,
        int win, const float *__restrict__ snk, int sink_off, int ring) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    constexpr int BR = 16 * NW, NT = 32 * NW, NKT = BC / 8, NDT = HD / 8, KS = HD / 16;
    static_assert(!QREG || BR <= (SV_SEP ? 2 : 1) * BC, "Q is staged where K and V go");
    extern __shared__ __align__(16) unsigned char cc_f2_sm[];
    __half *sK = reinterpret_cast<__half *>(cc_f2_sm), *sV = SV_SEP ? sK + BC * HD : sK;
    __half *sQ = QREG ? sK : sK + (SV_SEP ? 2 : 1) * BC * HD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int TPB = BR / GQ, g = blockIdx.y, t0 = blockIdx.x * TPB, S = p.S, pb = p.pos_base, nt = pb + S;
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
    constexpr int async_rows = NT / 32;  /* 32 lanes copy a key row in aligned groups of eight halves */
    const bool pipe_kv16 = QREG && SV_SEP && CP_ASYNC && sizeof(KT) == 2 && HD == 256 && BC == 32 &&
                           (NT == 64 || NT == 128) && !ring &&
                           ((p.k_off | p.v_off) & 7) == 0 && (((uintptr_t)kc | (uintptr_t)vc) & 15) == 0;
    if (pipe_kv16 && kb_lo <= kb_hi && kb_lo * BC + BC <= nt) {
        const int kl8 = tid >> 5, d8 = (tid & 31) << 3;
        size_t at = (size_t)(g * p.cap + kb_lo * BC + kl8) * 256 + d8;
        for (int s = 0; s < BC / async_rows; s++, at += async_rows * HD)
            cc_cp_async_16(sK + cc_f2_swz<256>(kl8 + s * async_rows, d8), kc + p.k_off + at);
        cc_cp_async_commit();
    }
    for (int kb = kb_lo; kb <= kb_hi; kb++) {
        const int k0 = kb * BC;
        const bool fast_kv16 = CP_ASYNC && sizeof(KT) == 2 && HD == 256 && BC == 32 && NT == 128 && !ring &&
                               k0 + BC <= nt && ((p.k_off | p.v_off) & 7) == 0 && (((uintptr_t)kc | (uintptr_t)vc) & 15) == 0;
        if (pipe_kv16 && k0 + BC <= nt) {
            const int kl8 = tid >> 5, d8 = (tid & 31) << 3;
            size_t at = (size_t)(g * p.cap + k0 + kl8) * 256 + d8;
            for (int s = 0; s < BC / async_rows; s++, at += async_rows * HD)
                cc_cp_async_16(sV + cc_f2_swz<256>(kl8 + s * async_rows, d8), vc + p.v_off + at);
            cc_cp_async_commit();
            cc_cp_async_wait_1();
        } else if (fast_kv16) {
            const int kl8 = tid >> 5, d8 = (tid & 31) << 3;
            size_t at = (size_t)(g * p.cap + k0 + kl8) * 256 + d8;
            for (int s = 0; s < 8; s++, at += 1024) {
                int sw = cc_f2_swz<256>(kl8 + s * 4, d8);
                cc_cp_async_16(sK + sw, kc + p.k_off + at);
                if (SV_SEP) cc_cp_async_16(sV + sw, vc + p.v_off + at);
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
            const int kl8 = tid >> 5, d8 = (tid & 31) << 3;
            size_t at = (size_t)(g * p.cap + k0 + kl8) * 256 + d8;
            for (int s = 0; s < 8; s++, at += 1024)
                cc_cp_async_16(sV + cc_f2_swz<256>(kl8 + s * 4, d8), vc + p.v_off + at);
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
                const int kl8 = tid >> 5, d8 = (tid & 31) << 3;
                size_t at = (size_t)(g * p.cap + (kb + 1) * BC + kl8) * 256 + d8;
                for (int s = 0; s < BC / async_rows; s++, at += async_rows * HD)
                    cc_cp_async_16(sK + cc_f2_swz<256>(kl8 + s * async_rows, d8), kc + p.k_off + at);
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
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
    static int on = -1, f2m = -1, bench = -1;
    if (bench < 0) bench = getenv("COLI_CUDA_CHAIN_BENCH") != nullptr || getenv("COLI_CUDA_CHAIN_TEST") != nullptr;
    if (on < 0 || bench) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH2"); on = !(e && *e == '0'); }
    if (f2m < 0 || bench) { const char *e = getenv("COLI_CUDA_F2_MODE"); f2m = e && *e ? atoi(e) : 0; }
    if (!on || c->major < 8 || 64 % G || (p->hd != 64 && p->hd != 128 && p->hd != 256) ||
        (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) return 0;
    dim3 fg((unsigned)((p->S + 64 / G - 1) / (64 / G)), (unsigned)p->KVH);
    if (p->hd == 64) {
        cc_tiled_attn_f2<64, 4, 64, true, KT><<<fg, 128, cc_tiled_f2_smem_bytes<64, 4, 64, true>(), c->stream>>>(
            fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
    } else if (p->hd == 128) {
        cc_tiled_attn_f2<128, 4, 64, true, KT><<<fg, 128, cc_tiled_f2_smem_bytes<128, 4, 64, true>(), c->stream>>>(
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
                    cc_tiled_attn_f2<256, 2, 32, true, KT, true, true><<<fg2, 64, sm2, c->stream>>>(
                        fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
                    return 1;
                }
            }
            const size_t sm6 = cc_tiled_f2_smem_bytes<256, 4, 32, true, true>();
            cc_tiled_attn_f2<256, 4, 32, true, KT, true, true><<<fg, 128, sm6, c->stream>>>(
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 1 && 16 % G == 0) {
            dim3 fg1((unsigned)((p->S + 16 / G - 1) / (16 / G)), (unsigned)p->KVH);
            cc_tiled_attn_f2<256, 1, 32, false, KT, false><<<fg1, 32, cc_tiled_f2_smem_bytes<256, 1, 32, false, false>(), c->stream>>>(
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 2 && 32 % G == 0) {
            dim3 fg2((unsigned)((p->S + 32 / G - 1) / (32 / G)), (unsigned)p->KVH);
            cc_tiled_attn_f2<256, 2, 32, false, KT, false><<<fg2, 64, cc_tiled_f2_smem_bytes<256, 2, 32, false, false>(), c->stream>>>(
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 3) {
            const size_t sm3 = cc_tiled_f2_smem_bytes<256, 4, 32, false, false>();
            cc_tiled_attn_f2<256, 4, 32, false, KT, false, true><<<fg, 128, sm3, c->stream>>>(
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
            return 1;
        }
        if (m == 5) {
            const size_t sm5 = cc_tiled_f2_smem_bytes<256, 4, 32, false, false>();
            cc_tiled_attn_f2<256, 4, 32, false, KT, false, false><<<fg, 128, sm5, c->stream>>>(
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
        cc_tiled_attn_f2<256, 4, 32, false, KT, true><<<fg, 128, sm, c->stream>>>(fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring);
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
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
    if (cc_uses_feature(c, Q36_FLASH_ATTN) && !sel && !win && !sk && !ring && 64 % G == 0)
        return cc_tiled_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, win, sk, so, ring, use_two_warps);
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
    if (p->hd == 64) {
        coli_launch(cc_attn_f2<64, 4, 64, true, KT>, fg, 128, cc_f2_smem_bytes<64, 4, 64, true>(), c->stream,
            fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring, (const int *)nullptr);
    } else if (p->hd == 128) {
        coli_launch(cc_attn_f2<128, 4, 64, true, KT>, fg, 128, cc_f2_smem_bytes<128, 4, 64, true>(), c->stream,
            fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), *p, G, win, sk, so, ring, (const int *)nullptr);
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

/* A prompt chunk's QSA attention over each block's packed union of selected positions (cc_sel_pack_k, cc_attn_f2_pk):
 * 4 warps a block (64 rows: 8 tokens at Qwen4's 8 query heads a kv head), tiles of 16 keys. On Qwen4's lists at 32k
 * positions (a 1,024-row chunk, RTX 5080): 8.1 ms for cc_attn_f2's aligned walk (its 16-key block: the 32-key block's 99 KiB
 * did not fit beside its static arrays there), 7.7 its 32-key block, 2.9 this (0.06 of it the union); 8 warps and 32-key tiles
 * 3.7 (a block a multiprocessor), 2 warps 4.8; a float16 cache's tiles pipelined (cc_attn_f2_pkp) 1.7, the same bits. The
 * union's scratch from the stream's pool, for the call. 1 launched, 0 not taken (the aligned walk then), -1 an error.
 * COLI_CUDA_ATTN_SEL_PACK=0: never */
template <typename KT>
static int cc_attn_sel_pack(CcCtx *c, CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, const CcAttn *p, int G, const int *sel) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ATTN_SEL_PACK"); on = !(e && *e == '0'); }
    constexpr int NW = 4, BC = 16;
    if (!on || c->capturing || c->major * 10 + c->minor < 75 || p->hd != 256 || !sel || p->sel_row < 2 || G < 1 ||
        (16 * NW) % G || (16 * NW) / G > 32 || (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4) return 0;
    const int TPB = 16 * NW / G, ngr = (p->S + TPB - 1) / TPB, nt = p->pos_base + p->S;
    const size_t ucap = (size_t)TPB * (p->sel_row - 1), bits = (size_t)((nt + 31) / 32) * 4;
    if (ucap > 0x7fffffffu || (size_t)ngr * ucap > ((size_t)1 << 31)) return 0;
    const int h = sizeof(KT) == 2;
    const size_t sm = cc_pk_smem_bytes<NW, BC>();
    if (!c->pk_ok[h]) {
        c->pk_ok[h] = cudaFuncSetAttribute(cc_attn_f2_pk<NW, BC, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess ? 1 : -1;
        (void)cudaGetLastError();
    }
    if (c->pk_ok[h] < 0) return 0;
    if (bits > c->pk_bits) {   /* the context's bitmap: past 48 KiB the opt-in attribute, refused past the card's limit */
        if (bits > 48 * 1024 && cudaFuncSetAttribute(cc_sel_pack_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bits) != cudaSuccess) {
            (void)cudaGetLastError(); return 0;
        }
        c->pk_bits = bits;
    }
    int *upos = nullptr, *ucnt = nullptr; unsigned *umask = nullptr;
    const size_t n = (size_t)ngr * ucap;
    cudaError_t e = cudaMallocAsync((void **)&upos, n * 4, c->stream);
    if (e == cudaSuccess) e = cudaMallocAsync((void **)&umask, n * 4, c->stream);
    if (e == cudaSuccess) e = cudaMallocAsync((void **)&ucnt, (size_t)ngr * 4, c->stream);
    if (e != cudaSuccess) {
        if (upos) (void)cudaFreeAsync(upos, c->stream);
        if (umask) (void)cudaFreeAsync(umask, c->stream);
        if (e == cudaErrorMemoryAllocation || e == cudaErrorNotSupported) { (void)cudaGetLastError(); return 0; }
        cc_ok(c, e, "attn packed selection allocation");
        return -1;
    }
    coli_launch(cc_sel_pack_k, dim3((unsigned)ngr), 256, bits, c->stream, sel, *p, TPB, (int)ucap, upos, umask, ucnt);
    int ok = launched(c, "attn selection union");
    static int pipe = -1;   /* COLI_CUDA_ATTN_SEL_PIPE (on): a float16 cache's tiles through cc_attn_f2_pkp, the same bits */
    if (pipe < 0) { const char *pe = getenv("COLI_CUDA_ATTN_SEL_PIPE"); pipe = !(pe && *pe == '0'); }
    if (ok && pipe && h) {
        coli_launch(cc_attn_f2_pkp<NW, BC>, dim3((unsigned)ngr, (unsigned)p->KVH), 32 * NW, cc_pkp_smem_bytes<BC>(), c->stream, fp(q),
                    kvp<__half>(kc), kvp<__half>(vc), fpw(o), fp(gate), *p, G, sel, (const int *)upos, (const unsigned *)umask,
                    (const int *)ucnt, (int)ucap);
        ok = launched(c, "attn (tensor cores, a packed selection list, pipelined)");
    } else if (ok) {
        coli_launch(cc_attn_f2_pk<NW, BC, KT>, dim3((unsigned)ngr, (unsigned)p->KVH), 32 * NW, sm, c->stream, fp(q), kvp<KT>(kc),
                    kvp<KT>(vc), fpw(o), fp(gate), *p, G, sel, (const int *)upos, (const unsigned *)umask, (const int *)ucnt, (int)ucap);
        ok = launched(c, "attn (tensor cores, a packed selection list)");
    }
    const bool freed = cc_ok(c, cudaFreeAsync(upos, c->stream), "attn packed free") &&
                       cc_ok(c, cudaFreeAsync(umask, c->stream), "attn packed free") &&
                       cc_ok(c, cudaFreeAsync(ucnt, c->stream), "attn packed free");
    return ok && freed ? 1 : -1;
#else
    (void)c; (void)q; (void)kc; (void)vc; (void)o; (void)gate; (void)p; (void)G; (void)sel;
    return 0;
#endif
}

/* a verify's copies: their device addresses as the launch's arguments. The table the caller fills is mapped host memory,
 * so a kernel that reads it goes over PCIe; cc_snap_at reads it on the host when the kernel is launched. at[0] = 0: the
 * kernel reads the table itself (more than CC_SNAP_AT copies, or a graph capture, whose replays must see the table as it
 * is then) */
#define CC_SNAP_AT 8
struct CcSnapAt {
    unsigned long long at[CC_SNAP_AT];
    __device__ float *row(const float *snap, int off, int s) const {   /* row s's copy; snap + off: the table */
        return (float *)(uintptr_t)(at[0] ? at[s & (CC_SNAP_AT - 1)] : reinterpret_cast<const unsigned long long *>(snap + off)[s]);
    }
};
/* one thread per channel, the rows in order, the channel's ring in registers. SN: a verify's rows each
 * with its own copy (snap_n > 0), a kernel apart so that a decode step's has no such code (#2757) */
template <bool SN>
__global__ static void cc_dnconv_k(const float *__restrict__ xin, const float *__restrict__ w, float *__restrict__ ring,
                                   float *__restrict__ o, float *__restrict__ snap, CcDnConv p, CcSnapAt sa) {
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
            float *dst = sa.row(snap, p.snap_off, s);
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
/* cc_dnconv_rows_k with CK 4 (orders 0 and 1) as runs: a thread four channels (float4s) down CC_DNCONV_RUN rows, the
 * three inputs before each row in registers (each input read once, not four times), each output the same expression
 * as cc_dnconv_rows_k's (the same bits) */
#define CC_DNCONV_RUN 32
__global__ static void __launch_bounds__(128) cc_dnconv_run_k(const float *__restrict__ xin, const float *__restrict__ w,
                                                              const float *__restrict__ ring, float *__restrict__ o, CcDnConv p) {
    COLI_PDL_WAIT();
    const int c0 = 4 * ((int)blockIdx.x * 128 + (int)threadIdx.x);
    if (c0 >= p.CD) return;
    const int s0 = (int)blockIdx.y * CC_DNCONV_RUN, s1 = min(s0 + CC_DNCONV_RUN, p.S);
    float wr[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int k = 0; k < 4; k++) wr[i][k] = w[p.w_off + (c0 + i) * 4 + k];
    auto in = [&](int r) -> float4 {
        if (r >= 0) return *reinterpret_cast<const float4 *>(xin + p.in_off + (long long)r * p.in_row + c0);
        const long long rb = (long long)p.ring_off + (long long)c0 * 3 + 3 + r;
        return make_float4(ring[rb], ring[rb + 3], ring[rb + 6], ring[rb + 9]);
    };
    float4 a0 = in(s0 - 3), a1 = in(s0 - 2), a2 = in(s0 - 1);
    for (int s = s0; s < s1; s++) {
        const float4 x = in(s);
        const float xv[4] = {x.x, x.y, x.z, x.w}, v0[4] = {a0.x, a0.y, a0.z, a0.w}, v1[4] = {a1.x, a1.y, a1.z, a1.w},
                    v2[4] = {a2.x, a2.y, a2.z, a2.w};
        float r[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float acc;
            if (p.order != 1) { acc = 0.f; acc += wr[i][0] * v0[i]; acc += wr[i][1] * v1[i]; acc += wr[i][2] * v2[i]; acc += wr[i][3] * xv[i]; }
            else { acc = wr[i][3] * xv[i]; acc += wr[i][0] * v0[i]; acc += wr[i][1] * v1[i]; acc += wr[i][2] * v2[i]; }
            r[i] = acc / (1.f + expf(-acc));
        }
        *reinterpret_cast<float4 *>(o + p.out_off + (long long)s * p.out_row + c0) = make_float4(r[0], r[1], r[2], r[3]);
        a0 = a1; a1 = a2; a2 = x;
    }
}
static int cc_dnconv_run_on(void) {   /* COLI_CUDA_DNCONV_RUN=0: cc_dnconv_rows_k */
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DNCONV_RUN"); on = !(e && *e == '0'); }
    return on;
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
        float *__restrict__ snap, CcDnRec p, CcSnapAt sa) {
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
                float *dst = sa.row(snap, p.snap_off, s) + h * KD * p.VD;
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
/* cc_dnrec_k over VD / 32 blocks a head (cc_dnrec_vs_k: a warp, 32 of the head's columns), the gated norm a kernel
 * after it (cc_dnrec_vnorm_k): a decode step's heads on 32 / VD as many blocks, each column's state the same registers
 * and the same sums. The q and k norms' sums: cc_dnrec_k's tree over its 128 threads (red[v] += red[v + off]), lane l
 * holding values l, 32 + l, 64 + l, 96 + l: offsets 64 and 32 within the lane, then 16 .. 1 by the butterfly, whose
 * lane 0 adds what the tree's thread 0 adds; the output norm's sums by cc_dnrec_k's own tree, over o in y */
__device__ __forceinline__ float cc_dn_tree128(float t0, float t1, float t2, float t3) {
    t0 += t2; t1 += t3;   /* offset 64: threads 0..63 */
    t0 += t1;             /* offset 32 */
    for (int off = 16; off > 0; off >>= 1) t0 += cc_shfl_xor(t0, off);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    return __shfl(t0, 0, 32);
#else
    return __shfl_sync(0xffffffffu, t0, 0);
#endif
}
template <int KD, bool SN>
__global__ static void __launch_bounds__(32) cc_dnrec_vs_k(const float *__restrict__ cv, const float *__restrict__ ab,
        float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y, float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    static_assert(KD <= 128, "a thread of cc_dnrec_k one of q's and k's values");
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    const int h = blockIdx.x, lane = threadIdx.x, v = (int)blockIdx.y * 32 + lane;
    const bool own = v < p.VD;
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    float col[KD];
    const int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KD; k++) col[k] = own ? st[sb + k * p.VD + v] : 0.f;
    const float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    for (int s = 0; s < p.S; s++) {
        const int cb = p.cv_off + s * p.cv_row;
        float qt[4], kt[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = j * 32 + lane;
            const float qv = k < KD ? cv[cb + kh * KD + k] : 0.f, kv = k < KD ? cv[cb + p.Ktot + kh * KD + k] : 0.f;
            if (k < KD) { qn[k] = qv; kn[k] = kv; }
            qt[j] = 0.f + qv * qv; kt[j] = 0.f + kv * kv;   /* cc_dnrec_k's qa += qv * qv from 0 */
            if (k >= KD) { qt[j] = 0.f; kt[j] = 0.f; }
        }
        const float qs2 = cc_dn_tree128(qt[0], qt[1], qt[2], qt[3]), ks2 = cc_dn_tree128(kt[0], kt[1], kt[2], kt[3]);
        const float qsc = 1.f / sqrtf(qs2 + 1e-6f) * p.qscale;
        const float ksc = 1.f / sqrtf(ks2 + 1e-6f);
        __syncthreads();
        for (int k = lane; k < KD; k += 32) { qn[k] *= qsc; kn[k] *= ksc; }
        __syncthreads();
        const float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        const float beta = 1.f / (1.f + expf(-bv));
        const float decay = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
        float o = 0.f;
        if (own) {
            const float vin = cv[cb + 2 * p.Ktot + h * p.VD + v];
            float kvs = 0.f;
            #pragma unroll
            for (int k = 0; k < KD; k++) { col[k] *= decay; kvs += kn[k] * col[k]; }
            const float delta = (vin - kvs) * beta;
            #pragma unroll
            for (int k = 0; k < KD; k++) col[k] += kn[k] * delta;
            #pragma unroll
            for (int k = 0; k < KD; k++) o += qn[k] * col[k];
            y[p.y_off + s * p.y_row + h * p.VD + v] = o;   /* the norm's input: cc_dnrec_vnorm_k */
            if (s == p.snap_row) {
                #pragma unroll
                for (int k = 0; k < KD; k++) snap[nb + k * p.VD + v] = col[k];
            }
            if (SN && s < p.snap_n) {
                float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + h * KD * p.VD;
                #pragma unroll
                for (int k = 0; k < KD; k++) dst[k * p.VD + v] = col[k];
            }
        }
        __syncthreads();
    }
    if (own) {
        #pragma unroll
        for (int k = 0; k < KD; k++) st[sb + k * p.VD + v] = col[k];
    }
}
/* cc_dnrec_vs_k with a column over G threads (block (32, G)): thread (lane, g) the column's rows g KD / G .. + KD / G - 1,
 * the column's dots joined over shared memory in g's order. G times the waves on the state's reads; other last bits than
 * cc_dnrec_vs_k (the dots' order). The q and k norms by wave 0, cc_dnrec_vs_k's sums. COLI_CUDA_DNREC_VSG (4 under HIP;
 * 8, or 0 for cc_dnrec_vs_k). Radeon 8060S, Qwen4-35B-A3B: 33 tokens without MTP 0.830-0.836 -> 0.800-0.810 s, with
 * MTP 53.1 -> 55.8 tok/s */
template <int KD, int G, bool SN>
__global__ static void __launch_bounds__(32 * G) cc_dnrec_vsg_k(const float *__restrict__ cv, const float *__restrict__ ab,
        float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y, float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int KP = KD / G;
    __shared__ float qn[KD];
    __shared__ float kn[KD];
    __shared__ float red[2][G][32];
    const int h = blockIdx.x, lane = threadIdx.x, g = threadIdx.y, v = (int)blockIdx.y * 32 + lane, k0 = g * KP;
    const bool own = v < p.VD;
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    float col[KP];
    const int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    #pragma unroll
    for (int k = 0; k < KP; k++) col[k] = own ? st[sb + (k0 + k) * p.VD + v] : 0.f;
    const float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
    for (int s = 0; s < p.S; s++) {
        const int cb = p.cv_off + s * p.cv_row;
        if (g == 0) {
            float qt[4], kt[4], qv4[4], kv4[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = j * 32 + lane;
                const float qv = k < KD ? cv[cb + kh * KD + k] : 0.f, kv = k < KD ? cv[cb + p.Ktot + kh * KD + k] : 0.f;
                qv4[j] = qv; kv4[j] = kv;
                qt[j] = 0.f + qv * qv; kt[j] = 0.f + kv * kv;
                if (k >= KD) { qt[j] = 0.f; kt[j] = 0.f; }
            }
            const float qs2 = cc_dn_tree128(qt[0], qt[1], qt[2], qt[3]), ks2 = cc_dn_tree128(kt[0], kt[1], kt[2], kt[3]);
            const float qsc = 1.f / sqrtf(qs2 + 1e-6f) * p.qscale;
            const float ksc = 1.f / sqrtf(ks2 + 1e-6f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = j * 32 + lane;
                if (k < KD) { qn[k] = qv4[j] * qsc; kn[k] = kv4[j] * ksc; }
            }
        }
        __syncthreads();
        const float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
        const float beta = 1.f / (1.f + expf(-bv));
        const float decay = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
        float kvs = 0.f;
        #pragma unroll
        for (int k = 0; k < KP; k++) { col[k] *= decay; kvs += kn[k0 + k] * col[k]; }
        red[0][g][lane] = kvs;
        __syncthreads();
        kvs = 0.f;
        #pragma unroll
        for (int i = 0; i < G; i++) kvs += red[0][i][lane];
        const float vin = own ? cv[cb + 2 * p.Ktot + h * p.VD + v] : 0.f;
        const float delta = (vin - kvs) * beta;
        float o = 0.f;
        #pragma unroll
        for (int k = 0; k < KP; k++) col[k] += kn[k0 + k] * delta;
        #pragma unroll
        for (int k = 0; k < KP; k++) o += qn[k0 + k] * col[k];
        red[1][g][lane] = o;
        __syncthreads();
        if (g == 0 && own) {
            o = 0.f;
            #pragma unroll
            for (int i = 0; i < G; i++) o += red[1][i][lane];
            y[p.y_off + s * p.y_row + h * p.VD + v] = o;
        }
        if (own && s == p.snap_row) {
            #pragma unroll
            for (int k = 0; k < KP; k++) snap[nb + (k0 + k) * p.VD + v] = col[k];
        }
        if (SN && own && s < p.snap_n) {
            float *dst = (float *)(uintptr_t)reinterpret_cast<const unsigned long long *>(snap + p.snap_off)[s] + h * KD * p.VD;
            #pragma unroll
            for (int k = 0; k < KP; k++) dst[(k0 + k) * p.VD + v] = col[k];
        }
        __syncthreads();
    }
    if (own) {
        #pragma unroll
        for (int k = 0; k < KP; k++) st[sb + (k0 + k) * p.VD + v] = col[k];
    }
}
/* cc_dnrec_k's gated norm of row s (blockIdx.y), head h (blockIdx.x), o in y: its tree, its expressions */
__global__ static void __launch_bounds__(128) cc_dnrec_vnorm_k(const float *__restrict__ z, const float *__restrict__ prm,
                                                               float *__restrict__ y, CcDnRec p, __half *__restrict__ yh = nullptr,
                                                               int ldh = 0) {
    COLI_PDL_WAIT();
    __shared__ float red[128];
    const int h = blockIdx.x, s = blockIdx.y, v = threadIdx.x;
    const bool own = v < p.VD;
    const int yi = p.y_off + s * p.y_row + h * p.VD + v;
    const float o = own ? y[yi] : 0.f;
    red[v] = o * o;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (v < off) red[v] += red[v + off];
        __syncthreads();
    }
    const float r = 1.f / sqrtf(red[0] / (float)p.VD + p.eps);
    if (own) {
        const float nw = prm[p.prm_off + 2 * p.VH + v];
        const float zv = z[p.z_off + s * p.z_row + h * p.VD + v];
        const float g = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
        const float out = o * r * nw * g;
        y[yi] = out;
        if (yh) yh[(size_t)s * ldh + h * p.VD + v] = cc_h16(out);   /* the published rows' next ones (coli_cuda_pfg_x_extend) */
    }
}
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
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
/* a prompt row's convolved value of channel ch, from the raw rows (xin, CcDnConv's in_off / in_row; the rows before the
 * chunk in the ring) as cc_dnconv_run_k takes it, order 1 (CK 4): its fused products as gfx1151's code of it has them
 * (w0 v0 rounded, then w3 x, w1 v1, w2 v2 each fused onto it): the same bits, every value of a 7903-row prompt's
 * layers on a Radeon 8060S */
__device__ static inline float cc_dnconv4_sum(float w0, float w1, float w2, float w3, float v0, float v1, float v2, float x) {
    float acc = __fmaf_rn(w3, x, __fmul_rn(w0, v0));
    acc = __fmaf_rn(w1, v1, acc);
    return __fmaf_rn(w2, v2, acc);
}
__device__ static inline float cc_dnconv4_at(const float *__restrict__ xin, const float *__restrict__ ring,
                                             const float *__restrict__ w, int ch, int s, const CcDnConv &cp) {
    auto in = [&](int r) -> float {
        return r >= 0 ? xin[cp.in_off + (long long)r * cp.in_row + ch] : ring[(long long)cp.ring_off + (long long)ch * 3 + 3 + r];
    };
    const float w0 = w[cp.w_off + ch * 4], w1 = w[cp.w_off + ch * 4 + 1], w2 = w[cp.w_off + ch * 4 + 2], w3 = w[cp.w_off + ch * 4 + 3];
    const float v0 = in(s - 3), v1 = in(s - 2), v2 = in(s - 1), x = in(s);
    const float acc = cc_dnconv4_sum(w0, w1, w2, w3, v0, v1, v2, x);
    return acc / (1.f + expf(-acc));
}
/* cc_dnprep_k (KD 128) over the raw rows: each q and k value convolved here (cc_dnconv4_at), not read from cv */
__global__ static void __launch_bounds__(128) cc_dnprep_conv_k(const float *__restrict__ xin, const float *__restrict__ ring,
        const float *__restrict__ ab, const float *__restrict__ prm, float *__restrict__ qk, float *__restrict__ bd, int nvb,
        CcDnRec p, CcDnConv cp) {
    COLI_PDL_WAIT();
    constexpr int KD = 128;
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31;
    if ((int)blockIdx.x < nvb) {
        const int g = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (g >= p.S * 2 * p.KH) return;
        const int s = g / (2 * p.KH), rem = g - s * 2 * p.KH, isk = rem / p.KH, kh = rem - isk * p.KH;
        const int c0 = isk * p.Ktot + kh * KD;
        float xv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) xv[j] = cc_dnconv4_at(xin, ring, prm, c0 + lane + 32 * j, s, cp);
        /* cc_dnprep_k's sum from 0 in the same order: its first square rounded, each next fused onto it (left to the
         * compiler, 0 + x0 x0 + x1 x1 fuses x0 x0 onto x1 x1 instead) */
        float a = __fmul_rn(xv[0], xv[0]);
        #pragma unroll
        for (int j = 1; j < 4; j++) a = __fmaf_rn(xv[j], xv[j], a);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
        const float sc = 1.f / sqrtf(a + 1e-6f) * (isk ? 1.f : p.qscale);
        float *o = qk + (size_t)g * KD;
        #pragma unroll
        for (int j = 0; j < 4; j++) o[lane + 32 * j] = xv[j] * sc;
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
/* A prompt chunk's rows on gfx11's waves (wave32), the recurrence with four lanes a column: a block 32 of a value head's
 * columns (VD / 32 blocks a head), lane g of a column holding its state rows 32 g .. 32 g + 31 in registers, so a row
 * needs no barrier: the four k . s and q . s partials meet by shuffles, added in the order 0 + 1 + 2 + 3. q and k
 * (cc_dnprep_k's, normalised), v, beta and decay staged in shared memory four rows at a time, the next four read into
 * registers while these run. cc_dnrec_rows_k's arithmetic (s *= decay, delta = (v - k . s) beta, s += k delta,
 * o = q . s), the dots summed in four parts; the gated norm after it (cc_dnnorm_k). KD 128. Grid VH * (VD / 32),
 * 128 threads. */
/* a value of lane i of each four (DPP quad_perm broadcast: register to register, no LDS) */
template <int I_>
__device__ static inline float cc_quad_bcast(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), I_ * 0x55, 0xF, 0xF, false));
}
/* DPP: a column's four lanes adjacent (lane & 3 its part), their partials met by DPP broadcasts in the order 0 + 1 + 2 + 3
 * (the same sums as the shuffles' from lanes 8 apart; a 10675-token prompt on a Radeon 8060S 4.53 -> 4.48 s;
 * COLI_CUDA_DNREC_DPP=0 those) */
/* CONV: v convolved here from the raw rows cv (cc_dnconv4_at's expression, the three rows before in registers) */
template <bool SNAP, bool DPP, bool CONV = false>
__global__ static void __launch_bounds__(128) cc_dnrec_quad_k(const float *__restrict__ cv, const float *__restrict__ qk,
        const float *__restrict__ bd, float *__restrict__ st, float *__restrict__ y, float *__restrict__ snap, CcDnRec p,
        const float *__restrict__ ring, const float *__restrict__ cw, CcDnConv cp) {
    COLI_PDL_WAIT();
    constexpr int KD = 128, HT = 4, QRS = 36, QPF = HT * 2 * KD / 4 / 128;
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][32];
    const int nvb = p.VD / 32, h = blockIdx.x / nvb, cb = blockIdx.x % nvb;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = DPP ? lane & 3 : lane >> 3, cl = wave * 8 + (DPP ? lane >> 2 : lane & 7), col = cb * 32 + cl;
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    const int T = p.S;
    float sr[32];
    const size_t sb = (size_t)p.st_off + (size_t)h * KD * p.VD + col;
    #pragma unroll
    for (int r = 0; r < 32; r++) sr[r] = st[sb + (size_t)(g * 32 + r) * p.VD];
    float4 pf[QPF];
    float pv[HT], pgb = 0.f;
    const int vch = 2 * p.Ktot + h * p.VD + col;
    float ra0 = 0.f, ra1 = 0.f, ra2 = 0.f, cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
    if (CONV && g == 0) {
        const long long rb = (long long)cp.ring_off + (long long)vch * 3;
        ra0 = ring[rb]; ra1 = ring[rb + 1]; ra2 = ring[rb + 2];
        cw0 = cw[cp.w_off + vch * 4]; cw1 = cw[cp.w_off + vch * 4 + 1]; cw2 = cw[cp.w_off + vch * 4 + 2]; cw3 = cw[cp.w_off + vch * 4 + 3];
    }
    auto fetch = [&](int c) {
        const int t0 = c * HT;
        #pragma unroll
        for (int u = 0; u < QPF; u++) {
            const int i = tid + u * 128;
            const int tt = i / (2 * KD / 4), rem = i % (2 * KD / 4), part = rem / (KD / 4), r4 = rem % (KD / 4);
            const int t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4 *>(qk + ((size_t)(t * 2 + part) * p.KH + kh) * KD + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
            #pragma unroll
            for (int tt = 0; tt < HT; tt++) {
                const int t = t0 + tt;
                if (CONV) {
                    if (t < T) {
                        const float x = cv[p.cv_off + (size_t)t * p.cv_row + vch];
                        const float acc = cc_dnconv4_sum(cw0, cw1, cw2, cw3, ra0, ra1, ra2, x);
                        pv[tt] = acc / (1.f + expf(-acc));
                        ra0 = ra1; ra1 = ra2; ra2 = x;
                    } else pv[tt] = 0.f;
                } else pv[tt] = t < T ? cv[p.cv_off + (size_t)t * p.cv_row + vch] : 0.f;
            }
        }
        if (tid < 2 * HT) {
            const int t = t0 + (tid % HT);
            pgb = t < T ? bd[((size_t)t * p.VH + h) * 2 + (tid < HT ? 1 : 0)] : 0.f;   /* decay | beta */
        }
    };
    const int src0 = lane & 7, nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int c = 0; c < nch; c++) {
        const int b = c & 1;
        if (g == 0) {
            #pragma unroll
            for (int tt = 0; tt < HT; tt++) sv[b][tt][cl] = pv[tt];
        }
        #pragma unroll
        for (int u = 0; u < QPF; u++) {
            const int i = tid + u * 128;
            const int tt = i / (2 * KD / 4), rem = i % (2 * KD / 4), part = rem / (KD / 4), r4 = rem % (KD / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4 *>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int t0 = c * HT, nt = T - t0 < HT ? T - t0 : HT;
        for (int tt = 0; tt < nt; tt++) {
            float kk[32], qq[32];
            {
                const float4 *k4 = reinterpret_cast<const float4 *>(&sqk[b][tt][1][g * QRS]);
                const float4 *q4 = reinterpret_cast<const float4 *>(&sqk[b][tt][0][g * QRS]);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float4 a = k4[j], e = q4[j];
                    kk[4 * j] = a.x; kk[4 * j + 1] = a.y; kk[4 * j + 2] = a.z; kk[4 * j + 3] = a.w;
                    qq[4 * j] = e.x; qq[4 * j + 1] = e.y; qq[4 * j + 2] = e.z; qq[4 * j + 3] = e.w;
                }
            }
            const float decay = sgb[b][0][tt];
            float kv = 0.f;
            #pragma unroll
            for (int r = 0; r < 32; r++) { sr[r] *= decay; kv += kk[r] * sr[r]; }
            const float kvs = DPP ? ((cc_quad_bcast<0>(kv) + cc_quad_bcast<1>(kv)) + cc_quad_bcast<2>(kv)) + cc_quad_bcast<3>(kv)
                                  : ((__shfl(kv, src0, 32) + __shfl(kv, src0 + 8, 32)) + __shfl(kv, src0 + 16, 32)) + __shfl(kv, src0 + 24, 32);
            const float delta = (sv[b][tt][cl] - kvs) * sgb[b][1][tt];
            float o = 0.f;
            #pragma unroll
            for (int r = 0; r < 32; r++) sr[r] += kk[r] * delta;
            #pragma unroll
            for (int r = 0; r < 32; r++) o += qq[r] * sr[r];
            const float os = DPP ? ((cc_quad_bcast<0>(o) + cc_quad_bcast<1>(o)) + cc_quad_bcast<2>(o)) + cc_quad_bcast<3>(o)
                                 : ((__shfl(o, src0, 32) + __shfl(o, src0 + 8, 32)) + __shfl(o, src0 + 16, 32)) + __shfl(o, src0 + 24, 32);
            if (g == 0) y[p.y_off + (size_t)(t0 + tt) * p.y_row + h * p.VD + col] = os;
            if (SNAP && t0 + tt == p.snap_row) {
                #pragma unroll
                for (int r = 0; r < 32; r++) snap[(size_t)p.snap_off + (size_t)h * KD * p.VD + (size_t)(g * 32 + r) * p.VD + col] = sr[r];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 32; r++) st[sb + (size_t)(g * 32 + r) * p.VD] = sr[r];
}
/* A prompt chunk's rows a value head a block (8 waves): lane 4 j + g holds two state columns' rows 32 g .. 32 g + 31, so
 * each q and k value read from shared memory serves two columns; the output from the decayed state before its update
 * (o = (decay s) . q + (k . q) delta: one pass of dots, not two, the same value with other roundings). Four rows a window
 * in shared memory, three windows of loads ahead in registers (waves 0-3 a row's q and k each, 4-7 its v, convolved here
 * from the raw rows, and z); the gated norm of a window's rows (cc_dnnorm_k's arithmetic) by half the waves after it,
 * its f16 copy too where yh. KD = VD = 128. Radeon 8060S, a 1686-token prompt 0.800 -> 0.775 s, 8190 tokens 3.01 -> 2.85 s
 * (with the norm, 65.8 -> 43.1 ms of kernels). COLI_CUDA_DNREC_GDN=0: off (other last bits) */
__global__ static void __launch_bounds__(256) cc_dnrec_gdn_k(const float *__restrict__ cv, const float *__restrict__ qk,
        const float *__restrict__ bd, float *__restrict__ st, float *__restrict__ y, const float *__restrict__ ring,
        const float *__restrict__ prm, CcDnRec p, CcDnConv cp, const float *__restrict__ zin, __half *__restrict__ yh, int ldh) {
    COLI_PDL_WAIT();
    constexpr int KD = 128, VD = 128, W = 4, NR = 2, KV = 8;
    __shared__ float4 s_qk[2][2][W][32];
    __shared__ float4 s_v[2][W][32];
    __shared__ float s_misc[2][W][3];   /* k . q, decay, beta */
    __shared__ float s_o[2][W][VD];
    __shared__ float4 s_z[3][W][32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int seg = lane & 3, rg = lane >> 2, vec0 = seg * KV;
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    const int T = p.S, last = T - 1, nw = (T + W - 1) / W;
    auto colof = [&](int rr) { return wave * 16 + rr * 8 + rg; };
    const size_t sb = (size_t)p.st_off + (size_t)h * KD * VD;
    float4 sr[NR][KV];
    #pragma unroll
    for (int rr = 0; rr < NR; rr++)
        #pragma unroll
        for (int i = 0; i < KV; i++) {
            const float *b = st + sb + (size_t)(4 * (vec0 + i)) * VD + colof(rr);
            sr[rr][i] = make_float4(b[0], b[VD], b[2 * VD], b[3 * VD]);
        }
    const bool qkw = wave < W;
    const int lt = wave % W;
    const int vch = 2 * p.Ktot + h * VD + 4 * lane;
    float4 cw0 = make_float4(0.f, 0.f, 0.f, 0.f), cw1 = cw0, cw2 = cw0, cw3 = cw0;
    if (!qkw) {
        const float *w = prm + cp.w_off + (size_t)vch * 4;
        cw0 = make_float4(w[0], w[4], w[8], w[12]); cw1 = make_float4(w[1], w[5], w[9], w[13]);
        cw2 = make_float4(w[2], w[6], w[10], w[14]); cw3 = make_float4(w[3], w[7], w[11], w[15]);
    }
    struct Win { float4 a, b, c, d, e; float gate; };
    auto rawv = [&](int r) -> float4 {
        if (r >= 0) return *reinterpret_cast<const float4 *>(cv + p.cv_off + (size_t)r * p.cv_row + vch);
        const float *g = ring + cp.ring_off + (size_t)vch * 3 + 3 + r;
        return make_float4(g[0], g[3], g[6], g[9]);
    };
    auto load = [&](int w, Win &x) {
        const int t = min(w * W + lt, last);
        if (qkw) {
            x.a = *reinterpret_cast<const float4 *>(qk + ((size_t)(t * 2) * p.KH + kh) * KD + 4 * lane);
            x.b = *reinterpret_cast<const float4 *>(qk + ((size_t)(t * 2 + 1) * p.KH + kh) * KD + 4 * lane);
        } else {
            x.a = rawv(t); x.b = rawv(t - 1); x.c = rawv(t - 2); x.d = rawv(t - 3);
            x.e = *reinterpret_cast<const float4 *>(zin + p.z_off + (size_t)t * p.z_row + h * VD + 4 * lane);
            x.gate = lane < 2 ? bd[2 * ((size_t)t * p.VH + h) + (lane == 0 ? 1 : 0)] : 0.f;
        }
    };
    const int slot = (lane % KV) * 4 + lane / KV;   /* float4 `lane` of a row at [i][seg] */
    auto commit = [&](const Win &x, int l, int zs) {
        if (qkw) {
            s_qk[l][0][lt][slot] = x.a; s_qk[l][1][lt][slot] = x.b;
            float kq = x.a.x * x.b.x + x.a.y * x.b.y + x.a.z * x.b.z + x.a.w * x.b.w;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) kq += cc_shfl_xor(kq, m);
            if (lane == 0) s_misc[l][lt][0] = kq;
        } else {
            auto cnv = [&](float w0, float w1, float w2, float w3, float v0, float v1, float v2, float xx) {
                const float acc = cc_dnconv4_sum(w0, w1, w2, w3, v0, v1, v2, xx);
                return acc / (1.f + expf(-acc));
            };
            s_v[l][lt][lane] = make_float4(cnv(cw0.x, cw1.x, cw2.x, cw3.x, x.d.x, x.c.x, x.b.x, x.a.x),
                                           cnv(cw0.y, cw1.y, cw2.y, cw3.y, x.d.y, x.c.y, x.b.y, x.a.y),
                                           cnv(cw0.z, cw1.z, cw2.z, cw3.z, x.d.z, x.c.z, x.b.z, x.a.z),
                                           cnv(cw0.w, cw1.w, cw2.w, cw3.w, x.d.w, x.c.w, x.b.w, x.a.w));
            s_z[zs][lt][lane] = x.e;
            if (lane < 2) s_misc[l][lt][lane == 0 ? 1 : 2] = x.gate;
        }
    };
    auto bar = [] {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
    };
    float nwt[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) nwt[r] = prm[p.prm_off + 2 * p.VH + r * 32 + lane];
    auto epilogue = [&](int w, int zs) {
        const int t = w * W + lt;
        if (t >= T) return;
        const float *zr = reinterpret_cast<const float *>(s_z[zs][lt]);
        float v[4], oo = 0.f;
        #pragma unroll
        for (int r = 0; r < 4; r++) { v[r] = s_o[w & 1][lt][r * 32 + lane]; oo += v[r] * v[r]; }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
        const float rr = 1.f / sqrtf(oo / (float)VD + p.eps);
        float *yr = y + p.y_off + (size_t)t * p.y_row + h * VD;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int c = r * 32 + lane;
            const float zv = zr[c], gt = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
            const float o = v[r] * rr * nwt[r] * gt;
            yr[c] = o;
            if (yh) yh[(size_t)t * ldh + h * VD + c] = cc_h16(o);
        }
    };
    auto qsum = [](float x) { return ((cc_quad_bcast<0>(x) + cc_quad_bcast<1>(x)) + cc_quad_bcast<2>(x)) + cc_quad_bcast<3>(x); };
    Win r0, r1, r2;
    load(0, r0); load(1, r1); load(2, r2);
    commit(r0, 0, 0);
    bar();
    auto window = [&](int w, int k, Win &cur, const Win &next) {
        if (w >= nw) return;
        const int l = w & 1;
        load(w + 3, cur);
        const int te = min(W, T - w * W);
        for (int tl = 0; tl < te; tl++) {
            const float4 *q4 = s_qk[l][0][tl], *k4 = s_qk[l][1][tl];
            const float decay = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, s_misc[l][tl][1])));
            float u[NR], pq[NR];
            float4 kc[KV];
            #pragma unroll
            for (int i = 0; i < KV; i++) {
                const float4 qv = q4[i * 4 + seg];
                kc[i] = k4[i * 4 + seg];
                #pragma unroll
                for (int rr = 0; rr < NR; rr++) {
                    float4 &e = sr[rr][i];
                    e.x *= decay; e.y *= decay; e.z *= decay; e.w *= decay;
                    if (i == 0) { u[rr] = e.x * kc[i].x; pq[rr] = e.x * qv.x; }
                    else { u[rr] = __fmaf_rn(e.x, kc[i].x, u[rr]); pq[rr] = __fmaf_rn(e.x, qv.x, pq[rr]); }
                    u[rr] = __fmaf_rn(e.y, kc[i].y, u[rr]); pq[rr] = __fmaf_rn(e.y, qv.y, pq[rr]);
                    u[rr] = __fmaf_rn(e.z, kc[i].z, u[rr]); pq[rr] = __fmaf_rn(e.z, qv.z, pq[rr]);
                    u[rr] = __fmaf_rn(e.w, kc[i].w, u[rr]); pq[rr] = __fmaf_rn(e.w, qv.w, pq[rr]);
                }
            }
            const float kq = s_misc[l][tl][0], beta = s_misc[l][tl][2];
            const float *vv = reinterpret_cast<const float *>(s_v[l][tl]);
            #pragma unroll
            for (int rr = 0; rr < NR; rr++) {
                const float us = qsum(u[rr]), ps = qsum(pq[rr]);
                const int col = colof(rr);
                const float delta = (vv[col] - us) * beta;
                s_o[l][tl][col] = __fmaf_rn(kq, delta, ps);
                #pragma unroll
                for (int i = 0; i < KV; i++) {
                    sr[rr][i].x = __fmaf_rn(delta, kc[i].x, sr[rr][i].x); sr[rr][i].y = __fmaf_rn(delta, kc[i].y, sr[rr][i].y);
                    sr[rr][i].z = __fmaf_rn(delta, kc[i].z, sr[rr][i].z); sr[rr][i].w = __fmaf_rn(delta, kc[i].w, sr[rr][i].w);
                }
            }
        }
        if (w + 1 < nw) commit(next, l ^ 1, (k + 1) % 3);
        bar();
        if (wave / W == l) epilogue(w, k);
    };
    for (int w = 0; w < nw; w += 3) {
        window(w, 0, r0, r1);
        window(w + 1, 1, r1, r2);
        window(w + 2, 2, r2, r0);
    }
    #pragma unroll
    for (int rr = 0; rr < NR; rr++)
        #pragma unroll
        for (int i = 0; i < KV; i++) {
            float *b = st + sb + (size_t)(4 * (vec0 + i)) * VD + colof(rr);
            b[0] = sr[rr][i].x; b[VD] = sr[rr][i].y; b[2 * VD] = sr[rr][i].z; b[3 * VD] = sr[rr][i].w;
        }
}
#endif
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
                if (c0 + 4 * c4 + 3 < p.VD) z = make_float4(src[0], src[1], src[2], src[3]);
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
            float kv[C], o[C];
            #pragma unroll
            for (int c = 0; c < C; c++) kv[c] = 0.f;
            #pragma unroll
            for (int i = 0; i < KQ; i++) {
                const float kk = ks[P * i + qt];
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
                const float kk = ks[P * i + qt], qq = qs[P * i + qt];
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
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))   /* CUDA only, as the split recurrence's dispatch */
/* The recurrence a key head at a time: a block takes CC_KH_CB columns of the VPK value heads that share a key head, a
 * thread one column of each over its row group's KD / CC_KH_RG rows. cc_dnrec_split_k's time goes to shared memory and
 * shuffles, not to arithmetic: here a q or k value read once feeds VPK heads, a token's k row goes into registers once
 * for both its uses, the two cross-row-group sums have arrays of their own (2 __syncthreads a token, no shuffles), and
 * the rows' q, k, v, beta and decay come CC_KH_TB tokens at a time, copied by cp.async while the block before computes.
 * KH x VD / CC_KH_CB blocks (64 for 16 key heads of 128 columns), run only where every one of them is resident at once:
 * each walks the whole chunk, so a second wave would double the time (cc_dnrec_kh_ok). Per head and column the arithmetic
 * of cc_dnrec_split_k (the state decayed, k's dot, the delta, q's dot), its sums in another order.
 * COLI_CUDA_DNREC_KH=0: cc_dnrec_split_k. */
#define CC_KH_CB 32
#define CC_KH_RG 4
#define CC_KH_TB 8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CC_KH_ASYNC 1
#else
#define CC_KH_ASYNC 0
#endif
__device__ __forceinline__ void cc_kh_cp16(float *smem, const float *gmem) {
#if CC_KH_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4 *>(smem) = *reinterpret_cast<const float4 *>(gmem);
#endif
}
__device__ __forceinline__ void cc_kh_cp4(float *smem, const float *gmem) {
#if CC_KH_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void cc_kh_commit() {
#if CC_KH_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cc_kh_wait_prev() {   /* every group but the newest landed */
#if CC_KH_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
template <int VPK>
__global__ static void __launch_bounds__(CC_KH_CB * CC_KH_RG) cc_dnrec_kh_k(const float *__restrict__ cv, const float *__restrict__ qk,
        const float *__restrict__ bd, float *__restrict__ st, float *__restrict__ y, float *__restrict__ snap, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int KD = 128, CB = CC_KH_CB, RG = CC_KH_RG, RPG = KD / RG, TB = CC_KH_TB, NT = CB * RG;
    __shared__ __align__(16) float sq[2][TB][KD];
    __shared__ __align__(16) float sk[2][TB][KD];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sbt[2][TB][VPK], sdc[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int ncb = p.VD / CB, kh = blockIdx.x / ncb, cb = blockIdx.x % ncb;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    int hd[VPK];   /* the value heads of key head kh: tiled (flags 4, a GGUF's: h % KH) or in runs of VPK */
    #pragma unroll
    for (int j = 0; j < VPK; j++) hd[j] = (p.flags & 4) ? kh + j * p.KH : kh * VPK + j;
    float s[VPK][RPG];
    #pragma unroll
    for (int j = 0; j < VPK; j++)
        #pragma unroll
        for (int r = 0; r < RPG; r++) s[j][r] = st[p.st_off + (size_t)hd[j] * KD * p.VD + (size_t)(rg * RPG + r) * p.VD + col];
    const int nblk = (p.S + TB - 1) / TB;
    auto stage = [&](int k) {   /* tokens [k TB, k TB + TB) into buffer k & 1 */
        const int bb = k & 1, t0 = k * TB;
        for (int q = tid; q < TB * 2 * (KD / 4); q += NT) {
            const int i = q / (KD / 2), w = q % (KD / 2), isk = w / (KD / 4), jj = (w % (KD / 4)) * 4;
            if (t0 + i < p.S) cc_kh_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], qk + (((size_t)(t0 + i) * 2 + isk) * p.KH + kh) * KD + jj);
        }
        for (int q = tid; q < TB * VPK * (CB / 4); q += NT) {
            const int i = q / (VPK * (CB / 4)), w = q % (VPK * (CB / 4)), j = w / (CB / 4), jj = (w % (CB / 4)) * 4;
            if (t0 + i < p.S)
                cc_kh_cp16(&sv[bb][i][j][jj], cv + p.cv_off + (size_t)(t0 + i) * p.cv_row + 2 * p.Ktot + (size_t)hd[j] * p.VD + cb * CB + jj);
        }
        for (int q = tid; q < 2 * TB * VPK; q += NT) {
            const int isd = q / (TB * VPK), w = q % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < p.S) cc_kh_cp4(isd ? &sdc[bb][i][j] : &sbt[bb][i][j], bd + 2 * ((size_t)(t0 + i) * p.VH + hd[j]) + isd);
        }
    };
    if (nblk > 0) stage(0);
    cc_kh_commit();
    for (int k = 0; k < nblk; k++) {
        /* buffer (k + 1) & 1 was read by block k - 1, whose last token's second __syncthreads every thread passed */
        if (k + 1 < nblk) stage(k + 1);
        cc_kh_commit();
        cc_kh_wait_prev();
        __syncthreads();
        const int bb = k & 1, n = min(TB, p.S - k * TB);
        for (int i = 0; i < n; i++) {
            const int t = k * TB + i;
            float kc[RPG], dc[VPK], kv[VPK], o[VPK];
            #pragma unroll
            for (int r = 0; r < RPG; r++) kc[r] = sk[bb][i][rg * RPG + r];
            #pragma unroll
            for (int j = 0; j < VPK; j++) { dc[j] = sdc[bb][i][j]; kv[j] = 0.f; o[j] = 0.f; }
            #pragma unroll
            for (int r = 0; r < RPG; r++)
                #pragma unroll
                for (int j = 0; j < VPK; j++) { s[j][r] *= dc[j]; kv[j] = fmaf(kc[r], s[j][r], kv[j]); }
            #pragma unroll
            for (int j = 0; j < VPK; j++) rkv[j][rg][c] = kv[j];
            __syncthreads();
            float dl[VPK];
            #pragma unroll
            for (int j = 0; j < VPK; j++)   /* the column's delta */
                dl[j] = (sv[bb][i][j][c] - ((rkv[j][0][c] + rkv[j][1][c]) + (rkv[j][2][c] + rkv[j][3][c]))) * sbt[bb][i][j];
            #pragma unroll
            for (int r = 0; r < RPG; r++) {
                const float qr = sq[bb][i][rg * RPG + r];
                #pragma unroll
                for (int j = 0; j < VPK; j++) { s[j][r] = fmaf(kc[r], dl[j], s[j][r]); o[j] = fmaf(qr, s[j][r], o[j]); }
            }
            #pragma unroll
            for (int j = 0; j < VPK; j++) ro[j][rg][c] = o[j];
            if (t == p.snap_row)
                #pragma unroll
                for (int j = 0; j < VPK; j++)
                    #pragma unroll
                    for (int r = 0; r < RPG; r++) snap[p.snap_off + (size_t)hd[j] * KD * p.VD + (size_t)(rg * RPG + r) * p.VD + col] = s[j][r];
            __syncthreads();
            for (int j = rg; j < VPK; j += RG)   /* row group j writes head j's output */
                y[p.y_off + (size_t)t * p.y_row + (size_t)hd[j] * p.VD + col] = (ro[j][0][c] + ro[j][1][c]) + (ro[j][2][c] + ro[j][3][c]);
        }
    }
    if (tid == 0) COLI_PDL_TRIGGER();
    #pragma unroll
    for (int j = 0; j < VPK; j++)
        #pragma unroll
        for (int r = 0; r < RPG; r++) st[p.st_off + (size_t)hd[j] * KD * p.VD + (size_t)(rg * RPG + r) * p.VD + col] = s[j][r];
}
/* cc_dnrec_kh_k for these heads on this device: Ampere or later (cp.async), every block resident at once */
template <int VPK>
static int cc_dnrec_kh_fits(int dev, int blocks) {
    static int known[64];   /* 0 not asked, 1 yes, 2 no */
    if (dev < 0 || dev >= 64) return 0;
    if (!known[dev]) {
        int major = 0, sms = 0, per = 0;
        const int yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, cc_dnrec_kh_k<VPK>, CC_KH_CB * CC_KH_RG, 0) == cudaSuccess &&
                        (long long)per * sms >= blocks;
        if (!yes) (void)cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}
/* The recurrence of a prompt chunk in chunks of 32 tokens on the tensor cores (the WY form): within a chunk
 * T = (I + A)^-1, A[t][i] = beta_t exp(g_t - g_i) k_t.k_i (i < t), the state's products and the update as
 * matrix products, every product split in f16 hi / lo images (three mma, small terms first) of operands scaled
 * by powers of two, so the sums stay within ~1e-6 of the f32 ones. cc_dntc_prep_k: a block per (chunk, value
 * head), the Gram products, T, P = exp(g_t - g_i) q_t.k_i, the token scalars, written as the scan stages
 * them; cc_dntc_scan_k: a block per (value head, column tile), the state slice in registers across every chunk
 * of a super-block of 2048 tokens, the next chunk's operands copied by cp.async during this one. The rows' q
 * and k come normalised from cc_dnprep_k (q times qscale). cc_dnrec_kh_k's per-token form took 1.64 s of an
 * 88k-token prompt of Qwen3.8 on an RTX PRO 4000; this one is ~0.7. COLI_CUDA_DNREC_TC=0: cc_dnrec_kh_k. */
#define CC_TC_CH 32
#define CC_TC_HS 128
#define CC_TC_GSB 2048
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CC_TC_SM80 1
#else
#define CC_TC_SM80 0
#endif
constexpr int CC_TC_GTP = CC_TC_CH + 1;          /* padded rows of the Gram arrays */
constexpr int CC_TC_KP = CC_TC_HS + 8;           /* f16 k / q rows: 272 B, a ldmatrix's 8 rows on 8 distinct 16-B lanes */
constexpr int CC_TC_VP = CC_TC_HS + 4;           /* f32 v rows */
constexpr int CC_TC_PP = CC_TC_CH + 8;           /* f16 T / P rows */
constexpr int CC_TC_CW = CC_TC_HS / 16;          /* warps a head: 16 value columns each */
/* the scan's shared memory: k / q hi / lo and the token scalars double-buffered, v, T and P once (staged for the
 * next chunk after this one's last read of them): 97,808 B, within the 101,376 B of a 99-KB card */
constexpr size_t cc_tc_scan_smem = 2 * (4 * CC_TC_CH * CC_TC_KP * 2 + CC_TC_CH * 16) + CC_TC_CH * CC_TC_VP * 4 + 4 * CC_TC_CH * CC_TC_PP * 2 + 16;
constexpr size_t cc_tc_prep_smem = (size_t)4 * CC_TC_CH * CC_TC_KP * 2 + 2 * CC_TC_CH * CC_TC_GTP * 4;
static_assert(cc_tc_scan_smem == 97808, "cc_dntc_scan_k: the shared-memory plan");
static_assert(4 * CC_TC_CH * CC_TC_GTP * 4 <= 4 * CC_TC_CH * CC_TC_KP * 2, "cc_dntc_prep_k: four value heads' A fit where the images were");
__device__ __forceinline__ void cc_tc_cp4(void *smem, const void *gmem) {
#if CC_TC_SM80
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *(float *)smem = *(const float *)gmem;
#endif
}
__device__ __forceinline__ void cc_tc_cp16(void *smem, const void *gmem) {
#if CC_TC_SM80
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4 *>(smem) = *reinterpret_cast<const float4 *>(gmem);
#endif
}
__device__ __forceinline__ void cc_tc_commit() {
#if CC_TC_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cc_tc_wait_all() {
#if CC_TC_SM80
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
/* the warp's largest of non-negative floats (their bits order as unsigned integers), under the full mask */
__device__ __forceinline__ float cc_tc_wmax(float v) {
#if CC_TC_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ float cc_tc_pow2(int e) { return __int_as_float((e + 127) << 23); }
/* the power of two that puts m = max |x| in [2^14, 2^15): f16 hi never overflows and the low part stays normal */
__device__ __forceinline__ int cc_tc_sexp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}
__device__ __forceinline__ void cc_tc_ldsm(uint32_t (&r)[4], const void *smem) {
#if CC_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void)smem; __trap();
#endif
}
__device__ __forceinline__ void cc_tc_ldsm_t(uint32_t (&r)[4], const void *smem) {
#if CC_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void)smem; __trap();
#endif
}
__device__ __forceinline__ void cc_tc_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if CC_TC_SM80
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}
/* a split product's three passes, small terms first: lo.hi, hi.lo, hi.hi */
__device__ __forceinline__ void cc_tc_mma3(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                           uint32_t bl0, uint32_t bl1) {
    cc_tc_mma(c, al, bh0, bh1);
    cc_tc_mma(c, ah, bl0, bl1);
    cc_tc_mma(c, ah, bh0, bh1);
}
/* x0, x1 -> packed f16 hi and lo = f16(x - hi) */
__device__ __forceinline__ void cc_tc_split(float x0, float x1, uint32_t &hi, uint32_t &lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}
__device__ __forceinline__ void cc_tc_split4(uint16_t *hi, uint16_t *lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    cc_tc_split(v.x * scale, v.y * scale, h0, l0);
    cc_tc_split(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2 *>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2 *>(lo) = make_uint2(l0, l1);
}
__device__ __forceinline__ float4 cc_tc_lds128(const float4 *p) {
    float4 v;
#if CC_TC_SM80
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"((unsigned)__cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}
/* X^T = S^T K^T and QS^T = S^T Q^T: A = the state x sA split per k16 step, B = the k and q images by ldmatrix */
__device__ __forceinline__ void cc_tc_prod_state(const float (&s)[16][4], float sA, const uint16_t *kh, const uint16_t *kl,
                                                 const uint16_t *qh, const uint16_t *ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * CC_TC_KP + 8 * ((lane >> 3) & 1);
    #pragma unroll
    for (int kk = 0; kk < CC_TC_HS / 16; ++kk) {
        uint32_t ah[4], al[4];
        cc_tc_split(s[2 * kk][0] * sA, s[2 * kk][1] * sA, ah[0], al[0]);
        cc_tc_split(s[2 * kk][2] * sA, s[2 * kk][3] * sA, ah[1], al[1]);
        cc_tc_split(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        cc_tc_split(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * CC_TC_KP + 16 * kk;
            uint32_t bh[4], bl[4];
            cc_tc_ldsm(bh, kh + o);
            cc_tc_ldsm(bl, kl + o);
            cc_tc_mma3(xt[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            cc_tc_ldsm(bh, qh + o);
            cc_tc_ldsm(bl, ql + o);
            cc_tc_mma3(qs[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
/* o^T += (sD D^T)(P^T images), and D^T += (sY Y^T)(T^T images): the tiles above the diagonal left out */
__device__ __forceinline__ void cc_tc_prod_dt(const float (&dt)[4][4], float sD, const uint16_t *ph, const uint16_t *pl, float (&ot)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * CC_TC_PP + 8 * ((lane >> 3) & 1);
    #pragma unroll
    for (int ks = 0; ks < CC_TC_CH / 16; ++ks) {
        uint32_t ah[4], al[4];
        cc_tc_split(dt[2 * ks][0] * sD, dt[2 * ks][1] * sD, ah[0], al[0]);
        cc_tc_split(dt[2 * ks][2] * sD, dt[2 * ks][3] * sD, ah[1], al[1]);
        cc_tc_split(dt[2 * ks + 1][0] * sD, dt[2 * ks + 1][1] * sD, ah[2], al[2]);
        cc_tc_split(dt[2 * ks + 1][2] * sD, dt[2 * ks + 1][3] * sD, ah[3], al[3]);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            if (ks == 1 && hf == 0) continue;
            const int o = off + 16 * hf * CC_TC_PP + 16 * ks;
            uint32_t bh[4], bl[4];
            cc_tc_ldsm(bh, ph + o);
            cc_tc_ldsm(bl, pl + o);
            cc_tc_mma3(ot[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(ot[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
/* S^T += Dd^T K: B = the k images read the other way by ldmatrix.trans */
__device__ __forceinline__ void cc_tc_update(float (&s)[16][4], const float (&dd)[4][4], const uint16_t *kh, const uint16_t *kl) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * ((lane >> 3) & 1) + (lane & 7)) * CC_TC_KP + 8 * (lane >> 4);
    #pragma unroll
    for (int ks = 0; ks < CC_TC_CH / 16; ++ks) {
        uint32_t ah[4], al[4];
        cc_tc_split(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
        cc_tc_split(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
        cc_tc_split(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        cc_tc_split(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
        #pragma unroll
        for (int hf = 0; hf < CC_TC_HS / 16; ++hf) {
            const int o = off + 16 * ks * CC_TC_KP + 16 * hf;
            uint32_t bh[4], bl[4];
            cc_tc_ldsm_t(bh, kh + o);
            cc_tc_ldsm_t(bl, kl + o);
            cc_tc_mma3(s[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(s[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
/* the key head of value head vh, and whether vh is its first (that block writes the key head's k / q images) */
__device__ __forceinline__ int cc_tc_khead(const CcDnRec &p, int vh, bool *first) {
    if (p.flags & 4) { *first = vh < p.KH; return vh % p.KH; }
    const int vpk = p.VH / p.KH;
    *first = vh % vpk == 0;
    return vh / vpk;
}
__global__ static void __launch_bounds__(256) cc_dntc_prep_k(const float *__restrict__ qk, const float *__restrict__ ab,
        const float *__restrict__ prm, uint16_t *__restrict__ ti, float *__restrict__ te, float4 *__restrict__ sc,
        uint16_t *__restrict__ kq, uint16_t *__restrict__ pi, int t0, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int GCH = CC_TC_CH, GTS = CC_TC_HS, GTP = CC_TC_GTP, KP = CC_TC_KP;
    extern __shared__ __align__(16) float gsm[];
    uint16_t *im = reinterpret_cast<uint16_t *>(gsm);   /* [4][GCH][KP]  k hi, k lo, q hi, q lo (x 2^8) */
    float *skk = gsm + 4 * GCH * KP / 2;                /* [GCH][GTP]  k_t.k_i */
    float *sqk = skk + GCH * GTP;                       /* [GCH][GTP]  q_t.k_i */
    float *sa = gsm;                                    /* A, over the images once they are read */
    const int vh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nk = p.KH, nv = p.VH;
    bool first;
    const int qh = cc_tc_khead(p, vh, &first);
    const int tb = t0 + ch * GCH, n = min(GCH, p.S - tb), i = lane;
    const bool pv = warp < 2 && i < n;
    float b = 0.0f, gam = 0.0f;
    if (pv) {
        const float alog = prm[p.prm_off + vh], dtb = prm[p.prm_off + nv + vh];
        gam = ((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(ab[p.a_off + (size_t)(tb + i) * p.a_row + vh] + dtb);
        b = 1.0f / (1.0f + expf(-ab[p.b_off + (size_t)(tb + i) * p.b_row + vh]));
    }
    {
        constexpr int NP = GCH * GTS / 4 / 256;
        float4 kv[NP], qv[NP];
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int pp = tid + 256 * m, t = pp / (GTS / 4), r = (pp % (GTS / 4)) * 4;
            const float *row = qk + ((size_t)(tb + t) * 2) * nk * GTS + (size_t)qh * GTS + r;
            kv[m] = t < n ? *reinterpret_cast<const float4 *>(row + (size_t)nk * GTS) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4 *>(row) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint16_t *img = kq + ((size_t)ch * nk + qh) * 4 * GCH * GTS;
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int pp = tid + 256 * m, t = pp / (GTS / 4), r = (pp % (GTS / 4)) * 4, o = t * KP + r;
            cc_tc_split4(im + o, im + GCH * KP + o, kv[m], 256.0f);
            cc_tc_split4(im + 2 * GCH * KP + o, im + 3 * GCH * KP + o, qv[m], 256.0f);
            if (first) {
                cc_tc_split4(img + t * GTS + r, img + GCH * GTS + t * GTS + r, kv[m], 256.0f);
                cc_tc_split4(img + 2 * GCH * GTS + t * GTS + r, img + 3 * GCH * GTS + t * GTS + r, qv[m], 256.0f);
            }
        }
    }
    __syncthreads();
    {   /* the Gram products on the tensor cores: warp w takes product w >> 2 (k.k, q.k), a 16 x 16 tile; x 2^16 */
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t *ah_ = im + 2 * pr * GCH * KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * KP + 8 * (lane >> 4);
        const uint16_t *bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            cc_tc_ldsm(ah, ah_ + 16 * kk);
            cc_tc_ldsm(al, ah_ + GCH * KP + 16 * kk);
            cc_tc_ldsm(bh, bh_ + 16 * kk);
            cc_tc_ldsm(bl, bh_ + GCH * KP + 16 * kk);
            cc_tc_mma3(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float *g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), ii = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + ii] = ii <= t ? c[j][q] * cc_tc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2) return;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {   /* the chunk's running sum of the log decays */
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= 1) {   /* P x 2^8 as f16 hi / lo, and the token scalars */
        uint16_t *Ph = pi + ((size_t)ch * nv + vh) * 2 * GCH * GCH, *Pl = Ph + GCH * GCH;
        #pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float pv2 = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(pv2);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(pv2 - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((size_t)ch * nv + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float *a = sa;
    #pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    /* T = (I + A)^-1 by forward substitution, lane i its column in registers */
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
    #pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
    #pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = cc_tc_sexp(cc_tc_wmax(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = cc_tc_pow2(et);
    uint16_t *Th = ti + ((size_t)ch * nv + vh) * 2 * GCH * GCH, *Tl = Th + GCH * GCH;
    #pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(size_t)ch * nv + vh] = cc_tc_pow2(-et);
}
/* cc_dntc_prep_k a block per (chunk, key head): its value heads' VPK share the k and q images and the Gram products
 * (cc_dntc_prep_k makes them once a value head), warps j and VPK + j value head j's A, T and P; the same bits */
/* RAW: q and k straight from the convolution's rows (cv), each row's l2 norm here as cc_dnprep_k takes it (the same
 * sums in the same order: lane l the squares of elements l, l + 32, l + 64, l + 96, then the shuffles), the same bits */
__device__ __forceinline__ void cc_tc_l2(float4 &v, float scale) {
    const int lane = threadIdx.x & 31;
    float a = 0.f;
    #pragma unroll
    for (int mm = 0; mm < 4; mm++) {   /* element lane + 32 mm: lane (lane >> 2) + 8 mm's float4, its (lane & 3)th */
        const int src = (lane >> 2) + 8 * mm;
        const float e0 = __shfl_sync(0xffffffffu, v.x, src), e1 = __shfl_sync(0xffffffffu, v.y, src),
                    e2 = __shfl_sync(0xffffffffu, v.z, src), e3 = __shfl_sync(0xffffffffu, v.w, src);
        const int cmp = lane & 3;
        const float x = cmp == 0 ? e0 : cmp == 1 ? e1 : cmp == 2 ? e2 : e3;
        a += x * x;
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
    const float sc = 1.f / sqrtf(a + 1e-6f) * scale;
    v.x = v.x * sc; v.y = v.y * sc; v.z = v.z * sc; v.w = v.w * sc;
}
template <int VPK, bool RAW>
__global__ static void __launch_bounds__(256) cc_dntc_prepk_k(const float *__restrict__ qk, const float *__restrict__ ab,
        const float *__restrict__ prm, uint16_t *__restrict__ ti, float *__restrict__ te, float4 *__restrict__ sc,
        uint16_t *__restrict__ kq, uint16_t *__restrict__ pi, int t0, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int GCH = CC_TC_CH, GTS = CC_TC_HS, GTP = CC_TC_GTP, KP = CC_TC_KP;
    extern __shared__ __align__(16) float gsm[];
    uint16_t *im = reinterpret_cast<uint16_t *>(gsm);   /* [4][GCH][KP]  k hi, k lo, q hi, q lo (x 2^8) */
    float *skk = gsm + 4 * GCH * KP / 2;                /* [GCH][GTP]  k_t.k_i */
    float *sqk = skk + GCH * GTP;                       /* [GCH][GTP]  q_t.k_i */
    float *sa = gsm;                                    /* A, over the images once they are read */
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nk = p.KH, nv = p.VH;
    const int j = warp % VPK, vh = (p.flags & 4) ? qh + j * nk : qh * VPK + j;   /* warps j and VPK + j: value head j */
    const int tb = t0 + ch * GCH, n = min(GCH, p.S - tb), i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    float b = 0.0f, gam = 0.0f;
    if (pv) {
        const float alog = prm[p.prm_off + vh], dtb = prm[p.prm_off + nv + vh];
        gam = ((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(ab[p.a_off + (size_t)(tb + i) * p.a_row + vh] + dtb);
        b = 1.0f / (1.0f + expf(-ab[p.b_off + (size_t)(tb + i) * p.b_row + vh]));
    }
    {
        constexpr int NP = GCH * GTS / 4 / 256;
        float4 kv[NP], qv[NP];
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int pp = tid + 256 * m, t = pp / (GTS / 4), r = (pp % (GTS / 4)) * 4;
            const float *row = RAW ? qk + p.cv_off + (size_t)(tb + t) * p.cv_row + (size_t)qh * GTS + r
                                   : qk + ((size_t)(tb + t) * 2) * nk * GTS + (size_t)qh * GTS + r;
            const size_t ko = RAW ? (size_t)p.Ktot : (size_t)nk * GTS;
            kv[m] = t < n ? *reinterpret_cast<const float4 *>(row + ko) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4 *>(row) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (RAW) {   /* a warp a row (GTS / 4 lanes of float4s) */
            #pragma unroll
            for (int m = 0; m < NP; ++m) { cc_tc_l2(kv[m], 1.f); cc_tc_l2(qv[m], p.qscale); }
        }
        uint16_t *img = kq + ((size_t)ch * nk + qh) * 4 * GCH * GTS;
        #pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int pp = tid + 256 * m, t = pp / (GTS / 4), r = (pp % (GTS / 4)) * 4, o = t * KP + r;
            cc_tc_split4(im + o, im + GCH * KP + o, kv[m], 256.0f);
            cc_tc_split4(im + 2 * GCH * KP + o, im + 3 * GCH * KP + o, qv[m], 256.0f);
            cc_tc_split4(img + t * GTS + r, img + GCH * GTS + t * GTS + r, kv[m], 256.0f);
            cc_tc_split4(img + 2 * GCH * GTS + t * GTS + r, img + 3 * GCH * GTS + t * GTS + r, qv[m], 256.0f);
        }
    }
    __syncthreads();
    {   /* the Gram products on the tensor cores: warp w takes product w >> 2 (k.k, q.k), a 16 x 16 tile; x 2^16 */
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t *ah_ = im + 2 * pr * GCH * KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * KP + 8 * (lane >> 4);
        const uint16_t *bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            cc_tc_ldsm(ah, ah_ + 16 * kk);
            cc_tc_ldsm(al, ah_ + GCH * KP + 16 * kk);
            cc_tc_ldsm(bh, bh_ + 16 * kk);
            cc_tc_ldsm(bl, bh_ + GCH * KP + 16 * kk);
            cc_tc_mma3(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            cc_tc_mma3(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float *g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), ii = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + ii] = ii <= t ? c[j][q] * cc_tc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {   /* the chunk's running sum of the log decays */
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {   /* P x 2^8 as f16 hi / lo, and the token scalars */
        uint16_t *Ph = pi + ((size_t)ch * nv + vh) * 2 * GCH * GCH, *Pl = Ph + GCH * GCH;
        #pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float pv2 = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(pv2);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(pv2 - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((size_t)ch * nv + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float *a = sa + j * GCH * GTP;
    #pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    /* T = (I + A)^-1 by forward substitution, lane i its column in registers */
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
    #pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
    #pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = cc_tc_sexp(cc_tc_wmax(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = cc_tc_pow2(et);
    uint16_t *Th = ti + ((size_t)ch * nv + vh) * 2 * GCH * GCH, *Tl = Th + GCH * GCH;
    #pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(size_t)ch * nv + vh] = cc_tc_pow2(-et);
}
/* a block per (value head, column tile of 128 / NTL), GTC_CW / NTL warps of 16 columns, the state slice in registers */
template <int NTL>
__global__ static void __launch_bounds__(CC_TC_CW * 32, 1) cc_dntc_scan_k(float *__restrict__ st, const float *__restrict__ cv,
        const uint16_t *__restrict__ tig_, const float *__restrict__ teg, const float4 *__restrict__ scg, const uint16_t *__restrict__ kqg,
        const uint16_t *__restrict__ pig, float *__restrict__ y, int t0, int nch, CcDnRec p) {
    COLI_PDL_WAIT();
    constexpr int GCH = CC_TC_CH, GTS = CC_TC_HS, KP = CC_TC_KP, VP = CC_TC_VP, PP = CC_TC_PP, NT = (CC_TC_CW / NTL) * 32;
    extern __shared__ __align__(16) unsigned char cc_tc_sm[];
    uint16_t *kh = reinterpret_cast<uint16_t *>(cc_tc_sm);              /* [2][GCH][KP]  k x 2^8 hi */
    uint16_t *kl = kh + 2 * GCH * KP;
    uint16_t *qh = kl + 2 * GCH * KP;
    uint16_t *ql = qh + 2 * GCH * KP;
    float *sv = reinterpret_cast<float *>(ql + 2 * GCH * KP);           /* [GCH][VP]  v */
    uint16_t *th = reinterpret_cast<uint16_t *>(sv + GCH * VP);         /* [GCH][PP]  T x 2^et hi / lo */
    uint16_t *tl = th + GCH * PP;
    uint16_t *ph = tl + GCH * PP;                                       /* [GCH][PP]  P x 2^8 hi / lo */
    uint16_t *pl = ph + GCH * PP;
    float4 *sc = reinterpret_cast<float4 *>(pl + GCH * PP);             /* [2][GCH]  beta, exp(g), exp(gL - g), g */
    float *ste = reinterpret_cast<float *>(sc + 2 * GCH);               /* [2]  2^-et */
    const int nk = p.KH, nv = p.VH, vh = blockIdx.x / NTL, cb = (blockIdx.x % NTL) * (GTS / NTL);
    bool first;
    const int qhd = cc_tc_khead(p, vh, &first);
    (void)first;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const float *vrow = cv + p.cv_off + 2 * (size_t)p.Ktot + (size_t)vh * GTS + cb;
    auto stage = [&](int ch, int b, int parts) {
        const int c_t0 = t0 + ch * GCH, n = min(GCH, p.S - c_t0);
        if (parts & 1) {
            const uint16_t *img = kqg + ((size_t)ch * nk + qhd) * 4 * GCH * GTS;
            #pragma unroll
            for (int m = 0; m < 4 * GCH * GTS / 8 / NT; ++m) {
                const int pc = tid + NT * m, imx = pc / (GCH * GTS / 8), t = (pc % (GCH * GTS / 8)) / (GTS / 8), r = (pc % (GTS / 8)) * 8;
                uint16_t *dst = (imx == 0 ? kh : imx == 1 ? kl : imx == 2 ? qh : ql) + (b * GCH + t) * KP + r;
                cc_tc_cp16(dst, img + (imx * GCH + t) * GTS + r);
            }
            if (tid < GCH) cc_tc_cp16(sc + b * GCH + tid, scg + ((size_t)ch * nv + vh) * GCH + tid);
            if (tid == 0) cc_tc_cp4(ste + b, teg + (size_t)ch * nv + vh);
        }
        if (parts & 2) {
            #pragma unroll
            for (int m = 0; m < GCH * (GTS / NTL) / 4 / NT; ++m) {
                const int pp = tid + NT * m, t = pp / (GTS / NTL / 4), r = (pp % (GTS / NTL / 4)) * 4;
                float *dst = sv + t * VP + r;
                if (t < n) cc_tc_cp16(dst, vrow + (size_t)(c_t0 + t) * p.cv_row + r);
                else *reinterpret_cast<float4 *>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, imx = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), ii = (pc % (GCH / 8)) * 8;
                const size_t src = ((((size_t)ch * nv + vh) * 2 + imx) * GCH + t) * GCH + ii;
                const int dst = t * PP + ii;
                cc_tc_cp16((imx ? tl : th) + dst, tig_ + src);
                cc_tc_cp16((imx ? pl : ph) + dst, pig + src);
            }
        }
        cc_tc_commit();
    };
    const int c0 = 16 * warp, ca = cb + c0;
    float *sbase = st + p.st_off + (size_t)vh * GTS * GTS;
    float s[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float *q = sbase + (size_t)(8 * j + 2 * tig) * GTS + ca + gid;
        s[j][0] = q[0]; s[j][1] = q[GTS]; s[j][2] = q[8]; s[j][3] = q[GTS + 8];
    }
    stage(0, 0, 3);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1, c_t0 = t0 + ch * GCH, n = min(GCH, p.S - c_t0);
        cc_tc_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);
        const uint16_t *bkh = kh + b * GCH * KP, *bkl = kl + b * GCH * KP, *bqh = qh + b * GCH * KP, *bql = ql + b * GCH * KP;
        const float4 *bsc = sc + b * GCH;
        /* (a) X^T = S^T K^T and QS^T = S^T Q^T, the state x 2^es */
        float m8[8] = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float mm = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = cc_tc_sexp(cc_tc_wmax(mm));
        float xt[4][4] = {}, qs[4][4] = {};
        cc_tc_prod_state(s, cc_tc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        /* (b) Y^T = beta_i (V^T - e'_i X^T) */
        const float eS = cc_tc_pow2(-(8 + es));
        float yt[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = cc_tc_lds128(bsc + 8 * nt + 2 * tig), s1 = cc_tc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float *v = sv + (8 * nt + 2 * tig) * VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[VP + 8]);
        }
        /* (c) D^T = Y^T T^T */
        float my4[4] = {};
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = cc_tc_sexp(cc_tc_wmax(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        cc_tc_prod_dt(yt, cc_tc_pow2(ey), th, tl, dt);
        const float sYT = cc_tc_pow2(-ey) * ste[b];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        /* (d) o^T = e_t QS^T + D^T P^T */
        float md4[4] = {};
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = cc_tc_sexp(cc_tc_wmax(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = cc_tc_pow2(ed), sO = cc_tc_pow2(ed + 8), sOi = cc_tc_pow2(-(ed + 8)), eO = cc_tc_pow2(ed - es);
        float ot[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = cc_tc_lds128(bsc + 8 * nt + 2 * tig).y * eO, e1 = cc_tc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1; ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        cc_tc_prod_dt(dt, sD, ph, pl, ot);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 8 * nt + 2 * tig + (q & 1);
                if (t < n) y[p.y_off + (size_t)(c_t0 + t) * p.y_row + (size_t)vh * GTS + ca + gid + 8 * (q >> 1)] = ot[nt][q] * sOi;
            }
        __syncthreads();   /* v, T and P of this chunk are dead: the next chunk's land during (e) */
        if (ch + 1 < nch) stage(ch + 1, 0, 2);
        /* (e) S^T = eL S^T + Dd^T K, Dd^T = exp(gL - g_i) D^T */
        const float sPre = cc_tc_lds128(bsc + GCH - 1).y * sO;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = cc_tc_lds128(bsc + 8 * nt + 2 * tig).z * sD, f1 = cc_tc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1; dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        cc_tc_update(s, dd, bkh, bkl);
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }
    if (tid == 0) COLI_PDL_TRIGGER();
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float *q = sbase + (size_t)(8 * j + 2 * tig) * GTS + ca + gid;
        q[0] = s[j][0]; q[GTS] = s[j][1]; q[8] = s[j][2]; q[GTS + 8] = s[j][3];
    }
}
/* the prep's scratch for a super-block (one a device, grown as needed and kept): T images, their scales, the token
 * scalars, the k / q images, the P images */
static size_t cc_dntc_bytes(int nk, int nv, int nb) {
    return (size_t)nb * nv * 2 * CC_TC_CH * CC_TC_CH * 2 + (size_t)nb * nv * 4 + (size_t)nb * nv * CC_TC_CH * 16 +
           (size_t)nb * nk * 4 * CC_TC_CH * CC_TC_HS * 2 + (size_t)nb * nv * 2 * CC_TC_CH * CC_TC_CH * 2 + 16;
}
/* 1 launched, 0 not taken here (the caller runs cc_dnrec_kh_k): needs the q / k arrays of cc_dnprep_k in qk */
/* raw: the rows' q and k from cv (no cc_dnprep_k before it), the preparation's norms; only a block per key head
 * (2 or 4 value heads a key head) takes it, else 0 and nothing launched */
static int cc_dntc_raw_on(void) {   /* COLI_CUDA_DNTC_RAW=0: cc_dnprep_k's arrays */
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DNTC_RAW"); on = !(e && *e == '0'); }
    return on;
}
static int cc_dntc_perk_on(void) {   /* COLI_CUDA_DNTC_PREPK=0: a prep block a value head */
    static int perk = -1;
    if (perk < 0) { const char *e = getenv("COLI_CUDA_DNTC_PREPK"); perk = !(e && *e == '0'); }
    return perk;
}
static int cc_dntc_run(CcCtx *c, const float *cv, const float *ab, const float *prm, const float *qk, float *st, float *y,
                       const CcDnRec *p, int KD, int raw = 0) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DNREC_TC"); on = !(e && *e == '0'); }
    if (!on || KD != CC_TC_HS || p->VD != CC_TC_HS || p->KH <= 0 || p->VH % p->KH || p->snap_row >= 0 || p->snap_n > 0 ||
        p->S < 2 * CC_TC_CH || (p->y_row % 4) || (p->y_off % 4) || (p->st_off % 4)) return 0;
    if (raw && (!cc_dntc_perk_on() || (p->VH / p->KH != 2 && p->VH / p->KH != 4) || (p->cv_off % 4) || (p->cv_row % 4) || (p->Ktot % 4))) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    static int known[16];   /* 0 not asked, else 1 + the column tiles a head */
    if (!known[dev]) {
        int major = 0, sms = 0, smem = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        int ntl = 1;   /* the most of 1, 2, 4, 8 tiles a head that keep the heads' blocks within one wave */
        while (ntl < 8 && p->VH * ntl * 2 <= sms) ntl *= 2;
        int ok = major >= 8 && (size_t)smem >= cc_tc_scan_smem;
        if (ok) {
            ok = cudaFuncSetAttribute(cc_dntc_scan_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_scan_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_scan_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_scan_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_scan_k<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_scan_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_scan_k<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_scan_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_prep_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_prep_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_prepk_k<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_prep_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_prepk_k<4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_prep_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_prepk_k<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_prep_smem) == cudaSuccess &&
                 cudaFuncSetAttribute(cc_dntc_prepk_k<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cc_tc_prep_smem) == cudaSuccess;
            if (!ok) (void)cudaGetLastError();
        }
        known[dev] = ok ? 1 + ntl : -1;
    }
    if (known[dev] < 0) return 0;
    const int ntl = known[dev] - 1;
    static unsigned char *bufs[16];
    static size_t sizes[16];
    const int nb = (p->S < CC_TC_GSB ? p->S + CC_TC_CH - 1 : CC_TC_GSB) / CC_TC_CH;
    const size_t need = cc_dntc_bytes(p->KH, p->VH, nb);
    if (!bufs[dev] || sizes[dev] < need) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(c->stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
        /* what this chunk's rows need (the chain's reserve counts it for its rows, cc_dntc_bytes): a larger call
         * grows it, the stream's kernels that read the old one done first */
        unsigned char *np = nullptr;
        if (bufs[dev]) {
            if (cudaStreamSynchronize(c->stream) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
            (void)cudaFree(bufs[dev]); bufs[dev] = nullptr; sizes[dev] = 0;
        }
        if (cudaMalloc((void **)&np, need) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
        sizes[dev] = need;
        bufs[dev] = np;
    }
    const int nv = p->VH, nk = p->KH;
    for (int t0 = 0; t0 < p->S; t0 += CC_TC_GSB) {
        const int nch = ((p->S - t0 < CC_TC_GSB ? p->S - t0 : CC_TC_GSB) + CC_TC_CH - 1) / CC_TC_CH;
        unsigned char *q = bufs[dev];
        const size_t tiB = (size_t)nch * nv * 2 * CC_TC_CH * CC_TC_CH * 2, teB = (size_t)nch * nv * 4, scB = (size_t)nch * nv * CC_TC_CH * 16,
                     kqB = (size_t)nch * nk * 4 * CC_TC_CH * CC_TC_HS * 2;
        uint16_t *ti = reinterpret_cast<uint16_t *>(q);
        float *te = reinterpret_cast<float *>(q + tiB);
        float4 *sc = reinterpret_cast<float4 *>(q + ((tiB + teB + 15) & ~(size_t)15));
        uint16_t *kq = reinterpret_cast<uint16_t *>(q + ((tiB + teB + 15) & ~(size_t)15) + scB);
        uint16_t *pi = reinterpret_cast<uint16_t *>(q + ((tiB + teB + 15) & ~(size_t)15) + scB + kqB);
        const int vpk = nv / nk, perk = cc_dntc_perk_on();
        const float *qs = raw ? cv : qk;
        #define CC_TC_PREPK(V_, R_) coli_launch(cc_dntc_prepk_k<V_, R_>, dim3((unsigned)nch, (unsigned)nk), dim3(256), cc_tc_prep_smem, c->stream, \
                                                qs, ab, prm, ti, te, sc, kq, pi, t0, *p)
        if (perk && vpk == 2) { if (raw) CC_TC_PREPK(2, true); else CC_TC_PREPK(2, false); }
        else if (perk && vpk == 4) { if (raw) CC_TC_PREPK(4, true); else CC_TC_PREPK(4, false); }
        #undef CC_TC_PREPK
        else coli_launch(cc_dntc_prep_k, dim3((unsigned)nch, (unsigned)nv), dim3(256), cc_tc_prep_smem, c->stream, qk, ab, prm, ti, te, sc, kq, pi, t0, *p);
        #define CC_TC_SCAN(N_) coli_launch(cc_dntc_scan_k<N_>, dim3((unsigned)(nv * N_)), dim3((CC_TC_CW / N_) * 32), cc_tc_scan_smem, c->stream, \
                                           st, cv, (const uint16_t *)ti, (const float *)te, (const float4 *)sc, (const uint16_t *)kq, (const uint16_t *)pi, y, t0, nch, *p)
        if (ntl == 8) CC_TC_SCAN(8);
        else if (ntl == 4) CC_TC_SCAN(4);
        else if (ntl == 2) CC_TC_SCAN(2);
        else CC_TC_SCAN(1);
        #undef CC_TC_SCAN
    }
    return 1;
}
/* the value heads a key head has where cc_dnrec_kh_k takes the call, else 0 */
static int cc_dnrec_kh_vpk(const CcDnRec *p, int KD) {
    static int off = -1;
    if (off < 0) { const char *e = getenv("COLI_CUDA_DNREC_KH"); off = e && *e == '0'; }
    if (off || KD != 128 || p->KH <= 0 || p->VH % p->KH || p->VD % CC_KH_CB || p->snap_n > 0) return 0;
    const int vpk = p->VH / p->KH, blocks = p->KH * (p->VD / CC_KH_CB);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    switch (vpk) {
    case 1: return cc_dnrec_kh_fits<1>(dev, blocks) ? 1 : 0;
    case 2: return cc_dnrec_kh_fits<2>(dev, blocks) ? 2 : 0;
    case 3: return cc_dnrec_kh_fits<3>(dev, blocks) ? 3 : 0;
    case 4: return cc_dnrec_kh_fits<4>(dev, blocks) ? 4 : 0;
    default: return 0;
    }
}
#endif
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
/* sm_70 decode and verify rows (S < CC_DNREC_ROWS, or a verify's copies) in one launch: cc_dnrec_k keeps a
 * thread's column of the state, KD floats, in local memory on sm_70 (2808 bytes of stack, 103 microseconds a call, 30
 * layers a token). Here the state is in registers, cc_dnrec_split_k<KD, 16, 8, 4>'s layout (8 threads share
 * 4 columns, thread qt of a group the rows 8 i + qt) and its arithmetic, cc_dnprep_k's norms, beta and decay
 * and cc_dnnorm_k's gated RMSNorm in the same kernel: a row here is the prompt path's row, bit for bit. One
 * block of 256 a value head: 32 groups of 4 columns. SN: the rows' own copies, as cc_dnrec_k. */
template <int KD, bool SN>
__global__ static void __launch_bounds__(256) cc_dnrec_dec_k(const float *__restrict__ cv, const float *__restrict__ ab,
        const float *__restrict__ z, float *__restrict__ st, const float *__restrict__ prm, float *__restrict__ y,
        float *__restrict__ snap, CcDnRec p, CcSnapAt sa) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int P = 8, C = 4, KQ = KD / P;
    __shared__ __align__(16) float qs[KD];
    __shared__ __align__(16) float ks[KD];
    __shared__ float os[2][128];
    __shared__ float bsh, dsh;
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int grp = t / P, qt = t % P, v0 = grp * C;
    const bool own = v0 < p.VD;   /* VD % 4 == 0: a group is all in or all out */
    const int kh = (p.flags & 4) ? h % p.KH : h / (p.VH / p.KH);
    const int sb = p.st_off + h * KD * p.VD, nb = p.snap_off + h * KD * p.VD;
    float col[C][KQ];
    /* the state next: in flight while the first row's q and k are normalised */
    #pragma unroll
    for (int i = 0; i < KQ; i++) {
        float4 f = own ? *reinterpret_cast<const float4 *>(st + sb + (P * i + qt) * p.VD + v0) : make_float4(0.f, 0.f, 0.f, 0.f);
        col[0][i] = f.x; col[1][i] = f.y; col[2][i] = f.z; col[3][i] = f.w;
    }
    float nw[4], zr[4];   /* warp 0's norm weights, and the row's z: read before the row, off the norm's path */
    #pragma unroll
    for (int j = 0; j < 4; j++) nw[j] = warp == 0 && lane + 32 * j < p.VD ? prm[p.prm_off + 2 * p.VH + lane + 32 * j] : 0.f;
    for (int s = 0; s < p.S; s++) {
        const int b = s & 1;
        if (warp == 0)
            #pragma unroll
            for (int j = 0; j < 4; j++) zr[j] = lane + 32 * j < p.VD ? z[p.z_off + s * p.z_row + h * p.VD + lane + 32 * j] : 0.f;
        float4 vf = own ? *reinterpret_cast<const float4 *>(cv + p.cv_off + s * p.cv_row + 2 * p.Ktot + h * p.VD + v0)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
        if (warp < 2) {   /* warp 0 q, warp 1 k: cc_dnprep_k's sums */
            const int isk = warp;
            const int cb = p.cv_off + s * p.cv_row + isk * p.Ktot + kh * KD;
            float a = 0.f;
            for (int k = lane; k < KD; k += 32) { float x = cv[cb + k]; a += x * x; }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) a += cc_shfl_xor(a, m);
            const float sc = 1.f / sqrtf(a + 1e-6f) * (isk ? 1.f : p.qscale);
            float *dst = isk ? ks : qs;
            for (int k = lane; k < KD; k += 32) dst[k] = cv[cb + k] * sc;
        } else if (t == 64) {
            const float alog = prm[p.prm_off + h], dtb = prm[p.prm_off + p.VH + h];
            const float bv = ab[p.b_off + s * p.b_row + h], av = ab[p.a_off + s * p.a_row + h];
            bsh = 1.f / (1.f + expf(-bv));
            dsh = expf(((p.flags & 2) ? alog : -expf(alog)) * cc_softplus(av + dtb));
        }
        __syncthreads();
        const float decay = dsh, beta = bsh;
        const float vin[C] = {vf.x, vf.y, vf.z, vf.w};
        float kv[C], o[C];
        #pragma unroll
        for (int c = 0; c < C; c++) kv[c] = 0.f;
        #pragma unroll
        for (int i = 0; i < KQ; i++) {
            const float kk = ks[P * i + qt];
            #pragma unroll
            for (int c = 0; c < C; c++) { col[c][i] *= decay; kv[c] += kk * col[c][i]; }
        }
        #pragma unroll
        for (int c = 0; c < C; c++) {
            #pragma unroll
            for (int m = 1; m < P; m <<= 1) kv[c] += cc_shfl_xor(kv[c], m);
            kv[c] = (vin[c] - kv[c]) * beta;   /* the column's delta */
            o[c] = 0.f;
        }
        #pragma unroll
        for (int i = 0; i < KQ; i++) {
            const float kk = ks[P * i + qt], qq = qs[P * i + qt];
            #pragma unroll
            for (int c = 0; c < C; c++) { col[c][i] += kk * kv[c]; o[c] += qq * col[c][i]; }
        }
        #pragma unroll
        for (int c = 0; c < C; c++) {
            #pragma unroll
            for (int m = 1; m < P; m <<= 1) o[c] += cc_shfl_xor(o[c], m);
            if (qt == 0 && own) os[b][v0 + c] = o[c];
        }
        if (own && s == p.snap_row) {
            #pragma unroll
            for (int i = 0; i < KQ; i++)
                *reinterpret_cast<float4 *>(snap + nb + (P * i + qt) * p.VD + v0) = make_float4(col[0][i], col[1][i], col[2][i], col[3][i]);
        }
        if (SN && own && s < p.snap_n) {   /* a verify's row s: its own copy (the table's address s) */
            float *dst = sa.row(snap, p.snap_off, s) + h * KD * p.VD;
            if (((uintptr_t)dst & 15) == 0) {
                #pragma unroll
                for (int i = 0; i < KQ; i++)
                    *reinterpret_cast<float4 *>(dst + (P * i + qt) * p.VD + v0) = make_float4(col[0][i], col[1][i], col[2][i], col[3][i]);
            } else {
                #pragma unroll
                for (int i = 0; i < KQ; i++)
                    #pragma unroll
                    for (int c = 0; c < C; c++) dst[(P * i + qt) * p.VD + v0 + c] = col[c][i];
            }
        }
        __syncthreads();
        if (warp == 0) {   /* the row's gated RMSNorm, cc_dnnorm_k's sums; the other warps go on to the next row */
            float oo = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) { const int c = lane + 32 * j; if (c < p.VD) oo += os[b][c] * os[b][c]; }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) oo += cc_shfl_xor(oo, m);
            const float rr = 1.f / sqrtf(oo / (float)p.VD + p.eps);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c = lane + 32 * j;
                if (c >= p.VD) continue;
                const float zv = zr[j];
                const float gt = (p.flags & 1) ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv));
                y[p.y_off + s * p.y_row + h * p.VD + c] = os[b][c] * rr * nw[j] * gt;
            }
        }
    }
    if (t == 0) COLI_PDL_TRIGGER();
    if (own) {
        #pragma unroll
        for (int i = 0; i < KQ; i++)
            *reinterpret_cast<float4 *>(st + sb + (P * i + qt) * p.VD + v0) = make_float4(col[0][i], col[1][i], col[2][i], col[3][i]);
    }
#else
    __trap();   /* the host takes this kernel on sm 7.0 only */
#endif
}
#endif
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
/* 4 contiguous channels per thread (float4 loads/stores, BS rows/block) when CK == 4, order == 0, snap_row < 0 */
template <int BS = 32>
__global__ static void __launch_bounds__(128) cc_dnconv_f4_k(const float *__restrict__ xin, const float *__restrict__ w,
                                                             float *__restrict__ ring, float *__restrict__ o, CcDnConv p) {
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
        float ax = __fmaf_rn(w0.x, h0.x, 0.f); ax = fmaf(w1.x, h1.x, ax); ax = fmaf(w2.x, h2.x, ax); ax = fmaf(w3.x, cur.x, ax);
        float ay = __fmaf_rn(w0.y, h0.y, 0.f); ay = fmaf(w1.y, h1.y, ay); ay = fmaf(w2.y, h2.y, ay); ay = fmaf(w3.y, cur.y, ay);
        float az = __fmaf_rn(w0.z, h0.z, 0.f); az = fmaf(w1.z, h1.z, az); az = fmaf(w2.z, h2.z, az); az = fmaf(w3.z, cur.z, az);
        float aw = __fmaf_rn(w0.w, h0.w, 0.f); aw = fmaf(w1.w, h1.w, aw); aw = fmaf(w2.w, h2.w, aw); aw = fmaf(w3.w, cur.w, aw);
        *reinterpret_cast<float4 *>(&o[outb + (size_t)s * p.out_row]) = make_float4(
            ax / (1.f + expf(-ax)), ay / (1.f + expf(-ay)), az / (1.f + expf(-az)), aw / (1.f + expf(-aw)));
        h0 = h1; h1 = h2; h2 = cur;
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
/* yh: each value's f16 copy too (cc_h16, pfg_xh_k's rounding), row s at s ldh halves (coli_cuda_pfg_x_publish's) */
__global__ static void __launch_bounds__(128) cc_dnnorm_k(const float *__restrict__ z, const float *__restrict__ prm,
                                                           float *__restrict__ y, CcDnRec p, __half *__restrict__ yh = nullptr, int ldh = 0) {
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
        const float v = yr[c] * rr * prm[p.prm_off + 2 * p.VH + c] * gt;
        yr[c] = v;
        if (yh) yh[(size_t)s * ldh + h * p.VD + c] = cc_h16(v);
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
__global__ static void __launch_bounds__(128) cc_qsa_score_k(const float *__restrict__ src, const float *__restrict__ pk,
                                                             float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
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
/* cc_qsa_score_t's scores on the tensor cores, for an indexer of 4 heads of 128 dims: the scores of 16 rows by 32
 * blocks are one GEMM a head (K = 128), the positive part of each head's added after. 3xTF32: each operand split into
 * a TF32 high and low part, hi x hi + hi x lo + lo x hi, keeps FP32's accuracy; the sums in another order, so a score
 * can move in its last bits and a near tie select the other block. A warp a head, its 16 rows' queries in registers;
 * a block of 128 threads takes 16 rows by CC_QTC_IT x 32 blocks, the keys split once into shared memory a half of
 * their dims at a time. Ampere or later (mma.sync); COLI_CUDA_QSA_TC=0: cc_qsa_score_t. Grid: x = rows / 16,
 * y = the most blocks / (CC_QTC_IT x 32). */
#define CC_QTC_QT 16
#define CC_QTC_NB 32
#define CC_QTC_IT 8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#define CC_QTC_ON 1
#else
#define CC_QTC_ON 0
#endif
__device__ __forceinline__ unsigned cc_tf32(float x) {
#if CC_QTC_ON
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void cc_mma_tf32(float *c, const unsigned *a, const unsigned *b) {
#if CC_QTC_ON
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}
__global__ static void __launch_bounds__(128, 2) cc_qsa_score_tc(const float *__restrict__ src, const float *__restrict__ pk,
                                                                 float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
#if CC_QTC_ON
    constexpr int ID = 128, IQ = 4, BK = ID / 2;
    __shared__ __align__(16) union { uint2 k[CC_QTC_NB][BK]; float red[IQ][CC_QTC_QT][CC_QTC_NB + 1]; } U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int q0 = blockIdx.x * CC_QTC_QT, bfirst = blockIdx.y * CC_QTC_IT * CC_QTC_NB;
    int my = 0;   /* row q0 + lane's blocks to score (0: it takes them all, no scores) */
    if (lane < CC_QTC_QT && q0 + lane < p.S) {
        const int vis = p.pos_base + q0 + lane + 1, blocks = vis / p.R, take = min(blocks, p.budget / p.R);
        my = take < blocks ? blocks : 0;
    }
    int hi = my;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    hi = __shfl_sync(0xffffffffu, hi, 0);
    if (bfirst >= hi) return;   /* every thread alike: the block leaves whole */
    float qv[16][4];
    {
        const bool r0 = q0 + gid < p.S, r1 = q0 + gid + 8 < p.S;
        const float *qa = src + p.q_off + (size_t)(r0 ? q0 + gid : 0) * p.q_row + h * ID + tig;
        const float *qb = src + p.q_off + (size_t)(r1 ? q0 + gid + 8 : 0) * p.q_row + h * ID + tig;
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f; qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f; qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
    for (int it = 0; it < CC_QTC_IT; it++) {
        const int b0 = bfirst + it * CC_QTC_NB;
        if (b0 >= hi) break;
        float acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        #pragma unroll
        for (int kh = 0; kh < 2; kh++) {
            __syncthreads();
            for (int i = t; i < CC_QTC_NB * (BK / 4); i += 128) {
                const int r = i >> 4, cc = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi) v = reinterpret_cast<const float4 *>(pk + p.pk_off + (size_t)(b0 + r) * ID + kh * BK)[cc];
                const int cs = (cc ^ (r & 3)) * 4;
                const unsigned h0 = cc_tf32(v.x), h1 = cc_tf32(v.y), h2 = cc_tf32(v.z), h3 = cc_tf32(v.w);
                uint2 *d = &U.k[r][cs];
                d[0] = make_uint2(h0, cc_tf32(v.x - __uint_as_float(h0))); d[1] = make_uint2(h1, cc_tf32(v.y - __uint_as_float(h1)));
                d[2] = make_uint2(h2, cc_tf32(v.z - __uint_as_float(h2))); d[3] = make_uint2(h3, cc_tf32(v.w - __uint_as_float(h3)));
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                const int sg = kh * 8 + s;
                unsigned ah[4], al[4];
                #pragma unroll
                for (int u = 0; u < 4; u++) { ah[u] = cc_tf32(qv[sg][u]); al[u] = cc_tf32(qv[sg][u] - __uint_as_float(ah[u])); }
                const int swz = (gid & 3) << 2, c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint2 *kr = &U.k[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const unsigned bh[2] = {k0.x, k1.x}, bl[2] = {k0.y, k1.y};
                    cc_mma_tf32(acc[n], al, bh); cc_mma_tf32(acc[n], ah, bl); cc_mma_tf32(acc[n], ah, bh);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < 4; n++) {   /* each head's positive part */
            const int cc = n * 8 + 2 * tig;
            U.red[h][gid][cc] = fmaxf(acc[n][0], 0.f); U.red[h][gid][cc + 1] = fmaxf(acc[n][1], 0.f);
            U.red[h][gid + 8][cc] = fmaxf(acc[n][2], 0.f); U.red[h][gid + 8][cc + 1] = fmaxf(acc[n][3], 0.f);
        }
        __syncthreads();
        for (int e = t; e < CC_QTC_QT * CC_QTC_NB; e += 128) {
            const int r = e >> 5, cc = e & 31, nb = __shfl_sync(0xffffffffu, my, r), b = b0 + cc;
            if (q0 + r >= p.S || b >= nb) continue;
            sc[(size_t)(q0 + r) * 2 * p.nbmax + b] = ((U.red[0][r][cc] + U.red[1][r][cc]) + (U.red[2][r][cc] + U.red[3][r][cc])) / sqrtf((float)ID);
        }
    }
#endif
}
/* chain_qsa.comp: mode 0 one block of 128 per block key; mode 1 one block per query row (its scores
 * cc_qsa_score_k's) */
__global__ static void __launch_bounds__(128) cc_qsa_k(const float *__restrict__ src, const float *__restrict__ w,
        float *__restrict__ pk, const float *__restrict__ cs, float *__restrict__ sc, int *__restrict__ sel, CcQsa p) {
    COLI_PDL_WAIT();
    __shared__ float pool[256];
    __shared__ float red[128];
    int tid = threadIdx.x;
    if (p.mode == 0) {
        int b = p.b0 + blockIdx.x;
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
        int cb = p.cs_off + blockIdx.x * 2 * p.half_;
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
        return;
    }
    int s = blockIdx.x;
    int visible = p.pos_base + s + 1, blocks = visible / p.R;
    int take = min(blocks, p.budget / p.R);
    int lb = p.sel_out + s * p.sel_row;
    if (take >= blocks) {
        if (tid == 0) sel[lb] = -1;
        return;
    }
    int sb = s * 2 * p.nbmax;
    /* The blocks of rank < take (a higher score first, of equal ones the lower block), as the CPU
     * ranks them. Each block counted its rank against every other and one thread wrote the list:
     * O(blocks^2) on 128 threads, 298 us a call at 4400 positions (1100 blocks, Qwen3.8-Flash-Next
     * on an RTX PRO 4000), 7 ms of a 31 ms decode step over its 13 QSA layers, and four times
     * that a doubling of the context. Here the take-th score's key by a radix select over its
     * four bytes, then, in the blocks' order, every block above it and of those equal to it the
     * first by index, their positions written by prefix sums: the same list. */
    __shared__ unsigned hist[256];
    __shared__ unsigned s_pre;
    __shared__ int s_rem, s_eq, s_out, sbuf[128];
    unsigned pre = 0u, msk = 0u;
    int rem = take;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = tid; i < 256; i += 128) hist[i] = 0u;
        __syncthreads();
        for (int b = tid; b < blocks; b += 128) {
            const unsigned k = cc_qsa_key(sc[sb + b]);
            if ((k & msk) == pre) atomicAdd(&hist[(k >> sh) & 255u], 1u);
        }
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
/* cc_qsa_score_d for the rows of a decode step or a verify together (up to CC_QSA_ROWS_MAX, rows x heads up to
 * CC_QSA_RH_MAX), as the reference engine's decode scorer: a block stages 32 blocks of keys once and scores them for every
 * row, the (row, head) pairs over its warps, each (row, block, head) dot and
 * each block's sum in cc_qsa_score_d's order, so the same scores bit for bit. cc_qsa_score_d read a long context's keys
 * once a row: Qwen4-35B-A3B at 88k positions, 11 MB a layer a row; RTX PRO 4000 Blackwell, two rows 41 -> 36 us, three
 * 60 -> 46. Past 8192 blocks (32k positions in blocks of 4): below, the rows' grid was as fast or faster */
#define CC_QSA_ROWS_MAX 8
#define CC_QSA_RH_MAX 32   /* rows x heads */
__global__ static void __launch_bounds__(128) cc_qsa_score_dm(const float *__restrict__ src, const float *__restrict__ pk,
                                                              float *__restrict__ sc, CcQsa p) {
    COLI_PDL_WAIT();
    extern __shared__ float qsd[];   /* 32 blocks' keys (ID + 1 a row), then every row's IQ queries (ID each) */
    __shared__ float rh[CC_QSA_RH_MAX][32];
    const int b0 = blockIdx.x * 32, tid = threadIdx.x;
    const int vis_last = p.pos_base + p.S, blocks_last = vis_last / p.R;
    if (b0 >= blocks_last) return;
    const int ID = p.ID, kr = ID + 1;
    float *ks = qsd, *qv = qsd + 32 * kr;
    for (int e = tid; e < 32 * ID; e += 128) {
        const int r = e / ID, d = e - r * ID, b = b0 + r;
        ks[r * kr + d] = b < blocks_last ? pk[p.pk_off + (size_t)b * ID + d] : 0.f;
    }
    for (int s = 0; s < p.S; s++) {
        const int qb = p.q_off + s * p.q_row;
        for (int e = tid; e < p.IQ * ID; e += 128) qv[s * p.IQ * ID + e] = src[qb + e];
    }
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    for (int x = warp; x < p.S * p.IQ; x += 4) {   /* the (row, head) pairs over the warps */
        const int s = x / p.IQ, h = x - s * p.IQ;
        const int blocks = (p.pos_base + s + 1) / p.R, take = min(blocks, p.budget / p.R);
        if (take >= blocks || b0 >= blocks) continue;
        const float *q = qv + s * p.IQ * ID;
        float a = 0.f;
        for (int d = 0; d < ID; d++) a += q[h * ID + d] * ks[lane * kr + d];
        rh[x][lane] = a;
    }
    __syncthreads();
    for (int s = warp; s < p.S; s += 4) {
        const int blocks = (p.pos_base + s + 1) / p.R, take = min(blocks, p.budget / p.R);
        const int b = b0 + lane;
        if (take >= blocks || b >= blocks) continue;
        float score = 0.f;
        for (int h = 0; h < p.IQ; h++) { const float a = rh[s * p.IQ + h][lane]; if (a > 0.f) score += a; }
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
/* cc_qsa_sel_k's selection with each row's keys read once, as the reference engine's register top-k: 1024 threads hold up
 * to CC_QSR_PER consecutive blocks' keys in registers (rows of up to 1024 * CC_QSR_PER blocks), per-warp histograms, the
 * digit from a scan of the 256 bins from the top, then one scan of the threshold's ties and one of the picks: each
 * thread writes its own run of blocks. The same rule (radix threshold, ties to the lowest block, blocks ascending):
 * identical lists. cc_qsa_sel_k's 256 threads walked an 88k-token row's 22k blocks 256 at a time with two block
 * scans each to write them (COLI_CUDA_QSA_SEL_REG=0: cc_qsa_sel_k) */
#define CC_QSR_T 1024
#define CC_QSR_PER 33
__device__ static int cc_qsr_excl(int v, int *s_warp, int *total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = s_warp[lane];
        int z = w;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, z, o); if (lane >= o) z += y; }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    *total = s_warp[32];
    __syncthreads();
    return r;
}
/* the keys' loops skip the slots past a thread's blocks (continue, not break): every key[j] a constant index of the
 * unrolled loops, the array in registers, not scratch memory (the same selection): a 10675-token prompt on a Radeon
 * 8060S 4.27 -> 4.25 s */
template <int PER>
__global__ static void __launch_bounds__(CC_QSR_T) cc_qsa_sel_reg(const float *__restrict__ scg, int *__restrict__ sel, CcQsa p) {
    COLI_PDL_WAIT();
    __shared__ int hist[CC_QSR_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, s = blockIdx.x;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    const int lb = p.sel_out + s * p.sel_row;
    if (take >= blocks) {
        if (t == 0) sel[lb] = -1;
        return;
    }
    const float *sc = scg + (size_t)s * 2 * p.nbmax;
    const int per = (blocks + CC_QSR_T - 1) / CC_QSR_T;   /* <= PER (the caller checks) */
    const int b0 = t * per, b1 = b0 + per < blocks ? b0 + per : blocks;
    unsigned key[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = b0 + j < b1 ? cc_qsa_key(sc[b0 + j]) : 0u;
    unsigned prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const unsigned hi = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        #pragma unroll
        for (int j = 0; j < PER; ++j)
            if (b0 + j < b1 && (key[j] & hi) == (prefix & hi)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], 1);
        __syncthreads();
        if (t < 256) {   /* the warps' histograms into warp 0's */
            int a = 0;
            for (int w2 = 0; w2 < CC_QSR_T / 32; ++w2) a += hist[w2][t];
            hist[0][t] = a;
        }
        __syncthreads();
        /* the digit: the first bin from the top where the count above reaches take (bin 0 when none of 255..1 does) */
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < take && (above + inc >= take || t == 255)) { s_digit = 255 - t; s_above = before; }
        }
        __syncthreads();
        prefix |= (unsigned)s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const int eq_budget = take - above;
    int gt = 0, eq = 0;
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (b0 + j >= b1) continue;
        if (key[j] > prefix) gt++;
        else if (key[j] == prefix) eq++;
    }
    int tot;
    const int eq_before = cc_qsr_excl(eq, s_warp, &tot);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int wpos = cc_qsr_excl(gt + my_eq, s_warp, &tot);
    int eq_left = my_eq;
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = b0 + j;
        if (b >= b1) continue;
        if (key[j] > prefix || (key[j] == prefix && eq_left-- > 0)) {
            for (int r = 0; r < p.R; r++) sel[lb + 1 + wpos * p.R + r] = b * p.R + r;
            wpos++;
        }
    }
    const int n0 = take * p.R, t0 = blocks * p.R;
    for (int q = t0 + t; q < visible; q += CC_QSR_T) sel[lb + 1 + n0 + q - t0] = q;
    if (t == 0) sel[lb] = n0 + visible - t0;
}
static int cc_qsa_sel_reg_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_QSA_SEL_REG"); on = !(e && *e == '0'); }
    return on;
}
/* cc_qsa_sel_k's selection split over a cluster of CC_QCL_N blocks of 1024 threads (sm_90 and later), as the reference
 * engine's decode top-k: each block a run of the row's blocks' keys in its shared memory, the four radix passes' histograms
 * pushed to every block of the cluster through distributed shared memory, then the blocks' counts above and at the
 * threshold. cc_qsa_sel_k's one block of 256 read a long context's scores from global memory five times: Qwen4-35B-A3B
 * at 88k positions, two rows a step, 134 us a layer on an RTX PRO 4000 Blackwell. The same list, bit for bit */
#define CC_QCL_N 8
#define CC_QCL_T 1024
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define CC_QCL_ON 1
__device__ __forceinline__ static void cc_cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ static void cc_cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ static void cc_cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ static unsigned cc_cl_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
template <typename T> __device__ __forceinline__ static T *cc_cl_map(T *q, unsigned rank) {
    unsigned long long o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((unsigned long long)q), "r"(rank));
    return reinterpret_cast<T *>(o);
}
/* the exclusive prefix of a 64-bit value over CC_QCL_T threads, *tot the block's sum */
__device__ __forceinline__ static unsigned long long cc_cl_scan64(unsigned long long v, unsigned long long *sw, unsigned long long *tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) sw[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = sw[lane];
        unsigned long long z = w;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o); if (lane >= o) z += y; }
        sw[lane] = z - w;
        if (lane == 31) sw[32] = z;
    }
    __syncthreads();
    *tot = sw[32];
    return sw[warp] + x - v;
}
#else
#define CC_QCL_ON 0
#endif
/* grid (CC_QCL_N, rows), cluster (CC_QCL_N, 1, 1), CC_QCL_T threads, dynamic shared memory: per keys */
__global__ static void __launch_bounds__(CC_QCL_T) cc_qsa_sel_cl(const float *__restrict__ scg, int *__restrict__ sel, CcQsa p, int per) {
#if CC_QCL_ON
    extern __shared__ unsigned qkeys[];
    __shared__ __align__(16) int hin[2][CC_QCL_N][256];   /* the cluster's histograms, slot: the pushing block */
    __shared__ __align__(16) int hloc[2][256];
    __shared__ unsigned long long cnt[CC_QCL_N];          /* per block: its keys above the threshold (low 32 bits) and at it */
    __shared__ unsigned long long sw[33];
    __shared__ unsigned s_pre;
    __shared__ int s_rem;
    const int s = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int visible = p.pos_base + s + 1, blocks = visible / p.R, take = min(blocks, p.budget / p.R);
    const int lb = p.sel_out + s * p.sel_row;
    const unsigned rank = cc_cl_rank();
    if (take >= blocks) {   /* the whole cluster alike */
        if (rank == 0 && t == 0) sel[lb] = -1;
        return;
    }
    cc_cl_arrive_relaxed();   /* phase 0: this block runs */
    const int lo = min((int)rank * per, blocks), hi = min(lo + per, blocks), n = hi - lo;
    const float *sc = scg + (size_t)s * 2 * p.nbmax + lo;
    for (int i = t; i < n; i += CC_QCL_T) qkeys[i] = cc_qsa_key(sc[i]);
    for (int i = t; i < 2 * 256; i += CC_QCL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();
    unsigned pre = 0u;
    int rem = take;
    for (int pass = 0; pass < 4; pass++) {
        const int sh = 24 - 8 * pass;
        const unsigned msk = pass == 0 ? 0u : (0xffffffffu << (sh + 8));
        int *hl = hloc[pass & 1];
        for (int i0 = 0; i0 < n; i0 += CC_QCL_T) {   /* warp-aggregated: the scores share their top bits */
            const int i = i0 + t;
            int bin = -1;
            if (i < n) { const unsigned k = qkeys[i]; if ((k & msk) == pre) bin = (int)((k >> sh) & 255u); }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same));
        }
        __syncthreads();
        if (pass == 0) cc_cl_wait();   /* phase 0 done: every block's shared memory is there */
        for (int i = t; i < CC_QCL_N * 64; i += CC_QCL_T) {
            const int dst = i >> 6, c4 = i & 63;
            *cc_cl_map(reinterpret_cast<int4 *>(&hin[pass & 1][rank][0]) + c4, (unsigned)dst) = reinterpret_cast<const int4 *>(hl)[c4];
        }
        for (int i = t; i < 256; i += CC_QCL_T) hloc[(pass + 1) & 1][i] = 0;
        cc_cl_arrive();
        cc_cl_wait();
        if (warp == 0) {   /* lane L the digits 255 - 8L down to 248 - 8L: the one holding the rem-th key from the top */
            int tot[8], part = 0;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const int d = 255 - 8 * lane - k;
                int v = 0;
                #pragma unroll
                for (int r = 0; r < CC_QCL_N; r++) v += hin[pass & 1][r][d];
                tot[k] = v; part += v;
            }
            int incl = part;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
            const int excl = incl - part;
            const unsigned hit = __ballot_sync(0xffffffffu, excl < rem && incl >= rem);
            const int who = hit ? __ffs(hit) - 1 : 31;
            if (lane == who) {
                int acc = excl, k = 0;
                for (; k < 7; k++) { if (acc + tot[k] >= rem) break; acc += tot[k]; }
                s_pre = pre | ((unsigned)(255 - 8 * lane - k) << sh);
                s_rem = rem - acc;
            }
        }
        __syncthreads();
        pre = s_pre; rem = s_rem;
    }
    /* rem: the keys at the threshold taken, the lowest blocks first; each thread a run of the block's keys, of odd length */
    int seg = (n + CC_QCL_T - 1) / CC_QCL_T;
    if (seg > 0 && (seg & 1) == 0) seg++;
    const int s0 = min(t * seg, n), s1 = min(s0 + seg, n);
    unsigned gt = 0, eq = 0;
    for (int i = s0; i < s1; i++) { const unsigned k = qkeys[i]; gt += k > pre; eq += k == pre; }
    unsigned long long ctot;
    const unsigned long long before = cc_cl_scan64((unsigned long long)gt | ((unsigned long long)eq << 32), sw, &ctot);
    if (t < CC_QCL_N) *cc_cl_map(&cnt[rank], (unsigned)t) = ctot;
    cc_cl_arrive();
    cc_cl_wait();
    long long gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; r++) { gt_off += (long long)(cnt[r] & 0xffffffffu); eq_off += (long long)(cnt[r] >> 32); }
    long long eqc = eq_off + (long long)(before >> 32);
    long long o = gt_off + (long long)(before & 0xffffffffu) + (eqc < rem ? eqc : rem);
    for (int i = s0; i < s1; i++) {
        const unsigned k = qkeys[i];
        int tk = k > pre;
        if (k == pre) { tk = eqc < rem; eqc++; }
        if (tk) {
            const int b = lo + i;
            for (int r = 0; r < p.R; r++) sel[lb + 1 + (int)o * p.R + r] = b * p.R + r;
            o++;
        }
    }
    if (rank == 0) {
        const int n0 = take * p.R, t0 = blocks * p.R;
        for (int q = t0 + t; q < visible; q += CC_QCL_T) sel[lb + 1 + n0 + q - t0] = q;
        if (t == 0) sel[lb] = n0 + visible - t0;
    }
#else
    (void)scg; (void)sel; (void)p; (void)per;
#endif
}
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
/* the cluster kernel on this device for a row of mb blocks: 1 launched; 0 not (no sm_90 code or device, COLI_CUDA_QSA_CLUSTER=0,
 * or no room for a cluster of such blocks), cc_qsa_sel_k then */
static int cc_qsa_sel_cluster(cudaStream_t st, const float *sc, int *sel, const CcQsa &p, int mb) {
    static int env = -1;
    static signed char ok[16];
    static size_t opt[16];
    if (env < 0) { const char *e = getenv("COLI_CUDA_QSA_CLUSTER"); env = !(e && *e == '0'); }
    int dev = 0;
    if (!env || p.S > 65535 || mb < 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return 0; }
    if (!ok[dev]) {
        int major = 0;
        cudaFuncAttributes fa;
        ok[dev] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9 &&
                  cudaFuncGetAttributes(&fa, cc_qsa_sel_cl) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90 ? 1 : -1;
        (void)cudaGetLastError();
    }
    if (ok[dev] < 0) return 0;
    const int per = (mb + CC_QCL_N - 1) / CC_QCL_N;
    const size_t smem = (size_t)per * 4;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CC_QCL_N; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.blockDim = dim3(CC_QCL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (smem > opt[dev]) {   /* a larger row: opt in, and a cluster of such blocks resident */
        int clusters = 0;
        cfg.gridDim = dim3(CC_QCL_N, 1, 1);
        if (cudaFuncSetAttribute(cc_qsa_sel_cl, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, cc_qsa_sel_cl, &cfg) != cudaSuccess || clusters < 1) {
            (void)cudaGetLastError();
            return 0;
        }
        opt[dev] = smem;
    }
    cfg.gridDim = dim3(CC_QCL_N, (unsigned)p.S, 1);
    cfg.stream = st;
    if (cudaLaunchKernelEx(&cfg, cc_qsa_sel_cl, sc, sel, p, per) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return 1;
}
#endif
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
/* cc_ple_k's mode 1 with every row at once: a thread a (row, channel), each tap read where cc_ple_k's ring would have it (an
 * earlier row of normv, or before the call the ring's), summed in its order: the same bits. Then cc_ple_ring_k writes the
 * snapshot and the ring. One thread a channel walked the rows one by one: an 8190-token prompt of Qwen4-35B-A3B on a
 * Radeon 8060S, 29 ms in that launch. COLI_CUDA_PLE_PAR=0: cc_ple_k */
__global__ static void __launch_bounds__(256) cc_ple_conv_k(float *__restrict__ hyp, const float *__restrict__ gated,
        const float *__restrict__ normv, const float *__restrict__ conv, const float *__restrict__ ring, CcPle p) {
    COLI_PDL_WAIT();
    const int W = p.C * p.H;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)p.S * W) return;
    const int s = (int)(i / W), d = (int)(i - (long long)s * W), SL = (p.CK - 1) * p.NG, cw = p.conv_off + d * p.CK;
    const float nv = normv[s * W + d];
    float a = conv[cw + p.CK - 1] * nv;
    for (int t = 0; t < p.CK - 1; t++) {
        const int tau = s - SL + t * p.NG;   /* the tap's row; before the call's first, the ring's */
        a += conv[cw + t] * (tau >= 0 ? normv[tau * W + d] : ring[p.ring_off + d * SL + tau + SL]);
    }
    hyp[p.hyp_off + s * W + d] += gated[s * W + d] + a * cc_sig(a);
}
__global__ static void __launch_bounds__(256) cc_ple_ring_k(const float *__restrict__ normv, float *__restrict__ ring, CcPle p) {
    COLI_PDL_WAIT();
    const int W = p.C * p.H;
    const long long d = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= W) return;
    const int SL = (p.CK - 1) * p.NG;
    float old[32];
    for (int t = 0; t < 32; t++) old[t] = t < SL ? ring[p.ring_off + d * SL + t] : 0.f;
    if (p.snap_row >= 0 && p.snap_row < p.S)   /* the ring after row snap_row */
        for (int t = 0; t < SL; t++) {
            const int tau = p.snap_row + 1 - SL + t;
            ring[p.snap_off + d * SL + t] = tau >= 0 ? normv[tau * W + d] : old[tau + SL];
        }
    for (int t = 0; t < SL; t++) {
        const int tau = p.S - SL + t;
        ring[p.ring_off + d * SL + t] = tau >= 0 ? normv[tau * W + d] : old[tau + SL];
    }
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
                long long i = (long long)row * D + d;
                float v;
                if (pe.op == CC_EW_ADD) v = a[pe.a_off + i] + b[pe.b_off + i];
                else {
                    float t = (pe.flags & 1) ? b[pe.b_off + row * D + d] : 0.f;
                    if (pe.flags & 2) {
                        float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f;
                        t = t + g * c[pe.c_off + row * D + d];
                    }
                    v = (pe.flags & 8) ? t : a[pe.a_off + i] + t;
                }
                y[pe.y_off + i] = v;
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
                float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[p.w_off + d] : w[p.w_off + d]);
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
                    float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[p.w_off + d] : w[p.w_off + d]);
                    sg = fmaf(rv[k] * wv * r * p.post, w[p.w_off + D + d], sg);
                }
            }
            sg = cc_norm_reduce(red, sg, tid);
            if (!tid) e[pe.e_off + row * pe.e_row] = sg;
        }
        return;
    }
    for (int d = tid; d < D; d += 256) {
        long long i = (long long)row * D + d;
        float v;
        if (pe.op == CC_EW_ADD) v = a[pe.a_off + i] + b[pe.b_off + i];
        else {
            float t = (pe.flags & 1) ? b[pe.b_off + row * D + d] : 0.f;
            if (pe.flags & 2) {
                float g = (pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f;
                t = t + g * c[pe.c_off + row * D + d];
            }
            v = (pe.flags & 8) ? t : a[pe.a_off + i] + t;
        }
        y[pe.y_off + i] = v;
        acc += v * v;
    }
    float sum = cc_norm_reduce(red, acc, tid);
    float r = (p.flags & 4) ? 1.f / sqrtf(sum + p.eps) : 1.f / sqrtf(sum / (float)p.D + p.eps);
    for (int d = tid; d < D; d += 256) {
        float wv = (p.flags & 2) ? 1.f : ((p.flags & 1) ? 1.f + w[p.w_off + d] : w[p.w_off + d]);
        yn[yb + d] = y[xb + d] * wv * r * p.post;
    }
}

/* chain_route.comp: one block per row, its 8 warps the shader's subgroups (the row's max
 * and sum: each warp's, then theirs in warp order) */
__device__ __forceinline__ float cc_wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, cc_shfl_xor(v, o)); return v; }
__device__ __forceinline__ float cc_wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += cc_shfl_xor(v, o); return v; }
__device__ __forceinline__ int cc_wmin(int v) { for (int o = 16; o > 0; o >>= 1) v = min(v, cc_shfl_xor(v, o)); return v; }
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
                                                         int *__restrict__ ids, float *__restrict__ w, CcRoute p,
                                                         int *__restrict__ ids2, float *__restrict__ w2) {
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
        if (ids2) { ids2[p.i_off + s * p.i_row + tid] = b; w2[p.w_off + s * p.w_row + tid] = x * p.scale; }   /* cc_route_dup's */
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
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)   /* the flash attention's tensor cores (CUDA only) */
    if (cudaDeviceGetAttribute(&c->major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&c->minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        c->major = c->minor = 0; (void)cudaGetLastError();
    }
#else
    c->major = c->minor = 0;
#endif
    if (c == &g_cc[g_ncc]) g_ncc++;
    g_cur = (int)(c - g_cc);
    return 1;
}
static int cc_device_properties(CcCtx *c, cudaDeviceProp *prop) {
    if (!c || !c->up || c->lost) return 0;
    if (cudaGetDeviceProperties(prop, c->device) == cudaSuccess) return 1;
    (void)cudaGetLastError();
    return 0;
}
static int cc_device_named_(const char *name) {
    cudaDeviceProp prop;
    return name && cc_device_properties(cur(), &prop) && !strcmp(prop.name, name);
}
static int cc_probe_qwen36_profile_(void) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    CcCtx *c = cur();
    cudaDeviceProp prop;
    if (cc_device_properties(c, &prop))
        return q36_cuda_device_profile(c->major, c->minor, prop.name, prop.totalGlobalMem);
#endif
    return Q36_GPU_NONE;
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
            if (c->ps_ok) {
                if (!c->lost) cudaStreamSynchronize(c->ps);
                cudaStreamDestroy(c->ps);
                cudaEventDestroy(c->ps_ev[0]); cudaEventDestroy(c->ps_ev[1]);
                c->ps_ok = c->ps_open = c->ps_mark = 0;
            }
            if (c->ds_ok) {
                if (!c->lost) cudaStreamSynchronize(c->ds);
                cudaStreamDestroy(c->ds);
                if (!c->cs_ok && c->ev_down) { cudaEventDestroy(c->ev_down); cudaEventDestroy(c->ev_down_done); }
            }
            if (c->up_made) { for (int i = 0; i < CC_UP_MARKS; i++) cudaEventDestroy(c->up_ev[i]); cudaEventDestroy(c->up_after); }
            c->up_made = 0; c->up_seq = 0;
            if (c->adec) cudaFree(c->adec);
            if (c->dn_scr) cudaFree(c->dn_scr);
            if (c->pick_scr) cudaFree(c->pick_scr);
            if (c->rr_count) cudaFree(c->rr_count);
            cc_adec_reap(c);
        }
        if (c->device_profile) (void)coli_cuda_enable_qwen36(c->device, 0);
        c->pend_norm = 0; c->device_profile = c->qx_warmed = 0;
        c->adec = nullptr; c->adec_bytes = 0;
        c->dn_scr = nullptr; c->dn_scr_bytes = 0;
        c->pick_scr = nullptr; c->pick_scr_bytes = 0;
        c->rr_count = nullptr;
        (void)cudaGetLastError();
        c->ev_down = c->ev_down_done = nullptr;
        c->down_seq = c->down_joined = 0;
        c->up = 0; c->ev_ok = 0; c->cs_ok = 0; c->ds_ok = 0;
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
/* ---- two or more cards: copies from card to card ----------------------------------------
 * CUDA's take of the chain's peer ops (cuda_chain.h): peer_put's segments are copies on the calling card's stream
 * (cudaMemcpyPeerAsync: the direct path where the pair has one and a test copy each way arrived exact, else the
 * driver stages them through the host), then a mark (an event) for the flag's word; peer_wait makes the calling
 * card's stream wait for the last mark put there. A wait never runs out (err untouched). v is not read: a wait
 * takes the mark the put before it left, so each wait is recorded after the put it waits for. */
static int g_peer_tried[COLI_CUDA_MAX_DEVICES][COLI_CUDA_MAX_DEVICES];   /* 1 direct, -1 staged */
static int cc_flush_on(int dev);
__global__ static void cc_peer_fill_k(unsigned *p, size_t n, unsigned salt) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (unsigned)(i * 2654435761u) ^ salt;
}
/* a test copy of n words from card a to card b (the direct path open): 1 when it arrived exact */
static int cc_peer_probe(int a, int b) {
    const size_t n = 1u << 18;
    unsigned *pa = nullptr, *pb = nullptr, *h = nullptr;
    int ok = 0;
    if (cudaSetDevice(a) == cudaSuccess && cudaMalloc((void **)&pa, n * 4) == cudaSuccess &&
        cudaSetDevice(b) == cudaSuccess && cudaMalloc((void **)&pb, n * 4) == cudaSuccess && cudaMemset(pb, 0, n * 4) == cudaSuccess &&
        cudaDeviceSynchronize() == cudaSuccess && (h = (unsigned *)std::malloc(n * 4))) {
        cudaSetDevice(a);
        cc_peer_fill_k<<<(unsigned)((n + 255) / 256), 256>>>(pa, n, 0x5bd1e995u);
        if (cudaDeviceSynchronize() == cudaSuccess && cudaMemcpyPeer(pb, b, pa, a, n * 4) == cudaSuccess &&
            cudaSetDevice(b) == cudaSuccess && cudaMemcpy(h, pb, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
            ok = 1;
            for (size_t i = 0; i < n && ok; i++) ok = h[i] == ((unsigned)(i * 2654435761u) ^ 0x5bd1e995u);
        }
    }
    (void)cudaGetLastError();
    if (pa) { cudaSetDevice(a); cudaFree(pa); }
    if (pb) { cudaSetDevice(b); cudaFree(pb); }
    std::free(h);
    return ok;
}
static int cc_peer_ok(int other) {
    CcCtx *c = live();
    CcCtx *o = c ? ctx_of(other) : nullptr;
    if (!c || !o || !o->up || o->lost || other == c->device || c->device < 0 || other < 0 ||
        c->device >= COLI_CUDA_MAX_DEVICES || other >= COLI_CUDA_MAX_DEVICES) return 0;
    const int a = c->device, b = other;
    if (!g_peer_tried[a][b]) {
        const char *e = getenv("COLI_CUDA_P2P");
        int ab = 0, ba = 0, direct = 0;
        if (!(e && *e == '0') && cudaDeviceCanAccessPeer(&ab, a, b) == cudaSuccess && cudaDeviceCanAccessPeer(&ba, b, a) == cudaSuccess && ab && ba) {
            cudaSetDevice(a); cudaError_t r1 = cudaDeviceEnablePeerAccess(b, 0);
            cudaSetDevice(b); cudaError_t r2 = cudaDeviceEnablePeerAccess(a, 0);
            (void)cudaGetLastError();
            direct = (r1 == cudaSuccess || r1 == cudaErrorPeerAccessAlreadyEnabled) && (r2 == cudaSuccess || r2 == cudaErrorPeerAccessAlreadyEnabled) &&
                     cc_peer_probe(a, b) && cc_peer_probe(b, a);
            if (!direct) {   /* a pair whose direct path moved nothing right: the driver's staging */
                cudaSetDevice(a); (void)cudaDeviceDisablePeerAccess(b);
                cudaSetDevice(b); (void)cudaDeviceDisablePeerAccess(a);
                (void)cudaGetLastError();
            }
        }
        g_peer_tried[a][b] = g_peer_tried[b][a] = direct ? 1 : -1;
        fprintf(stderr, "[chain] cards %d and %d: copies between them %s\n", a, b,
                direct ? "on the direct path (a test copy each way arrived exact; COLI_CUDA_P2P=0: through the host)"
                       : e && *e == '0' ? "through the host (COLI_CUDA_P2P=0)" : "through the host (no direct path, or a test copy on it was wrong)");
        cudaSetDevice(a);
    }
    return 1;
}
static int cc_peer_put(const CcPeerSeg *seg, int n, CcBuf *flag, size_t word, unsigned v) {
    (void)v;
    CcCtx *c = live();
    if (!c || n < 0 || n > CC_PEER_SEGS || (n && !seg) || !flag || word >= CC_PEER_EV) return 0;
    for (int i = 0; i < n; i++) {
        const CcPeerSeg &q = seg[i];
        if (!q.src || !q.dst || q.src->kind != CC_DEV || q.dst->kind != CC_DEV || q.src->dev != c->device ||
            (q.soff + q.n) * 4 > q.src->bytes || (q.doff + q.n) * 4 > q.dst->bytes) return 0;
        if (!q.n) continue;
        const cudaError_t r = q.dst->dev == c->device
            ? cudaMemcpyAsync(q.dst->d + q.doff, q.src->d + q.soff, q.n * 4, cudaMemcpyDeviceToDevice, c->stream)
            : cudaMemcpyPeerAsync(q.dst->d + q.doff, q.dst->dev, q.src->d + q.soff, c->device, q.n * 4, c->stream);
        if (!cc_ok(c, r, "peer copy")) return 0;
        g_st.ops++;
    }
    if (flag->pev[word] && flag->pev_dev[word] != c->device) {
        cudaSetDevice(flag->pev_dev[word]); cudaEventDestroy(flag->pev[word]); flag->pev[word] = nullptr;
        cudaSetDevice(c->device);
    }
    if (!flag->pev[word]) {
        if (!cc_ok(c, cudaEventCreateWithFlags(&flag->pev[word], cudaEventDisableTiming), "peer mark")) return 0;
        flag->pev_dev[word] = c->device;
    }
    if (!cc_ok(c, cudaEventRecord(flag->pev[word], c->stream), "peer mark")) return 0;
    if (cc_flush_on(c->device)) {   /* the other card waits for it: out of a driver's batch now (cc_signal) */
        const cudaError_t r = cudaStreamQuery(c->stream);
        if (r == cudaErrorNotReady) (void)cudaGetLastError();
        else if (!cc_ok(c, r, "peer flush")) return 0;
    }
    return 1;
}
static int cc_peer_wait(CcBuf *flag, size_t word, unsigned v, CcBuf *err) {
    (void)v; (void)err;
    CcCtx *c = live();
    if (!c || !flag || word >= CC_PEER_EV || !flag->pev[word]) return 0;
    return cc_ok(c, cudaStreamWaitEvent(c->stream, flag->pev[word], 0), "peer wait");
}
/* moe_merge (a decode step's layout, S up to CC_MOE_FRAME_ROWS): the slots whose expert tab holds take their row of
 * down's output from rem (slot j's at j * D, another card's rows copied there) into hid at the slot's place, which
 * the sum then reads as this card's own */
__global__ static void cc_moe_merge_k(const CcExpert *__restrict__ tab, const int *__restrict__ ids, const float *__restrict__ rem,
                                      float *__restrict__ hid, CcMoe p) {
    const int j = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const int s = j / p.K, k = j - s * p.K, e = ids[p.i_off + s * p.i_row + k];
    if (e < 0 || (p.E > 0 && e >= p.E) || !tab[p.t_off + e].g) return;
    hid[(size_t)p.S * p.K * p.I + (size_t)j * p.D + d] = rem[(size_t)j * p.D + d];
}
/* a prompt chunk's (S > CC_MOE_FRAME_ROWS, the slots sorted by expert: posof in hid, coli_cuda_moe_posof) */
extern "C" long long coli_cuda_moe_posof(const CcMoe *p);
/* moe_rows_out: this card's slots' rows of down's output (parts 1 left them at their places, posof) into out in slot order
 * (slot j's at float j * D), for a copy to the card that sums them; a slot this card did not run is left as it is */
__global__ static void cc_moe_rows_out_k(const int *__restrict__ posof, const float *__restrict__ yd, float *__restrict__ out, CcMoe p) {
    const int j = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    const int pos = posof[j];
    if (pos >= 0) out[(size_t)j * p.D + d] = yd[(size_t)pos * p.D + d];
}
static int cc_moe_rows_out(CcBuf *hid, CcBuf *out, const CcMoe *p) {
    CcCtx *c = live();
    auto mine = [&](const CcBuf *b) { return b && b->kind == CC_DEV && b->dev == c->device && b->d; };
    if (!c || !p || p->S <= CC_MOE_FRAME_ROWS || p->lay_S || p->lay_s0 || p->K < 1 || p->D < 1 || !mine(hid) || !mine(out) || out == hid ||
        (p->fmt == 4 && p->gs == 64)) return 0;
    const size_t A = (size_t)p->S * p->K;
    const long long po = coli_cuda_moe_posof(p);
    if (po < 0 || ((size_t)po + A) * 4 > hid->bytes || A * (size_t)(p->I + p->D) * 4 > hid->bytes || A * (size_t)p->D * 4 > out->bytes || A > 65535) return 0;
    cc_moe_rows_out_k<<<dim3((unsigned)((p->D + 255) / 256), (unsigned)A), 256, 0, c->stream>>>((const int *)hid->d + po, hid->d + A * p->I, out->d, *p);
    return launched(c, "moe rows out");
}
/* moe_join_peers: a prompt chunk's parts 2 where other cards ran some of its slots: y[s] = the host's row (h_off >= 0) or 0,
 * then each slot in rank order, w * its row of down's output: this card's from hid (posof), else the first other card's
 * whose table tabp[q] holds the slot's expert, from rem[q] in slot order (moe_rows_out's, copied here). The expression and
 * the order of moe_rows_sum_k (backend_cuda.cu): one card's sum of the same rows, so its bits. */
#define CC_JOIN_PEERS 7
struct CcJoinPeers { const CcExpert *tab[CC_JOIN_PEERS]; const float *rem[CC_JOIN_PEERS]; int n; };
__global__ static void cc_moe_join_peers_k(const int *__restrict__ ids, const float *__restrict__ w, const int *__restrict__ posof,
                                           const float *__restrict__ yd, const float *__restrict__ hy, float *__restrict__ y,
                                           CcJoinPeers pr, CcMoe p) {
    const int s = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= p.D) return;
    float v = p.h_off >= 0 ? hy[p.h_off + (size_t)s * p.D + d] : 0.f;
    for (int k = 0; k < p.K; k++) {
        const int j = s * p.K + k, pos = posof[j];
        if (pos >= 0) { v += w[p.w_off + s * p.w_row + k] * yd[(size_t)pos * p.D + d]; continue; }
        const int e = ids[p.i_off + s * p.i_row + k];
        if (e < 0 || e >= p.E) continue;
        for (int q = 0; q < pr.n; q++)
            if (pr.tab[q][p.t_off + e].g) { v += w[p.w_off + s * p.w_row + k] * pr.rem[q][(size_t)j * p.D + d]; break; }
    }
    y[p.y_off + (size_t)s * p.y_row + d] = v;
}
static int cc_moe_join_peers(CcBuf *ids, CcBuf *w, CcBuf *hid, CcBuf *const *tabp, CcBuf *const *rem, int np, CcBuf *y, CcBuf *hy, const CcMoe *p) {
    CcCtx *c = live();
    auto mine = [&](const CcBuf *b) { return b && b->d && b->dev == c->device; };
    if (!c || !p || p->S <= CC_MOE_FRAME_ROWS || p->lay_S || p->lay_s0 || p->K < 1 || p->D < 1 || p->E < 1 || np < 1 || np > CC_JOIN_PEERS ||
        !mine(ids) || !mine(w) || !mine(hid) || !mine(y) || (p->h_off >= 0 && !mine(hy)) || (p->fmt == 4 && p->gs == 64)) return 0;
    const size_t A = (size_t)p->S * p->K;
    const long long po = coli_cuda_moe_posof(p);
    if (po < 0 || ((size_t)po + A) * 4 > hid->bytes || A * (size_t)(p->I + p->D) * 4 > hid->bytes ||
        (size_t)(p->i_off + (size_t)(p->S - 1) * p->i_row + p->K) * 4 > ids->bytes ||
        (size_t)(p->w_off + (size_t)(p->S - 1) * p->w_row + p->K) * 4 > w->bytes ||
        (size_t)(p->y_off + (size_t)(p->S - 1) * p->y_row + p->D) * 4 > y->bytes ||
        (p->h_off >= 0 && ((size_t)p->h_off + (size_t)p->S * p->D) * 4 > hy->bytes) || p->S > 65535) return 0;
    CcJoinPeers pr = {};
    pr.n = np;
    for (int q = 0; q < np; q++) {
        if (!mine(tabp[q]) || !mine(rem[q]) || (size_t)(p->t_off + p->E) * sizeof(CcExpert) > tabp[q]->bytes || A * (size_t)p->D * 4 > rem[q]->bytes) return 0;
        pr.tab[q] = (const CcExpert *)tabp[q]->d; pr.rem[q] = rem[q]->d;
    }
    cc_moe_join_peers_k<<<dim3((unsigned)((p->D + 255) / 256), (unsigned)p->S), 256, 0, c->stream>>>((const int *)ids->d, w->d, (const int *)hid->d + po,
                                                                                                 hid->d + A * p->I, p->h_off >= 0 ? hy->d : nullptr, y->d, pr, *p);
    return launched(c, "moe join (other cards)");
}
static int cc_moe_merge(CcBuf *tab, CcBuf *ids, CcBuf *rem, CcBuf *hid, const CcMoe *p) {
    CcCtx *c = live();
    auto mine = [&](const CcBuf *b) { return b && b->kind == CC_DEV && b->dev == c->device && b->d; };
    if (!c || !p || p->S < 1 || p->S > CC_MOE_FRAME_ROWS || p->K < 1 || p->D < 1 || p->I < 1 || p->lay_S || p->lay_s0 ||
        !mine(tab) || !mine(ids) || !mine(rem) || !mine(hid) || rem == hid) return 0;
    const size_t A = (size_t)p->S * p->K;
    if (A * (size_t)(p->I + p->D) * 4 > hid->bytes || A * (size_t)p->D * 4 > rem->bytes ||
        (size_t)(p->i_off + (size_t)(p->S - 1) * p->i_row + p->K) * 4 > ids->bytes ||
        (p->E > 0 && (size_t)(p->t_off + p->E) * sizeof(CcExpert) > tab->bytes)) return 0;
    cc_moe_merge_k<<<dim3((unsigned)((p->D + 255) / 256), (unsigned)A), 256, 0, c->stream>>>((const CcExpert *)tab->d, (const int *)ids->d,
                                                                                         rem->d, hid->d, *p);
    return launched(c, "moe merge");
}
static void cc_free(CcBuf *b) {
    if (!b) return;
    CcCtx *c = ctx_of(b->dev);
    if (c && c->up && cudaSetDevice(c->device) == cudaSuccess) {
        if (c->device_profile) {
            if (!c->lost && c->pend_norm) {
                int saved = g_cur;
                g_cur = (int)(c - g_cc);
                cc_flush_norm(c);
                g_cur = saved;
            }
            coli_cuda_qx_invalidate(b->dev, nullptr, 0);
        }
        if (!c->lost) cudaStreamSynchronize(c->stream);   /* the frames that may read it */
        if (!c->lost && c->cs_ok) cudaStreamSynchronize(c->cs);   /* and the copies that may write it */
        for (int k = 0; k < CC_PEER_EV; k++)
            if (b->pev[k] && cudaSetDevice(b->pev_dev[k]) == cudaSuccess) cudaEventDestroy(b->pev[k]);
        (void)cudaSetDevice(c->device);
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
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, nullptr, 0);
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
    if (c->device_profile) {
        coli_cuda_qx_invalidate(c->device, dst->d + doff, n);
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
    if (getenv("COLI_DBG_COPY")) fprintf(stderr, "CPYDBG %d %d %zu\n", dst->kind, src->kind, n);
    if (!ordered_copies && n * 4 <= CC_COPY_K_MAX && cc_copy_k_on()) {
        size_t blocks = (n / 4 + 255) / 256;
        if (blocks < 1) blocks = 1;
        if (blocks > 256) blocks = 256;
        coli_launch(cc_copy_k, dim3((unsigned)blocks), 256, 0, c->stream, dst->d + doff, src->d + soff, (long long)n);
        return launched(c, "copy (kernel)");
    }
    return cc_ok(c, cudaMemcpyAsync(dst->d + doff, src->d + soff, n * 4, cudaMemcpyDefault, c->stream), "copy");
}
/* copy_down: n floats of a device buffer into a mapped one on a stream of its own (ds), beside the frame's next kernels:
 * the next ordered call (a submit, a signal, a mark) and a kernel's read of dst (fp) join it, as cc_copy's async
 * readbacks. For a source the frame does not write again (a prompt chunk's K and V rows: 312 copies of 4 MiB on the
 * frames' stream, 0.6 ms each, an 88k-token prompt of Qwen4). 1 done, 0 failed, -1 not taken (nothing done) */
static int cc_copy_down(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !dst || !src || dst->kind != CC_DOWN || src->kind != CC_DEV) return -1;
    if (!n) return 1;
    if ((doff + n) * 4 > dst->bytes || (soff + n) * 4 > src->bytes) return 0;
    if (!c->ds_ok) {
        if (cudaStreamCreateWithFlags(&c->ds, cudaStreamNonBlocking) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
        c->ds_ok = 1;
    }
    if (!cc_readback_events(c)) return 0;
    cc_down_access(dst);
    g_st.ops++; g_st.bytes_down += n * 4;
    if (!cc_ok(c, cudaEventRecord(c->ev_down, c->stream), "copy down event") ||
        !cc_ok(c, cudaStreamWaitEvent(c->ds, c->ev_down, 0), "copy down wait") ||
        !cc_ok(c, cudaMemcpyAsync(dst->d + doff, src->d + soff, n * 4, cudaMemcpyDefault, c->ds), "copy down") ||
        !cc_ok(c, cudaEventRecord(c->ev_down_done, c->ds), "copy down completion")) return 0;
    src->down_seq = dst->down_seq = ++c->down_seq;
    return 1;
}
static int cc_zero(CcBuf *dst, size_t off, size_t n) {
    CcCtx *c = live();
    if (!c || !dst) return 0;
    if (!n) return 1;
    if ((off + n) * 4 > dst->bytes) return 0;
    g_st.ops++;
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, dst->d + off, n);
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
    if (c->device_profile && n > 0) coli_cuda_qx_invalidate(c->device, dst->d, dst->bytes / sizeof(float));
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
    if (c->device_profile) coli_cuda_qx_invalidate(c->device, dst->d + off, (bytes + 3) / 4);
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
    /* strided rows from pageable memory: packed on the host into a pinned buffer, then one contiguous copy and the device's
     * 2D copy (HIP on Windows staged the pageable 2D copy nearly row by row: 8188 rows of 8 KiB 345 ms on a Radeon 8060S).
     * COLI_CUDA_WRITE_REP_PIN=0: the pageable 2D copy */
    static int pin = -1;
    if (pin < 0) { const char *e = getenv("COLI_CUDA_WRITE_REP_PIN"); pin = !(e && *e == '0'); }
    static float *stage[64]; static size_t stage_cap[64]; static cudaEvent_t stage_ev[64]; static float *dscr[64]; static size_t dscr_cap[64];
    const size_t need = (size_t)rows * len * 4;
    const int dv = c->device >= 0 && c->device < 64 ? c->device : -1;
    bool packed = false;
    if (pin && src_pitch != len && dv >= 0 && rows >= 2048) {   /* 1686 rows: no gain */
        if (stage_ev[dv]) (void)cudaEventSynchronize(stage_ev[dv]);   /* the last copy out of the buffer done */
        if (stage_cap[dv] < need) {
            if (stage[dv]) cudaFreeHost(stage[dv]);
            stage[dv] = nullptr; stage_cap[dv] = 0;
            if (cudaHostAlloc((void **)&stage[dv], need, cudaHostAllocPortable) == cudaSuccess) stage_cap[dv] = need;
            else { (void)cudaGetLastError(); stage[dv] = nullptr; }
        }
        if (dscr_cap[dv] < need) {
            if (dscr[dv] && cudaStreamSynchronize(c->stream) == cudaSuccess) cudaFree(dscr[dv]);
            dscr[dv] = nullptr; dscr_cap[dv] = 0;
            if (cudaMalloc((void **)&dscr[dv], need) == cudaSuccess) dscr_cap[dv] = need;
            else { (void)cudaGetLastError(); dscr[dv] = nullptr; }
        }
        if (!stage_ev[dv] && cudaEventCreateWithFlags(&stage_ev[dv], cudaEventDisableTiming) != cudaSuccess) { (void)cudaGetLastError(); stage_ev[dv] = nullptr; }
        if (stage[dv] && dscr[dv] && stage_ev[dv]) {
            float *sp = stage[dv];
            #pragma omp parallel for schedule(static) if (rows >= 512)
            for (int r = 0; r < rows; r++) std::memcpy(sp + (size_t)r * len, src + (size_t)r * src_pitch, len * 4);
            if (!cc_ok(c, cudaMemcpyAsync(dscr[dv], sp, need, cudaMemcpyHostToDevice, c->stream), "write rows") ||
                !cc_ok(c, cudaEventRecord(stage_ev[dv], c->stream), "write rows") ||
                !cc_ok(c, cudaMemcpy2DAsync(dst->d + off, pitch * 4, dscr[dv], len * 4, len * 4, (size_t)rows, cudaMemcpyDeviceToDevice, c->stream),
                       "write rows"))
                return 0;
            packed = true;
        }
    }
    if (!packed &&
        !cc_ok(c, cudaMemcpy2DAsync(dst->d + off, pitch * 4, src, src_pitch * 4, len * 4, (size_t)rows, cudaMemcpyHostToDevice, c->stream),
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
        if (!ok) { c->lost = 1; return 0; }
        return 1;
    }
    /* the input of the last matmul, with no call to the chain between (q, k and v; gate and up): its
     * quantization stays (norm_half's output too: its f16 copy is the GEMM's) */
    auto &last = g_mm_last;
    const float *xp = x->d + xo;
    coli_cuda_bd_x_same(last.x == xp && last.S == S && last.I == I && last.st == c->stream && last.seq + 1 == t_cc_seq);
    const int ok = coli_cuda_tensor_gemm_async(t, y->d + yo, xp, S, (void *)c->stream);
    coli_cuda_bd_x_same(0);
    last = {xp, S, I, t_cc_seq, c->stream};
    if (!ok) { if (c->capturing) c->cap_broke = 1; else c->lost = 1; last.x = nullptr; return 0; }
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
    static int wp = -1;   /* COLI_CUDA_NORM_ROPE_WARP=0: a block a segment */
    if (wp < 0) { const char *e = getenv("COLI_CUDA_NORM_ROPE_WARP"); wp = !(e && *e == '0'); }
    /* f16 2: the segments then rotated (kvq's mode 3 of a query head), the warp form only (D 256); -1 elsewhere */
    if (f16 == 2 && !(wp && p->D == 256)) return -1;
    if (wp && p->D <= 256) {
        const unsigned nb = (unsigned)((p->nseg + 7) / 8);
        if (f16 == 2) coli_launch((cc_norm_rope_w<false, true>), dim3(nb), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p, fp(cs), *pr);
        else if (f16) coli_launch(cc_norm_rope_w<true>, dim3(nb), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p, fp(cs), *pr);
        else coli_launch(cc_norm_rope_w<false>, dim3(nb), 256, 0, c->stream, fp(x), fp(w), fpw(y), *p, fp(cs), *pr);
        return launched(c, "norm and rope");
    }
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
/* norm_half without the outputs' floats (cc_norm_wk with CC_NORM_R): segment g's factor r at y[g], the outputs' f16 copy
 * published as y's for matmul_pub (whose GEMMs read it alone) */
static int cc_norm_r(CcBuf *x, CcBuf *w, CcBuf *y, const CcNorm *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    int big = 0;   /* segments of 2049 to 4096: cc_norm_rb_k, where the rows' GEMMs from the f16 copy are the matrix cores' */
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    static int rb = -1;   /* COLI_CUDA_NORM_RB=0: not taken past 2048 */
    if (rb < 0) { const char *e = getenv("COLI_CUDA_NORM_RB"); rb = !(e && *e == '0'); }
    big = rb && p && p->D > 8 * 256 && p->D <= 16 * 256;
#endif
    if (!c || !x || !y || !w || !p || p->nseg < 64 || p->D < 1 || (p->D > 8 * 256 && !big) || p->per_row < 1 || c->device_profile || p->eps < 0.f) return -1;
    static int wk = -1, on = -1;
    if (wk < 0) { const char *e = getenv("COLI_CUDA_NORM_WARP"); wk = !(e && *e == '0'); }
    if (on < 0) { const char *e = getenv("COLI_CUDA_NORM_HALF"); on = !(e && *e == '0'); }
    if (!wk || !on || (p->flags & (8 | CC_NORM_R)) || p->nseg % p->per_row || p->y_off || p->y_seg != p->D || p->y_row != p->per_row * p->D) return -1;
    const int S = p->nseg / p->per_row, I = p->y_row;
    if ((size_t)S * I * 4 > y->bytes || I % 4) return -1;
    float *yy = fpw(y);
    __half *yh = (__half *)coli_cuda_hcm_x_publish((void *)c->stream, yy, S, I);
    if (!yh) return -1;
    CcNorm q = *p; q.flags |= CC_NORM_R;
    if (big && p->D <= 10 * 256) coli_launch(cc_norm_rb_k<10>, dim3((unsigned)p->nseg), 256, 0, c->stream, fp(x), fp(w), yy, q, yh);
    else if (big) coli_launch(cc_norm_rb_k<16>, dim3((unsigned)p->nseg), 256, 0, c->stream, fp(x), fp(w), yy, q, yh);
    else coli_launch(cc_norm_wk, grid1((size_t)p->nseg, 8), 256, 0, c->stream, fp(x), fp(w), yy, q, yh);
    return launched(c, "norm factors and f16 copy");
}
static int cc_matmul_pub(ColiCudaTensor *t, CcBuf *x, CcBuf *y, size_t yo, int n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !x || !y || n < 1) return c ? -1 : 0;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device) return -1;
    if ((size_t)n * I * 4 > x->bytes || (yo + (size_t)n * O) * 4 > y->bytes) return 0;
    cc_down_access(y);
    (void)fp(x);
    if (c->lost) return 0;
    const int r = coli_cuda_tensor_gemm_pub_async(t, y->d + yo, x->d, n, (void *)c->stream);
    if (r > 0) { g_st.matmuls++; g_st.ops++; }
    if (r == 0) c->lost = 1;
    return r;
}
/* matmul_h: a prompt chunk's n rows from f16 rows the caller made (xh, halves from xh_off, I a row): -1 not taken */
static int cc_matmul_h(ColiCudaTensor *t, CcBuf *xh, size_t xh_off, CcBuf *y, size_t yo, int n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !xh || !y || n < 1) return c ? -1 : 0;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device) return -1;
    if ((xh_off + (size_t)n * I) * 2 > xh->bytes || (yo + (size_t)n * O) * 4 > y->bytes || (xh_off & 7)) return 0;
    cc_down_access(y);
    const __half *xp = reinterpret_cast<const __half *>(fp(xh)) + xh_off;
    if (c->lost) return 0;
    const int r = coli_cuda_tensor_gemm_h_async(t, y->d + yo, xp, n, (void *)c->stream);
    if (r > 0) { g_st.matmuls++; g_st.ops++; }
    if (r == 0) c->lost = 1;
    return r;
}
static int cc_matmul_hcmix_x(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                             int add1, CcBuf *y, int n, int H, int C, float fc, int lo);
/* COLI_CUDA_MIX_PUB=1: the mix's f16 copy of mixed published for the next f16 GEMM. Off: the mix's stores grew 6.5 ms of a
 * 1686-token prompt (Radeon 8060S) and the projection after it is seldom the next call */
static int cc_mix_pub_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("COLI_CUDA_MIX_PUB"); on = e && *e == '1'; } return on; }
static int cc_matmul_hcmix_r(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                             int add1, CcBuf *y, int n, int H, int C, float fc) {
    return cc_matmul_hcmix_x(t, x, R, R_off, R_row, r, w, w_off, post, add1, y, n, H, C, fc, 0);
}
static int cc_matmul_hcmix_lo(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                              int add1, CcBuf *y, int n, int H, int C, float fc) {
    return cc_matmul_hcmix_x(t, x, R, R_off, R_row, r, w, w_off, post, add1, y, n, H, C, fc, 1);
}
static int cc_matmul_hcmix_x(ColiCudaTensor *t, CcBuf *x, CcBuf *R, size_t R_off, int R_row, CcBuf *r, CcBuf *w, size_t w_off, float post,
                             int add1, CcBuf *y, int n, int H, int C, float fc, int lo) {
    CcCtx *c = live();
    if (!c || !t || !x || !R || !r || !w || !y || n < 1) return c ? -1 : 0;
    if ((R_off + (size_t)n * R_row) * 4 > R->bytes || (size_t)n * C * 4 > r->bytes || (w_off + (size_t)C * H) * 4 > w->bytes ||
        (size_t)n * H * 4 > y->bytes) return 0;
    if (c->lost) return 0;
    const void *Rp = R->half ? (const void *)(hp(R) + R_off) : (const void *)(fp(R) + R_off);
    const int k = coli_cuda_tensor_gemm_hcmix_r_async(t, fpw(y), fp(x), Rp, R_row, fp(r), fp(w) + w_off, post, add1, n, H, C, fc,
                                                      (void *)c->stream, R->half | (lo ? 2 : 0) | (cc_mix_pub_on() ? 4 : 0));
    if (k == 2) g_mm_last = {y->d, n, H, t_cc_seq, c->stream};   /* mixed's f16 copy published: the next matmul of it reads that */
    if (k < 0 && lo) return -1;   /* the backend did not take x before its HC_LOW: nothing launched */
    if (k < 0 && R->half) { cc_half_trip(R); return 0; }   /* the BF16 streams: the backend's mix or nothing */
    if (k > 0) { g_st.matmuls++; g_st.ops++; }
    if (k == 0) c->lost = 1;
    return k > 0 ? 1 : k;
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
    #define CC_AN(NV_) coli_launch(cc_addnorm_k<NV_>, dim3((unsigned)p->rows), 256, 0, c->stream, fpw(x), fp(t), fp(w), fpw(y), *p)
    if (nv <= 8) CC_AN(8); else if (nv <= 16) CC_AN(16); else if (nv <= 24) CC_AN(24); else CC_AN(32);
    #undef CC_AN
    return launched(c, "addnorm");
}
/* a prompt chunk's n matmuls of one x where two in a row the backend takes in one pass (coli_cuda_tensor_pair_async:
 * DeltaNet's b and a), the rest one by one (cc_matmul): the same bits as n cc_matmul's. -1 no such two (nothing run) */
static int cc_matmul_pairs(CcCtx *c, ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S) {
    int pair[6] = {0}, any = 0;
    for (int k = 0; k + 1 < n; k++) {
        int f0, I0, O0, f1, I1, O1;
        if (!w[k] || !w[k + 1] || !y[k] || !y[k + 1] || !coli_cuda_tensor_shape(w[k], &f0, &I0, &O0) || !coli_cuda_tensor_shape(w[k + 1], &f1, &I1, &O1) ||
            coli_cuda_tensor_device(w[k]) != c->device || coli_cuda_tensor_device(w[k + 1]) != c->device) return -1;
        if ((size_t)(xo + (size_t)S * I0) * 4 > x->bytes || (size_t)(yo[k] + (size_t)S * O0) * 4 > y[k]->bytes ||
            (size_t)(yo[k + 1] + (size_t)S * O1) * 4 > y[k + 1]->bytes) continue;
        if (coli_cuda_tensor_pair_async(w[k], w[k + 1], nullptr, nullptr, x->d + xo, S, (void *)c->stream) == 1) { pair[k] = 1; any = 1; k++; }
    }
    if (!any) return -1;
    for (int k = 0; k < n; k++) {
        if (!pair[k]) { if (!cc_matmul(w[k], x, xo, y[k], yo[k], S)) return 0; continue; }
        CcCtx *cc = live(CC_OVERLAP_DOWN);
        if (!cc) return 0;
        cc_down_access(y[k]); cc_down_access(y[k + 1]);
        (void)fp(x);
        if (cc->lost) return 0;
        auto &last = g_mm_last;
        const float *xp = x->d + xo;
        int fmt, I, O;
        (void)coli_cuda_tensor_shape(w[k], &fmt, &I, &O);
        coli_cuda_bd_x_same(last.x == xp && last.S == S && last.I == I && last.st == cc->stream && last.seq + 1 == t_cc_seq);
        const int r = coli_cuda_tensor_pair_async(w[k], w[k + 1], y[k]->d + yo[k], y[k + 1]->d + yo[k + 1], xp, S, (void *)cc->stream);
        coli_cuda_bd_x_same(0);
        last = {xp, S, I, t_cc_seq, cc->stream};
        if (r != 1) { if (cc->capturing) cc->cap_broke = 1; else cc->lost = 1; last.x = nullptr; return 0; }
        g_st.matmuls += 2; g_st.ops++;
        k++;
    }
    return 1;
}
static int cc_matmul_multi(ColiCudaTensor *const *w, int n, CcBuf *x, size_t xo, CcBuf *const *y, const size_t *yo, int S,
                           const CcEw *const *ew) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (c && w && x && y && yo && n >= 2 && n <= 6 && S > 8 && !ew) {   /* a prompt chunk's: two narrow ones of a row in one pass */
        const int r = cc_matmul_pairs(c, w, n, x, xo, y, yo, S);
        if (r >= 0) return r;
    }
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
/* matmul_multi_x: one row, each tensor its own x (x[k] at xo[k]), one launch; -1 not taken */
static int cc_matmul_multi_x(ColiCudaTensor *const *w, int n, CcBuf *const *x, const size_t *xo, CcBuf *const *y, const size_t *yo) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !w || !x || !xo || !y || !yo || n < 2 || n > 6) return c ? -1 : 0;
    float *yd[6]; const float *xd[6];
    int fmt0 = -1, I0 = 0;
    for (int k = 0; k < n; k++) {
        int fmt, I, O;
        if (!w[k] || !x[k] || !y[k] || !coli_cuda_tensor_shape(w[k], &fmt, &I, &O) || coli_cuda_tensor_device(w[k]) != c->device) return 0;
        if (fmt < 100 || (k && (fmt != fmt0 || I != I0))) return -1;
        fmt0 = fmt; I0 = I;
        if ((size_t)(xo[k] + (size_t)I) * 4 > x[k]->bytes || (size_t)(yo[k] + (size_t)O) * 4 > y[k]->bytes) return 0;
        (void)fp(x[k]);
        cc_down_access(y[k]);
        yd[k] = y[k]->d + yo[k]; xd[k] = x[k]->d + xo[k];
    }
    if (c->lost) return 0;
    g_mm_last.x = nullptr;
    if (!coli_cuda_tensor_multi_xs_async(w, n, yd, xd, (void *)c->stream)) return -1;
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
    if (!coli_cuda_tensor_glu_async(wg, wu, y->d, x->d, S, (void *)c->stream)) return -1;   /* the two matmuls then */
    g_st.matmuls += 2; g_st.ops++;
    return 1;
}
static int cc_swiglu_impl(ColiCudaTensor *tg, ColiCudaTensor *tu, CcBuf *x, size_t xo, CcBuf *y, size_t yo, int S, bool pair_codes) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !tg || !tu || !x || !y || S < 1) return 0;
    int fmtg, Ig, Og, fmtu, Iu, Ou;
    if (!coli_cuda_tensor_shape(tg, &fmtg, &Ig, &Og) || !coli_cuda_tensor_shape(tu, &fmtu, &Iu, &Ou) ||
        coli_cuda_tensor_device(tg) != c->device || coli_cuda_tensor_device(tu) != c->device ||
        fmtg != fmtu || Ig != Iu || Og != Ou) return 0;
    const size_t x_floats = x->bytes / sizeof(float), y_floats = y->bytes / sizeof(float);
    if (xo > x_floats || (size_t)S * Ig > x_floats - xo ||
        yo > y_floats || (size_t)S * Og > y_floats - yo) return 0;
    if (c->device_profile) {
        const char *mode = getenv("COLI_CUDA_FUSED_SWIGLU");
        if ((q36_has_request_rules(c->device_profile) && !(mode ? *mode != '0' : cc_uses_feature(c, Q36_SHARED_SWIGLU))) ||
            !coli_cuda_swiglu_formats_supported(tg, tu)) return -1;
    }
    cc_down_access(y);
    (void)fp(x);
    if (c->lost) return 0;
    const int rc = pair_codes && c->device_profile == Q36_GPU_PRO6000 && cc_uses_feature(c, Q36_SHARED_SWIGLU)
        ? coli_cuda_tensor_swiglu_weights_async(tg, tu, y->d + yo, x->d + xo, S, (void *)c->stream, 1)
        : coli_cuda_tensor_swiglu_async(tg, tu, y->d + yo, x->d + xo, S, (void *)c->stream);
    if (rc < 0) return -1;   /* No fused output was enqueued. */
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
        static int wk = -1;   /* COLI_CUDA_NORM_WARP=0: a block a segment (cc_norm_k) */
        if (wk < 0) { const char *e = getenv("COLI_CUDA_NORM_WARP"); wk = !(e && *e == '0'); }
        if (wk && p->D <= 8 * 256 && p->nseg >= 64)   /* a prompt's many segments; a decode step's few keep 256 threads each */
            coli_launch(cc_norm_wk, grid1((size_t)p->nseg, 8), 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary, (__half *)nullptr);
        else
            coli_launch(cc_norm_k, grid1((size_t)p->nseg, 1), 256, 0, c->stream, fp(x), fp(w), fpw(y), ordinary);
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
 * decode step of that row alone chooses it: 64, doubled to 256 at most while there would be
 * more than 1024 blocks */
__host__ __device__ static inline int cc_attn_dec_len(int n, int H) {
    if (H * ((n + 31) / 32) <= 512) return 32;
    int L = 64, nb = (n + L - 1) / L;
    while (L < 256 && H * nb > 1024) { L *= 2; nb = (n + L - 1) / L; }
    return L;
}
#define CC_ATTN_DEC_ROWS 8   /* a decode step's or a verify's rows (every engine's verify) */
template <typename KT = float>
__global__ static void __launch_bounds__(256) cc_attn_dec_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ o, const float *__restrict__ gt, float *__restrict__ xs,
        CcAttn p, int mode, int nb, int win = 0, const float *__restrict__ snk = nullptr, int sink_off = 0, int ring = 0,
        int hc = 0,   /* hc: the blocks' rule's heads (cc_attn_dec_len), 0 = H */
        const int *__restrict__ sel = nullptr) {   /* sel: the rows' selection lists (CcAttn.sel_row), as cc_attn_k reads them */
    COLI_PDL_WAIT();
    __shared__ float qs[256];
    __shared__ float sc[256];
    __shared__ int pt[256];
    __shared__ float red[8];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, h = blockIdx.x, hd = p.hd, stride = hd + 2;
    if (hc < 1) hc = p.H;
    if (mode == 0) {
        int b = blockIdx.y, s = blockIdx.z, kvh = h / (p.H / p.KVH);
        int n = p.pos_base + s + 1, lb = 0;
        bool list = false;
        if (sel && p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; int c = sel[lb]; if (c >= 0) { n = c; list = true; } }
        int first = !list && win > 0 && n > win ? n - win : 0;   /* a window: its last win positions */
        int L = cc_attn_dec_len(n - first, hc), t0 = first + b * L, cnt = min(L, n - t0);
        size_t xo = ((size_t)(s * p.H + h) * nb + b) * stride;
        if (cnt <= 0) {   /* past the row's positions: an empty block */
            if (tid == 0) { xs[xo] = -3.0e38f; xs[xo + 1] = 0.f; }
            for (int d = tid; d < hd; d += 256) xs[xo + 2 + d] = 0.f;
            return;
        }
        int qb = p.q_off + s * p.q_row + h * p.q_seg;
        for (int d = tid; d < hd; d += 256) qs[d] = q[qb + d];
        __syncthreads();
        int kbase = kvh * p.cap;
        for (int j = tid; j < cnt; j += 256) { int t = list ? sel[lb + 1 + t0 + j] : t0 + j; pt[j] = ring ? t % ring : t; }
        __syncthreads();
        for (int j = wp; j < cnt; j += 8) {
            const KT *kr = kc + p.k_off + (size_t)(kbase + pt[j]) * hd;
            float a = 0.f;
            for (int d = lane; d < hd; d += 32) a += qs[d] * cc_kvf(kr, d);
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
            for (int j = 0; j < cnt; j++) acc += sc[j] * cc_kvf(vc, p.v_off + (size_t)(kbase + pt[j]) * hd + d);
            xs[xo + 2 + d] = acc;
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
            const float *xv = xs + xo + (size_t)b0 * stride + 2 + tid;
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
/* a 4-bit (or 8-bit) cache's codes read as they are by cc_attn_decg_k (QK): K's and V's codes, their bits, the rows'
 * capacity; each value decoded as cc_kvq_at decodes it and rounded to float16 as cc_kvq_gather_k's copies are, so the
 * same values the copies would give */
struct CcDgQ { const unsigned char *k, *v; int kb, vb, cap; };
__device__ static inline size_t cc_kvq_sc(int KVH, int cap, int bits);   /* below */
__device__ static inline float cc_kvq_at(const unsigned char *c, const __half *sc, size_t r, int e, int bits);
template <int Z = 0>
__device__ __forceinline__ float4 cc_dgq4(const unsigned char *a, int bits, int KVH, int cap, size_t r, int e) {
    const __half *sc = reinterpret_cast<const __half *>(a + cc_kvq_sc(KVH, cap, bits));
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = __half2float(__float2half_rn(cc_kvq_at(a, sc, r, e + i, bits)));
    return make_float4(v[0], v[1], v[2], v[3]);
}
/* QK: the rows from qd's codes (rows kvh * qd.cap + the list's positions, a list's length at most sel_row - 1, as
 * cc_kvq_gather_k gathers them), not from kc and vc */
template <int G, typename KT = float, bool STG = false, bool QK = false>
__global__ static void __launch_bounds__(256) cc_attn_decg_k(const float *__restrict__ q, const KT *__restrict__ kc,
        const KT *__restrict__ vc, float *__restrict__ xs, CcAttn p, int nb, int win, int ring, int hc, int tpp,
        const int *__restrict__ sel, CcDgQ qd) {
    COLI_PDL_WAIT();
    extern __shared__ float4 cc_decg_sm[];
    __shared__ float red[G * 8];
    __shared__ int pt[256];
    const int hd = p.hd, stride = hd + 2, NV = hd / 4, NG = 256 / NV;
    float4 *qv = cc_decg_sm;                       /* G * NV: the heads' q rows, then the groups' V sums */
    float *sc = (float *)(cc_decg_sm + G * NV);    /* G * 256 */
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, kvh = blockIdx.x, b = blockIdx.y, s = blockIdx.z;
    int n = p.pos_base + s + 1, lb = 0;
    bool list = false;
    if (sel && p.sel_row > 0) { lb = p.sel_off + s * p.sel_row; int c = sel[lb]; if (c >= 0) { n = c; list = true; } }
    if (QK && n > p.sel_row - 1) n = p.sel_row - 1;   /* cc_kvq_gather_k's lmax */
    int first = !list && win > 0 && n > win ? n - win : 0;
    int L = cc_attn_dec_len(n - first, hc), t0 = first + b * L, cnt = min(L, n - t0);
    size_t xo0 = ((size_t)(s * p.H + kvh * G) * nb + b) * stride, xg = (size_t)nb * stride;   /* head kvh * G + g at xo0 + g * xg */
    if (cnt <= 0) {
        if (tid < G) { xs[xo0 + tid * xg] = -3.0e38f; xs[xo0 + tid * xg + 1] = 0.f; }
        for (int i = tid; i < G * hd; i += 256) xs[xo0 + (i / hd) * xg + 2 + i % hd] = 0.f;
        return;
    }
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
    int kbase = kvh * (QK ? qd.cap : p.cap);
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
    if (tpp == 0) {
        for (int j = wp; j < cnt; j += 8) {
            const KT *kb = kc + p.k_off + (size_t)(kbase + pt[j]) * hd;
            float4 kk[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int c = lane + 32 * i;
                if constexpr (QK) kk[i] = c < NV ? cc_dgq4(qd.k, qd.kb, p.KVH, qd.cap, (size_t)(kbase + pt[j]), 4 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
                else kk[i] = c < NV ? cc_kv4(kb, 4 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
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
                const KT *kb = kc + p.k_off + (size_t)(kbase + pt[j]) * hd;
#pragma unroll 4
                for (int c = part; c < NV; c += tpp) {
                    float4 kk;
                    if constexpr (QK) kk = cc_dgq4(qd.k, qd.kb, p.KVH, qd.cap, (size_t)(kbase + pt[j]), 4 * c);
                    else kk = cc_kv4(kb, 4 * c);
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
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) e[g] = 0.f;
    for (int j = tid; j < cnt; j += 256)
#pragma unroll
        for (int g = 0; g < G; g++) { float w = expf(sc[g * 256 + j] - M[g]); sc[g * 256 + j] = w; e[g] += w; }
#pragma unroll
    for (int g = 0; g < G; g++) {
        float x = e[g];
        for (int m = 16; m > 0; m >>= 1) x += cc_shfl_xor(x, m);
        if (lane == 0) red[g * 8 + wp] = x;
    }
    if (stg) cc_cp_wait_all();   /* this thread's V copies, then the barrier below makes every thread's visible */
    __syncthreads();
    int c = tid % NV, grp = tid / NV;
    float4 acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    /* four positions' loads in flight, then their sums in position order (the bits of one at a time) */
    int j = grp;
    for (; j + 3 * NG < cnt; j += 4 * NG) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            if constexpr (QK) v[u] = cc_dgq4(qd.v, qd.vb, p.KVH, qd.cap, (size_t)(kbase + pt[j + u * NG]), 4 * c);
            else v[u] = stg ? cc_kv4(vsm + (size_t)(j + u * NG) * hd, 4 * c) : cc_kv4(vc, p.v_off + (size_t)(kbase + pt[j + u * NG]) * hd + 4 * c);
        }
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                float w = sc[g * 256 + j + u * NG];
                acc[g].x += w * v[u].x; acc[g].y += w * v[u].y; acc[g].z += w * v[u].z; acc[g].w += w * v[u].w;
            }
    }
    for (; j < cnt; j += NG) {
        float4 v;
        if constexpr (QK) v = cc_dgq4(qd.v, qd.vb, p.KVH, qd.cap, (size_t)(kbase + pt[j]), 4 * c);
        else v = stg ? cc_kv4(vsm + (size_t)j * hd, 4 * c) : cc_kv4(vc, p.v_off + (size_t)(kbase + pt[j]) * hd + 4 * c);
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
            float *o = xs + xo0 + g * xg + 2 + 4 * c;
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
    if (tid < G) {
        float l = 0.f;
        for (int k = 0; k < 8; k++) l += red[tid * 8 + k];
#pragma unroll
        for (int g = 0; g < G; g++) if (g == tid) { xs[xo0 + g * xg] = M[g]; xs[xo0 + g * xg + 1] = l; }   /* M[] by a constant index */
    }
}
/* the query heads a KV head cc_attn_decg_k takes (0: none, cc_attn_dec_k a head a block);
 * COLI_CUDA_ATTN_DEC_GQA=0 never */
static int cc_decg_heads(int G, int hd) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_GQA"); on = !(e && *e == '0'); }
    return on && hd >= 4 && hd <= 256 && hd % 4 == 0 && (G == 2 || G == 4 || G == 6 || G == 8 || G == 12 || G == 16) ? G : 0;
}
/* cc_attn_decg_k's scores: two threads a position, COLI_CUDA_ATTN_DEC_TPP (0, 1, 2 or 4) sets it.
 * One layer after 18K positions in float16 on an RTX PRO 4000 (tests/test_cuda_chain.cu's
 * COLI_CUDA_CHAIN_BENCH=adec), at 0 / 1 / 2 / 4: Qwen3.6's 16/2 heads of 256 115.0 / 128.1 /
 * 108.6 / 108.5 us, Flint's 32/4 of 128 140.5 / 146.2 / 122.1 / 121.9 */
static int cc_decg_tpp(void) {
    static int v = -2;
    if (v == -2) { const char *e = getenv("COLI_CUDA_ATTN_DEC_TPP"); v = e && (*e == '0' || *e == '1' || *e == '2' || *e == '4') ? *e - '0' : -1; }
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
                           int win, int ring, int hc, const int *sel = nullptr, int max_L = 256, const CcDgQ *dq = nullptr) {
    const CcDgQ qd = dq ? *dq : CcDgQ{nullptr, nullptr, 0, 0, 0};
    dim3 g((unsigned)p.KVH, (unsigned)nb, (unsigned)p.S);
    size_t sm = (size_t)G * (p.hd + 256) * sizeof(float), sms = 0;
    int tpp = cc_decg_tpp();
    if (tpp < 0) tpp = (max_L <= 64 && p.hd >= 16) ? 4 : 2;
    if (dq) {   /* the codes as they are: no staged copies. On AMD too: kc and vc are the codes then, which the
                 * float16 kernels below would read as halves */
        dim3 gq = g;
        switch (G) {
        case 2: coli_launch(cc_attn_decg_k<2, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        case 4: coli_launch(cc_attn_decg_k<4, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        case 6: coli_launch(cc_attn_decg_k<6, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        case 8: coli_launch(cc_attn_decg_k<8, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        case 12: coli_launch(cc_attn_decg_k<12, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        default: coli_launch(cc_attn_decg_k<16, KT, false, true>, gq, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
        }
        return;
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (win == 0 && ring == 0 && c->major >= 8 && cc_decg_stage<KT>(p, hc, sel, sm, &sms)) {
        /* the opt-in to sms bytes, once a size: a device that refuses it keeps the rows in place */
#define CC_DGS(G_) do { static size_t set_b; static int bad; \
            if (!bad && set_b < sms) { \
                if (cudaFuncSetAttribute(cc_attn_decg_k<G_, KT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sms) == cudaSuccess) set_b = sms; \
                else { (void)cudaGetLastError(); bad = 1; } } \
            if (!bad) { coli_launch(cc_attn_decg_k<G_, KT, true>, g, 256, sms, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); return; } } while (0)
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
#endif
    switch (G) {
    case 2: coli_launch(cc_attn_decg_k<2, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    case 4: coli_launch(cc_attn_decg_k<4, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    case 6: coli_launch(cc_attn_decg_k<6, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    case 8: coli_launch(cc_attn_decg_k<8, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    case 12: coli_launch(cc_attn_decg_k<12, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    default: coli_launch(cc_attn_decg_k<16, KT>, g, 256, sm, c->stream, q, kc, vc, xs, p, nb, win, ring, hc, tpp, sel, qd); break;
    }
}
template <typename KT>
/* dq: a decode step's rows over a 4-bit cache's codes as they are (kc and vc those codes, cc_attn_decg_k's QK form), -1
 * where that form is not the one these rows would take (the caller's float16 copies then) */
static int cc_attn_t(CcBuf *q, CcBuf *kc, CcBuf *vc, CcBuf *o, CcBuf *gate, CcBuf *sel, const CcAttn *p, const CcDgQ *dq = nullptr) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !q || !kc || !vc || !o || !p || p->S < 1 || p->H < 1 || p->KVH < 1 || p->H % p->KVH || p->hd < 1 || p->hd > 256) return 0;
    if (p->has_gate && !gate) return 0;
    if (p->sel_row > 0 && !sel) return 0;
    /* has_gate 2: the output rotated back, then gated (kvq's mode 4), only where cc_attn_w4 takes the rows; -1 elsewhere,
     * the caller then attends with has_gate 0 and rotates apart */
    if (p->has_gate == 2) {
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        static int w4r = -1;
        if (w4r < 0) { const char *e = getenv("COLI_CUDA_ATTN_W4"); w4r = !(e && *e == '0'); }
        const char *fe = getenv("COLI_CUDA_CHAIN_FLASH"), *te = getenv("COLI_CUDA_ATTN_SEL_TC");
        const int fl2 = fe && *fe ? atoi(fe) : 16, G2 = p->H / p->KVH, nbk = (p->pos_base + p->S - 1) / 4 + 1;
        if (dq || !w4r || (te && *te == '0') || fl2 <= 0 || p->S < fl2 || p->sel_row <= 0 || p->hd != 256 || G2 % 4 || G2 > 16 ||
            (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4 || !cc_w11_able(c) || nbk > CC_W4_NB || c->qsa_R <= 0 ||
            c->qsa_R % 4) return -1;
#else
        return -1;
#endif
    }
    if (dq && (p->S > CC_ATTN_DEC_ROWS || p->sel_row < 2 || c->device_profile)) return -1;
    /* a prompt chunk's plain causal attention on the tensor cores (cc_attn_fk), from
     * COLI_CUDA_CHAIN_FLASH rows (16; 0 = never): sm_70 and later, head dim 64, 128 or 256,
     * the query heads of a kv head dividing 16, no selection list */
    static int fl = -1;
    if (fl < 0) { const char *e = getenv("COLI_CUDA_CHAIN_FLASH"); fl = e && *e ? atoi(e) : 16; if (fl < 0) fl = 0; }
    const auto read_decode_setting = [] {
        const char *e = getenv("COLI_CUDA_ATTN_DEC");
        return !(e && *e == '0');
    };
    static int plain_dec = -1, profiled_dec = -1;
    int &dec = c->device_profile ? profiled_dec : plain_dec;
    if (c->device_profile && (dec < 0 || (cc_uses_feature(c, Q36_LONG_ATTN) &&
        (getenv("COLI_CUDA_CHAIN_TEST") || getenv("COLI_CUDA_CHAIN_BENCH")))))
        dec = read_decode_setting();
    const bool long_turn = cc_uses_feature(c, Q36_LONG_ATTN) && p->sel_row <= 0 && p->pos_base >= 2048;
    int G = p->H / p->KVH;
    bool ordered_long = false;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
    if (dq && fl > 0 && p->S >= fl) return -1;
    const int max_dec_rows = long_turn && !ordered_long ? 64 : CC_ATTN_DEC_ROWS;
    const bool dec_long = dec && long_turn && !ordered_long && p->S <= max_dec_rows;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
    /* a decode's or a verify's rows over many positions: split over them */
    if (dec < 0) dec = read_decode_setting();
    int last = p->pos_base + p->S;
    /* only where a prompt chunk takes cc_attn_fk (f16 on the tensor cores): elsewhere a row's
     * bits do not depend on how a forward is cut into steps, and a prefix resumed answers as
     * the prompt recomputed does */
    int fk = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
    if (dec && (p->sel_row <= 0 ? fk : lists) && p->S <= max_dec_rows && last >= CC_ATTN_DEC_MIN) {
        /* each row as a decode step of it alone: its own blocks of positions (cc_attn_dec_len),
         * and the rows whose positions are fewer than CC_ATTN_DEC_MIN through cc_attn_k */
        int k = CC_ATTN_DEC_MIN - (p->pos_base + 1);
        if (dq && k > 0) return -1;
        if (k > 0) {
            CcAttn a = *p; a.S = k;
            coli_launch(cc_attn_k<KT>, dim3((unsigned)p->H, (unsigned)k), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, a, 0, nullptr, 0, 0);
            if (!launched(c, "attn")) return 0;
            CcAttn b = *p; b.S -= k; b.pos_base += k; b.q_off += k * p->q_row; b.o_off += k * p->o_row; b.g_off += k * p->g_row;
            if (b.sel_row > 0) b.sel_off += k * p->sel_row;
            return cc_attn_t<KT>(q, kc, vc, o, gate, sel, &b);
        }
        /* a KV head's query heads a block where cc_attn_decg_k takes them (offsets of whole float4s):
         * its rule counts four blocks a KV head */
        int gq = p->k_off % 4 == 0 && p->v_off % 4 == 0 ? cc_decg_heads(G, p->hd) : 0, hc = gq ? 4 * p->KVH : p->H, nb = 1, max_L = 32;
        if (dq && !gq) return -1;
        for (int r = 0; r < p->S; r++) {
            int n = p->pos_base + r + 1, L = cc_attn_dec_len(n, hc), m = (n + L - 1) / L;
            if (L > max_L) max_L = L;
            if (p->sel_row > 0) {   /* a list's length is the device's: the most blocks any length up to the row's can take
                                     * (a row without a list, -1, its causal positions: m above) */
                int nl = n < p->sel_row - 1 ? n : p->sel_row - 1, F = 1024 / hc > 1 ? 1024 / hc : 1, a = (nl + 63) / 64;
                int ml = a < F ? a : F;
                int F32 = 512 / hc;
                if (F32 > 0) { int a32 = (nl + 31) / 32; int m32 = a32 < F32 ? a32 : F32; if (m32 > ml) ml = m32; }
                if ((nl + 255) / 256 > ml) ml = (nl + 255) / 256;
                if (ml > m) m = ml;
                if (nl > 0 && cc_attn_dec_len(nl, hc) > max_L) max_L = cc_attn_dec_len(nl, hc);
            }
            if (m > nb) nb = m;
        }
        size_t need = (size_t)p->S * p->H * nb * (p->hd + 2) * sizeof(float);
        if (need > c->adec_bytes) {   /* rare: the context past what it was; the frames before done first */
            if (c->adec) {   /* retired, not freed: the frames before may still read it, and a sync here can deadlock a hybrid layer */
                if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "attn scratch")) return 0; cc_adec_reap(c); }
                c->adec_old[c->adec_n_old++] = c->adec;
            }
            c->adec = nullptr; c->adec_bytes = 0;
            size_t want = need + need / 2;
            if (cudaMalloc((void **)&c->adec, want) == cudaSuccess) c->adec_bytes = want;
            else { c->adec = nullptr; (void)cudaGetLastError(); }
        }
        if (c->adec) {
            if (gq) cc_decg_launch(c, gq, fp(q), kvp<KT>(kc), kvp<KT>(vc), c->adec, *p, nb, 0, 0, hc, lists ? sp : nullptr, max_L, dq);
            else coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)nb, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 0, nb, 0, nullptr, 0, 0, 0, lists ? sp : nullptr);
            coli_launch(cc_attn_dec_k<KT>, dim3((unsigned)p->H, (unsigned)p->S), 256, 0, c->stream,
                fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), c->adec, *p, 1, nb, 0, nullptr, 0, 0, hc, lists ? sp : nullptr);
            return launched(c, "attn (positions in blocks)");
        }
    }
    if (dq) return -1;
    /* a prompt chunk's rows with a selection list on the tensor cores (cc_attn_f2 with sel, head dim
     * 256), from COLI_CUDA_CHAIN_FLASH rows: the lists' positions ascending, as cc_qsa writes them.
     * cc_attn_gk took 15.9 ms of a 2048-row chunk of Qwen3.8's on an RTX PRO 4000 (CUDA cores, f32).
     * COLI_CUDA_ATTN_SEL_TC=0 keeps cc_attn_gk below. Not bit-identical to it (f16 operands, one pass) */
    int stc = 1;   /* read each call, as COLI_CUDA_ATTN_DEC_SEL */
    { const char *e = getenv("COLI_CUDA_ATTN_SEL_TC"); stc = !(e && *e == '0'); }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
    /* or a block per (row, kv head) over the row's own list (cc_attn_sg) from float16 copies: only with
     * COLI_CUDA_ATTN_SG=2 (read each call; the tests' bits of attn_q's). From float16 rows it reads 4x the bytes of a
     * 4-bit cache's codes and lost to cc_attn_f2's shared tiles (8.2 s against 7.4 of an 88K prompt) */
    const char *sge = getenv("COLI_CUDA_ATTN_SG");
    const int sg = sge && *sge == '2';
    if (sg && stc && fl > 0 && p->S >= fl && p->sel_row > 0 && p->hd == 256 && G <= 16 && sizeof(KT) == 2 && c->major >= 8 &&
        p->q_seg % 4 == 0 && p->q_off % 4 == 0 && p->q_row % 4 == 0 && (p->k_off | p->v_off) % 4 == 0) {
        coli_launch(cc_attn_sg<0, 0, KT>, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream, fp(q), (const void *)kvp<KT>(kc), (const void *)kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
        return launched(c, "attn (tensor cores, a row's selection list)");
    }
    if (stc && fl > 0 && p->S >= fl && p->sel_row > 0 && p->hd == 256) {   /* the union packed first (cc_attn_sel_pack) */
        const int pk = cc_attn_sel_pack<KT>(c, q, kc, vc, o, gate, p, G, sp);
        if (pk) return pk > 0;
    }
    if (stc && fl > 0 && p->S >= fl && p->sel_row > 0 && p->hd == 256 && cc_attn_f2_go<KT>(c, q, kc, vc, o, gate, p, G, 0, nullptr, 0, 0, sp))
        return launched(c, "attn (tensor cores, a selection list)");
#else
    if (stc && fl > 0 && p->S >= fl && p->sel_row > 0 && p->hd == 256 && G <= 16 && (p->q_off | p->q_row | p->q_seg | p->k_off | p->v_off) % 4 == 0 &&
        cc_w11_able(c)) {
        /* COLI_CUDA_ATTN_W4 (on): four rows a block over their lists' union (cc_attn_w4), the lists' blocks a multiple of
         * four positions and up to CC_W4_NB blocks of four */
        static int w4 = -1;
        if (w4 < 0) { const char *e = getenv("COLI_CUDA_ATTN_W4"); w4 = !(e && *e == '0'); }
        const int nbk = (p->pos_base + p->S - 1) / 4 + 1;
        if (w4 && G % 4 == 0 && G <= 16 && nbk <= CC_W4_NB && c->qsa_R > 0 && c->qsa_R % 4 == 0) {
            const dim3 g4((unsigned)p->KVH, (unsigned)((p->S + 3) / 4));
            const size_t w4b = (size_t)((nbk + 7) / 8) * 4;   /* the union's words (cc_attn_w4's memw) */
            if (p->has_gate == 2) {
                if (G == 4) coli_launch((cc_attn_w4<KT, 1, true>), g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
                else if (G == 8) coli_launch((cc_attn_w4<KT, 2, true>), g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
                else if (G == 12) coli_launch((cc_attn_w4<KT, 3, true>), g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
                else coli_launch((cc_attn_w4<KT, 4, true>), g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
                return launched(c, "attn (matrix cores, four rows over their lists, rotated back)");
            }
            if (G == 4) coli_launch(cc_attn_w4<KT, 1>, g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
            else if (G == 8) coli_launch(cc_attn_w4<KT, 2>, g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
            else if (G == 12) coli_launch(cc_attn_w4<KT, 3>, g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
            else coli_launch(cc_attn_w4<KT, 4>, g4, 256, w4b, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
            return launched(c, "attn (matrix cores, four rows over their lists)");
        }
        coli_launch(cc_attn_w11<KT>, dim3((unsigned)p->KVH, (unsigned)p->S), 128, 0, c->stream, fp(q), kvp<KT>(kc), kvp<KT>(vc), fpw(o), fp(gate), sp, *p, G);
        return launched(c, "attn (matrix cores, a selection list)");
    }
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
static inline CcSnapAt cc_snap_at(const CcCtx *c, const CcBuf *snap, int off, int n) {
    CcSnapAt a = {};
    if (n > 0 && n <= CC_SNAP_AT && snap && snap->h && !c->capturing)
        memcpy(a.at, (const float *)snap->h + off, (size_t)n * sizeof a.at[0]);
    return a;
}
static int cc_dnconv(CcBuf *in, CcBuf *w, CcBuf *ring, CcBuf *out, CcBuf *snap, const CcDnConv *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !in || !w || !ring || !out || !p || p->S < 1 || p->CD < 1 || p->CK < 2 || p->CK > 9) return 0;
    if ((p->snap_row >= 0 || p->snap_n > 0) && !snap) return 0;
    if (p->snap_n > 0 && (p->snap_row >= 0 || p->snap_n > p->S || p->snap_off % 2 || ((size_t)p->snap_off + 2 * (size_t)p->snap_n) * 4 > snap->bytes)) return 0;
    if (p->snap_n > 0 && c->down_seq != c->down_joined && !cc_join_down(c)) return 0;
    if (cc_uses_feature(c, Q36_DNCONV) && p->order != 2 && p->snap_n == 0)
        return cc_dnconv_tiled(in, w, ring, out, snap, p);
    if (p->S > 16 && p->S < 65536 && p->snap_n == 0) {   /* a prompt's rows apart, then the ring past them */
        if (cc_dnconv_run_on() && p->CK == 4 && p->order != 2 && p->CD % 4 == 0 && ((p->in_off | p->in_row | p->out_off | p->out_row) & 3) == 0) {
            dim3 g((unsigned)((p->CD / 4 + 127) / 128), (unsigned)((p->S + CC_DNCONV_RUN - 1) / CC_DNCONV_RUN));
            coli_launch(cc_dnconv_run_k, g, 128, 0, c->stream, fp(in), fp(w), fp(ring), fpw(out), *p);
        } else {
            dim3 g((unsigned)((p->CD + 127) / 128), (unsigned)p->S);
            coli_launch(cc_dnconv_rows_k, g, 128, 0, c->stream, fp(in), fp(w), fp(ring), fpw(out), *p);
        }
        coli_launch(cc_dnconv_ring_k, grid1((size_t)p->CD, 128), 128, 0, c->stream, fp(in), fpw(ring), fpw(snap), *p);
        return launched(c, "dnconv");
    }
    if (p->snap_n > 0) coli_launch(cc_dnconv_k<true>, grid1((size_t)p->CD, 64), 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p, cc_snap_at(c, snap, p->snap_off, p->snap_n));
    else coli_launch(cc_dnconv_k<false>, grid1((size_t)p->CD, 64), 64, 0, c->stream, fp(in), fp(w), fpw(ring), fpw(out), fpw(snap), *p, CcSnapAt{});
    return launched(c, "dnconv");
}
/* fc, ring: cv the raw rows, the convolution (CcDnConv fc, its ring) taken in the preparation and the recurrence
 * (cc_dnconv_rec): only the quad form, -1 elsewhere before anything is launched */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
/* cc_dnnorm_k of a prompt chunk's rows with their f16 copy where the next f16 GEMM of y reads it (coli_cuda_pfg_x_publish),
 * y then that matmul's x unchanged (g_mm_last): the out projection's conversion not run, the same halves (a 10675-token
 * prompt on a Radeon 8060S 4.30 -> 4.28 s, six pairs). COLI_CUDA_DNNORM_PUB=0: the conversion */
static int cc_dnnorm_pub(CcCtx *c, const float *zz, const float *pr, float *yy, const CcDnRec *p) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DNNORM_PUB"); on = !(e && *e == '0'); }
    const int I = p->VH * p->VD;
    int ldh = 0;
    __half *yh = on && p->y_off == 0 && p->y_row == I ? (__half *)coli_cuda_pfg_x_publish(c->stream, yy, p->S, I, &ldh) : nullptr;
    coli_launch(cc_dnnorm_k, (unsigned)((p->S * p->VH + 3) / 4), 128, 0, c->stream, zz, pr, yy, *p, yh, ldh);
    if (!launched(c, "dnrec norm")) return 0;
    if (yh) g_mm_last = {yy, p->S, I, t_cc_seq, c->stream};   /* the next matmul of y: its f16 copy is there */
    return 1;
}
#endif
static int cc_dnrec_x(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p,
                      const CcDnConv *fc, CcBuf *ring) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !cv || !ab || !z || !st || !prm || !y || !p || p->S < 1 || p->VH < 1 || p->KH < 1 || p->VH % p->KH ||
        p->VD < 1 || p->VD > 128) return 0;
    if ((p->snap_row >= 0 || p->snap_n > 0) && !snap) return 0;
    if (p->snap_n > 0 && (p->snap_row >= 0 || p->snap_n > p->S || p->snap_off % 2 || ((size_t)p->snap_off + 2 * (size_t)p->snap_n) * 4 > snap->bytes)) return 0;
    if (p->snap_n > 0 && c->down_seq != c->down_joined && !cc_join_down(c)) return 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    /* COLI_CUDA_DNREC_VSPLIT (on under HIP): a decode step's or a verify's rows over VD / 32 blocks a head
     * (cc_dnrec_vs_k, then cc_dnrec_vnorm_k), cc_dnrec_k's bits. Radeon 8060S (gfx1151), Qwen3.8 Flash Next: a verify of
     * three rows 1.44-1.46 -> 1.32-1.36 of a one-row forward */
    static int vsplit = -1;
    if (vsplit < 0) { const char *e = getenv("COLI_CUDA_DNREC_VSPLIT"); vsplit = !(e && *e == '0'); }
    if (fc && (p->S < CC_DNREC_ROWS || p->snap_n > 0)) return -1;
    if (vsplit && p->S < CC_DNREC_ROWS && KD >= 4 && KD <= 128 && y != z && y != cv) {
        const float *a = fp(cv), *b = fp(ab), *zz = fp(z), *pr = fp(prm);
        float *s = fpw(st), *yy = fpw(y), *sn = (p->snap_row >= 0 || p->snap_n > 0) ? fpw(snap) : nullptr;
        const dim3 gv((unsigned)p->VH, (unsigned)((p->VD + 31) / 32));
#define CC_DV(KD_) do { if (p->snap_n > 0) coli_launch(cc_dnrec_vs_k<KD_, true>, gv, 32, 0, c->stream, a, b, s, pr, yy, sn, *p); \
                        else coli_launch(cc_dnrec_vs_k<KD_, false>, gv, 32, 0, c->stream, a, b, s, pr, yy, sn, *p); } while (0)
        static int vsg = -1;
        if (vsg < 0) { const char *e = getenv("COLI_CUDA_DNREC_VSG"); vsg = e && *e ? atoi(e) : 4; }
        if (KD == 128 && (vsg == 4 || vsg == 8)) {
            if (vsg == 8) {
                if (p->snap_n > 0) coli_launch(cc_dnrec_vsg_k<128, 8, true>, gv, dim3(32, 8), 0, c->stream, a, b, s, pr, yy, sn, *p);
                else coli_launch(cc_dnrec_vsg_k<128, 8, false>, gv, dim3(32, 8), 0, c->stream, a, b, s, pr, yy, sn, *p);
            } else {
                if (p->snap_n > 0) coli_launch(cc_dnrec_vsg_k<128, 4, true>, gv, dim3(32, 4), 0, c->stream, a, b, s, pr, yy, sn, *p);
                else coli_launch(cc_dnrec_vsg_k<128, 4, false>, gv, dim3(32, 4), 0, c->stream, a, b, s, pr, yy, sn, *p);
            }
        } else switch (KD) {
        case 4: CC_DV(4); break;   case 8: CC_DV(8); break;   case 16: CC_DV(16); break;
        case 32: CC_DV(32); break; case 64: CC_DV(64); break; case 128: CC_DV(128); break;
        default: return 0;
        }
#undef CC_DV
        if (!launched(c, "dnrec vsplit")) return 0;
        /* the rows right after a prompt chunk's first rows whose f16 copy the recurrence published (cc_dnrec_gdn_k's, the chunk
         * split where the answer's snapshot is taken): the rest's written after them, the out projection's conversion not run
         * (COLI_CUDA_DNNORM_PUB=0: the conversion) */
        static int pub = -1;
        if (pub < 0) { const char *e = getenv("COLI_CUDA_DNNORM_PUB"); pub = !(e && *e == '0'); }
        const int I = p->VH * p->VD, S0 = g_mm_last.S;
        int ldh = 0;
        __half *yh = pub && p->y_row == I && g_mm_last.x == yy && g_mm_last.st == c->stream && g_mm_last.I == I &&
                     (size_t)p->y_off == (size_t)S0 * I ? (__half *)coli_cuda_pfg_x_extend(c->stream, yy, S0, S0 + p->S, I, &ldh) : nullptr;
        coli_launch(cc_dnrec_vnorm_k, dim3((unsigned)p->VH, (unsigned)p->S), 128, 0, c->stream, zz, pr, yy, *p,
                    yh ? yh + (size_t)S0 * ldh : nullptr, ldh);
        if (!launched(c, "dnrec vnorm")) return 0;
        if (yh) g_mm_last = {yy, S0 + p->S, I, t_cc_seq, c->stream};
        return 1;
    }
#endif
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
    /* sm 7.0: the rows that would take cc_dnrec_k (or cc_dnrec_prepared_k) go to cc_dnrec_dec_k, the state in
     * registers (COLI_CUDA_DNREC_DEC=0: dev's kernels). Its float4s need the offsets below in fours; the buffers'
     * bases are cudaMalloc's, 256-byte aligned */
    static int dec_on = -1, dec_rows_on = -1;
    if (dec_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_DEC"); dec_on = !(e && *e == '0'); }
    if (dec_rows_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_ROWS"); dec_rows_on = !(e && *e == '0'); }
    if (c->major == 7 && c->minor == 0 && dec_on && (KD == 64 || KD == 128) && p->VD % 4 == 0 && p->st_off % 4 == 0 &&
        p->cv_off % 4 == 0 && p->cv_row % 4 == 0 && p->Ktot % 4 == 0 && (p->snap_row < 0 || p->snap_off % 4 == 0) &&
        (p->snap_n > 0 || p->S < CC_DNREC_ROWS || !dec_rows_on)) {
        const float *a = fp(cv), *b = fp(ab), *zz = fp(z), *pr = fp(prm);
        float *s = fpw(st), *yy = fpw(y), *sn = fpw(snap);
#define CC_DD(KD_) do { if (p->snap_n > 0) coli_launch(cc_dnrec_dec_k<KD_, true>, (unsigned)p->VH, 256, 0, c->stream, a, b, zz, s, pr, yy, sn, *p, cc_snap_at(c, snap, p->snap_off, p->snap_n)); \
                        else coli_launch(cc_dnrec_dec_k<KD_, false>, (unsigned)p->VH, 256, 0, c->stream, a, b, zz, s, pr, yy, sn, *p, CcSnapAt{}); } while (0)
        if (KD == 64) CC_DD(64); else CC_DD(128);
#undef CC_DD
        return launched(c, "dnrec dec");
    }
#endif
    const bool prepare_recurrence = cc_uses_feature(c, Q36_DNREC) && p->snap_n == 0 && KD == 128 && p->VD == 128;
    if (fc && prepare_recurrence) return -1;
    if (prepare_recurrence && p->S < CC_DNREC_ROWS)
        return cc_dnrec_prepared(cv, ab, z, st, prm, y, snap, p);
    const float *a = fp(cv), *b = fp(ab), *zz = fp(z), *pr = fp(prm);
    float *s = fpw(st), *yy = fpw(y), *sn = fpw(snap);
    if (p->snap_n > 0) goto one;   /* a verify's rows with their copies: one block a head, the rows in order */
    static int rows_on = -1;
    if (rows_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_ROWS"); rows_on = !(e && *e == '0'); }
#if !(defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))   /* HIP keeps cc_dnrec_rows_k */
    if (fc) return -1;
    static int split_on = -1;
    if (split_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_SPLIT"); split_on = !(e && *e == '0'); }
    /* COLI_CUDA_DNREC_SPLIT=0: cc_dnrec_rows_k. COLI_CUDA_DNREC_CFG=PC (tests): P threads over C columns */
    static int cfg = -1;
    if (cfg < 0) { const char *e = getenv("COLI_CUDA_DNREC_CFG"); cfg = e ? atoi(e) : 84; }
    if (rows_on && split_on && p->S >= CC_DNREC_ROWS && (KD == 64 || KD == 128) && p->VD % 4 == 0 &&
        p->cv_row % 4 == 0 && p->cv_off % 4 == 0 && p->Ktot % 4 == 0) {
        const int P = cfg / 10, C = cfg % 10, cb = 128 / (P ? P : 1) * C;   /* a block's columns */
        const size_t nq = (size_t)p->S * 2 * p->KH * KD, nbd = (size_t)p->S * p->VH * 2;
        const size_t need = (nq + nbd) * sizeof(float);
        float *qk = nullptr;
        int qk_tmp = 0;
        if (need <= c->dn_scr_bytes && c->dn_scr) {
            qk = c->dn_scr;
        } else {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            bool capturing = cudaStreamIsCapturing(c->stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
            if (capturing) (void)cudaGetLastError();
            if (!capturing && (!c->dn_scr || c->adec_n_old < 4)) {
                float *np = nullptr;
                if (cudaMalloc((void **)&np, need) == cudaSuccess) {
                    if (c->dn_scr) c->adec_old[c->adec_n_old++] = c->dn_scr;
                    c->dn_scr = np;
                    c->dn_scr_bytes = need;
                    qk = np;
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (!qk) {
                if (cudaMallocAsync((void **)&qk, need, c->stream) != cudaSuccess) { (void)cudaGetLastError(); goto rows; }
                qk_tmp = 1;
            }
        }
        {
            const int nvb = (p->S * 2 * p->KH + 3) / 4, nbb = (p->S * p->VH + 127) / 128;
            /* The tiled recurrence prepares the same q/k and beta/decay arrays in a different grid.
             * Keep the standard split-column dot products and sequential state updates. */
            /* the chunks on the tensor cores, q and k normalised in their preparation (no cc_dnprep_k) where it takes them */
            int tc = !prepare_recurrence && cc_dntc_raw_on() && cc_dntc_run(c, a, b, pr, qk, s, yy, p, KD, 1);
            if (tc) {}
            else if (prepare_recurrence) cc_dnrec_prep_k<<<grid1((size_t)p->S * 2 * p->KH, 8), 256, 0, c->stream>>>(a, b, pr, qk, *p);
            else coli_launch(cc_dnprep_k, (unsigned)(nvb + nbb), 128, 0, c->stream, a, b, pr, qk, qk + nq, KD, nvb, *p);
            if (!tc) tc = !prepare_recurrence && cc_dntc_run(c, a, b, pr, qk, s, yy, p, KD);
            const int vpk = tc ? 0 : cc_dnrec_kh_vpk(p, KD);   /* a key head's value heads together where every block fits at once */
            const dim3 gk((unsigned)(p->KH * (p->VD / CC_KH_CB))), bk(CC_KH_CB, CC_KH_RG);
            dim3 g((unsigned)p->VH, (unsigned)((p->VD + cb - 1) / cb));
            #define CC_DS(P_, C_) do { if (KD == 64) coli_launch(cc_dnrec_split_k<64, 16, P_, C_>, g, 128, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p); \
                                        else coli_launch(cc_dnrec_split_k<128, 16, P_, C_>, g, 128, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p); } while (0)
            if (tc) {}
            else if (vpk == 1) coli_launch(cc_dnrec_kh_k<1>, gk, bk, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p);
            else if (vpk == 2) coli_launch(cc_dnrec_kh_k<2>, gk, bk, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p);
            else if (vpk == 3) coli_launch(cc_dnrec_kh_k<3>, gk, bk, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p);
            else if (vpk == 4) coli_launch(cc_dnrec_kh_k<4>, gk, bk, 0, c->stream, a, qk, qk + nq, s, yy, sn, *p);
            else switch (cfg) {
            case 81: CC_DS(8, 1); break;   case 82: CC_DS(8, 2); break;   case 84: CC_DS(8, 4); break;
            case 162: CC_DS(16, 2); break; case 41: CC_DS(4, 1); break;
            case 42: CC_DS(4, 2); break;   default: CC_DS(8, 4); break;
            }
            #undef CC_DS
            if (qk_tmp) (void)cudaFreeAsync(qk, c->stream);
        }
        if (!launched(c, "dnrec split")) return 0;
        if (prepare_recurrence) cc_dnrec_norm_k<1><<<grid1((size_t)p->S * p->VH, 8), 256, 0, c->stream>>>(zz, pr, yy, *p);
        else coli_launch(cc_dnnorm_k, (unsigned)((p->S * p->VH + 3) / 4), 128, 0, c->stream, zz, pr, yy, *p, (__half *)nullptr, 0);
        return launched(c, "dnrec norm");
    }
rows:
#endif
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    /* COLI_CUDA_DNREC_QUAD (on): a prompt chunk's rows four lanes a column (cc_dnrec_quad_k), q and k prepared once
     * (cc_dnprep_k) in the persistent scratch, the gated norm after it (cc_dnnorm_k) */
    static int quad_on = -1;
    if (quad_on < 0) { const char *e = getenv("COLI_CUDA_DNREC_QUAD"); quad_on = !(e && *e == '0'); }
    if (fc && !(rows_on && quad_on && KD == 128 && p->VD % 32 == 0 && p->Ktot % 4 == 0)) return -1;
    if (rows_on && quad_on && p->S >= CC_DNREC_ROWS && KD == 128 && p->VD % 32 == 0 && p->Ktot % 4 == 0) {
        const size_t nq = (size_t)p->S * 2 * p->KH * KD, nbd = (size_t)p->S * p->VH * 2, need = (nq + nbd) * sizeof(float);
        if (need > c->dn_scr_bytes || !c->dn_scr) {
            const bool capturing = c->capturing;
            float *np = nullptr;
            if (!capturing && (!c->dn_scr || c->adec_n_old < 4) && cudaMalloc((void **)&np, need) == cudaSuccess) {
                if (c->dn_scr) c->adec_old[c->adec_n_old++] = c->dn_scr;
                c->dn_scr = np; c->dn_scr_bytes = need;
            } else (void)cudaGetLastError();
        }
        if (need <= c->dn_scr_bytes && c->dn_scr) {
            float *qk = c->dn_scr;
            const int nvb = (p->S * 2 * p->KH + 3) / 4, nbb = (p->S * p->VH + 127) / 128;
            const unsigned gq = (unsigned)(p->VH * (p->VD / 32));
            static int dpp = -1;
            if (dpp < 0) { const char *e = getenv("COLI_CUDA_DNREC_DPP"); dpp = !(e && *e == '0'); }
            const float *qa = qk, *ba = qk + nq;
            if (fc) {
                const float *rg = fp(ring);
                coli_launch(cc_dnprep_conv_k, (unsigned)(nvb + nbb), 128, 0, c->stream, a, rg, b, pr, qk, qk + nq, nvb, *p, *fc);
                static int gdn = -1;   /* COLI_CUDA_DNREC_GDN=0: four blocks a head, the norm after (cc_dnrec_quad_k) */
                if (gdn < 0) { const char *e = getenv("COLI_CUDA_DNREC_GDN"); gdn = !(e && *e == '0'); }
                if (gdn && dpp && p->VD == 128 && p->Ktot % 4 == 0 && p->cv_off % 4 == 0 && p->cv_row % 4 == 0 &&
                    p->z_off % 4 == 0 && p->z_row % 4 == 0) {
                    static int pub = -1;
                    if (pub < 0) { const char *e = getenv("COLI_CUDA_DNNORM_PUB"); pub = !(e && *e == '0'); }
                    const int I = p->VH * p->VD;
                    int ldh = 0;
                    __half *yh = pub && p->y_off == 0 && p->y_row == I ? (__half *)coli_cuda_pfg_x_publish(c->stream, yy, p->S, I, &ldh) : nullptr;
                    coli_launch(cc_dnrec_gdn_k, (unsigned)p->VH, 256, 0, c->stream, a, qa, ba, s, yy, rg, pr, *p, *fc, zz, yh, ldh);
                    if (!launched(c, "dnrec gdn")) return 0;
                    if (yh) g_mm_last = {yy, p->S, I, t_cc_seq, c->stream};
                } else {
                if (dpp) coli_launch((cc_dnrec_quad_k<false, true, true>), gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, rg, pr, *fc);
                else coli_launch((cc_dnrec_quad_k<false, false, true>), gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, rg, pr, *fc);
                if (!launched(c, "dnrec quad, convolved")) return 0;
                if (!cc_dnnorm_pub(c, zz, pr, yy, p)) return 0;
                }
                coli_launch(cc_dnconv_ring_k, grid1((size_t)fc->CD, 128), 128, 0, c->stream, a, fpw(ring), (float *)nullptr, *fc);
                return launched(c, "dnconv ring");
            }
            coli_launch(cc_dnprep_k, (unsigned)(nvb + nbb), 128, 0, c->stream, a, b, pr, qk, qk + nq, KD, nvb, *p);
            if (p->snap_row >= 0) {
                if (dpp) coli_launch(cc_dnrec_quad_k<true, true>, gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, (const float *)nullptr, (const float *)nullptr, CcDnConv{});
                else coli_launch(cc_dnrec_quad_k<true, false>, gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, (const float *)nullptr, (const float *)nullptr, CcDnConv{});
            } else if (dpp) coli_launch(cc_dnrec_quad_k<false, true>, gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, (const float *)nullptr, (const float *)nullptr, CcDnConv{});
            else coli_launch(cc_dnrec_quad_k<false, false>, gq, 128, 0, c->stream, a, qa, ba, s, yy, sn, *p, (const float *)nullptr, (const float *)nullptr, CcDnConv{});
            if (!launched(c, "dnrec quad")) return 0;
            return cc_dnnorm_pub(c, zz, pr, yy, p);
        }
    }
#endif
    if (fc) return -1;   /* the quad form's scratch not had: nothing launched */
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
#define CC_DR(KD_) do { if (p->snap_n > 0) coli_launch(cc_dnrec_k<KD_, true>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p, cc_snap_at(c, snap, p->snap_off, p->snap_n)); \
                        else coli_launch(cc_dnrec_k<KD_, false>, (unsigned)p->VH, 128, 0, c->stream, a, b, zz, s, pr, yy, sn, *p, CcSnapAt{}); } while (0)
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
static int cc_dnrec(int KD, CcBuf *cv, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y, CcBuf *snap, const CcDnRec *p) {
    return cc_dnrec_x(KD, cv, ab, z, st, prm, y, snap, p, nullptr, nullptr);
}
/* dnconv_rec: dnconv (cp, order 1, CK 4, w in prm) then dnrec (p) of a prompt chunk's rows in fewer passes: the convolved
 * rows not written, each value convolved where the preparation and the recurrence read it, the ring after (the same
 * bits): a 10675-token prompt on a Radeon 8060S 4.37 -> 4.34 s. 1 done, 0 failed, -1 not taken (nothing launched).
 * COLI_CUDA_DNCONV_FUSE=0: never */
static int cc_dnconv_rec(int KD, CcBuf *in, CcBuf *ring, CcBuf *ab, CcBuf *z, CcBuf *st, CcBuf *prm, CcBuf *y,
                         const CcDnConv *cp, const CcDnRec *p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_DNCONV_FUSE"); on = !(e && *e == '0'); }
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!on || !c || !in || !ring || !cp || !p || cp->S != p->S || cp->S <= 16 || cp->S >= 65536 || cp->CK != 4 || cp->order != 1 ||
        cp->snap_n || cp->snap_row >= 0 || p->snap_row >= 0 || p->snap_n || cp->in_off != p->cv_off || cp->in_row != p->cv_row ||
        cp->CD != 2 * p->Ktot + p->VH * p->VD || cc_uses_feature(c, Q36_DNCONV) || y == in || z == in) return -1;
    return cc_dnrec_x(KD, in, ab, z, st, prm, y, nullptr, p, cp, ring);
#else
    (void)KD; (void)in; (void)ring; (void)ab; (void)z; (void)st; (void)prm; (void)y; (void)cp; (void)p;
    return -1;
#endif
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
/* apply_norm_r: a prompt chunk's hyper-connection apply (CC_EW_HC_APPLY or CC_EW_COMBINE_HC_APPLY, cc_hcapply4_k's and
 * cc_combapply4_k's expressions) and the next read's norm_r over the rows it writes (cc_norm_wk's with CC_NORM_R), a
 * block a stream's segment: thread t's elements t + 256 k are cc_norm_wk's lane t & 31, group t >> 5, so its sums of
 * squares fold in that kernel's order (the same bits); the factor into r[g], the normed outputs' f16 into yh. The rows
 * read once, where the apply and the norm read them twice */
__global__ static void __launch_bounds__(256) cc_applynorm_r_k(float *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b,
                                                              const float *__restrict__ cv, const float *__restrict__ e, CcEw pe,
                                                              const float *__restrict__ w, CcNorm p, float *__restrict__ rout,
                                                              __half *__restrict__ yh) {
    COLI_PDL_WAIT();
    __shared__ float part_s[8][33];
    __shared__ float r_s;
    const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, mg = t >> 5;
    const int row = g / p.per_row, j = g - row * p.per_row;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
    const int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    const float av = a[pe.a_off + row * pe.C + j];
    const bool comb = pe.op == CC_EW_COMBINE_HC_APPLY;
    const float gg = comb && (pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f;
    float xv[8], acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int d = t + 256 * k;
        xv[k] = 0.f;
        if (d < p.D) {
            float tv;
            if (comb) {
                tv = 0.f;
                if (pe.flags & 1) tv = b[pe.b_off + row * pe.D + d];
                if (pe.flags & 2) tv = tv + gg * cv[pe.c_off + row * pe.D + d];
            } else tv = b[pe.b_off + row * pe.D + d];
            float yv = y[xb + d];
            yv += av * tv;
            y[xb + d] = yv;
            xv[k] = yv;
            float v = yv; acc += v * v;
        }
    }
    part_s[mg][lane] = acc;
    __syncthreads();
    if (mg == 0) {
        float pt[8];
        #pragma unroll
        for (int m = 0; m < 8; m++) pt[m] = part_s[m][lane];
        #pragma unroll
        for (int m = 0; m < 4; m++) pt[m] += pt[m + 4];
        #pragma unroll
        for (int m = 0; m < 2; m++) pt[m] += pt[m + 2];
        pt[0] += pt[1];
        float v = pt[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = v + __shfl_down_sync(0xffffffffu, v, off);
        const float tot = __shfl_sync(0xffffffffu, v, 0);
        const float r = 1.f / sqrtf(tot / (float)p.D + p.eps);
        if (lane == 0) { r_s = r; rout[g] = r; }
    }
    __syncthreads();
    const float r = r_s;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int d = t + 256 * k;
        if (d >= p.D) continue;
        const float wk = w[wb + d];
        const float wv = (p.flags & 1) ? 1.f + wk : wk;
        const float o = xv[k] * wv * r * p.post;
        yh[yb + d] = cc_h16(o);
    }
}
/* cc_applynorm_r_k four elements a thread (D a multiple of 4 up to 2048, every offset of whole float4s, the f16 rows' of
 * whole half quads): the rows read and written as float4s, kept in shared memory, the sums of squares from there in
 * cc_norm_wk's order (the same bits) */
template<typename YT>
__global__ static void __launch_bounds__(256) cc_applynorm_r4_k(YT *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b,
                                                               const float *__restrict__ cv, const float *__restrict__ e, CcEw pe,
                                                               const float *__restrict__ w, CcNorm p, float *__restrict__ rout,
                                                               __half *__restrict__ yh) {
    COLI_PDL_WAIT();
    __shared__ __align__(16) float ys[2048];
    __shared__ float part_s[8][33];
    __shared__ float r_s;
    const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, mg = t >> 5;
    const int row = g / p.per_row, j = g - row * p.per_row;
    const int xb = p.x_off + row * p.x_row + j * p.x_seg, yb = p.y_off + row * p.y_row + j * p.y_seg;
    const int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * p.D : 0);
    const float av = a[pe.a_off + row * pe.C + j];
    const bool comb = pe.op == CC_EW_COMBINE_HC_APPLY;
    const float gg = comb && (pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f;
    for (int d = 4 * t; d < p.D; d += 1024) {
        float4 tv;
        if (comb) {
            tv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (pe.flags & 1) tv = *reinterpret_cast<const float4 *>(b + pe.b_off + row * pe.D + d);
            if (pe.flags & 2) {
                const float4 c4 = *reinterpret_cast<const float4 *>(cv + pe.c_off + row * pe.D + d);
                tv.x = tv.x + gg * c4.x; tv.y = tv.y + gg * c4.y; tv.z = tv.z + gg * c4.z; tv.w = tv.w + gg * c4.w;
            }
        } else tv = *reinterpret_cast<const float4 *>(b + pe.b_off + row * pe.D + d);
        float4 yv = cc_ld4(y + xb + d);
        yv.x += av * tv.x; yv.y += av * tv.y; yv.z += av * tv.z; yv.w += av * tv.w;
        cc_st4(y + xb + d, yv);
        *reinterpret_cast<float4 *>(ys + d) = yv;
    }
    __syncthreads();
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int i = lane + 32 * mg + 256 * k;
        if (i < p.D) { const float v = ys[i]; acc += v * v; }
    }
    part_s[mg][lane] = acc;
    __syncthreads();
    if (mg == 0) {
        float pt[8];
        #pragma unroll
        for (int m = 0; m < 8; m++) pt[m] = part_s[m][lane];
        #pragma unroll
        for (int m = 0; m < 4; m++) pt[m] += pt[m + 4];
        #pragma unroll
        for (int m = 0; m < 2; m++) pt[m] += pt[m + 2];
        pt[0] += pt[1];
        float v = pt[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = v + __shfl_down_sync(0xffffffffu, v, off);
        const float tot = __shfl_sync(0xffffffffu, v, 0);
        const float r = 1.f / sqrtf(tot / (float)p.D + p.eps);
        if (lane == 0) { r_s = r; rout[g] = r; }
    }
    __syncthreads();
    const float r = r_s;
    const bool add1 = (p.flags & 1) != 0;
    for (int d = 4 * t; d < p.D; d += 1024) {
        const float4 wk = *reinterpret_cast<const float4 *>(w + wb + d), xv = *reinterpret_cast<const float4 *>(ys + d);
        const float o0 = xv.x * (add1 ? 1.f + wk.x : wk.x) * r * p.post, o1 = xv.y * (add1 ? 1.f + wk.y : wk.y) * r * p.post;
        const float o2 = xv.z * (add1 ? 1.f + wk.z : wk.z) * r * p.post, o3 = xv.w * (add1 ? 1.f + wk.w : wk.w) * r * p.post;
        __half2 h01 = __halves2half2(cc_h16(o0), cc_h16(o1)), h23 = __halves2half2(cc_h16(o2), cc_h16(o3));
        uint2 u;
        u.x = *reinterpret_cast<unsigned *>(&h01); u.y = *reinterpret_cast<unsigned *>(&h23);
        *reinterpret_cast<uint2 *>(yh + yb + d) = u;
    }
}
static int cc_apply_norm_r_on(void) {
    static int on = -1;   /* COLI_CUDA_APPLY_NORM_R=0: the apply, then norm_r */
    if (on < 0) { const char *e = getenv("COLI_CUDA_APPLY_NORM_R"); on = !(e && *e == '0'); }
    return on;
}
/* 1 done, 0 failed, -1 not taken (nothing launched): the apply pe (its rows where the norm p reads them), norm_r's
 * factors into r from r_off, the f16 outputs into xh (halves) from xh_off */
static int cc_apply_norm_r(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p,
                           CcBuf *r, size_t r_off, CcBuf *xh, size_t xh_off) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !y || !a || !b || !w || !p || !pe || !r || !xh || !cc_apply_norm_r_on()) return c ? -1 : 0;
    const bool comb = pe->op == CC_EW_COMBINE_HC_APPLY;
    if ((pe->op != CC_EW_HC_APPLY && !comb) || (comb && (((pe->flags & 2) && !cb) || ((pe->flags & 4) && !e) || !(pe->flags & 1))) ||
        (p->flags & ~CC_NORM_ADD1) || p->D < 1 || p->D > 8 * 256 || p->per_row != pe->C || p->D != pe->D || p->nseg < 1 ||
        p->nseg % p->per_row || pe->n != p->nseg * p->D || p->x_seg != p->D || p->x_row != pe->C * pe->D || p->x_off != pe->y_off)
        return -1;
    const int rows = p->nseg / p->per_row;
    if ((size_t)(pe->y_off + pe->n) * 4 > y->bytes || (r_off + (size_t)p->nseg) * 4 > r->bytes ||
        (xh_off + (size_t)p->y_off + (size_t)(rows - 1) * p->y_row + (size_t)(p->per_row - 1) * p->y_seg + p->D) * 2 > xh->bytes) return 0;
    static int vec = -1;   /* COLI_CUDA_EW_VEC=0: an element a thread here too */
    if (vec < 0) { const char *ev = getenv("COLI_CUDA_EW_VEC"); vec = !(ev && *ev == '0'); }
    const bool v4 = vec && p->D % 4 == 0 && p->x_off % 4 == 0 && p->x_row % 4 == 0 && p->w_off % 4 == 0 && pe->b_off % 4 == 0 &&
                    pe->c_off % 4 == 0 && (xh_off + (size_t)p->y_off) % 4 == 0 && p->y_row % 4 == 0 && p->y_seg % 4 == 0 &&
                    ((uintptr_t)fp(w) & 15) == 0 && ((uintptr_t)y->d & 15) == 0 && ((uintptr_t)fp(b) & 15) == 0 &&
                    (!cb || ((uintptr_t)fp(cb) & 15) == 0) && ((uintptr_t)fp(xh) & 7) == 0;
    if (y->half && !v4) { cc_half_trip(y); return 0; }   /* the BF16 streams: the four-value kernel only */
    if (v4 && y->half)
        coli_launch((cc_applynorm_r4_k<cc_bf16>), dim3((unsigned)p->nseg), 256, 0, c->stream, hpw(y), fp(a), fp(b), comb && (pe->flags & 2) ? fp(cb) : nullptr,
                    comb && (pe->flags & 4) ? fp(e) : nullptr, *pe, fp(w), *p, fpw(r) + r_off, reinterpret_cast<__half *>(fpw(xh)) + xh_off);
    else if (v4) coli_launch((cc_applynorm_r4_k<float>), dim3((unsigned)p->nseg), 256, 0, c->stream, fpw(y), fp(a), fp(b), comb && (pe->flags & 2) ? fp(cb) : nullptr,
                        comb && (pe->flags & 4) ? fp(e) : nullptr, *pe, fp(w), *p, fpw(r) + r_off, reinterpret_cast<__half *>(fpw(xh)) + xh_off);
    else coli_launch(cc_applynorm_r_k, dim3((unsigned)p->nseg), 256, 0, c->stream, fpw(y), fp(a), fp(b), comb && (pe->flags & 2) ? fp(cb) : nullptr,
                comb && (pe->flags & 4) ? fp(e) : nullptr, *pe, fp(w), *p, fpw(r) + r_off, reinterpret_cast<__half *>(fpw(xh)) + xh_off);
    return launched(c, "apply and norm_r") ? 1 : 0;
}
/* apply_norm_rq's int8 tiles (backend_cuda.cu's w8a layout: 16 tokens by 32 inputs a tile, the codes then the scales) */
#define CC_Q8T_TT 16
#define CC_Q8T_TB 576
#define CC_Q8T_SOFF 512
static size_t cc_q8t_bytes(int S, int K) { return (size_t)((S + 127) / 128) * 8 * (size_t)(K / 32) * CC_Q8T_TB; }
/* cc_applynorm_r4_k a block a row (its C segments of D, C D <= 8192, D a multiple of 1024): the same apply and norm, then the
 * outputs' f16 values (not written) as int8 tiles into xt, as w8a::quant_k quantizes f16 rows (8 lanes a 32-input block, its
 * absolute maximum over 127), and, iw given, the sums of a Q8_0 matrix of O <= 8 rows of C D inputs into iy: wave o output
 * o, as pfg_few_q8_k (a lane eight inputs a step, 256 a step, the sums down the wave): the same bits as those passes. Those
 * sums read the f16 values the tiles' pass rounded, left in ys (each value rounded once, its Q8_0 codes 16 bits a read): a
 * 8190-token prompt of Qwen4-35B-A3B UD-Q4_K_XL on a Radeon 8060S 2.76-2.78 -> 2.71-2.73 s, the same answers */
template<typename YT>
__global__ static void __launch_bounds__(256) cc_applynorm_rq_k(YT *__restrict__ y, const float *__restrict__ a, const float *__restrict__ b,
                                                               const float *__restrict__ cv, const float *__restrict__ e, CcEw pe,
                                                               const float *__restrict__ w, CcNorm p, float *__restrict__ rout,
                                                               int8_t *__restrict__ xt, const uint8_t *__restrict__ iw, int iO,
                                                               float *__restrict__ iy) {
    COLI_PDL_WAIT();
    __shared__ __align__(16) float ys[8192];
    __shared__ float part_s[8][33];
    __shared__ float r_s[8];
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, mg = t >> 5, C = p.per_row, D = p.D, K = C * D, nb = K / 32;
    const bool comb = pe.op == CC_EW_COMBINE_HC_APPLY;
    const float gg = comb && (pe.flags & 4) ? cc_sig(e[pe.e_off + row * pe.e_row]) : 1.f;
    for (int j = 0; j < C; j++) {
        const int g = row * C + j, xb = p.x_off + row * p.x_row + j * p.x_seg;
        const float av = a[pe.a_off + row * pe.C + j];
        float *ysj = ys + j * D;
        for (int d = 4 * t; d < D; d += 1024) {
            float4 tv;
            if (comb) {
                tv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (pe.flags & 1) tv = *reinterpret_cast<const float4 *>(b + pe.b_off + row * pe.D + d);
                if (pe.flags & 2) {
                    const float4 c4 = *reinterpret_cast<const float4 *>(cv + pe.c_off + row * pe.D + d);
                    tv.x = tv.x + gg * c4.x; tv.y = tv.y + gg * c4.y; tv.z = tv.z + gg * c4.z; tv.w = tv.w + gg * c4.w;
                }
            } else tv = *reinterpret_cast<const float4 *>(b + pe.b_off + row * pe.D + d);
            float4 yv = cc_ld4(y + xb + d);
            yv.x += av * tv.x; yv.y += av * tv.y; yv.z += av * tv.z; yv.w += av * tv.w;
            cc_st4(y + xb + d, yv);
            *reinterpret_cast<float4 *>(ysj + d) = yv;
        }
        __syncthreads();
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = lane + 32 * mg + 256 * k;
            if (i < D) { const float v = ysj[i]; acc += v * v; }
        }
        part_s[mg][lane] = acc;
        __syncthreads();
        if (mg == 0) {
            float pt[8];
            #pragma unroll
            for (int m = 0; m < 8; m++) pt[m] = part_s[m][lane];
            #pragma unroll
            for (int m = 0; m < 4; m++) pt[m] += pt[m + 4];
            #pragma unroll
            for (int m = 0; m < 2; m++) pt[m] += pt[m + 2];
            pt[0] += pt[1];
            float v = pt[0];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = v + __shfl_down_sync(0xffffffffu, v, off);
            const float tot = __shfl_sync(0xffffffffu, v, 0);
            const float r = 1.f / sqrtf(tot / (float)D + p.eps);
            if (lane == 0) { r_s[j] = r; rout[g] = r; }
        }
        __syncthreads();
    }
    const bool add1 = (p.flags & 1) != 0;
    int8_t *trow = xt + (long long)(row / CC_Q8T_TT) * nb * CC_Q8T_TB;
    const int tl = row % CC_Q8T_TT;
    for (int j = 0; j < C; j++) {
        const float r = r_s[j];
        const int wb = p.w_off + (p.w_mod > 0 ? (j % p.w_mod) * D : 0);
        for (int d = 4 * t; d < D; d += 1024) {
            const float4 wk = *reinterpret_cast<const float4 *>(w + wb + d), xv = *reinterpret_cast<const float4 *>(ys + j * D + d);
            const float o0 = xv.x * (add1 ? 1.f + wk.x : wk.x) * r * p.post, o1 = xv.y * (add1 ? 1.f + wk.y : wk.y) * r * p.post;
            const float o2 = xv.z * (add1 ? 1.f + wk.z : wk.z) * r * p.post, o3 = xv.w * (add1 ? 1.f + wk.w : wk.w) * r * p.post;
            const float v0 = __half2float(cc_h16(o0)), v1 = __half2float(cc_h16(o1)), v2 = __half2float(cc_h16(o2)), v3 = __half2float(cc_h16(o3));
            if (iw) *reinterpret_cast<float4 *>(ys + j * D + d) = make_float4(v0, v1, v2, v3);   /* inject's inputs, rounded once */
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float ds = mx / 127.f, id = ds != 0.f ? 1.f / ds : 0.f;
            const uint32_t q0 = (uint8_t)(int8_t)roundf(v0 * id), q1 = (uint8_t)(int8_t)roundf(v1 * id), q2 = (uint8_t)(int8_t)roundf(v2 * id),
                           q3 = (uint8_t)(int8_t)roundf(v3 * id);
            const int kk = j * D + d, blk = kk / 32, pos = kk & 31;
            int8_t *tile = trow + (long long)blk * CC_Q8T_TB;
            *reinterpret_cast<uint32_t *>(tile + (pos >> 4) * 256 + tl * 16 + (pos & 15)) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if ((t & 7) == 0) *reinterpret_cast<float *>(tile + CC_Q8T_SOFF + tl * 4) = ds;
        }
    }
    if (!iw) return;
    __syncthreads();   /* every lane's rounded values in ys */
    if (mg >= iO) return;
    const int o = mg;
    const size_t rb = (size_t)(K / 32) * 34;
    float acc = 0.f;
    for (int k = 8 * lane; k < K; k += 256) {
        const float4 x0 = *reinterpret_cast<const float4 *>(ys + k), x1 = *reinterpret_cast<const float4 *>(ys + k + 4);
        const float xf[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const uint8_t *blk = iw + (size_t)o * rb + (size_t)(k / 32) * 34;
        const uint16_t dh = *reinterpret_cast<const uint16_t *>(blk);
        const uint16_t *q16 = reinterpret_cast<const uint16_t *>(blk + 2 + (k & 31));   /* an even start: four 16-bit reads */
        int8_t q[8];
        #pragma unroll
        for (int u = 0; u < 4; u++) { const uint16_t h = q16[u]; q[2 * u] = (int8_t)(h & 0xff); q[2 * u + 1] = (int8_t)(h >> 8); }
        float dot = 0.f;
        #pragma unroll
        for (int jj = 0; jj < 8; jj++) dot += xf[jj] * (float)q[jj];
        acc += __half2float(__ushort_as_half(dh)) * dot;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) iy[(size_t)row * iO + o] = acc;
}
static int cc_apply_norm_rq_on(void) {
    static int on = -1;   /* COLI_CUDA_APPLY_NORM_RQ=0: apply_norm_r's f16 rows, then their int8 tiles and the inject's sums from them */
    if (on < 0) { const char *e = getenv("COLI_CUDA_APPLY_NORM_RQ"); on = !(e && *e == '0'); }
    return on;
}
static int cc_apply_norm_rq(CcBuf *y, CcBuf *a, CcBuf *b, CcBuf *cb, CcBuf *e, const CcEw *pe, CcBuf *w, const CcNorm *p, CcBuf *r,
                            size_t r_off, ColiCudaTensor *dw, CcBuf *xt, size_t xt_off, ColiCudaTensor *iw, CcBuf *iy, size_t iy_off) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !y || !a || !b || !w || !p || !pe || !r || !xt || !dw || !cc_apply_norm_rq_on() || !cc_apply_norm_r_on()) return c ? -1 : 0;
    const bool comb = pe->op == CC_EW_COMBINE_HC_APPLY;
    if ((pe->op != CC_EW_HC_APPLY && !comb) || (comb && (((pe->flags & 2) && !cb) || ((pe->flags & 4) && !e) || !(pe->flags & 1))) ||
        (p->flags & ~CC_NORM_ADD1) || p->D < 1024 || p->D % 1024 || p->per_row < 1 || p->per_row > 8 || p->per_row * p->D > 8192 ||
        p->per_row != pe->C || p->D != pe->D || p->nseg < 1 || p->nseg % p->per_row || pe->n != p->nseg * p->D || p->x_seg != p->D ||
        p->x_row != pe->C * pe->D || p->x_off != pe->y_off || p->x_off % 4 || p->w_off % 4 || pe->b_off % 4 || pe->c_off % 4)
        return -1;
    const int rows = p->nseg / p->per_row, K = p->per_row * p->D;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(dw, &fmt, &I, &O) || I != K || coli_cuda_tensor_device(dw) != c->device || coli_cuda_tensor_gemm_q8t_async(dw, nullptr, nullptr, rows, nullptr) <= 0)
        return -1;
    const uint8_t *iwp = nullptr;
    int iO = 0;
    if (iw) {
        int f2, I2;
        if (!iy || !coli_cuda_tensor_shape(iw, &f2, &I2, &iO) || I2 != K || coli_cuda_tensor_device(iw) != c->device ||
            !(iwp = (const uint8_t *)coli_cuda_tensor_few_q8(iw)) || ((uintptr_t)iwp & 1)) return -1;   /* 16-bit reads of its codes */
    }
    if ((pe->y_off + (size_t)pe->n) * 4 > y->bytes || (r_off + (size_t)p->nseg) * 4 > r->bytes || (xt_off & 15) ||
        xt_off + cc_q8t_bytes(rows, K) > xt->bytes || (iw && (iy_off + (size_t)rows * iO) * 4 > iy->bytes) ||
        ((uintptr_t)fp(w) & 15) || ((uintptr_t)y->d & 15) || ((uintptr_t)fp(b) & 15) || (cb && ((uintptr_t)fp(cb) & 15))) return -1;
    if (iw) cc_down_access(iy);
    if (y->half)
        coli_launch((cc_applynorm_rq_k<cc_bf16>), dim3((unsigned)rows), 256, 0, c->stream, hpw(y), fp(a), fp(b), comb && (pe->flags & 2) ? fp(cb) : nullptr,
                    comb && (pe->flags & 4) ? fp(e) : nullptr, *pe, fp(w), *p, fpw(r) + r_off, reinterpret_cast<int8_t *>(fpw(xt)) + xt_off, iwp, iO,
                    iw ? fpw(iy) + iy_off : nullptr);
    else
        coli_launch((cc_applynorm_rq_k<float>), dim3((unsigned)rows), 256, 0, c->stream, fpw(y), fp(a), fp(b), comb && (pe->flags & 2) ? fp(cb) : nullptr,
                    comb && (pe->flags & 4) ? fp(e) : nullptr, *pe, fp(w), *p, fpw(r) + r_off, reinterpret_cast<int8_t *>(fpw(xt)) + xt_off, iwp, iO,
                    iw ? fpw(iy) + iy_off : nullptr);
    return launched(c, "apply and norm_rq") ? 1 : 0;
}
static int cc_matmul_q8t(ColiCudaTensor *t, CcBuf *xt, size_t xt_off, CcBuf *y, int n) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !t || !xt || !y || n < 1) return c ? -1 : 0;
    int fmt, I, O;
    if (!coli_cuda_tensor_shape(t, &fmt, &I, &O) || coli_cuda_tensor_device(t) != c->device) return -1;
    if (xt_off + cc_q8t_bytes(n, I) > xt->bytes || (size_t)n * O * 4 > y->bytes || (xt_off & 15)) return 0;
    cc_down_access(y);
    if (c->lost) return 0;
    const int k = coli_cuda_tensor_gemm_q8t_async(t, y->d, reinterpret_cast<const char *>(fp(xt)) + xt_off, n, (void *)c->stream);
    if (k > 0) { g_st.matmuls++; g_st.ops++; }
    if (k == 0) c->lost = 1;
    return k;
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
    /* the norm reads y's rows as ew wrote them: a segment a row, no prescale */
    if (p->per_row != 1 || p->x_off != pe->y_off || p->x_row != p->D || pe->D != p->D ||
        pe->n != p->nseg * p->D || (p->flags & CC_NORM_PRESCALE)) return 0;
    if (!(p->flags & CC_NORM_NOW) && !w) return 0;
    switch (pe->op) {
    case CC_EW_ADD: if (!b || ((pe->flags & 4) && (!e || !w || p->D > 2048))) return 0; break;
    case CC_EW_COMBINE: if ((pe->flags & 1) && !b) return 0; if ((pe->flags & 2) && !cb) return 0;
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
/* COLI_CUDA_QSA_ROWS (on): a decode step's or a verify's rows scored together, the keys read once (cc_qsa_score_dm) */
static int cc_qsa_rows_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_CUDA_QSA_ROWS"); on = !(e && *e == '0'); }
    return on;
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
        static int tc_on = -1;   /* COLI_CUDA_QSA_TC (on): a prompt chunk's scores on the tensor cores where the indexer is 4 x 128 */
        if (tc_on < 0) {
            const char *e = getenv("COLI_CUDA_QSA_TC");
            int dev = 0, major = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
            (void)e; (void)dev; (void)major; tc_on = 0;   /* no mma.sync: the kernel's body is empty there */
#else
            tc_on = !(e && *e == '0') && cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
            (void)cudaGetLastError();
#endif
        }
        if (st && tc_on && p->S >= 32 && mb > 0 && p->IQ == 4 && p->ID == 128 && p->pk_off % 4 == 0 &&
            (size_t)mb * p->ID * 4 <= pk->bytes - (size_t)p->pk_off * 4)
            coli_launch(cc_qsa_score_tc, dim3((unsigned)((p->S + CC_QTC_QT - 1) / CC_QTC_QT), (unsigned)((mb + CC_QTC_IT * CC_QTC_NB - 1) / (CC_QTC_IT * CC_QTC_NB))),
                        128, 0, c->stream, fp(src), fp(pk), fpw(sc), *p);
        else if (st && p->S >= 32 && mb > 0 && (size_t)((mb + CC_QST - 1) / CC_QST * CC_QST) * p->ID * 4 <= pk->bytes - (size_t)p->pk_off * 4)
            coli_launch(cc_qsa_score_t, dim3((unsigned)((mb + CC_QST - 1) / CC_QST), (unsigned)((p->S + CC_QST - 1) / CC_QST)), 256, 0, c->stream,
                        fp(src), fp(pk), fpw(sc), *p);
        else if (fast && p->IQ <= CC_QSA_IQ_MAX && p->S > 1 && p->S <= CC_QSA_ROWS_MAX && p->S * p->IQ <= CC_QSA_RH_MAX && mb > 8192 && cc_qsa_rows_on() &&
                 sd + (size_t)(p->S - 1) * p->IQ * p->ID * 4 <= 48 * 1024)
            coli_launch(cc_qsa_score_dm, dim3((unsigned)(((mb > 0 ? mb : 1) + 31) / 32)), 128, sd + (size_t)(p->S - 1) * p->IQ * p->ID * 4,
                        c->stream, fp(src), fp(pk), fpw(sc), *p);
        else if (fast && p->IQ <= CC_QSA_IQ_MAX && sd <= 48 * 1024)
            coli_launch(cc_qsa_score_d, dim3((unsigned)(((mb > 0 ? mb : 1) + 31) / 32), (unsigned)p->S), 128, sd, c->stream, fp(src), fp(pk), fpw(sc), *p);
        else
            coli_launch(cc_qsa_score_k, dim3((unsigned)(((mb > 0 ? mb : 1) + 127) / 128), (unsigned)p->S), 128, 0, c->stream, fp(src), fp(pk), fpw(sc), *p);
        if (fast) {   /* the scores in shared memory up to 8192 blocks (32 KiB) */
            const int cap = mb <= 8192 ? (mb > 0 ? mb : 1) : 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
            /* a cluster a row only for a step's few rows: a prompt chunk's rows fill the card a block each (an 88k-token
             * prompt's 2048-row chunks spent 2.0 s in the clusters; its first token 26.93 -> 26.07 s on an RTX PRO 4000
             * Blackwell with the blocks) */
            if (!(cap == 0 && p->S <= CC_ATTN_DEC_ROWS && cc_qsa_sel_cluster(c->stream, (const float *)fp(sc), (int *)sel->d, *p, mb)))
#endif
            {
            if (p->S > CC_ATTN_DEC_ROWS && mb > 0 && mb <= CC_QSR_T * CC_QSR_PER && cc_qsa_sel_reg_on())   /* a prompt chunk's rows */
                coli_launch(cc_qsa_sel_reg<CC_QSR_PER>, (unsigned)p->S, CC_QSR_T, 0, c->stream, (const float *)fp(sc), (int *)sel->d, *p);
            else
                coli_launch(cc_qsa_sel_k, (unsigned)p->S, 256, (size_t)cap * 4, c->stream, (const float *)fp(sc), (int *)sel->d, *p, cap);
            }
        }
        else coli_launch(cc_qsa_k, (unsigned)p->S, 128, 0, c->stream, fp(src), nullptr, fpw(pk), nullptr, fpw(sc), (int *)sel->d, *p);
        c->qsa_R = p->R;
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
        static int par = -1;
        if (par < 0) { const char *e = getenv("COLI_CUDA_PLE_PAR"); par = !(e && *e == '0'); }
        if (par && p->S > 1) {
            coli_launch(cc_ple_conv_k, grid1((size_t)p->S * p->C * p->H, 256), 256, 0, c->stream, fpw(hyp), fp(gated), fp(normv), fp(conv), fp(ring), *p);
            coli_launch(cc_ple_ring_k, grid1((size_t)p->C * p->H, 256), 256, 0, c->stream, fp(normv), fpw(ring), *p);
        } else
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
    coli_launch(cc_route_k, (unsigned)p->S, 256, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p, (int *)nullptr, (float *)nullptr);
    return launched(c, "route");
}
/* cc_route's picks into ids and w and, at the same offsets, into ids2 and w2 (a decode step's routes for the host's
 * books: the copies after a route, in the route's own kernel); with xd the S rows of nx floats of x into it and then,
 * with flag, the word v at its word (a copy and a cc_signal after the route, in the same kernel); -1 not taken */
static int cc_flush_on(int dev);
static int cc_route_dup(CcBuf *l, CcBuf *bias, CcBuf *ids, CcBuf *w, CcBuf *ids2, CcBuf *w2, CcBuf *x, CcBuf *xd, int nx,
                        CcBuf *flag, size_t word, unsigned v, const CcRoute *p) {
    CcCtx *c = live(flag ? CC_ORDERED : CC_OVERLAP_DOWN);   /* a word joins the readbacks before it, as cc_signal */
    if (c && l && ids && w && ids2 && w2 && p && p->E != 256 && !xd && !flag && p->S >= 1 && p->S <= 8 && p->E <= CC_ROUTE_EMAX &&
        p->K >= 1 && p->K <= CC_ROUTE_KMAX && p->K <= p->E && p->kind >= 0 && p->kind <= 2 && p->n_group >= 0 && p->n_group <= 1 &&
        p->has_bias >= 0 && p->has_bias <= 2 && !(p->has_bias && !bias) && p->temp > 0.f) {
        /* other expert counts (Qwen3.8's 512): cc_route's kernel writing the host's copies too, where the route and two copies
         * were three launches. Radeon 8060S (gfx1151), a decode step of Qwen3.8 UD-IQ3_XXS: the 96 copies cost 0.8 ms of 34 */
        const size_t ni = (size_t)(p->i_off + (p->S - 1) * p->i_row + p->K) * 4, nw = (size_t)(p->w_off + (p->S - 1) * p->w_row + p->K) * 4;
        if ((size_t)(p->l_off + (p->S - 1) * p->l_row + p->E) * 4 > l->bytes || ni > ids->bytes || ni > ids2->bytes || nw > w->bytes ||
            nw > w2->bytes) return -1;
        cc_down_access(ids2); cc_down_access(w2);
        g_st.bytes_down += (size_t)p->S * p->K * 8;
        coli_launch(cc_route_k, (unsigned)p->S, 256, 0, c->stream, fp(l), fp(bias), (int *)fpw(ids), fpw(w), *p, (int *)ids2->d, w2->d);
        return launched(c, "route") ? 1 : 0;
    }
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
    /* an AMD GPU: the two calls unless COLI_CUDA_ROUTER_ROUTE=1. A Radeon 8060S's decode step (Qwen4-35B-A3B): the one
     * launch's 256 warps of word loads 67 us a layer, f32_gemv_k's 256 blocks then the routes 28 + 11 (a step 1 ms less);
     * a host's word (flag) still takes the one launch */
    static int on = -1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    if (on < 0) { const char *e = getenv("COLI_CUDA_ROUTER_ROUTE"); on = e && *e == '1'; }
    if (!on && !flag) return -1;
#else
    if (on < 0) { const char *e = getenv("COLI_CUDA_ROUTER_ROUTE"); on = !(e && *e == '0'); }
    if (!on) return -1;
#endif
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
            c->lost = 1; return 0;
        }
        return 1;
    }
    if (!(xq && (p->parts & 1) ? coli_cuda_moe_xq_async(c->device, (const CcExpert *)fp(tab), fp(x), (const void *)fp(xq), (const int *)fp(ids), fp(w),
                                                        fpw(hid), fpw(y), fp(hy), p, (void *)c->stream)
                               : coli_cuda_moe_async(c->device, (const CcExpert *)fp(tab), fp(x), (const int *)fp(ids), fp(w), fpw(hid), fpw(y), fp(hy), p,
                                                     (void *)c->stream))) { c->lost = 1; return 0; }
    return 1;
}
/* the backend's scratch of the routed experts and the mixes back to the card (it grows again as a call needs); the bytes */
extern "C" size_t coli_cuda_hcm_scratch_trim(int device);
static size_t cc_moe_scratch_trim(void) {
    CcCtx *c = live();
    return c ? coli_cuda_hcm_scratch_trim(c->device) : 0;
}
/* device memory of the caller's (p, bytes) as the backend's scratch of the routed experts on this stream; p NULL: no more */
extern "C" int coli_cuda_hcm_scratch_lend(int device, void *stream, void *p, size_t bytes);
static int cc_moe_scratch_lend(void *p, size_t bytes) {
    CcCtx *c = live();
    if (!c) return 0;
    if (!p) cc_finish();   /* the calls that read it end before it goes back */
    return coli_cuda_hcm_scratch_lend(c->device, (void *)c->stream, p, bytes);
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
    if (r == 0) c->lost = 1;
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
#if defined(_WIN32) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
        int tcc = 0;
        on = cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev) != cudaSuccess || !tcc;
#elif defined(_WIN32)
        (void)dev;
        on = 1;   /* HIP on Windows has no TCC mode: WDDM's batching, as CUDA's default driver there */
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
static int cc_host_put(CcBuf *dst, size_t off, const void *src, size_t bytes) {
    CcCtx *c = live(CC_OVERLAP_DOWN);   /* not the readbacks' join: the frame in flight waits for the host's word */
    if (!c || !dst || !src || dst->kind != CC_DEV || off > dst->bytes || bytes > dst->bytes - off) return 0;
    if (!bytes) return 1;
    if (!c->ps_ok) {   /* a stream of its own: the copy stream's fetches wait for marks the frame makes after its waits */
        if (!cc_ok(c, cudaStreamCreateWithFlags(&c->ps, cudaStreamNonBlocking), "put stream")) return 0;
        if (cudaEventCreate(&c->ps_ev[0]) != cudaSuccess) { (void)cudaStreamDestroy(c->ps); return cc_ok(c, cudaErrorMemoryAllocation, "put mark"); }
        if (cudaEventCreate(&c->ps_ev[1]) != cudaSuccess) {
            (void)cudaEventDestroy(c->ps_ev[0]); (void)cudaStreamDestroy(c->ps); return cc_ok(c, cudaErrorMemoryAllocation, "put mark");
        }
        c->ps_ok = 1;
    }
    if (!c->ps_open) {
        if (!cc_ok(c, cudaEventRecord(c->ps_ev[0], c->ps), "put mark")) return 0;
        c->ps_open = 1;
    }
    if (!cc_ok(c, cudaMemcpyAsync((char *)dst->d + off, src, bytes, cudaMemcpyHostToDevice, c->ps), "host put")) return 0;
    g_st.bytes_up += bytes;
    return 1;
}
__global__ void cc_put_word_k(volatile unsigned *w, unsigned v) {
    __threadfence_system();
    *w = v;
    __threadfence_system();
}
static int cc_host_put_word(CcBuf *flag, size_t word, unsigned v) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !flag || flag->kind != CC_UP || (word + 1) * 4 > flag->bytes) return 0;
    if (!c->ps_ok) {   /* no copies yet: the word now */
        __sync_synchronize();
        ((volatile unsigned *)flag->h)[word] = v;
        __sync_synchronize();
        return 1;
    }
    cc_put_word_k<<<1, 1, 0, c->ps>>>((volatile unsigned *)flag->d + word, v);
    /* the copies' end marked here, behind them: the wait's time is the copies' own, not the host's work before the wait too (the
     * balance of the misses fitted the device's cost per expert from it) */
    if (c->ps_open && !c->ps_mark) {
        if (!cc_ok(c, cudaEventRecord(c->ps_ev[1], c->ps), "put mark")) return 0;
        c->ps_mark = 1;
    }
    return launched(c, "put word");
}
static int cc_host_put_wait(float *ms) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (ms) *ms = 0.f;
    if (!c) return 0;
    if (!c->ps_ok || !c->ps_open) return 1;
    c->ps_open = 0;
    const int marked = c->ps_mark;
    c->ps_mark = 0;
    if ((!marked && !cc_ok(c, cudaEventRecord(c->ps_ev[1], c->ps), "put mark")) || !cc_ok(c, cudaEventSynchronize(c->ps_ev[1]), "host put wait")) return 0;
    if (ms && cudaEventElapsedTime(ms, c->ps_ev[0], c->ps_ev[1]) != cudaSuccess) { (void)cudaGetLastError(); *ms = 0.f; }
    return 1;
}
static int cc_fetch_at(CcBuf *dst, const CcFetch *r, int n, int bank) {
    CcCtx *c = live();
    if (!c || !dst || dst->kind != CC_DEV || n < 0 || (n && !r) || (unsigned)bank > 1) return 0;
    for (int i = 0; i < n; i++) if (!r[i].src || r[i].dst > dst->bytes || r[i].bytes > dst->bytes - r[i].dst) return 0;
    if (c->device_profile && n > 0) coli_cuda_qx_invalidate(c->device, dst->d, dst->bytes / sizeof(float));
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
static int cc_host_xfer_n(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket, int down) {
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
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && !defined(COLI_GPU_PORTABLE_ONLY)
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
        if (!cc_ok(c, cudaMemcpyAsync(dst[i], src[i], bytes[i], down ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, c->cs), "host up")) return 0;
    if (!cc_ok(c, cudaEventRecord(ev, c->cs), "host up mark")) return 0;
    for (int i = 0; i < n && !down; i++) g_st.bytes_up += bytes[i];
    *ticket = t;
    return 1;
}
static int cc_host_up_n(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket) {
    return cc_host_xfer_n(dst, src, bytes, n, ticket, 0);
}
/* host_up_n the other way: device bytes into page-locked host memory, the same stream and tickets */
static int cc_host_down_n(void *const *dst, const void *const *src, const size_t *bytes, int n, unsigned *ticket) {
    return cc_host_xfer_n(dst, src, bytes, n, ticket, 1);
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
    if (dec < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC"); dec = !(e && *e == '0'); }
    int G = p->H / p->KVH, fk = 0;
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__) && !defined(COLI_GPU_PORTABLE_ONLY)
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
    if (dec && fk && p->S <= CC_ATTN_DEC_ROWS && CC_WPOS(p->S - 1) >= CC_ATTN_DEC_MIN) {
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
        size_t need = (size_t)p->S * p->H * nb * (p->hd + 2) * sizeof(float);
        if (need > c->adec_bytes) {   /* the frames before done first, as in cc_attn */
            if (c->adec) {   /* retired, not freed: the frames before may still read it, and a sync here can deadlock a hybrid layer */
                if (c->adec_n_old == 4) { if (!cc_ok(c, cudaStreamSynchronize(c->stream), "attn scratch")) return 0; cc_adec_reap(c); }
                c->adec_old[c->adec_n_old++] = c->adec;
            }
            c->adec = nullptr; c->adec_bytes = 0;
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
    if (p.mode == 0 || p.mode == 2) {
        const int C3 = 3 * p.C, C9 = 9 * p.C;
        const int px = (int)(i / C9), rem = (int)(i - (long long)px * C9);
        const int kx = rem / C3, r2 = rem - kx * C3, ky = r2 / p.C, c = r2 - ky * p.C;
        const int row = p.y0 + px / p.Wo, col = px - (px / p.Wo) * p.Wo;
        const int sy = row + ky - 1, sx = col + kx - 1;
        float v = 0.f;
        if (sy >= 0 && sy < p.Ho && sx >= 0 && sx < p.Wo) v = x[p.x_off + ((size_t)(sy >> p.up) * p.W + (sx >> p.up)) * p.C + c];
        if (p.mode == 2) reinterpret_cast<__half *>(o)[p.o_off + i] = __float2half_rn(v * 0.0078125f);   /* x 2^-7: f16's range */
        else o[p.o_off + i] = v;
    } else {
        const int px = (int)(i / p.Co), oc = (int)(i - (long long)px * p.Co);
        const int row = p.y0 + px / p.Wo, col = px - (px / p.Wo) * p.Wo;
        const int src = (row >> 1) * (p.Wo >> 1) + (col >> 1), s = (row & 1) * 2 + (col & 1);
        o[p.o_off + i] += x[p.x_off + (size_t)src * p.dupC + tab[oc * 4 + s]];
    }
}
static int cc_vae(CcBuf *x, CcBuf *o, CcBuf *tab, const CcVae *p) {
    CcCtx *c = live();
    if (!c || !x || !o || !p || p->n < 1 || p->C < 1 || p->Wo < 1 || p->mode < 0 || p->mode > 2 || (p->mode == 1 && (!tab || p->Co < 1)))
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
static int cc_pick(CcBuf *logits, CcBuf *out, int n) {
    CcCtx *c = live();
    if (!c || !logits || !out || n < 1 || (size_t)n * 4 > logits->bytes || out->bytes < 8) return 0;
    cc_pick_launch(c, fp(logits), fpw(out), n, 1);
    return launched(c, "pick");
}
static int cc_pick_rows(CcBuf *logits, size_t off, CcBuf *out, int n, int rows) {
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
#if !defined(COLI_HIP_NO_KVH)   /* on AMD too: the float16 and 4-bit caches' kernels are plain CUDA-C (no tensor cores) */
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
/* ---- kvq: a 4-bit K/V cache (CcKvq, cuda_chain.h) ----------------------------------- */
/* the orthonormal Walsh-Hadamard transform (Sylvester order, times 1/16) of x's 256 values, a thread a value: its own
 * inverse, so a row rotated twice is the row */
__device__ static inline void cc_wht256(float *x) {
    const int t = threadIdx.x;
    for (int h = 1; h < 256; h <<= 1) {
        __syncthreads();
        const float a = x[t], b = x[t ^ h];
        __syncthreads();
        x[t] = (t & h) ? b - a : a + b;
    }
    __syncthreads();
    x[t] *= 0.0625f;
    __syncthreads();
}
/* cc_kvq_scales_at (cuda_chain.h, host code) in device code: head dim 256 */
__device__ static inline size_t cc_kvq_sc(int KVH, int cap, int bits) { return ((size_t)KVH * cap * 32 * bits + 255) / 256 * 256; }
/* mode 0: a block a (row, head, K or V); its row rotated, then a warp a block of 32: d = the value of the largest
 * magnitude / -8, q = min(15, (int)(x / d + 8.5)) (ggml's q4_0); keys of kbits 8: d = the largest magnitude / 127,
 * q = round(x / d) (ggml's q8_0) */
__global__ static void __launch_bounds__(256) cc_kvq_put_k(const float *__restrict__ a, const float *__restrict__ b,
        unsigned char *__restrict__ ka, unsigned char *__restrict__ va, CcKvq p) {
    COLI_PDL_WAIT();
    __shared__ float x[256];
    const int s = blockIdx.x, h = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float *src = (blockIdx.z ? b : a) + (size_t)s * p.q_row + (size_t)h * p.q_seg;
    unsigned char *dst = blockIdx.z ? va : ka;
    const int bits = blockIdx.z ? p.vbits : p.kbits;
    x[t] = src[t];
    cc_wht256(x);
    const float v = x[t];
    const size_t row = (size_t)h * p.cap + p.pos_base + s;
    float m = v;
    for (int o = 16; o > 0; o >>= 1) { const float u = cc_shfl_xor(m, o); if (fabsf(u) > fabsf(m) || (fabsf(u) == fabsf(m) && u > m)) m = u; }
    float d;
    if (bits == 16) {   /* float16 after the rotation: the path's own error, without the codes' */
        reinterpret_cast<__half *>(dst)[row * 256 + t] = __float2half_rn(v);
        d = 1.f;
    } else if (bits == 8) {
        d = fabsf(m) / 127.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        dst[row * 256 + t] = (unsigned char)(signed char)__float2int_rn(v * id);
    } else {
        d = m / -8.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        int q = (int)(v * id + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int hi = __shfl_down_sync(0xffffffffu, q, 16, 32);
        if (lane < 16) dst[row * 128 + w * 16 + lane] = (unsigned char)(q | (hi << 4));
    }
    if (lane == 0) reinterpret_cast<__half *>(dst + cc_kvq_sc(p.KVH, p.cap, bits))[row * 8 + w] = __float2half_rn(d);
}
/* row r's value e of a 4-bit (or 8-bit) cache */
__device__ static inline float cc_kvq_at(const unsigned char *c, const __half *sc, size_t r, int e, int bits) {
    const int bk = e >> 5, k = e & 31;
    if (bits == 16) return __half2float(reinterpret_cast<const __half *>(c)[r * 256 + e]);
    if (bits == 8) return (float)(signed char)c[r * 256 + e] * __half2float(sc[r * 8 + bk]);
    const unsigned char by = c[r * 128 + bk * 16 + (k & 15)];
    return (float)((k < 16 ? by & 15 : by >> 4) - 8) * __half2float(sc[r * 8 + bk]);
}
/* row r of ka and va into rows o of kh and vh: 128 threads, two values each */
__device__ static inline void cc_kvq_row(const unsigned char *ka, const unsigned char *va, const __half *ks, const __half *vs,
                                         __half *kh, __half *vh, size_t r, size_t o, int kb, int vb) {
    const int e = 2 * threadIdx.x;
    reinterpret_cast<__half2 *>(kh + o * 256)[threadIdx.x] = __floats2half2_rn(cc_kvq_at(ka, ks, r, e, kb), cc_kvq_at(ka, ks, r, e + 1, kb));
    reinterpret_cast<__half2 *>(vh + o * 256)[threadIdx.x] = __floats2half2_rn(cc_kvq_at(va, vs, r, e, vb), cc_kvq_at(va, vs, r, e + 1, vb));
}
/* mode 1: a block a (list entry, row) */
__global__ static void __launch_bounds__(128) cc_kvq_gather_k(const unsigned char *__restrict__ ka, const unsigned char *__restrict__ va,
        __half *__restrict__ kh, __half *__restrict__ vh, const int *__restrict__ sel, int *__restrict__ sel2, CcKvq p) {
    COLI_PDL_WAIT();
    const int j = blockIdx.x, s = blockIdx.y;
    const size_t lb = (size_t)p.sel_off + (size_t)s * p.sel_row;
    const int c = sel[lb];
    int n = c >= 0 ? c : p.pos_base + s + 1;
    if (n > p.lmax) n = p.lmax;
    if (j == 0 && threadIdx.x == 0) sel2[lb] = n;
    if (j >= n) return;
    const int t = c >= 0 ? sel[lb + 1 + j] : j;
    if (threadIdx.x == 0) sel2[lb + 1 + j] = s * p.lmax + j;
    const __half *ks = reinterpret_cast<const __half *>(ka + cc_kvq_sc(p.KVH, p.cap, p.kbits));
    const __half *vs = reinterpret_cast<const __half *>(va + cc_kvq_sc(p.KVH, p.cap, p.vbits));
    const size_t cap2 = (size_t)p.S * p.lmax;
    for (int h = 0; h < p.KVH; h++)
        cc_kvq_row(ka, va, ks, vs, kh, vh, (size_t)h * p.cap + t, (size_t)h * cap2 + (size_t)s * p.lmax + j, p.kbits, p.vbits);
}
/* mode 2: a block a (position, head) */
__global__ static void __launch_bounds__(128) cc_kvq_range_k(const unsigned char *__restrict__ ka, const unsigned char *__restrict__ va,
        __half *__restrict__ kh, __half *__restrict__ vh, CcKvq p) {
    COLI_PDL_WAIT();
    const int t = p.pos_base + blockIdx.x, h = blockIdx.y;
    const __half *ks = reinterpret_cast<const __half *>(ka + cc_kvq_sc(p.KVH, p.cap, p.kbits));
    const __half *vs = reinterpret_cast<const __half *>(va + cc_kvq_sc(p.KVH, p.cap, p.vbits));
    cc_kvq_row(ka, va, ks, vs, kh, vh, (size_t)h * p.cap + t, (size_t)h * p.lmax + t, p.kbits, p.vbits);
}
/* modes 3 and 4: a block a (row, query head) */
__global__ static void __launch_bounds__(256) cc_kvq_rot_k(float *__restrict__ a, const float *__restrict__ g, CcKvq p) {
    COLI_PDL_WAIT();
    __shared__ float x[256];
    const int s = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    float *r = a + (p.mode == 3 ? (size_t)s * p.q_row + (size_t)h * p.q_seg : (size_t)s * p.o_row + (size_t)h * 256);
    x[t] = r[t];
    cc_wht256(x);
    float v = x[t];
    if (p.mode == 4) v *= 1.f / (1.f + expf(-g[(size_t)s * p.q_row + (size_t)h * p.q_seg + p.g_off + t]));
    r[t] = v;
}
static int cc_kvq(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *kh, CcBuf *vh, CcBuf *sel, CcBuf *sel2, const CcKvq *p) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !p || p->D != 256 || p->S < 1 || p->KVH < 1 || (p->mode <= 2 && ((p->kbits != 4 && p->kbits != 8 && p->kbits != 16) || (p->vbits != 4 && p->vbits != 8 && p->vbits != 16)))) return 0;
    const size_t qb = cc_kvq_bytes(p->KVH, p->cap, 256, p->kbits), qv = cc_kvq_bytes(p->KVH, p->cap, 256, p->vbits),
                 hb = (size_t)p->KVH * p->lmax * 256 * 2;
    switch (p->mode) {
    case 0: {
        const size_t need = ((size_t)(p->S - 1) * p->q_row + (size_t)(p->KVH - 1) * p->q_seg + 256) * 4;
        if (!a || !b || !ka || !va || p->cap < 1 || p->pos_base < 0 || p->pos_base + p->S > p->cap || ka->bytes < qb || va->bytes < qv ||
            a->bytes < need || b->bytes < need) return 0;
        coli_launch(cc_kvq_put_k, dim3((unsigned)p->S, (unsigned)p->KVH, 2u), 256, 0, c->stream, fp(a), fp(b),
                    reinterpret_cast<unsigned char *>(fpw(ka)), reinterpret_cast<unsigned char *>(fpw(va)), *p);
        return launched(c, "kvq put");
    }
    case 1: {
        const size_t sb = ((size_t)p->sel_off + (size_t)p->S * p->sel_row) * 4;
        if (!ka || !va || !kh || !vh || !sel || !sel2 || sel == sel2 || p->lmax < 1 || p->sel_row < 2 || ka->bytes < qb || va->bytes < qv ||
            kh->bytes < hb * p->S || vh->bytes < hb * p->S || sel->bytes < sb || sel2->bytes < sb) return 0;
        coli_launch(cc_kvq_gather_k, dim3((unsigned)p->lmax, (unsigned)p->S), 128, 0, c->stream,
                    reinterpret_cast<const unsigned char *>(fp(ka)), reinterpret_cast<const unsigned char *>(fp(va)),
                    reinterpret_cast<__half *>(fpw(kh)), reinterpret_cast<__half *>(fpw(vh)), (const int *)fp(sel), (int *)fpw(sel2), *p);
        return launched(c, "kvq gather");
    }
    case 2:
        if (!ka || !va || !kh || !vh || p->pos_base < 0 || p->pos_base + p->S > p->cap || p->pos_base + p->S > p->lmax ||
            ka->bytes < qb || va->bytes < qv || kh->bytes < hb || vh->bytes < hb) return 0;
        coli_launch(cc_kvq_range_k, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream,
                    reinterpret_cast<const unsigned char *>(fp(ka)), reinterpret_cast<const unsigned char *>(fp(va)),
                    reinterpret_cast<__half *>(fpw(kh)), reinterpret_cast<__half *>(fpw(vh)), *p);
        return launched(c, "kvq range");
    case 3:
    case 4: {
        if (!a || p->QH < 1) return 0;
        const size_t na = p->mode == 3 ? ((size_t)(p->S - 1) * p->q_row + (size_t)(p->QH - 1) * p->q_seg + 256) * 4
                                       : ((size_t)(p->S - 1) * p->o_row + (size_t)p->QH * 256) * 4;
        if (a->bytes < na) return 0;
        if (p->mode == 4 && (!b || b->bytes < ((size_t)(p->S - 1) * p->q_row + (size_t)(p->QH - 1) * p->q_seg + p->g_off + 256) * 4)) return 0;
        coli_launch(cc_kvq_rot_k, dim3((unsigned)p->S, (unsigned)p->QH), 256, 0, c->stream, fpw(a), p->mode == 4 ? fp(b) : nullptr, *p);
        return launched(c, p->mode == 3 ? "kvq query" : "kvq output");
    }
    default: return 0;
    }
}
/* ---- kvqp: the 4-bit cache in pages (CcKvPg, cuda_chain.h) ------------------------------ */
/* the two caches a position can be read from: the pool's (dk, dv at pcap positions) and the host's (hk, hv at cap) */
struct CcKvpView {
    const unsigned char *dk, *dv, *hk, *hv;
    const __half *dks, *dvs, *hks, *hvs;
    const int *pt;
    int pg, pcap, cap;
};
/* position t of head h into rows o of kh and vh, from the pool where its page is there */
__device__ static inline void cc_kvp_row(const CcKvpView &w, __half *kh, __half *vh, int h, int t, size_t o, int kb, int vb) {
    const int sl = w.pt[t / w.pg];
    if (sl >= 0) cc_kvq_row(w.dk, w.dv, w.dks, w.dvs, kh, vh, (size_t)h * w.pcap + (size_t)sl * w.pg + t % w.pg, o, kb, vb);
    else cc_kvq_row(w.hk, w.hv, w.hks, w.hvs, kh, vh, (size_t)h * w.cap + t, o, kb, vb);
}
/* mode 0: cc_kvq_put_k's codes into the host's cache, and the pool's where the row's page is there */
__global__ static void __launch_bounds__(256) cc_kvp_put_k(const float *__restrict__ a, const float *__restrict__ b,
        unsigned char *__restrict__ ka, unsigned char *__restrict__ va, unsigned char *__restrict__ hk,
        unsigned char *__restrict__ hv, const int *__restrict__ pt, CcKvq p, CcKvPg g) {
    COLI_PDL_WAIT();
    __shared__ float x[256];
    const int s = blockIdx.x, h = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float *src = (blockIdx.z ? b : a) + (size_t)s * p.q_row + (size_t)h * p.q_seg;
    const int bits = blockIdx.z ? p.vbits : p.kbits, pos = p.pos_base + s, sl = pt[pos / g.pg], pcap = g.slots * g.pg;
    x[t] = src[t];
    cc_wht256(x);
    const float v = x[t];
    float m = v;
    for (int o = 16; o > 0; o >>= 1) { const float u = cc_shfl_xor(m, o); if (fabsf(u) > fabsf(m) || (fabsf(u) == fabsf(m) && u > m)) m = u; }
    for (int k = 0; k < 2; k++) {   /* the host's, then the pool's */
        if (k && sl < 0) break;
        unsigned char *dst = k ? (blockIdx.z ? va : ka) : (blockIdx.z ? hv : hk);
        const int cap = k ? pcap : p.cap;
        const size_t row = (size_t)h * cap + (k ? (size_t)sl * g.pg + pos % g.pg : (size_t)pos);
        float d;
        if (bits == 16) {
            reinterpret_cast<__half *>(dst)[row * 256 + t] = __float2half_rn(v);
            d = 1.f;
        } else if (bits == 8) {
            d = fabsf(m) / 127.f;
            const float id = d != 0.f ? 1.f / d : 0.f;
            dst[row * 256 + t] = (unsigned char)(signed char)__float2int_rn(v * id);
        } else {
            d = m / -8.f;
            const float id = d != 0.f ? 1.f / d : 0.f;
            int q = (int)(v * id + 8.5f);
            q = q < 0 ? 0 : (q > 15 ? 15 : q);
            const int hi = __shfl_down_sync(0xffffffffu, q, 16, 32);
            if (lane < 16) dst[row * 128 + w * 16 + lane] = (unsigned char)(q | (hi << 4));
        }
        if (lane == 0) reinterpret_cast<__half *>(dst + cc_kvq_sc(p.KVH, cap, bits))[row * 8 + w] = __float2half_rn(d);
    }
}
/* mode 1: cc_kvq_gather_k's, a position from the pool or the host's */
__global__ static void __launch_bounds__(128) cc_kvp_gather_k(CcKvpView w, __half *__restrict__ kh, __half *__restrict__ vh,
        const int *__restrict__ sel, int *__restrict__ sel2, CcKvq p) {
    COLI_PDL_WAIT();
    const int j = blockIdx.x, s = blockIdx.y;
    const size_t lb = (size_t)p.sel_off + (size_t)s * p.sel_row;
    const int c = sel[lb];
    int n = c >= 0 ? c : p.pos_base + s + 1;
    if (n > p.lmax) n = p.lmax;
    if (j == 0 && threadIdx.x == 0) sel2[lb] = n;
    if (j >= n) return;
    const int t = c >= 0 ? sel[lb + 1 + j] : j;
    if (threadIdx.x == 0) sel2[lb + 1 + j] = s * p.lmax + j;
    const size_t cap2 = (size_t)p.S * p.lmax;
    for (int h = 0; h < p.KVH; h++) cc_kvp_row(w, kh, vh, h, t, (size_t)h * cap2 + (size_t)s * p.lmax + j, p.kbits, p.vbits);
}
/* mode 2: cc_kvq_range_k's */
__global__ static void __launch_bounds__(128) cc_kvp_range_k(CcKvpView w, __half *__restrict__ kh, __half *__restrict__ vh, CcKvq p) {
    COLI_PDL_WAIT();
    const int t = p.pos_base + blockIdx.x, h = blockIdx.y;
    cc_kvp_row(w, kh, vh, h, t, (size_t)h * p.lmax + t, p.kbits, p.vbits);
}
/* an exclusive prefix sum of one int a thread over a block of 1024 (total: the sum) */
__device__ static int cc_kvp_scan(int v, int *ws, int *total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o, 32); if (lane >= o) x += y; }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = ws[lane];
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, t, o, 32); if (lane >= o) t += y; }
        ws[lane] = t;
    }
    __syncthreads();
    *total = ws[31];
    const int ex = x - v + (w > 0 ? ws[w - 1] : 0);
    __syncthreads();
    return ex;
}
/* mode 5, one block of 1024: (1) the lists' pages: those in the pool marked used by this call, each one missing claimed
 * once (-1 -> -2); (2) a slot for each claimed page, from the hand on, among those this call does not use (a page used by
 * every step stays); (3) the table: the slot's old page out, the new one in; the pages short of a slot stay the host's.
 * The fills (page, slot) for mode 5's copy */
__global__ static void __launch_bounds__(1024) cc_kvp_resolve_k(int *__restrict__ pt, const int *__restrict__ sel, CcKvq p, CcKvPg g) {
    COLI_PDL_WAIT();
    int *const pslot = pt, *const spage = pt + g.pages, *const sep = spage + g.slots, *const ctl = sep + g.slots;
    int *const fpage = ctl + 4, *const fslot = fpage + g.slots;
    __shared__ int s_n, s_taken, s_last, ws[32];
    const int ep = ctl[0] + 1;
    if (threadIdx.x == 0) { s_n = 0; s_taken = 0; s_last = -1; }
    __syncthreads();
    for (int s = 0; s < p.S; s++) {
        const size_t lb = (size_t)p.sel_off + (size_t)s * p.sel_row;
        const int c = sel[lb];
        int n = c >= 0 ? c : p.pos_base + s + 1;
        if (n > p.lmax) n = p.lmax;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int t = c >= 0 ? sel[lb + 1 + j] : j, b = t / g.pg;
            if (t < 0 || b >= g.pages) continue;
            const int sl = ((volatile int *)pslot)[b];
            if (sl >= 0) sep[sl] = ep;
            else if (sl == -1 && atomicCAS(&pslot[b], -1, -2) == -1) {
                const int k = atomicAdd(&s_n, 1);
                if (k < g.slots) fpage[k] = b; else pslot[b] = -1;
            }
        }
    }
    __syncthreads();
    const int nmiss = s_n < g.slots ? s_n : g.slots, hand = ctl[1];
    for (int base = 0; base < g.slots && s_taken < nmiss; base += blockDim.x) {
        const int i = base + (int)threadIdx.x, sl = (hand + i) % g.slots;
        const int free_ = i < g.slots && sep[sl] != ep;
        int tot;
        const int r = cc_kvp_scan(free_, ws, &tot), k = s_taken + r;
        if (free_ && k < nmiss) { fslot[k] = sl; atomicMax(&s_last, i); }
        __syncthreads();
        if (threadIdx.x == 0) s_taken = s_taken + tot < nmiss ? s_taken + tot : nmiss;
        __syncthreads();
    }
    const int taken = s_taken;
    for (int k = threadIdx.x; k < nmiss; k += blockDim.x) {
        const int b = fpage[k];
        if (k >= taken) { pslot[b] = -1; continue; }
        const int sl = fslot[k], old = spage[sl];
        if (old >= 0) pslot[old] = -1;
        spage[sl] = b; pslot[b] = sl; sep[sl] = ep;
    }
    __syncthreads();
    if (threadIdx.x == 0) { ctl[0] = ep; ctl[1] = s_last >= 0 ? (hand + s_last + 1) % g.slots : hand; ctl[2] = taken; ctl[3] += taken; }
}
/* mode 5's copy: a block a fill, the blocks over the resolve's count of them, its page's rows of every head, K's codes and
 * scales, then V's, from the host's cache into the slot's */
__global__ static void __launch_bounds__(256) cc_kvp_fill_k(const int *__restrict__ pt, unsigned char *__restrict__ ka,
        unsigned char *__restrict__ va, const unsigned char *__restrict__ hk, const unsigned char *__restrict__ hv, CcKvq p, CcKvPg g) {
    COLI_PDL_WAIT();
    const int *ctl = pt + g.pages + 2 * g.slots, *fpage = ctl + 4, *fslot = fpage + g.slots;
    const int pcap = g.slots * g.pg;
    for (int k = blockIdx.x; k < ctl[2]; k += gridDim.x) {   /* the blocks over the fills: pages of a few positions, many of them */
    const int b = fpage[k], sl = fslot[k];
    for (int z = 0; z < 2; z++) {
        const int bits = z ? p.vbits : p.kbits, rb = 32 * bits;   /* a row's code bytes */
        const unsigned char *src = z ? hv : hk;
        unsigned char *dst = z ? va : ka;
        const size_t hsc = cc_kvq_sc(p.KVH, p.cap, bits), dsc = cc_kvq_sc(p.KVH, pcap, bits);
        for (int h = 0; h < p.KVH; h++) {
            const size_t hr = (size_t)h * p.cap + (size_t)b * g.pg, dr = (size_t)h * pcap + (size_t)sl * g.pg;
            const unsigned *cs = reinterpret_cast<const unsigned *>(src + hr * rb);
            unsigned *cd = reinterpret_cast<unsigned *>(dst + dr * rb);
            for (int i = threadIdx.x; i < g.pg * rb / 4; i += blockDim.x) cd[i] = cs[i];
            const unsigned *ss = reinterpret_cast<const unsigned *>(src + hsc + hr * 16);
            unsigned *sd = reinterpret_cast<unsigned *>(dst + dsc + dr * 16);
            for (int i = threadIdx.x; i < g.pg * 4; i += blockDim.x) sd[i] = ss[i];
        }
    }
    }
}
/* mode 6: no page in the pool */
__global__ static void cc_kvp_reset_k(int *__restrict__ pt, CcKvPg g) {
    COLI_PDL_WAIT();
    const int n = g.pages + 2 * g.slots + 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        pt[i] = i < g.pages + g.slots ? -1 : 0;
}
static int cc_kvqp(CcBuf *a, CcBuf *b, CcBuf *ka, CcBuf *va, CcBuf *hk, CcBuf *hv, CcBuf *pt, CcBuf *kh, CcBuf *vh, CcBuf *sel,
                   CcBuf *sel2, const CcKvq *p, const CcKvPg *g) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !p || !g || g->pg < 1 || g->slots < 1 || g->pages < 1 || !pt || pt->bytes < cc_kvpg_ints(g) * 4) return 0;
    if (p->mode == 6) {
        coli_launch(cc_kvp_reset_k, dim3(64u), 256, 0, c->stream, (int *)fpw(pt), *g);
        return launched(c, "kvqp reset");
    }
    const int pcap = g->slots * g->pg;
    if (p->D != 256 || p->S < 1 || p->KVH < 1 || (p->kbits != 4 && p->kbits != 8 && p->kbits != 16) ||
        (p->vbits != 4 && p->vbits != 8 && p->vbits != 16) || p->cap < 1 || (size_t)g->pages * g->pg < (size_t)p->cap) return 0;
    if (!ka || !va || !hk || !hv || ka->bytes < cc_kvq_bytes(p->KVH, pcap, 256, p->kbits) || va->bytes < cc_kvq_bytes(p->KVH, pcap, 256, p->vbits) ||
        hk->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, p->kbits) || hv->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, p->vbits)) return 0;
    unsigned char *dk = reinterpret_cast<unsigned char *>(fpw(ka)), *dv = reinterpret_cast<unsigned char *>(fpw(va));
    unsigned char *hkp = reinterpret_cast<unsigned char *>(fpw(hk)), *hvp = reinterpret_cast<unsigned char *>(fpw(hv));
    CcKvpView w = {dk, dv, hkp, hvp,
                   reinterpret_cast<const __half *>(dk + cc_kvq_scales_at(p->KVH, pcap, 256, p->kbits)),
                   reinterpret_cast<const __half *>(dv + cc_kvq_scales_at(p->KVH, pcap, 256, p->vbits)),
                   reinterpret_cast<const __half *>(hkp + cc_kvq_scales_at(p->KVH, p->cap, 256, p->kbits)),
                   reinterpret_cast<const __half *>(hvp + cc_kvq_scales_at(p->KVH, p->cap, 256, p->vbits)),
                   (const int *)fp(pt), g->pg, pcap, p->cap};
    const size_t hb = (size_t)p->KVH * p->lmax * 256 * 2;
    switch (p->mode) {
    case 0: {
        const size_t need = ((size_t)(p->S - 1) * p->q_row + (size_t)(p->KVH - 1) * p->q_seg + 256) * 4;
        if (!a || !b || p->pos_base < 0 || p->pos_base + p->S > p->cap || a->bytes < need || b->bytes < need) return 0;
        coli_launch(cc_kvp_put_k, dim3((unsigned)p->S, (unsigned)p->KVH, 2u), 256, 0, c->stream, fp(a), fp(b), dk, dv, hkp, hvp,
                    (const int *)fp(pt), *p, *g);
        return launched(c, "kvqp put");
    }
    case 1: {
        const size_t sb = ((size_t)p->sel_off + (size_t)p->S * p->sel_row) * 4;
        if (!kh || !vh || !sel || !sel2 || sel == sel2 || p->lmax < 1 || p->sel_row < 2 || kh->bytes < hb * p->S || vh->bytes < hb * p->S ||
            sel->bytes < sb || sel2->bytes < sb) return 0;
        coli_launch(cc_kvp_gather_k, dim3((unsigned)p->lmax, (unsigned)p->S), 128, 0, c->stream, w,
                    reinterpret_cast<__half *>(fpw(kh)), reinterpret_cast<__half *>(fpw(vh)), (const int *)fp(sel), (int *)fpw(sel2), *p);
        return launched(c, "kvqp gather");
    }
    case 2:
        if (!kh || !vh || p->pos_base < 0 || p->pos_base + p->S > p->cap || p->pos_base + p->S > p->lmax || kh->bytes < hb || vh->bytes < hb) return 0;
        coli_launch(cc_kvp_range_k, dim3((unsigned)p->S, (unsigned)p->KVH), 128, 0, c->stream, w,
                    reinterpret_cast<__half *>(fpw(kh)), reinterpret_cast<__half *>(fpw(vh)), *p);
        return launched(c, "kvqp range");
    case 5: {
        const size_t sb = ((size_t)p->sel_off + (size_t)p->S * p->sel_row) * 4;
        if (!sel || p->lmax < 1 || p->sel_row < 2 || sel->bytes < sb) return 0;
        coli_launch(cc_kvp_resolve_k, dim3(1u), 1024, 0, c->stream, (int *)fpw(pt), (const int *)fp(sel), *p, *g);
        if (!launched(c, "kvqp resolve")) return 0;
        coli_launch(cc_kvp_fill_k, dim3((unsigned)(g->slots < 1024 ? g->slots : 1024)), 256, 0, c->stream, (const int *)fp(pt), dk, dv,
                    (const unsigned char *)hkp, (const unsigned char *)hvp, *p, *g);
        return launched(c, "kvqp fill");
    }
    default: return 0;
    }
}
/* attn_q_rows: 1 where attn_q takes a prompt chunk's rows (more than CC_ATTN_DEC_ROWS: cc_attn_sg, from sm_80, not on
 * HIP; COLI_CUDA_ATTN_SG=0 never), 0 where it takes a decode step's alone: a caller sizes its float16 room by it */
static int cc_attn_q_rows(void) {
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const CcCtx *c = g_cur >= 0 ? &g_cc[g_cur] : nullptr;
    const char *e = getenv("COLI_CUDA_ATTN_SG");
    return c && c->up && c->major >= 8 && !(e && *e == '0');
#else
    return 0;
#endif
}
/* attn_q: a prompt chunk's rows with selection lists over a kvq cache's codes as they are (cc_attn_sg's KB, VB): 1
 * launched, 0 failed, -1 not taken here (the caller's float16 copies then). COLI_CUDA_ATTN_SG=0 never takes it */
static int cc_attn_q(CcBuf *q, CcBuf *ka, CcBuf *va, CcBuf *o, CcBuf *sel, const CcAttn *p, int kbits, int vbits) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !q || !ka || !va || !o || !sel || !p) return 0;
    static int sg = -1;
    if (sg < 0) { const char *e = getenv("COLI_CUDA_ATTN_SG"); sg = !(e && *e == '0'); }
    const int G = p->KVH > 0 ? p->H / p->KVH : 0;
    if (p->S <= CC_ATTN_DEC_ROWS) {   /* a decode step's rows: cc_attn_decg_k reading the codes (COLI_CUDA_ATTN_DEC_CODES=0: -1) */
        static int dc = -1;
        if (dc < 0) { const char *e = getenv("COLI_CUDA_ATTN_DEC_CODES"); dc = !(e && *e == '0'); }
        if (!dc || p->hd != 256 || p->has_gate || p->k_off || p->v_off || (kbits != 4 && kbits != 8 && kbits != 16) ||
            (vbits != 4 && vbits != 8 && vbits != 16) || ka->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, kbits) ||
            va->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, vbits)) return -1;
        const CcDgQ dq = {reinterpret_cast<const unsigned char *>(fp(ka)), reinterpret_cast<const unsigned char *>(fp(va)), kbits, vbits, p->cap};
        return cc_attn_t<__half>(q, ka, va, o, nullptr, sel, p, &dq);
    }
#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    if (!sg || c->major < 8 || p->S < 1 || p->hd != 256 || p->has_gate || p->sel_row <= 0 || G < 1 || G > 16 || p->H % p->KVH ||
        p->q_seg % 4 || p->q_off % 4 || p->q_row % 4 || p->k_off || p->v_off ||
        ka->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, kbits) || va->bytes < cc_kvq_bytes(p->KVH, p->cap, 256, vbits)) return -1;
    const dim3 gr((unsigned)p->S, (unsigned)p->KVH);
#define CC_ATTN_Q(KB_, VB_) if (kbits == KB_ && vbits == VB_) { \
        coli_launch(cc_attn_sg<KB_, VB_, __half>, gr, 128, 0, c->stream, fp(q), (const void *)fp(ka), (const void *)fp(va), fpw(o), (const float *)nullptr, (const int *)fp(sel), *p, G); \
        return launched(c, "attn (tensor cores, a row's selection list, the kvq codes)"); }
    CC_ATTN_Q(4, 4) CC_ATTN_Q(8, 4) CC_ATTN_Q(8, 8) CC_ATTN_Q(4, 8) CC_ATTN_Q(16, 16)
#undef CC_ATTN_Q
#else
    (void)sg; (void)G;
#endif
    return -1;
}
#else
static int cc_copy_regions_h(CcBuf *, CcBuf *, const CcRegion *, int) { return 0; }
static int cc_attn_h(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcAttn *) { return 0; }
static int cc_attn_wh(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcAttnW *, int) { return 0; }
static int cc_kvh(void) { return 0; }
static int cc_kvq(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcKvq *) { return 0; }
static int cc_kvqp(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcKvq *,
                   const CcKvPg *) { return 0; }
static int cc_attn_q(CcBuf *, CcBuf *, CcBuf *, CcBuf *, CcBuf *, const CcAttn *, int, int) { return -1; }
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
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(COLI_GPU_PORTABLE_ONLY)
    return 1;
#else
    cudaFuncAttributes fa;
    const int own = cudaFuncGetAttributes(&fa, (const void *)cc_norm_k) == cudaSuccess;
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
/* COLI_CUDA_RELATTN_GQA=0: a decode step's split on ccg_relattn_k's (head, row, tile) blocks. Read at each call (the tests). */
/* COLI_INK2_MIX4 (cuda_inkc.cuh's cc_ink2_mix4_go): the residual mixes in the reference engine's form, read at each call */
static int cc_ink2_mix4_on(void) {
    const char *e = getenv("COLI_INK2_MIX4");
    return !(e && *e == '0');
}
static int cc_relattn_gqa_on(void) {
    const char *e = getenv("COLI_CUDA_RELATTN_GQA");
    return !(e && *e == '0');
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
/* COLI_INK2_PF_ATTN (on): a prompt chunk's attention over fp8 rings on the tensor cores (cuda_inkc.cuh's
 * ccg_relattn_pf_k). Read at each call (the tests) */
static int cc_ink2_pf_attn(void) {
    const char *e = getenv("COLI_INK2_PF_ATTN");
    return !(e && *e == '0');
}
/* COLI_INK2_TC_ATTN (on): a decode step's global layer over fp8 rings on the tensor cores (cuda_inkc.cuh's
 * ccg_relattn_tc_k). Read at each call (the tests) */
static int cc_ink2_tc_attn(void) {
    const char *e = getenv("COLI_INK2_TC_ATTN");
    return !(e && *e == '0');
}
/* COLI_INK2_SCONV_PAR (on): a prompt chunk's short convolution on (channels, 16-row tiles) (cuda_inkc.cuh's
 * ccg_sconv_par_k). Read at each call (the tests) */
static int cc_ink2_sconv_par(void) {
    const char *e = getenv("COLI_INK2_SCONV_PAR");
    return !(e && *e == '0');
}
static int g_cc_rel16;       /* Inkling's rings in float16 (cuda_inkc.cuh, relattn_kv16) */
static int g_cc_rel8;        /* Inkling's rings in fp8 (cuda_inkc.cuh, relattn_kv8) */
#include "cuda_inkc.cuh"    /* Inkling's and Inkling-2's ops */
#include "cuda_dflash.cuh"  /* DFlash2's drafter's convolution */
#include "cuda_hadamard.cuh"  /* prism.hadamard's activation rotation */
#include "cuda_hy4c.cuh"     /* Hy4-Flash's layer ops */
#include "cuda_hy4mla.cuh"   /* its attention over a Q8_0 latent cache */
/* graphs: the ops between graph_begin and graph_end recorded on the stream, instantiated once and
 * replayed with one launch. HIP: no graphs, NULL entries. */
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
static int cc_graph_begin(void) {
    CcCtx *c = live();
    if (!c || c->capturing) return 0;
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
    if (cudaSetDevice(c->device) != cudaSuccess) { c->capturing = 0; c->lost = 1; (void)cudaGetLastError(); return nullptr; }
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(c->stream, &g);
    c->capturing = 0;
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
    if (!cc_ok(c, cudaGraphLaunch((cudaGraphExec_t)g, c->stream), "graph launch")) return 0;
    /* a frame's graph may hold a signal the host spins on (cc_signal's, the routes'): under a driver that batches
     * launches (cc_flush_on) it waits in the driver until a call flushes it, as an eager signal does */
    if (cc_flush_on(c->device)) {
        const cudaError_t q = cudaStreamQuery(c->stream);
        if (q == cudaErrorNotReady) (void)cudaGetLastError();
        else if (!cc_ok(c, q, "graph flush")) return 0;
    }
    return 1;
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
static const void *cc_graph_scratch(void) { return nullptr; }
#define CC_GRAPH_OPS cc_graph_begin, cc_graph_end, cc_graph_launch, cc_graph_free, cc_graph_scratch
#else
#define CC_GRAPH_OPS nullptr, nullptr, nullptr, nullptr, nullptr
#endif

/* ---- an image transformer's big products by cuBLASLt's f16 GEMM, as the reference engine's dit_gemm: the matrix held
 * as halves on the card (made once from the tensor's int8 rows, each weight code x its row's scale rounded to f16), the
 * input rows rounded to halves (the f16 the chain's own tiles give them), f32 sums. Qwen-Image-2.1's 4096-row products on
 * a GB10: 25 -> 89 TFLOP/s. */
#ifdef CC_LT
__global__ static void __launch_bounds__(256) cc_h16w_k(const int8_t *__restrict__ w, const float *__restrict__ sc,
                                                        __half *__restrict__ o, size_t n, int K) {
    COLI_PDL_WAIT();
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256)
        o[i] = __float2half_rn((float)w[i] * sc[i / (size_t)K]);
}
__global__ static void __launch_bounds__(256) cc_h16wf_k(const float *__restrict__ w, __half *__restrict__ o, size_t n) {
    COLI_PDL_WAIT();
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) o[i] = __float2half_rn(w[i]);
}
__global__ static void __launch_bounds__(256) cc_f2h_k(const float *__restrict__ x, __half2 *__restrict__ o, size_t n2) {
    COLI_PDL_WAIT();
    const float2 *x2 = reinterpret_cast<const float2 *>(x);
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n2; i += (size_t)gridDim.x * 256) o[i] = __float22half2_rn(x2[i]);
}
static CcLtPlan g_h16p[128];
static int g_h16n;
static const CcLtPlan *cc_h16_plan(int M, int N, int K, size_t wsb) {
    for (int i = 0; i < g_h16n; i++)
        if (g_h16p[i].M == M && g_h16p[i].N == N && g_h16p[i].K == K) return g_h16p[i].ok ? &g_h16p[i] : nullptr;
    if (g_h16n == 128) return nullptr;
    CcLtPlan *p = &g_h16p[g_h16n++];
    *p = CcLtPlan{M, N, K, 0, nullptr, nullptr, nullptr, nullptr, {}};
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t res = {};
    int found = 0;
    if (g_lt.md_create(&p->md, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT) != CUBLAS_STATUS_SUCCESS ||
        g_lt.md_set(p->md, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->la, CUDA_R_16F, (uint64_t)K, (uint64_t)N, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lb, CUDA_R_16F, (uint64_t)K, (uint64_t)M, K) != CUBLAS_STATUS_SUCCESS ||
        g_lt.ml_create(&p->lc, CUDA_R_32F, (uint64_t)N, (uint64_t)M, N) != CUBLAS_STATUS_SUCCESS ||
        g_lt.pr_create(&pref) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    const int hs = g_lt.pr_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb) == CUBLAS_STATUS_SUCCESS &&
                   g_lt.heur(g_lt.lt, p->md, p->la, p->lb, p->lc, p->lc, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
    g_lt.pr_destroy(pref);
    if (!hs) return nullptr;
    p->algo = res.algo;
    p->ok = 1;
    return p;
}
#endif
/* h16w: the int8 tensor t (fmt 1, a scale a row) as O x I halves into wh from half off on (the matrices of one product
 * one after another: q, k and v; gate and up); also loads cuBLASLt (outside a frame).
 * 1 done, 0 failed, -1 not taken (no cuBLASLt, another format, wh too small: nothing launched) */
static int cc_h16w(ColiCudaTensor *t, CcBuf *wh, size_t off) {
#ifdef CC_LT
    CcCtx *c = live();
    if (!c || c->capturing) return c ? -1 : 0;
    int f, I, O;
    const void *w; const float *sc;
    if (!t || !wh || !coli_cuda_tensor_shape(t, &f, &I, &O) || (f != 1 && f != 0) || I % 8 || O % 8 || off % 8 ||
        (off + (size_t)I * O) * 2 > wh->bytes || !coli_cuda_tensor_dev(t, &w, &sc, nullptr) || (f == 1 && !sc) || !cc_lt_load())
        return -1;
    const size_t n = (size_t)I * O;
    const dim3 g(grid1(n, 256) < 4096u ? grid1(n, 256) : 4096u);
    if (f == 1) coli_launch(cc_h16w_k, g, 256, 0, c->stream, (const int8_t *)w, sc, reinterpret_cast<__half *>(fpw(wh)) + off, n, I);
    else coli_launch(cc_h16wf_k, g, 256, 0, c->stream, (const float *)w, reinterpret_cast<__half *>(fpw(wh)) + off, n);
    return launched(c, "h16w");
#else
    (void)t; (void)wh; (void)off;
    return -1;
#endif
}
/* h16gemm: y (+yo, S rows of O) = rows W^T, W the O x I halves in wh, the rows x (+xo, S rows of I) rounded to halves
 * into xh first, or (x NULL) the halves xh holds already (qi_resln's, qi_swiglu's); ws: cuBLASLt's workspace.
 * 1 done, 0 failed, -1 not taken (nothing launched) */
static int cc_h16gemm(CcBuf *wh, int O, int I, CcBuf *x, size_t xo, int S, CcBuf *y, size_t yo, CcBuf *xh, CcBuf *ws, float alpha) {
#ifdef CC_LT
    CcCtx *c = live();
    if (!c) return 0;
    if (g_lt.state <= 0 || !wh || !y || !xh || !ws || S < 1 || I < 8 || O < 8 || I % 8 || O % 8 || (size_t)I * O * 2 > wh->bytes ||
        (x && (xo + (size_t)S * I) * 4 > x->bytes) || (yo + (size_t)S * O) * 4 > y->bytes || (size_t)S * I * 2 > xh->bytes ||
        ((xo | yo) & 3))
        return -1;
    const CcLtPlan *pl = cc_h16_plan(S, O, I, ws->bytes);
    if (!pl) return -1;
    if (x) {
        const size_t n2 = (size_t)S * I / 2;
        coli_launch(cc_f2h_k, dim3(grid1(n2, 256) < 4096u ? grid1(n2, 256) : 4096u), 256, 0, c->stream, fp(x) + xo,
                    reinterpret_cast<__half2 *>(fpw(xh)), n2);
    }
    const float zero = 0.f;
    float *yp = fpw(y) + yo;
    if (g_lt.matmul(g_lt.lt, pl->md, &alpha, fp(wh), pl->la, fp(xh), pl->lb, &zero, yp, pl->lc, yp, pl->lc, &pl->algo,
                    fpw(ws), ws->bytes, c->stream) != CUBLAS_STATUS_SUCCESS)
        return 0;
    return launched(c, "h16gemm");
#else
    (void)wh; (void)O; (void)I; (void)x; (void)xo; (void)S; (void)y; (void)yo; (void)xh; (void)ws; (void)alpha;
    return -1;
#endif
}
/* qi_resln: a row a block, as ew's CC_EW_GATE_ADD then enc_norm's LayerNorm (mode 0) did it, the same floats, in one
 * launch: (h given) x += prm[g_off + c] * h, written back; then LayerNorm(x) * prm[s_off + c] rounded to halves into
 * xh (what h16gemm's conversion made of enc_norm's floats): the reference engine's res_ln_mod_f16. D <= 4096 */
__global__ static void __launch_bounds__(256) cc_qi_resln_k(float *__restrict__ x, const float *__restrict__ h,
                                                            const float *__restrict__ prm, __half *__restrict__ xh, int D,
                                                            int g_off, int s_off, float eps) {
    COLI_PDL_WAIT();
    __shared__ double red[256];
    const int tid = threadIdx.x;
    const size_t rb = (size_t)blockIdx.x * D;
    float t[16];
    double s = 0.0;
    for (int k = 0; k < 16; k++) {
        const int i = tid + 256 * k;
        t[k] = 0.0f;
        if (i < D) {
            float v = x[rb + i];
            if (h) { v = v + prm[g_off + i] * h[rb + i]; x[rb + i] = v; }
            t[k] = v;
            s += v;
        }
    }
    const double mean = cc_enc_sum256(s, red, tid) / D;
    double q = 0.0;
    for (int k = 0; k < 16; k++) { const int i = tid + 256 * k; if (i < D) { const double c = (double)t[k] - mean; q += c * c; } }
    const double var = cc_enc_sum256(q, red, tid) / D;
    const float rstd = (float)(1.0 / sqrt(var + (double)eps));
    for (int k = 0; k < 16; k++) {
        const int i = tid + 256 * k;
        if (i < D) xh[rb + i] = __float2half_rn((float)((double)t[k] - mean) * rstd * prm[s_off + i]);
    }
}
/* qi_swiglu: gu's rows [gate M | up M] (one h16gemm of the two matrices) to silu(gate) * up as ew's CC_EW_SWIGLU, rounded
 * to halves into xh for the next h16gemm: the reference engine's swiglu_f16 */
__global__ static void __launch_bounds__(256) cc_qi_swiglu_k(const float *__restrict__ gu, __half *__restrict__ xh, size_t n, int M) {
    COLI_PDL_WAIT();
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
        const size_t r = i / (size_t)M, c = i - r * (size_t)M;
        const float g = gu[r * 2 * (size_t)M + c];
        xh[i] = __float2half_rn((g / (1.f + expf(-g))) * gu[r * 2 * (size_t)M + M + c]);
    }
}
static int cc_qi_resln(CcBuf *x, CcBuf *h, CcBuf *prm, int g_off, int s_off, CcBuf *xh, int S, int D, float eps) {
    CcCtx *c = live();
    if (!c) return 0;
    if (!x || !prm || !xh || S < 1 || D < 1 || D > 4096 || (size_t)S * D * 4 > x->bytes || (h && (size_t)S * D * 4 > h->bytes) ||
        (size_t)S * D * 2 > xh->bytes || g_off < 0 || s_off < 0 || (size_t)(s_off + D) * 4 > prm->bytes || (h && (size_t)(g_off + D) * 4 > prm->bytes))
        return -1;
    coli_launch(cc_qi_resln_k, dim3((unsigned)S), 256, 0, c->stream, fpw(x), h ? fp(h) : (const float *)nullptr, fp(prm),
                reinterpret_cast<__half *>(fpw(xh)), D, g_off, s_off, eps);
    return launched(c, "qi_resln");
}
static int cc_qi_swiglu(CcBuf *gu, CcBuf *xh, int S, int M) {
    CcCtx *c = live();
    if (!c) return 0;
    const size_t n = (size_t)S * M;
    if (!gu || !xh || S < 1 || M < 1 || n * 2 * 4 > gu->bytes || n * 2 > xh->bytes) return -1;
    coli_launch(cc_qi_swiglu_k, dim3(grid1(n, 256) < 8192u ? grid1(n, 256) : 8192u), 256, 0, c->stream, fp(gu),
                reinterpret_cast<__half *>(fpw(xh)), n, M);
    return launched(c, "qi_swiglu");
}

/* qi_qkvpost: the reference engine's qkv_post. A warp a (token, head), hd 128: an image token's q and k rows of qkv3
 * (+qo, rows of 3D) RMS-normed by prm's weights (w_off: q's, w_off + hd: k's), then turned by cs's pairs (cc_norm and
 * cc_mla_rope's style 1, the same products), and its v, as halves head by head: Q [H][N][hd], K and V [H][L+N][hd] in
 * qkvh; a prompt token's k and v from pk and pv (rows of D, already normed and turned). */
__global__ static void __launch_bounds__(256) cc_qi_qkvpost_k(const float *__restrict__ qkv, const float *__restrict__ pk,
                                                              const float *__restrict__ pv, const float *__restrict__ prm,
                                                              const float *__restrict__ cs, __half *__restrict__ qkvh,
                                                              size_t qo, int w_off, int N, int L, int H, float eps) {
    COLI_PDL_WAIT();
    const int lane = threadIdx.x & 31, wg = (int)blockIdx.x * 8 + (threadIdx.x >> 5), T = L + N, D = H * 128;
    if (wg >= T * H) return;
    const int t = wg / H, h = wg - t * H;
    __half *Q = qkvh, *K = qkvh + (size_t)N * D, *V = K + (size_t)T * D;
    const size_t kd = ((size_t)h * T + t) * 128;
    if (t < L) {
        const float4 a = *reinterpret_cast<const float4 *>(pk + (size_t)t * D + h * 128 + lane * 4);
        const float4 b = *reinterpret_cast<const float4 *>(pv + (size_t)t * D + h * 128 + lane * 4);
        __half2 *ko = reinterpret_cast<__half2 *>(K + kd + lane * 4), *vo = reinterpret_cast<__half2 *>(V + kd + lane * 4);
        ko[0] = __floats2half2_rn(a.x, a.y); ko[1] = __floats2half2_rn(a.z, a.w);
        vo[0] = __floats2half2_rn(b.x, b.y); vo[1] = __floats2half2_rn(b.z, b.w);
        return;
    }
    const int n = t - L;
    const float *row = qkv + qo + (size_t)n * 3 * D + h * 128;
    const float *c = cs + (size_t)n * 128;
    #pragma unroll
    for (int j = 0; j < 2; j++) {   /* q, then k */
        const float *x = row + j * D, *w = prm + w_off + j * 128;
        const float2 x0 = *reinterpret_cast<const float2 *>(x + 2 * lane), x1 = *reinterpret_cast<const float2 *>(x + 2 * lane + 64);
        float v = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float r = 1.f / sqrtf(v / 128.f + eps);
        __half *o = j ? K + kd : Q + ((size_t)h * N + n) * 128;
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            const int pr = lane + 32 * u;
            const float2 xv = u ? x1 : x0;
            const float a = __fmul_rn(__fmul_rn(xv.x, w[2 * pr]), r), b = __fmul_rn(__fmul_rn(xv.y, w[2 * pr + 1]), r);
            const float cc = c[2 * pr], sn = c[2 * pr + 1];
            o[pr] = __float2half_rn(__fsub_rn(__fmul_rn(a, cc), __fmul_rn(b, sn)));
            o[pr + 64] = __float2half_rn(__fadd_rn(__fmul_rn(b, cc), __fmul_rn(a, sn)));
        }
    }
    const float4 b = *reinterpret_cast<const float4 *>(row + 2 * D + lane * 4);
    __half2 *vo = reinterpret_cast<__half2 *>(V + kd + lane * 4);
    vo[0] = __floats2half2_rn(b.x, b.y); vo[1] = __floats2half2_rn(b.z, b.w);
}
static int cc_qi_qkvpost(CcBuf *qkv3, size_t qo, CcBuf *pk, CcBuf *pv, CcBuf *prm, int w_off, CcBuf *cs, CcBuf *qkvh,
                         int N, int L, int H, float eps) {
    CcCtx *c = live();
    if (!c) return 0;
    const size_t D = (size_t)H * 128, T = (size_t)L + N;
    if (!qkv3 || !prm || !cs || !qkvh || N < 1 || L < 0 || H < 1 || (L && (!pk || !pv)) || (qo & 3) ||
        (qo + (size_t)N * 3 * D) * 4 > qkv3->bytes || (L && ((size_t)L * D * 4 > pk->bytes || (size_t)L * D * 4 > pv->bytes)) ||
        (size_t)(w_off + 256) * 4 > prm->bytes || (size_t)N * 128 * 4 > cs->bytes || (N + 2 * T) * D * 2 > qkvh->bytes)
        return -1;
    coli_launch(cc_qi_qkvpost_k, dim3((unsigned)((T * H + 7) / 8)), 256, 0, c->stream, fp(qkv3), L ? fp(pk) : (const float *)nullptr,
                L ? fp(pv) : (const float *)nullptr, fp(prm), fp(cs), reinterpret_cast<__half *>(fpw(qkvh)), qo, w_off, N, L, H, eps);
    return launched(c, "qi_qkvpost");
}
/* qi_attn: the reference engine's attn_fast for NVIDIA (sm_80 and later), line for line: mma.sync m16n8k16 f16 -> f32
 * flash attention, 8 warps x 16 queries a block, 64-key tiles of K and V double-buffered by cp.async, ldmatrix (.trans
 * for V), the softmax online in f32 by exp2, P in f16; over qi_qkvpost's Q, K and V (hd 128, every key), the outputs as
 * halves in rows of H*128: the next product's operand. */
#define QA_NW 8
#define QA_BQ (QA_NW * 16)
#define QA_BKV 64
#define QA_LD (128 + 8)
#define QA_SMEM (4 * QA_BKV * QA_LD * 2)
__device__ __forceinline__ void qa_mma16816(float *c, const uint32_t *a, const uint32_t *b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}
__device__ __forceinline__ uint32_t qa_pack2(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&h);
}
__device__ __forceinline__ void qa_ldsm_x4(uint32_t *r, const __half *p, bool trans) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    (void)r; (void)p; (void)trans;
#endif
}
__device__ __forceinline__ void qa_cp16(__half *dst, const __half *src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(n));
#else
    (void)dst; (void)src; (void)ok;
#endif
}
__global__ static void __launch_bounds__(QA_NW * 32) cc_qi_attn_k(const __half *__restrict__ Q, const __half *__restrict__ K,
                                                                 const __half *__restrict__ V, __half *__restrict__ O,
                                                                 int H, int nq, int nkv, float scale_log2) {
    COLI_PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
    extern __shared__ __align__(16) unsigned char qa_raw[];
    __half *qa_smem = reinterpret_cast<__half *>(qa_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, c2 = (lane & 3) * 2, lr = lane & 7, lq = lane >> 3;
    const int head = blockIdx.y, q0 = blockIdx.x * QA_BQ + warp * 16;
    const __half *Qh = Q + (size_t)head * nq * 128;
    const __half *Kh = K + (size_t)head * nkv * 128;
    const __half *Vh = V + (size_t)head * nkv * 128;
    auto tile = [&](int st, int kv) { return qa_smem + ((st * 2 + kv) * QA_BKV) * QA_LD; };
    auto load = [&](int st, int k0) {
        for (int e = tid * 8; e < QA_BKV * 128; e += QA_NW * 32 * 8) {
            const int rr = e / 128, cc = e % 128, key = k0 + rr;
            const bool ok = key < nkv;
            const size_t off = (size_t)(ok ? key : 0) * 128 + cc;
            qa_cp16(tile(st, 0) + rr * QA_LD + cc, Kh + off, ok);
            qa_cp16(tile(st, 1) + rr * QA_LD + cc, Vh + off, ok);
        }
        asm volatile("cp.async.commit_group;\n");
    };
    uint32_t qa[128 / 16][4];
    {
        const int r0 = min(q0 + r, nq - 1), r1 = min(q0 + r + 8, nq - 1);
        for (int kc = 0; kc < 128 / 16; ++kc) {
            qa[kc][0] = *reinterpret_cast<const uint32_t *>(Qh + (size_t)r0 * 128 + kc * 16 + c2);
            qa[kc][1] = *reinterpret_cast<const uint32_t *>(Qh + (size_t)r1 * 128 + kc * 16 + c2);
            qa[kc][2] = *reinterpret_cast<const uint32_t *>(Qh + (size_t)r0 * 128 + kc * 16 + c2 + 8);
            qa[kc][3] = *reinterpret_cast<const uint32_t *>(Qh + (size_t)r1 * 128 + kc * 16 + c2 + 8);
        }
    }
    float o[128 / 8][4];
    for (int n = 0; n < 128 / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int ntiles = (nkv + QA_BKV - 1) / QA_BKV;
    load(0, 0);
    for (int it = 0; it < ntiles; ++it) {
        const int st = it & 1, k0 = it * QA_BKV;
        if (it + 1 < ntiles) {
            load(st ^ 1, k0 + QA_BKV);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        const __half *sK = tile(st, 0);
        const __half *sV = tile(st, 1);
        float s[QA_BKV / 8][4];
        for (int t = 0; t < QA_BKV / 8; ++t) {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.f;
            for (int kc = 0; kc < 128 / 16; kc += 2) {
                uint32_t b[4];
                qa_ldsm_x4(b, sK + (t * 8 + lr) * QA_LD + kc * 16 + lq * 8, false);
                qa_mma16816(s[t], qa[kc], b);
                qa_mma16816(s[t], qa[kc + 1], b + 2);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        for (int t = 0; t < QA_BKV / 8; ++t)
            for (int j = 0; j < 2; ++j) {
                const bool ok = k0 + t * 8 + c2 + j < nkv;
                s[t][j] = ok ? s[t][j] * scale_log2 : -INFINITY;
                s[t][2 + j] = ok ? s[t][2 + j] * scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, s[t][j]);
                mx1 = fmaxf(mx1, s[t][2 + j]);
            }
        for (int off = 1; off < 4; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, off));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
        for (int t = 0; t < QA_BKV / 8; ++t)
            for (int j = 0; j < 2; ++j) {
                s[t][j] = exp2f(s[t][j] - mn0);
                s[t][2 + j] = exp2f(s[t][2 + j] - mn1);
                sum0 += s[t][j];
                sum1 += s[t][2 + j];
            }
        for (int off = 1; off < 4; off <<= 1) {
            sum0 += __shfl_xor_sync(0xffffffff, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, off);
        }
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
        m0 = mn0;
        m1 = mn1;
        for (int n = 0; n < 128 / 8; ++n) {
            o[n][0] *= a0; o[n][1] *= a0; o[n][2] *= a1; o[n][3] *= a1;
        }
        for (int kc = 0; kc < QA_BKV / 16; ++kc) {
            uint32_t pa[4];
            pa[0] = qa_pack2(s[2 * kc][0], s[2 * kc][1]);
            pa[1] = qa_pack2(s[2 * kc][2], s[2 * kc][3]);
            pa[2] = qa_pack2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
            pa[3] = qa_pack2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
            for (int n = 0; n < 128 / 8; n += 2) {
                uint32_t b[4];
                qa_ldsm_x4(b, sV + (kc * 16 + (lq & 1) * 8 + lr) * QA_LD + n * 8 + (lq >> 1) * 8, true);
                qa_mma16816(o[n], pa, b);
                qa_mma16816(o[n + 1], pa, b + 2);
            }
        }
        __syncthreads();
    }
    const int row0 = q0 + r, row1 = q0 + r + 8;
    for (int n = 0; n < 128 / 8; ++n) {
        if (row0 < nq) *reinterpret_cast<__half2 *>(O + (size_t)row0 * H * 128 + head * 128 + n * 8 + c2) = __floats2half2_rn(o[n][0] / l0, o[n][1] / l0);
        if (row1 < nq) *reinterpret_cast<__half2 *>(O + (size_t)row1 * H * 128 + head * 128 + n * 8 + c2) = __floats2half2_rn(o[n][2] / l1, o[n][3] / l1);
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)H; (void)nq; (void)nkv; (void)scale_log2;
#endif
}
static int cc_qi_attn(CcBuf *qkvh, CcBuf *xh, int N, int L, int H) {
    CcCtx *c = live();
    if (!c) return 0;
#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    (void)qkvh; (void)xh; (void)N; (void)L; (void)H;
    return -1;
#else
    static int attr = 0;   /* 1 taken, -1 refused */
    if (!attr) {
        int major = 0;
        attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c->device) == cudaSuccess && major >= 8 &&
               cudaFuncSetAttribute(cc_qi_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QA_SMEM) == cudaSuccess ? 1 : -1;
        if (attr < 0) (void)cudaGetLastError();
    }
    const size_t D = (size_t)H * 128, T = (size_t)L + N;
    if (attr < 0 || !qkvh || !xh || N < 1 || L < 0 || H < 1 || H > 65535 || (N + 2 * T) * D * 2 > qkvh->bytes || (size_t)N * D * 2 > xh->bytes)
        return -1;
    const __half *Q = reinterpret_cast<const __half *>(fp(qkvh)), *K = Q + (size_t)N * D, *V = K + T * D;
    coli_launch(cc_qi_attn_k, dim3((unsigned)((N + QA_BQ - 1) / QA_BQ), (unsigned)H), QA_NW * 32, QA_SMEM, c->stream, Q, K, V,
                reinterpret_cast<__half *>(fpw(xh)), H, N, (int)T, (float)(1.0 / sqrt(128.0) * 1.4426950408889634));
    return launched(c, "qi_attn");
#endif
}

static int cc_ink2_caps_(void) { return CC_INK2_MOE | CC_INK2_LOOPGATE | CC_INK2_MOE_ROWS | CC_INK2_MOE_ROWS_I4 | CC_MOE_CLAMP | CC_ROUTE_GIVEN; }
/* buf_half: b's values BF16 bits from now (on) or floats (0); copy_h16: n values from src at soff to dst at doff, floats to
 * BF16 bits (to_half, dst marked half, cc_bf16_bits' rounding) or back (src marked half, exact). 1 done, 0 failed */
static int cc_buf_half(CcBuf *b, int on) {
    if (!b) return 0;
    b->half = on ? 1 : 0;
    return 1;
}
static int cc_copy_h16(CcBuf *dst, size_t doff, CcBuf *src, size_t soff, size_t n, int to_half) {
    CcCtx *c = live(CC_OVERLAP_DOWN);
    if (!c || !dst || !src || (to_half ? !dst->half || src->half : dst->half || !src->half)) return 0;
    if (!n) return 1;
    if ((doff + n) * (to_half ? 2 : 4) > dst->bytes || (soff + n) * (to_half ? 4 : 2) > src->bytes) return 0;
    if (to_half) coli_launch(cc_h16_copy_k<true>, grid1((n + 3) / 4, 256), 256, 0, c->stream, (void *)(hpw(dst) + doff), (const void *)(fp(src) + soff), (long long)n);
    else coli_launch(cc_h16_copy_k<false>, grid1((n + 3) / 4, 256), 256, 0, c->stream, (void *)(fpw(dst) + doff), (const void *)(hp(src) + soff), (long long)n);
    return launched(c, "streams to or from BF16");
}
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
    cc_moe_scratch_trim,
    cc_host_down_n,
    cc_kvq,
    cc_moe_scratch_lend,
    cc_kvqp,
    cc_attn_q,
    cc_norm_r,
    cc_matmul_pub,
    cc_matmul_hcmix_r,
    cc_copy_down,
    cc_apply_norm_r,
    cc_matmul_h,
    cc_ink2_mix_n,
    cc_ink2_ctrl,
    cc_ink2_post,
    cc_ink2_sconv_add,
    cc_matmul_multi_x,
    cc_ink2_mix_nw,
    cc_ink2_norm_n,
    cc_ink2_moe_join,
    cc_ink2_mix_pre,
    cc_ink2_softcap,
    cc_ink2_topk,
    cc_ink2_f8mv,
    cc_ink2_f8mm,
    cc_relattn_kv8_set,
    cc_ink2_kv8_put,
    cc_ink2_attn_ep,
    cc_attn_q_rows,
    cc_mhc_mix_split,
    cc_h16w,
    cc_h16gemm,
    cc_qi_resln,
    cc_qi_swiglu,
    cc_qi_qkvpost,
    cc_qi_attn,
    cc_device_named_,
    nullptr, nullptr, nullptr, nullptr,   /* dnconv_mx, dnrec_mx, attn_h_mx, copy_regions_h_mx: not on CUDA */
    cc_peer_ok, cc_peer_put, cc_peer_wait,
    nullptr, nullptr,   /* moe_put, moe_join: stores from a kernel into the other card's memory */
    nullptr, nullptr,   /* host_eval, eval_misses */
    cc_apply_norm_rq,
    cc_matmul_q8t,
    cc_dnconv_rec,
    cc_buf_half,
    cc_copy_h16,
    cc_matmul_hcmix_lo,
    cc_moe_merge,
    cc_moe_rows_out, cc_moe_join_peers,
    cc_host_put, cc_host_put_wait, cc_host_put_word,
    cc_hy4_kvq, cc_hy4_attq,
};
extern "C" const ColiCudaChainOps *coli_cuda_chain_ops(void) { return &g_cc_ops; }
